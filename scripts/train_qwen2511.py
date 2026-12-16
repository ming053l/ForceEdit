#!/usr/bin/env python3
"""Debiased Self-Forcing (DSF) LoRA trainer for Dual-Vision 20B Qwen-Image-Edit-2511.

Fits on a single 96 GB GPU without duplicating the 20B transformer by attaching three
PEFT adapters onto one shared frozen backbone:
  1. `lightning`  : Frozen official 4-step Qwen-Image-Edit-2511-Lightning LoRA
  2. `student_fe` : Trainable rank-16 ForceEdit DSF LoRA (attention projections)
  3. `aux_critic` : Trainable rank-16 auxiliary critic LoRA

Role switching costs zero extra VRAM:
  - Student (4-step) : adapters = ["lightning", "student_fe"]
  - Base Teacher CFG : adapters disabled (undistilled 20B Qwen-2511 with norm-preserving CFG)
  - Aux Critic       : adapters = ["aux_critic"]

Uses dual-encoder pixel-space re-encoded rollouts (feeding decoded uint8 RGB back through both
the VAE latent branch and the Qwen2.5-VL semantic branch), adaptive 1D Otsu teacher bias
removal, and a multi-step pixel-roundtrip identity anchor.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from huggingface_hub import hf_hub_download

from forceedit.config import DSFConfig
from forceedit.debias import compute_dmd_target, debias_teacher_prediction, sample_exit_step
from forceedit.training import (
    KEEP_PROMPTS,
    add_common_dsf_args,
    reject_unsupported_dsf_args,
    append_jsonl,
    load_training_chains,
    seed_everything,
    should_run_student,
)

DEFAULT_QWEN_MODEL = "Qwen/Qwen-Image-Edit-2511"
DEFAULT_LIGHTNING_REPO = "lightx2v/Qwen-Image-Edit-2511-Lightning"
DEFAULT_LIGHTNING_FILE = "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors"


def make_lightning_scheduler():
    from diffusers import FlowMatchEulerDiscreteScheduler
    return FlowMatchEulerDiscreteScheduler.from_config({
        "base_shift": math.log(3),
        "max_shift": math.log(3),
        "num_train_timesteps": 1000,
        "shift": 1.0,
        "shift_terminal": None,
        "time_shift_type": "exponential",
        "use_dynamic_shifting": True,
    })


def get_qwen_sigmas(scheduler, seq_len: int, num_steps: int, device: torch.device) -> torch.Tensor:
    from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import calculate_shift, retrieve_timesteps
    raw_sigmas = np.linspace(1.0, 1.0 / num_steps, num_steps)
    mu = calculate_shift(
        seq_len,
        scheduler.config.get("base_image_seq_len", 256),
        scheduler.config.get("max_image_seq_len", 4096),
        scheduler.config.get("base_shift", 0.5),
        scheduler.config.get("max_shift", 1.15),
    )
    retrieve_timesteps(scheduler, num_steps, device, sigmas=raw_sigmas, mu=mu)
    return scheduler.sigmas.to(device=device, dtype=torch.float32)


class Qwen2511ForceEditEngine:
    def __init__(
        self,
        device: str = "cuda:0",
        lora_rank: int = 16,
        resolution: int = 512,
        grad_ckpt: bool = True,
    ):
        import diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus as qmod
        from diffusers import QwenImageEditPlusPipeline
        from peft import LoraConfig

        self.device = torch.device(device)
        self.dtype = torch.bfloat16
        self.res = resolution
        qmod.VAE_IMAGE_SIZE = resolution * resolution

        t0 = time.time()
        print(f"[Qwen2511-FE] Loading {DEFAULT_QWEN_MODEL} -> {device}...", flush=True)
        self.scheduler = make_lightning_scheduler()
        self.pipe = QwenImageEditPlusPipeline.from_pretrained(
            DEFAULT_QWEN_MODEL, scheduler=self.scheduler, torch_dtype=self.dtype
        )
        lora_file = Path(hf_hub_download(DEFAULT_LIGHTNING_REPO, DEFAULT_LIGHTNING_FILE))
        self.pipe.set_progress_bar_config(disable=True)

        # Load frozen Lightning 4-step adapter (NOT fused so disable_adapters() recovers exact Base Teacher!)
        self.pipe.load_lora_weights(str(lora_file.parent), weight_name=lora_file.name, adapter_name="lightning")

        # Freeze all base + lightning weights
        self.pipe.vae.requires_grad_(False).eval()
        self.pipe.text_encoder.requires_grad_(False).eval()
        self.pipe.transformer.requires_grad_(False)

        # Attach trainable student_fe & aux_critic rank-r LoRAs
        target_mods = [
            "to_q", "to_k", "to_v", "to_out.0",
            "add_q_proj", "add_k_proj", "add_v_proj", "to_add_out",
        ]
        lcfg = LoraConfig(
            r=lora_rank,
            lora_alpha=lora_rank,
            lora_dropout=0.0,
            init_lora_weights="gaussian",
            target_modules=target_mods,
        )
        self.pipe.transformer.add_adapter(lcfg, adapter_name="student_fe")
        self.pipe.transformer.add_adapter(lcfg, adapter_name="aux_critic")

        # Keep trainable LoRA weights in float32 for clean AdamW precision
        for n, p in self.pipe.transformer.named_parameters():
            if ".student_fe." in n or ".aux_critic." in n:
                p.data = p.data.float()
                p.requires_grad_(True)
            else:
                p.requires_grad_(False)

        self.pipe.to(self.device)
        if grad_ckpt:
            self.pipe.transformer.enable_gradient_checkpointing()

        # Precompute VAE normalization stats
        self.z_dim = int(self.pipe.vae.config.z_dim)
        self.latents_mean = (
            torch.tensor(self.pipe.vae.config.latents_mean, device=self.device, dtype=self.dtype)
            .view(1, self.z_dim, 1, 1, 1)
        )
        self.latents_std = (
            torch.tensor(self.pipe.vae.config.latents_std, device=self.device, dtype=self.dtype)
            .view(1, self.z_dim, 1, 1, 1)
        )
        self.num_channels_latents = self.pipe.transformer.config.in_channels // 4
        h_tok = self.res // self.pipe.vae_scale_factor // 2
        w_tok = self.res // self.pipe.vae_scale_factor // 2
        self.img_shapes_1 = [[(1, h_tok, w_tok), (1, h_tok, w_tok)]]
        self.seq_len = h_tok * w_tok
        self.latent_dim = self.pipe.transformer.config.in_channels

        # Cache (sid, prompt) -> (prompt_embeds_cpu, mask_cpu) for fixed I_0 prompts (Teacher/Aux/Uncond)
        self._i0_prompt_cache: Dict[Tuple[str, str], Tuple[torch.Tensor, torch.Tensor]] = {}

        n_stu = sum(p.numel() for p in self.student_lora_params())
        n_aux = sum(p.numel() for p in self.aux_lora_params())
        print(
            f"[Qwen2511-FE] Ready in {time.time()-t0:.1f}s | student_fe={n_stu/1e6:.2f}M, aux={n_aux/1e6:.2f}M | "
            f"seq_len={self.seq_len}, VRAM={torch.cuda.memory_allocated(self.device)/1e9:.2f} GB",
            flush=True,
        )

    def student_lora_params(self) -> List[torch.nn.Parameter]:
        return [p for n, p in self.pipe.transformer.named_parameters() if ".student_fe." in n and p.requires_grad]

    def aux_lora_params(self) -> List[torch.nn.Parameter]:
        return [p for n, p in self.pipe.transformer.named_parameters() if ".aux_critic." in n and p.requires_grad]

    def set_mode_student(self) -> None:
        self.pipe.transformer.enable_adapters()
        self.pipe.transformer.set_adapter(["lightning", "student_fe"])
        # PEFT's set_adapter marks every activated adapter trainable; keep the Lightning LoRA frozen.
        for n, p in self.pipe.transformer.named_parameters():
            if ".lightning." in n:
                p.requires_grad_(False)

    def set_mode_teacher(self) -> None:
        self.pipe.transformer.disable_adapters()

    def set_mode_aux(self) -> None:
        self.pipe.transformer.enable_adapters()
        self.pipe.transformer.set_adapter(["aux_critic"])

    @torch.no_grad()
    def encode_pil_to_packed(self, pil: Image.Image) -> torch.Tensor:
        img = pil.convert("RGB").resize((self.res, self.res), Image.LANCZOS)
        t = self.pipe.image_processor.preprocess(img, self.res, self.res).unsqueeze(2)
        t = t.to(device=self.device, dtype=self.pipe.vae.dtype)
        gen = torch.Generator(device=self.device).manual_seed(0)
        z_raw = self.pipe._encode_vae_image(image=t, generator=gen)
        return self.pipe._pack_latents(z_raw, 1, self.num_channels_latents, z_raw.shape[3], z_raw.shape[4])

    @torch.no_grad()
    def decode_packed_to_pil(self, z_packed: torch.Tensor) -> Image.Image:
        unp = self.pipe._unpack_latents(z_packed.to(self.dtype), self.res, self.res, self.pipe.vae_scale_factor)
        unp = unp.to(self.pipe.vae.dtype)
        unp = unp * self.latents_std + self.latents_mean
        img = self.pipe.vae.decode(unp, return_dict=False)[0][:, :, 0]
        return self.pipe.image_processor.postprocess(img, output_type="pil")[0].convert("RGB")

    @torch.no_grad()
    def encode_dual_prompt(self, pil: Image.Image, prompt: str) -> Tuple[torch.Tensor, torch.Tensor]:
        from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import CONDITION_IMAGE_SIZE, calculate_dimensions
        img = pil.convert("RGB").resize((self.res, self.res), Image.LANCZOS)
        cw, ch = calculate_dimensions(CONDITION_IMAGE_SIZE, img.width / img.height)
        cond_img = self.pipe.image_processor.resize(img, ch, cw)
        pe, mask = self.pipe.encode_prompt(
            image=[cond_img],
            prompt=prompt,
            device=self.device,
            num_images_per_prompt=1,
            max_sequence_length=512,
        )
        return pe, mask

    @torch.no_grad()
    def get_i0_prompt(self, sid: str, pil0: Image.Image, prompt: str) -> Tuple[torch.Tensor, torch.Tensor]:
        key = (sid, prompt)
        if key not in self._i0_prompt_cache:
            pe, mask = self.encode_dual_prompt(pil0, prompt)
            self._i0_prompt_cache[key] = (pe.cpu(), mask.cpu() if mask is not None else None)
        pe_c, m_c = self._i0_prompt_cache[key]
        return pe_c.to(self.device), (m_c.to(self.device) if m_c is not None else None)

    def predict_velocity(
        self,
        x_t: torch.Tensor,
        sigma: torch.Tensor,
        cond_packed: torch.Tensor,
        prompt_embeds: torch.Tensor,
        prompt_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Single-item forward pass under bf16 autocast (keeps fp32 LoRA safe)."""
        latent_in = torch.cat([x_t.to(self.dtype), cond_packed.to(self.dtype)], dim=1)
        t_in = sigma.to(device=self.device, dtype=self.dtype).view(-1)
        with torch.autocast("cuda", dtype=self.dtype):
            v = self.pipe.transformer(
                hidden_states=latent_in,
                timestep=t_in,
                guidance=None,
                encoder_hidden_states_mask=prompt_mask,
                encoder_hidden_states=prompt_embeds,
                img_shapes=self.img_shapes_1,
                return_dict=False,
            )[0]
        return v[:, : x_t.size(1)]

    def save_student_lora(self, out_dir: Path, tag: str) -> Path:
        from peft.utils import get_peft_model_state_dict
        from safetensors.torch import save_file

        sub = out_dir / tag
        sub.mkdir(parents=True, exist_ok=True)
        peft_sd = get_peft_model_state_dict(self.pipe.transformer, adapter_name="student_fe")
        prefixed = {f"transformer.{k}": v.detach().to(torch.bfloat16).cpu() for k, v in peft_sd.items()}
        st_path = sub / "pytorch_lora_weights.safetensors"
        save_file(prefixed, str(st_path))
        return st_path


@torch.no_grad()
def collect_dual_rollout(
    engine: Qwen2511ForceEditEngine,
    chain: Dict[str, Any],
    pil0: Image.Image,
    i0_packed: torch.Tensor,
    exit_step: int,
    num_steps: int,
    p_pixel_rt: float,
    rng: random.Random,
) -> Tuple[List[torch.Tensor], List[Tuple[torch.Tensor, torch.Tensor]], List[torch.Tensor], List[torch.Tensor], float, int]:
    turns = chain["turns"]
    n_turns = len(turns)
    sigmas = get_qwen_sigmas(engine.scheduler, engine.seq_len, num_steps, engine.device)
    s_exit = float(sigmas[exit_step].item())
    s_after = float(sigmas[exit_step + 1].item())

    engine.set_mode_student()
    engine.pipe.transformer.eval()

    cur_packed = i0_packed
    cur_pil = pil0
    cur_conds: List[torch.Tensor] = []
    cur_pe_list: List[Tuple[torch.Tensor, torch.Tensor]] = []
    x_s_list: List[torch.Tensor] = []
    xhat_list: List[torch.Tensor] = []
    rts = 0

    for turn_idx, turn in enumerate(turns):
        pe_c, pm_c = engine.encode_dual_prompt(cur_pil, turn["instruction"])
        x = torch.randn((1, engine.seq_len, engine.latent_dim), device=engine.device, dtype=torch.float32)

        for k in range(exit_step):
            s_cur, s_nxt = sigmas[k], sigmas[k + 1]
            v = engine.predict_velocity(x, s_cur, cur_packed, pe_c, pm_c).float()
            x = x + (s_nxt - s_cur) * v

        x_s = x.clone()
        v_s = engine.predict_velocity(x_s, sigmas[exit_step], cur_packed, pe_c, pm_c).float()
        xhat_e = x_s - s_exit * v_s

        cur_conds.append(cur_packed)
        cur_pe_list.append((pe_c.cpu(), pm_c.cpu() if pm_c is not None else None))
        x_s_list.append(x_s.to(engine.dtype))
        xhat_list.append(xhat_e)

        if turn_idx + 1 < n_turns:
            x_next = x_s + (s_after - s_exit) * v_s
            for k in range(exit_step + 1, num_steps):
                s_cur, s_nxt = sigmas[k], sigmas[k + 1]
                v = engine.predict_velocity(x_next, s_cur, cur_packed, pe_c, pm_c).float()
                x_next = x_next + (s_nxt - s_cur) * v
            # Always decode for Qwen2.5-VL semantic branch; optionally re-encode VAE latent for pixel-RT feedback
            out_pil = engine.decode_packed_to_pil(x_next)
            cur_pil = out_pil
            if p_pixel_rt > 0.0 and rng.random() < p_pixel_rt:
                cur_packed = engine.encode_pil_to_packed(out_pil)
                rts += 1
            else:
                cur_packed = x_next.to(engine.dtype)

    return cur_conds, cur_pe_list, x_s_list, xhat_list, s_exit, rts


def run_aux_step(
    engine: Qwen2511ForceEditEngine,
    opt_aux: torch.optim.Optimizer,
    chain: Dict[str, Any],
    pil0: Image.Image,
    i0_packed: torch.Tensor,
    num_steps: int,
    p_pixel_rt: float,
    grad_clip: float,
    rng: random.Random,
) -> Dict[str, float]:
    turns = chain["turns"]
    n_turns = len(turns)
    sid = str(chain.get("sid") or chain.get("chain_id") or chain["source_path"])
    exit_step = sample_exit_step(num_steps, True, rng)

    _, _, _, xhat_list, _, rts = collect_dual_rollout(
        engine, chain, pil0, i0_packed, exit_step, num_steps, p_pixel_rt, rng
    )

    engine.set_mode_aux()
    engine.pipe.transformer.train()
    opt_aux.zero_grad(set_to_none=True)

    losses = []
    for turn_idx in range(n_turns):
        xhat = xhat_list[turn_idx].float()
        tau = torch.empty((1,), device=engine.device, dtype=torch.float32).uniform_(0.02, 0.98)
        eps = torch.randn_like(xhat)
        x_tau = (1.0 - tau.view(1, 1, 1)) * xhat + tau.view(1, 1, 1) * eps
        target_v = eps - xhat
        pe_h, pm_h = engine.get_i0_prompt(sid, pil0, turns[turn_idx]["compound"])
        v_aux = engine.predict_velocity(x_tau, tau, i0_packed, pe_h, pm_h).float()
        loss = F.mse_loss(v_aux, target_v, reduction="mean")
        (loss / n_turns).backward()
        losses.append(float(loss.item()))

    grad_norm = float(torch.nn.utils.clip_grad_norm_(engine.aux_lora_params(), grad_clip).item())
    opt_aux.step()
    opt_aux.zero_grad(set_to_none=True)
    return {"aux_loss": float(np.mean(losses)), "aux_gn": grad_norm, "rts": float(rts)}


def run_student_step(
    engine: Qwen2511ForceEditEngine,
    opt_stu: torch.optim.Optimizer,
    chain: Dict[str, Any],
    pil0: Image.Image,
    i0_packed: torch.Tensor,
    num_steps: int,
    cfg_scale: float,
    p_pixel_rt: float,
    vae_id_weight: float,
    grad_clip: float,
    rng: random.Random,
) -> Dict[str, float]:
    turns = chain["turns"]
    n_turns = len(turns)
    sid = str(chain.get("sid") or chain.get("chain_id") or chain["source_path"])
    exit_step = sample_exit_step(num_steps, True, rng)

    cur_conds, cur_pe_list, x_s_list, xhat_det_list, s_exit, rts = collect_dual_rollout(
        engine, chain, pil0, i0_packed, exit_step, num_steps, p_pixel_rt, rng
    )

    # 1) Precompute adaptive-Otsu debiased teacher CFG + aux DMD targets
    pe_neg, pm_neg = engine.get_i0_prompt(sid, pil0, " ")
    target_dmds: List[torch.Tensor] = []
    dmd_norms: List[float] = []

    with torch.no_grad():
        engine.pipe.transformer.eval()
        for turn_idx in range(n_turns):
            xhat_det = xhat_det_list[turn_idx].float()
            tau = torch.empty((1,), device=engine.device, dtype=torch.float32).uniform_(0.02, 0.98)
            eps = torch.randn_like(xhat_det)
            tau_v = tau.view(1, 1, 1)
            x_tau = (1.0 - tau_v) * xhat_det + tau_v * eps
            pe_h, pm_h = engine.get_i0_prompt(sid, pil0, turns[turn_idx]["compound"])

            engine.set_mode_teacher()
            v_cond = engine.predict_velocity(x_tau, tau, i0_packed, pe_h, pm_h).float()
            if cfg_scale > 1.0:
                v_unc = engine.predict_velocity(x_tau, tau, i0_packed, pe_neg, pm_neg).float()
                comb = v_unc + cfg_scale * (v_cond - v_unc)
                cond_norm = torch.norm(v_cond, dim=-1, keepdim=True)
                comb_norm = torch.norm(comb, dim=-1, keepdim=True).clamp(min=1e-6)
                v_teacher = comb * (cond_norm / comb_norm)
            else:
                v_teacher = v_cond

            engine.set_mode_aux()
            v_aux = engine.predict_velocity(x_tau, tau, i0_packed, pe_h, pm_h).float()

            x0_teacher, _ = debias_teacher_prediction(x_tau - tau_v * v_teacher, i0_packed, adaptive_otsu=True)
            target_dmd, g_abs = compute_dmd_target(xhat_det, x0_teacher, x_tau - tau_v * v_aux)
            target_dmds.append(target_dmd)
            dmd_norms.append(g_abs)

    # 2) Differentiable student exit-step backward over turns
    engine.set_mode_student()
    engine.pipe.transformer.train()
    opt_stu.zero_grad(set_to_none=True)
    s_exit_t = torch.tensor([s_exit], device=engine.device, dtype=torch.float32)

    for turn_idx in range(n_turns):
        pe_c = cur_pe_list[turn_idx][0].to(engine.device)
        pm_c = cur_pe_list[turn_idx][1].to(engine.device) if cur_pe_list[turn_idx][1] is not None else None
        v_s = engine.predict_velocity(x_s_list[turn_idx], s_exit_t, cur_conds[turn_idx], pe_c, pm_c).float()
        xhat = x_s_list[turn_idx].float() - s_exit * v_s
        loss_dmd = 0.5 * F.mse_loss(xhat, target_dmds[turn_idx], reduction="mean")
        (loss_dmd / n_turns).backward()

    # 3) Multi-step dual-encoder pixel-RT identity anchor across all denoising steps
    id_val = 0.0
    if vae_id_weight > 0.0:
        sigmas = get_qwen_sigmas(engine.scheduler, engine.seq_len, num_steps, engine.device)
        with torch.no_grad():
            engine.pipe.transformer.eval()
            n_rt = rng.choice([1, 1, 2])
            z_rt = i0_packed
            pil_rt = pil0
            for _ in range(n_rt):
                pil_rt = engine.decode_packed_to_pil(z_rt)
                z_rt = engine.encode_pil_to_packed(pil_rt)
            pe_k, pm_k = engine.encode_dual_prompt(pil_rt, rng.choice(KEEP_PROMPTS))
            x_id = torch.randn((1, engine.seq_len, engine.latent_dim), device=engine.device, dtype=torch.float32)

        engine.pipe.transformer.train()
        id_losses = []
        step_weights = [0.15, 0.20, 0.25, 0.40] if num_steps == 4 else [1.0 / num_steps] * num_steps
        for k in range(num_steps):
            s_cur = float(sigmas[k].item())
            s_nxt = float(sigmas[k + 1].item())
            x_in = x_id.detach().to(engine.dtype)
            v_id = engine.predict_velocity(x_in, torch.tensor([s_cur], device=engine.device), z_rt, pe_k, pm_k).float()
            xhat_id = x_in.float() - s_cur * v_id
            loss_k = F.mse_loss(xhat_id, i0_packed.float(), reduction="mean")
            (vae_id_weight * step_weights[k] * loss_k).backward()
            id_losses.append(float(loss_k.item()))
            with torch.no_grad():
                x_id = x_id.detach() + (s_nxt - s_cur) * v_id.detach()
        id_val = float(np.mean(id_losses))

    grad_norm = float(torch.nn.utils.clip_grad_norm_(engine.student_lora_params(), grad_clip).item())
    opt_stu.step()
    opt_stu.zero_grad(set_to_none=True)
    return {
        "dmd_g_abs": float(np.mean(dmd_norms)),
        "vae_id_loss": id_val,
        "stu_gn": grad_norm,
        "exit_step": float(exit_step),
        "rts": float(rts),
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Train ForceEdit DSF LoRA on Qwen-Image-Edit-2511.")
    add_common_dsf_args(
        ap,
        defaults=DSFConfig(
            total_iters=205,
            cfg_scale=3.5,
            student_lr=3e-5,
            p_pixel_rt=0.60,
            save_every_student=20,
        ),
        default_out_dir="checkpoints/forceedit_qwen2511",
    )
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--resolution", type=int, default=512)
    ap.add_argument("--num-steps", type=int, default=4)
    args = ap.parse_args()
    reject_unsupported_dsf_args(ap, args, ('affine_debias_strength', 'keep_noise_std', 'batch_cfg', 'rollout_reuse_steps'))
    return args


def main() -> None:
    args = parse_args()
    rng = seed_everything(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    chains = load_training_chains(args.train_json, max_turns=5)
    print(
        f"[Qwen2511-FE] Loaded {len(chains)} chains ({sum(len(c['turns']) for c in chains)} turns) @ {args.resolution}x{args.resolution}",
        flush=True,
    )

    engine = Qwen2511ForceEditEngine(
        device=args.device,
        lora_rank=args.lora_rank,
        resolution=args.resolution,
        grad_ckpt=True,
    )
    opt_stu = torch.optim.AdamW(engine.student_lora_params(), lr=args.student_lr, betas=(0.0, 0.999), weight_decay=args.weight_decay)
    opt_aux = torch.optim.AdamW(engine.aux_lora_params(), lr=args.aux_lr, betas=(0.0, 0.999), weight_decay=args.weight_decay)

    src_cache: Dict[str, Tuple[Image.Image, torch.Tensor]] = {}

    def get_source(ch: Dict[str, Any]) -> Tuple[Image.Image, torch.Tensor]:
        sid = str(ch.get("sid") or ch.get("chain_id") or ch["source_path"])
        if sid not in src_cache:
            pil = Image.open(ch["source_path"]).convert("RGB").resize((args.resolution, args.resolution), Image.LANCZOS)
            src_cache[sid] = (pil, engine.encode_pil_to_packed(pil).cpu())
        pil, z0_c = src_cache[sid]
        return pil, z0_c.to(engine.device)

    log_path = out_dir / "train_log.jsonl"
    student_updates = 0
    t_start = time.time()

    for it in range(1, args.total_iters + 1):
        t_it = time.time()
        rec: Dict[str, Any] = {"iter": it}

        do_stu = should_run_student(it, args.warmup_iters, args.student_interval)
        if do_stu:
            ch_s = rng.choice(chains)
            pil_s, z0_s = get_source(ch_s)
            rec.update(
                run_student_step(
                    engine, opt_stu, ch_s, pil_s, z0_s,
                    num_steps=args.num_steps,
                    cfg_scale=args.cfg_scale,
                    p_pixel_rt=args.p_pixel_rt,
                    vae_id_weight=args.identity_weight,
                    grad_clip=args.grad_clip,
                    rng=rng,
                )
            )
            student_updates += 1
            rec["student_update"] = student_updates

        ch_a = rng.choice(chains)
        pil_a, z0_a = get_source(ch_a)
        rec.update(
            run_aux_step(
                engine, opt_aux, ch_a, pil_a, z0_a,
                num_steps=args.num_steps,
                p_pixel_rt=args.p_pixel_rt,
                grad_clip=args.grad_clip,
                rng=rng,
            )
        )
        rec["iter_sec"] = round(time.time() - t_it, 2)
        rec["vram_peak_gb"] = round(torch.cuda.max_memory_allocated(engine.device) / 1e9, 2)
        append_jsonl(log_path, rec)

        if do_stu or it <= 5 or it % 10 == 0 or it == args.total_iters:
            stu_str = f" | STU#{student_updates:03d} g={rec['dmd_g_abs']:.3f} id={rec['vae_id_loss']:.4f}" if do_stu else ""
            print(f"[iter {it:03d}/{args.total_iters}] aux={rec['aux_loss']:.4f}{stu_str} | {rec['iter_sec']:.1f}s/it", flush=True)

        if do_stu and (student_updates % args.save_every_student == 0):
            print(f"  -> Saved checkpoint: {engine.save_student_lora(out_dir, f'student_step{student_updates:03d}')}", flush=True)

    final_p = engine.save_student_lora(out_dir, "final")
    print(f"\nTraining complete: {student_updates} student updates in {(time.time() - t_start) / 60:.1f}m -> {final_p}", flush=True)


if __name__ == "__main__":
    main()
