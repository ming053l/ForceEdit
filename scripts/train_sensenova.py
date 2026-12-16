#!/usr/bin/env python3
"""Debiased Self-Forcing (DSF) LoRA trainer for VAE-free SenseNova-U1.5-8B-MoT.

Architecture layout:
  - Student (`cuda:0`, ~42 GB):
      * Base `sensenova/SenseNova-U1.5-8B-MoT` (bf16) with merged official 8-step V2 LoRA.
      * Trainable rank-16 fp32 LoRA (`student_fe`) on the 294 generation-expert linear layers.
  - Teacher & Auxiliary Critic (`cuda:1`, ~42 GB):
      * Untouched base `sensenova/SenseNova-U1.5-8B-MoT` (bf16) with one toggleable rank-16
        fp32 LoRA (`aux_critic`) on the same 294 generation-expert modules.
      * Teacher mode (adapters disabled): undistilled base model with official editing CFG.
      * Aux Critic mode (adapters enabled): tracks the student rollout distribution.
  - Pixel-space self-forcing rollouts (`t: 0 -> 1`), adaptive 1D Otsu global RGB teacher
    bias removal, and an all-8-step pixel-space identity anchor.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

if os.environ.get("SENSENOVA_U1_SRC"):
    sys.path.insert(0, os.environ["SENSENOVA_U1_SRC"])

clear_flash_kv_cache = None
prepare_flash_kv_cache = None
SYSTEM_MESSAGE_FOR_GEN = None
load_image_native = None
load_and_merge_lora_weight_from_safetensors = None
load_model_and_tokenizer_for_format = None


def _ensure_sensenova_u1() -> None:
    """Lazy-import optional SenseNova-U1 package so `--help` works without it installed."""
    global clear_flash_kv_cache, prepare_flash_kv_cache, SYSTEM_MESSAGE_FOR_GEN
    global load_image_native, load_and_merge_lora_weight_from_safetensors, load_model_and_tokenizer_for_format
    if load_model_and_tokenizer_for_format is not None:
        return
    try:
        import sensenova_u1  # noqa: F401 - registers NEO-Unify with transformers AutoModel
        from sensenova_u1.models.neo_unify.modeling_neo_chat import (
            clear_flash_kv_cache as _clear_kv,
            prepare_flash_kv_cache as _prep_kv,
        )
        from sensenova_u1.models.neo_unify.utils import (
            SYSTEM_MESSAGE_FOR_GEN as _sys_gen,
            load_image_native as _load_img,
        )
        from sensenova_u1.utils import (
            load_and_merge_lora_weight_from_safetensors as _load_merge_lora,
            load_model_and_tokenizer_for_format as _load_model,
        )
    except ImportError as exc:
        raise ImportError(
            "train_sensenova.py requires the official `sensenova_u1` package. "
            "Install it or set SENSENOVA_U1_SRC=/path/to/SenseNova-U1."
        ) from exc
    clear_flash_kv_cache = _clear_kv
    prepare_flash_kv_cache = _prep_kv
    SYSTEM_MESSAGE_FOR_GEN = _sys_gen
    load_image_native = _load_img
    load_and_merge_lora_weight_from_safetensors = _load_merge_lora
    load_model_and_tokenizer_for_format = _load_model
from forceedit.config import DSFConfig
from forceedit.debias import compute_dmd_target, debias_teacher_prediction, sample_exit_step
from forceedit.image_ops import pil_to_tensor, tensor_to_pil
from forceedit.training import (
    KEEP_PROMPTS,
    add_common_dsf_args,
    reject_unsupported_dsf_args,
    append_jsonl,
    load_training_chains,
    seed_everything,
    should_run_student,
)

BASE_REPO = "sensenova/SenseNova-U1.5-8B-MoT"
LORA8_REPO = "sensenova/SenseNova-U1.5-8B-MoT-LoRAs"
LORA8_FILE = "SenseNova-U1.5-8B-MoT-LoRA-8step-V2.safetensors"

# Exact 294 generation-expert linear layers across all 42 decoder layers (understanding branch untouched!)
GEN_LORA_TARGET_REGEX = r"layers\.\d+\.(self_attn\.(q|k|v|o)_proj_mot_gen|mlp_mot_gen\.(gate|up|down)_proj)$"


def pil_to_m11(pil: Image.Image, res: int, device: torch.device) -> torch.Tensor:
    return pil_to_tensor(pil, res, res, device, dtype=torch.float32, center_crop=False)


def get_gen_target_module_names(qwen_model: nn.Module) -> List[str]:
    pat = re.compile(GEN_LORA_TARGET_REGEX)
    names = [n for n, m in qwen_model.named_modules() if isinstance(m, nn.Linear) and pat.search(n)]
    assert len(names) == 294, f"Expected 294 generation-expert linears (42x7), found {len(names)}"
    return names


def inject_gen_lora_fp32(
    neo_model: nn.Module,
    rank: int,
    adapter_name: str,
    device: torch.device,
) -> Tuple[List[str], List[nn.Parameter]]:
    from peft import LoraConfig, inject_adapter_in_model

    # Freeze entire model first
    neo_model.requires_grad_(False)
    target_names = get_gen_target_module_names(neo_model.language_model.model)
    lcfg = LoraConfig(
        r=rank,
        lora_alpha=rank,
        lora_dropout=0.0,
        init_lora_weights="gaussian",
        target_modules=target_names,
        bias="none",
    )
    inject_adapter_in_model(lcfg, neo_model.language_model.model, adapter_name=adapter_name)

    params: List[nn.Parameter] = []
    for n, p in neo_model.language_model.model.named_parameters():
        if f".{adapter_name}." in n and ("lora_A" in n or "lora_B" in n):
            p.data = p.data.to(device=device, dtype=torch.float32)
            p.requires_grad_(True)
            params.append(p)
        else:
            p.requires_grad_(False)
    assert len(params) == 294 * 2, f"Expected 588 LoRA tensors, got {len(params)}"
    return target_names, params


def set_lora_enabled(neo_model: nn.Module, enabled: bool) -> None:
    from peft.tuners.tuners_utils import BaseTunerLayer

    for mod in neo_model.language_model.model.modules():
        if isinstance(mod, BaseTunerLayer):
            mod.enable_adapters(enabled)


def compute_noise_scale(model: nn.Module, res: int) -> float:
    merge_size = int(1 / model.downsample_ratio)
    grid_h = res // model.patch_size
    grid_w = res // model.patch_size
    noise_scale = float(model.noise_scale)
    if model.noise_scale_mode in ("resolution", "dynamic", "dynamic_sqrt"):
        base = float(model.noise_scale_base_image_seq_len)
        scale = math.sqrt((grid_h * grid_w) / (merge_size**2) / base)
        noise_scale = scale * float(model.noise_scale)
        if model.noise_scale_mode == "dynamic_sqrt":
            noise_scale = math.sqrt(noise_scale)
    return float(min(noise_scale, model.noise_scale_max_value))


class SenseNovaPrefixCache:
    """Lightweight detached KV-prefix bundle for one (image, prompt) pair."""

    def __init__(self, pkv: Any, idx_img: torch.Tensor, token_h: int, token_w: int):
        self.pkv = pkv
        self.idx_img = idx_img
        self.token_h = token_h
        self.token_w = token_w


class SenseNovaForceEditEngine:
    def __init__(
        self,
        student_device: str = "cuda:0",
        teacher_device: str = "cuda:1",
        lora_rank: int = 16,
        resolution: int = 512,
        num_steps: int = 8,
        timestep_shift: float = 3.0,
        t_eps: float = 0.02,
        grad_ckpt: bool = False,
    ) -> None:
        from huggingface_hub import hf_hub_download, snapshot_download

        self.stu_dev = torch.device(student_device)
        self.tea_dev = torch.device(teacher_device)
        self.dtype = torch.bfloat16
        self.res = resolution
        self.lora_rank = lora_rank
        self.num_steps = num_steps
        self.timestep_shift = timestep_shift
        self.t_eps = t_eps
        self.grad_ckpt = grad_ckpt

        snap = snapshot_download(BASE_REPO, local_files_only=False)
        lora8_path = hf_hub_download(LORA8_REPO, LORA8_FILE, local_files_only=False)

        t0 = time.time()
        print(f"[SenseNova-FE] Loading Student (Base + merged 8-step V2 LoRA) on {student_device}...", flush=True)
        self.student, self.tokenizer = load_model_and_tokenizer_for_format(
            snap, model_format="auto", dtype=self.dtype, device=student_device, for_offload=False
        )
        load_and_merge_lora_weight_from_safetensors(self.student, lora8_path)
        self.student.config.t_eps = t_eps
        self.target_names, self.stu_params = inject_gen_lora_fp32(
            self.student, rank=lora_rank, adapter_name="student_fe", device=self.stu_dev
        )
        if grad_ckpt:
            self.student.language_model.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        self.student.eval()

        print(f"[SenseNova-FE] Loading Teacher + Aux Critic (untouched Base) on {teacher_device}...", flush=True)
        self.teacher, _ = load_model_and_tokenizer_for_format(
            snap, model_format="auto", dtype=self.dtype, device=teacher_device, for_offload=False
        )
        self.teacher.config.t_eps = t_eps
        _, self.aux_params = inject_gen_lora_fp32(
            self.teacher, rank=lora_rank, adapter_name="aux_critic", device=self.tea_dev
        )
        if grad_ckpt:
            self.teacher.language_model.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        self.teacher.eval()

        # Precompute geometry & schedule constants
        self.merge_size = int(1 / self.student.downsample_ratio)
        self.patch_size = int(self.student.patch_size)
        self.full_patch = self.patch_size * self.merge_size  # 32
        self.grid_h = resolution // self.patch_size          # 32
        self.grid_w = resolution // self.patch_size          # 32
        self.token_h = resolution // self.full_patch         # 16
        self.token_w = resolution // self.full_patch         # 16
        self.seq_len = self.token_h * self.token_w           # 256
        self.noise_scale = compute_noise_scale(self.student, resolution)
        self.gen_grid_hw_stu = torch.tensor([[self.grid_h, self.grid_w]], device=self.stu_dev)
        self.gen_grid_hw_tea = torch.tensor([[self.grid_h, self.grid_w]], device=self.tea_dev)

        raw_ts = torch.linspace(0.0, 1.0, num_steps + 1, device=self.stu_dev)
        self.timesteps = self.student._apply_time_schedule(raw_ts, self.seq_len, timestep_shift).float()

        self.img_ctx_id = self.tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
        self.student.img_context_token_id = self.img_ctx_id
        self.teacher.img_context_token_id = self.img_ctx_id

        n_stu = sum(p.numel() for p in self.stu_params)
        n_aux = sum(p.numel() for p in self.aux_params)
        print(
            f"[SenseNova-FE] Ready in {time.time() - t0:.1f}s | student_fe={n_stu/1e6:.2f}M, aux={n_aux/1e6:.2f}M | "
            f"seq_len={self.seq_len}, noise_scale={self.noise_scale:.2f}, ts={[round(float(x), 3) for x in self.timesteps]} | "
            f"VRAM stu={torch.cuda.memory_allocated(self.stu_dev)/1e9:.1f}GB tea={torch.cuda.memory_allocated(self.tea_dev)/1e9:.1f}GB",
            flush=True,
        )

    @torch.no_grad()
    def build_prefix_cache(
        self,
        model: nn.Module,
        img_pil: Image.Image,
        prompt: str,
        is_img_uncond: bool = False,
        device: Optional[torch.device] = None,
    ) -> SenseNovaPrefixCache:
        """Compute detached KV prefix cache for (img_pil, prompt) using ONLY frozen understanding branch."""
        dev = device or next(model.parameters()).device
        IMG_START_TOKEN = "<img>"
        IMG_END_TOKEN = "</img>"
        IMG_CONTEXT_TOKEN = "<IMG_CONTEXT>"

        pixel_values, grid_hw_in = load_image_native(
            img_pil,
            model.patch_size,
            model.downsample_ratio,
            min_pixels=512 * 512,
            max_pixels=2048 * 2048,
            upscale=False,
        )
        pixel_values = pixel_values.to(dev).to(self.dtype)
        grid_hw_in = grid_hw_in.to(dev)
        num_patch_token = int(grid_hw_in[0, 0] * grid_hw_in[0, 1] * model.downsample_ratio**2)
        image_tokens = IMG_START_TOKEN + IMG_CONTEXT_TOKEN * num_patch_token + IMG_END_TOKEN

        if is_img_uncond:
            query = model._build_t2i_query("<image>", append_text=IMG_START_TOKEN)
        else:
            p_txt = prompt if "<image>" in prompt else "<image>\n" + prompt
            think_content = "<think>\n\n</think>\n\n" + IMG_START_TOKEN
            query = model._build_t2i_query(p_txt, system_message=SYSTEM_MESSAGE_FOR_GEN, append_text=think_content)
        query = query.replace("<image>", image_tokens, 1)

        with torch.cuda.device(dev):
            in_emb, idx, am = model._build_it2i_inputs(self.tokenizer, query, pixel_values, grid_hw_in)
            pkv, _ = model._it2i_prefix_forward(in_emb, idx, am)
            idx_img = model._build_t2i_image_indexes(self.token_h, self.token_w, idx[0].max() + 1, device=dev)
        return SenseNovaPrefixCache(pkv=pkv, idx_img=idx_img, token_h=self.token_h, token_w=self.token_w)

    def predict_v_and_x1(
        self,
        model: nn.Module,
        img_t_m11: torch.Tensor,
        t_scalar: float,
        prefix: SenseNovaPrefixCache,
        gen_grid_hw: torch.Tensor,
        requires_grad_path: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run one NEO-Unify generation-branch forward pass.
        Returns (v_pred_fp32, x1_pred_fp32, z_t_fp32) all in patchified [1, L, 3072] space."""
        dev = img_t_m11.device
        t = torch.tensor(t_scalar, device=dev, dtype=self.dtype)
        img_bf16 = img_t_m11.to(self.dtype)

        with torch.cuda.device(dev):
            z = model.patchify(img_bf16, self.full_patch)
            with torch.no_grad():
                image_input = model.patchify(img_bf16, self.patch_size, channel_first=True)
                image_embeds = model.extract_feature(
                    image_input.view(self.grid_h * self.grid_w, -1), gen_model=True, grid_hw=gen_grid_hw
                ).view(1, self.seq_len, -1)
                t_expanded = t.expand(self.seq_len)
                ts_emb = model.fm_modules["timestep_embedder"](t_expanded).view(1, self.seq_len, -1)
                if model.add_noise_scale_embedding:
                    ns_tensor = torch.full_like(t_expanded, self.noise_scale / model.noise_scale_max_value)
                    ts_emb = ts_emb + model.fm_modules["noise_scale_embedder"](ns_tensor).view(1, self.seq_len, -1)
                image_embeds = image_embeds + ts_emb

            if requires_grad_path and self.grad_ckpt:
                image_embeds = image_embeds.detach().requires_grad_(True)

            am_denoise = {"full_attention": None}
            with torch.autocast("cuda", dtype=self.dtype):
                v_pred = model._t2i_predict_v(
                    image_embeds,
                    prefix.idx_img,
                    am_denoise,
                    prefix.pkv,
                    t,
                    z,
                    image_token_num=self.seq_len,
                    timestep_embeddings=ts_emb,
                    image_size=(self.res, self.res),
                )

        v_f32 = v_pred.float()
        z_f32 = z.float()
        denom = max(1.0 - float(t_scalar), self.t_eps)
        x1_f32 = z_f32 + denom * v_f32
        return v_f32, x1_f32, z_f32

    def save_student_lora(self, out_dir: Path, tag: str) -> Path:
        from safetensors.torch import save_file

        sub = out_dir / tag
        sub.mkdir(parents=True, exist_ok=True)
        sd: Dict[str, torch.Tensor] = {}
        for k, v in self.student.language_model.model.state_dict().items():
            if ".student_fe." in k and ("lora_A" in k or "lora_B" in k):
                # Store canonical fp32 LoRA weights (clean, zero bf16 ULP truncation!)
                clean_k = k.replace(".student_fe.", ".")
                sd[clean_k] = v.detach().float().cpu()
        st_path = sub / "pytorch_lora_weights.safetensors"
        save_file(sd, str(st_path))
        meta = {
            "backbone": BASE_REPO,
            "lora_rank": self.lora_rank,
            "lora_alpha": self.lora_rank,
            "target_modules": self.target_names,
            "n_tensors": len(sd),
        }
        (sub / "lora_meta.json").write_text(json.dumps(meta, indent=2))
        return st_path


@torch.no_grad()
def collect_student_rollout(
    engine: SenseNovaForceEditEngine,
    chain: Dict[str, Any],
    pil0: Image.Image,
    exit_step: int,
    keep_prefixes: bool = False,
) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[Optional[SenseNovaPrefixCache]], float]:
    """Run multi-turn 8-step student self-forcing rollout with exact 8-bit RGB pixel round trips."""
    turns = chain["turns"]
    n_turns = len(turns)
    t_exit = float(engine.timesteps[exit_step].item())
    t_after = float(engine.timesteps[exit_step + 1].item())

    engine.student.eval()
    cur_pil = pil0
    img_s_list: List[torch.Tensor] = []
    zhat_list: List[torch.Tensor] = []
    prefixes: List[Optional[SenseNovaPrefixCache]] = []

    for turn_idx, turn in enumerate(turns):
        pref = engine.build_prefix_cache(engine.student, cur_pil, turn["instruction"], is_img_uncond=False, device=engine.stu_dev)
        prepare_flash_kv_cache(pref.pkv, current_len=engine.seq_len, batch_size=1)

        img_t = engine.noise_scale * torch.randn((1, 3, engine.res, engine.res), device=engine.stu_dev, dtype=torch.float32)
        for k in range(exit_step):
            t_cur = float(engine.timesteps[k].item())
            t_nxt = float(engine.timesteps[k + 1].item())
            v, _, z = engine.predict_v_and_x1(engine.student, img_t, t_cur, pref, engine.gen_grid_hw_stu, requires_grad_path=False)
            z_nxt = z + (t_nxt - t_cur) * v
            img_t = engine.student.unpatchify(z_nxt, engine.full_patch, engine.res, engine.res)

        img_s = img_t.clone()
        v_s, zhat_e, z_s = engine.predict_v_and_x1(
            engine.student, img_s, t_exit, pref, engine.gen_grid_hw_stu, requires_grad_path=False
        )
        img_s_list.append(img_s)
        zhat_list.append(zhat_e)

        if turn_idx + 1 < n_turns:
            z_nxt = z_s + (t_after - t_exit) * v_s
            img_next = engine.student.unpatchify(z_nxt, engine.full_patch, engine.res, engine.res)
            for k in range(exit_step + 1, engine.num_steps):
                t_cur = float(engine.timesteps[k].item())
                t_nxt = float(engine.timesteps[k + 1].item())
                v, _, z = engine.predict_v_and_x1(
                    engine.student, img_next, t_cur, pref, engine.gen_grid_hw_stu, requires_grad_path=False
                )
                z_nxt = z + (t_nxt - t_cur) * v
                img_next = engine.student.unpatchify(z_nxt, engine.full_patch, engine.res, engine.res)
            cur_pil = tensor_to_pil(img_next)

        # Clear preallocated flash buffer so autograd uses safe out-of-place torch.cat during backward
        clear_flash_kv_cache(pref.pkv)
        prefixes.append(pref if keep_prefixes else None)

    return img_s_list, zhat_list, prefixes, t_exit


def run_aux_step(
    engine: SenseNovaForceEditEngine,
    opt_aux: torch.optim.Optimizer,
    chain: Dict[str, Any],
    pil0: Image.Image,
    grad_clip: float,
    rng: random.Random,
) -> Dict[str, float]:
    turns = chain["turns"]
    n_turns = len(turns)
    exit_step = sample_exit_step(engine.num_steps, weighted=True, rng=rng)

    _, zhat_list, _, _ = collect_student_rollout(engine, chain, pil0, exit_step, keep_prefixes=False)

    set_lora_enabled(engine.teacher, True)
    engine.teacher.language_model.model.train()
    opt_aux.zero_grad(set_to_none=True)

    losses: List[float] = []
    for turn_idx in range(n_turns):
        pref_h = engine.build_prefix_cache(
            engine.teacher, pil0, turns[turn_idx]["compound"], is_img_uncond=False, device=engine.tea_dev
        )
        zhat_tea = zhat_list[turn_idx].to(engine.tea_dev).float()
        xhat_img = engine.teacher.unpatchify(zhat_tea, engine.full_patch, engine.res, engine.res).clamp(-1.5, 1.5)
        z_target_clean = engine.teacher.patchify(xhat_img, engine.full_patch)

        tau = rng.uniform(0.10, 0.85)
        eps_img = torch.randn_like(xhat_img) * engine.noise_scale
        x_tau_img = tau * xhat_img + (1.0 - tau) * eps_img

        with torch.cuda.device(engine.tea_dev):
            _, x1_aux, _ = engine.predict_v_and_x1(
                engine.teacher, x_tau_img, tau, pref_h, engine.gen_grid_hw_tea, requires_grad_path=True
            )
            loss = F.mse_loss(x1_aux, z_target_clean, reduction="mean")
            (loss / n_turns).backward()
        losses.append(float(loss.item()))
        del pref_h

    grad_norm = float(torch.nn.utils.clip_grad_norm_(engine.aux_params, grad_clip).item())
    opt_aux.step()
    opt_aux.zero_grad(set_to_none=True)
    return {"aux_loss": float(np.mean(losses)), "aux_gn": grad_norm}


def run_student_step(
    engine: SenseNovaForceEditEngine,
    opt_stu: torch.optim.Optimizer,
    chain: Dict[str, Any],
    pil0: Image.Image,
    cfg_scale: float,
    id_weight: float,
    grad_clip: float,
    rng: random.Random,
) -> Dict[str, float]:
    turns = chain["turns"]
    n_turns = len(turns)
    exit_step = sample_exit_step(engine.num_steps, weighted=True, rng=rng)

    img_s_list, zhat_det_list, stu_prefixes, t_exit = collect_student_rollout(
        engine, chain, pil0, exit_step, keep_prefixes=True
    )

    # 1) Precompute adaptive-Otsu RGB-debiased teacher CFG + aux DMD targets on teacher device
    x0_tea = pil_to_m11(pil0, engine.res, engine.tea_dev)
    z0_tea = engine.teacher.patchify(x0_tea, engine.full_patch).float()
    pref_img_unc = engine.build_prefix_cache(engine.teacher, pil0, "", is_img_uncond=True, device=engine.tea_dev)

    target_dmds_stu: List[torch.Tensor] = []
    dmd_norms: List[float] = []
    bias_norms: List[float] = []

    with torch.no_grad():
        engine.teacher.eval()
        for turn_idx in range(n_turns):
            pref_h = engine.build_prefix_cache(
                engine.teacher, pil0, turns[turn_idx]["compound"], is_img_uncond=False, device=engine.tea_dev
            )
            zhat_det = zhat_det_list[turn_idx].to(engine.tea_dev).float()
            xhat_img = engine.teacher.unpatchify(zhat_det, engine.full_patch, engine.res, engine.res).clamp(-1.5, 1.5)

            tau = rng.uniform(0.10, 0.85)
            eps_img = torch.randn_like(xhat_img) * engine.noise_scale
            x_tau_img = tau * xhat_img + (1.0 - tau) * eps_img
            z_tau = engine.teacher.patchify(x_tau_img, engine.full_patch).float()
            denom_t = max(1.0 - tau, engine.t_eps)

            set_lora_enabled(engine.teacher, False)
            v_cond, _, _ = engine.predict_v_and_x1(
                engine.teacher, x_tau_img, tau, pref_h, engine.gen_grid_hw_tea, requires_grad_path=False
            )
            if cfg_scale > 1.0:
                v_img_cond, _, _ = engine.predict_v_and_x1(
                    engine.teacher, x_tau_img, tau, pref_img_unc, engine.gen_grid_hw_tea, requires_grad_path=False
                )
                v_teacher = v_img_cond + cfg_scale * (v_cond - v_img_cond)
            else:
                v_teacher = v_cond
            x1_teacher = (z_tau + denom_t * v_teacher).clamp(-1.5, 1.5)

            set_lora_enabled(engine.teacher, True)
            _, x1_aux, _ = engine.predict_v_and_x1(
                engine.teacher, x_tau_img, tau, pref_h, engine.gen_grid_hw_tea, requires_grad_path=False
            )
            x1_aux = x1_aux.clamp(-1.5, 1.5)

            x1_teacher, mu_rgb = debias_teacher_prediction(
                x1_teacher, z0_tea, adaptive_otsu=True, rgb_patch_mode=True
            )
            bias_norms.append(float(mu_rgb.abs().mean().item()))
            target_dmd, g_abs = compute_dmd_target(zhat_det, x1_teacher, x1_aux)
            target_dmds_stu.append(target_dmd.to(engine.stu_dev))
            dmd_norms.append(g_abs)
            del pref_h

    del pref_img_unc

    # 2) Differentiable student exit-step backward over turns
    engine.student.language_model.model.train()
    opt_stu.zero_grad(set_to_none=True)

    for turn_idx in range(n_turns):
        pref_c = stu_prefixes[turn_idx]
        assert pref_c is not None
        _, zhat_e, _ = engine.predict_v_and_x1(
            engine.student, img_s_list[turn_idx], t_exit, pref_c, engine.gen_grid_hw_stu, requires_grad_path=True
        )
        loss_dmd = 0.5 * F.mse_loss(zhat_e, target_dmds_stu[turn_idx], reduction="mean")
        (loss_dmd / n_turns).backward()
        stu_prefixes[turn_idx] = None

    # 3) All-8-step pixel-space identity preservation anchor
    id_val = 0.0
    if id_weight > 0.0:
        x0_stu = pil_to_m11(pil0, engine.res, engine.stu_dev)
        z0_stu = engine.student.patchify(x0_stu, engine.full_patch).float()
        pref_keep = engine.build_prefix_cache(
            engine.student, pil0, rng.choice(KEEP_PROMPTS), is_img_uncond=False, device=engine.stu_dev
        )
        img_id = engine.noise_scale * torch.randn((1, 3, engine.res, engine.res), device=engine.stu_dev, dtype=torch.float32)
        step_weights = (
            [0.05, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25]
            if engine.num_steps == 8
            else [1.0 / engine.num_steps] * engine.num_steps
        )
        id_losses: List[float] = []
        for k in range(engine.num_steps):
            t_cur = float(engine.timesteps[k].item())
            t_nxt = float(engine.timesteps[k + 1].item())
            v_id, zhat_id, z_id = engine.predict_v_and_x1(
                engine.student, img_id.detach(), t_cur, pref_keep, engine.gen_grid_hw_stu, requires_grad_path=True
            )
            loss_k = F.mse_loss(zhat_id, z0_stu, reduction="mean")
            (id_weight * step_weights[k] * loss_k).backward()
            id_losses.append(float(loss_k.item()))
            with torch.no_grad():
                z_nxt = z_id.detach() + (t_nxt - t_cur) * v_id.detach()
                img_id = engine.student.unpatchify(z_nxt, engine.full_patch, engine.res, engine.res)
        id_val = float(np.mean(id_losses))
        del pref_keep

    grad_norm = float(torch.nn.utils.clip_grad_norm_(engine.stu_params, grad_clip).item())
    opt_stu.step()
    opt_stu.zero_grad(set_to_none=True)
    return {
        "dmd_g_abs": float(np.mean(dmd_norms)),
        "rgb_bias_abs": float(np.mean(bias_norms)),
        "id_loss": id_val,
        "stu_gn": grad_norm,
        "exit_step": float(exit_step),
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Train ForceEdit DSF LoRA on SenseNova-U1.5-8B-MoT.")
    add_common_dsf_args(
        ap,
        defaults=DSFConfig(
            total_iters=205,
            cfg_scale=4.0,
            student_lr=3e-5,
            save_every_student=20,
        ),
        default_out_dir="checkpoints/forceedit_sensenova_u15",
    )
    ap.add_argument("--student-device", default="cuda:0")
    ap.add_argument("--teacher-device", default="cuda:1")
    ap.add_argument("--resolution", type=int, default=512)
    ap.add_argument("--num-steps", type=int, default=8)
    ap.add_argument("--timestep-shift", type=float, default=3.0)
    ap.add_argument("--grad-ckpt", action="store_true")
    args = ap.parse_args()
    reject_unsupported_dsf_args(ap, args, ('p_pixel_rt', 'affine_debias_strength', 'keep_noise_std', 'batch_cfg', 'rollout_reuse_steps'))
    return args


def main() -> None:
    args = parse_args()
    _ensure_sensenova_u1()
    rng = seed_everything(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    chains = load_training_chains(args.train_json, max_turns=5)
    print(
        f"[SenseNova-FE] Loaded {len(chains)} chains ({sum(len(c['turns']) for c in chains)} turns) @ {args.resolution}x{args.resolution}",
        flush=True,
    )

    engine = SenseNovaForceEditEngine(
        student_device=args.student_device,
        teacher_device=args.teacher_device,
        lora_rank=args.lora_rank,
        resolution=args.resolution,
        num_steps=args.num_steps,
        timestep_shift=args.timestep_shift,
        grad_ckpt=args.grad_ckpt,
    )
    opt_stu = torch.optim.AdamW(engine.stu_params, lr=args.student_lr, betas=(0.0, 0.999), weight_decay=args.weight_decay)
    opt_aux = torch.optim.AdamW(engine.aux_params, lr=args.aux_lr, betas=(0.0, 0.999), weight_decay=args.weight_decay)

    src_cache: Dict[str, Image.Image] = {}

    def get_source(ch: Dict[str, Any]) -> Image.Image:
        sid = str(ch.get("sid") or ch.get("chain_id") or ch["source_path"])
        if sid not in src_cache:
            src_cache[sid] = Image.open(ch["source_path"]).convert("RGB").resize((args.resolution, args.resolution), Image.LANCZOS)
        return src_cache[sid]

    log_path = out_dir / "train_log.jsonl"
    student_updates = 0
    t_start = time.time()

    for it in range(1, args.total_iters + 1):
        t_it = time.time()
        rec: Dict[str, Any] = {"iter": it}

        do_stu = should_run_student(it, args.warmup_iters, args.student_interval)
        if do_stu:
            ch_s = rng.choice(chains)
            rec.update(
                run_student_step(
                    engine, opt_stu, ch_s, get_source(ch_s),
                    cfg_scale=args.cfg_scale,
                    id_weight=args.identity_weight,
                    grad_clip=args.grad_clip,
                    rng=rng,
                )
            )
            student_updates += 1
            rec["student_update"] = student_updates

        ch_a = rng.choice(chains)
        rec.update(run_aux_step(engine, opt_aux, ch_a, get_source(ch_a), grad_clip=args.grad_clip, rng=rng))
        rec["iter_sec"] = round(time.time() - t_it, 2)
        rec["vram_stu_gb"] = round(torch.cuda.max_memory_allocated(engine.stu_dev) / 1e9, 2)
        rec["vram_tea_gb"] = round(torch.cuda.max_memory_allocated(engine.tea_dev) / 1e9, 2)
        append_jsonl(log_path, rec)

        if do_stu or it <= 5 or it % 10 == 0 or it == args.total_iters:
            stu_str = (
                f" | STU#{student_updates:03d} g={rec['dmd_g_abs']:.3f} bias={rec['rgb_bias_abs']:.4f} id={rec['id_loss']:.4f}"
                if do_stu
                else ""
            )
            print(f"[iter {it:03d}/{args.total_iters}] aux={rec['aux_loss']:.4f}{stu_str} | {rec['iter_sec']:.1f}s/it", flush=True)

        if do_stu and (student_updates % args.save_every_student == 0):
            print(f"  -> Saved checkpoint: {engine.save_student_lora(out_dir, f'student_step{student_updates:03d}')}", flush=True)

    final_p = engine.save_student_lora(out_dir, "final")
    print(f"\nTraining complete: {student_updates} student updates in {(time.time() - t_start) / 60:.1f}m -> {final_p}", flush=True)


if __name__ == "__main__":
    main()
