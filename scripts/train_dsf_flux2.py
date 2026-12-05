#!/usr/bin/env python3
"""Debiased Self-Forcing (DSF) LoRA Trainer for FLUX.2-klein (4B & 9B).

Trains a rank-16 LoRA adapter in under 1.5 GPU-hours on a single GPU using only
source images and sequential instructions (no paired edit target images):
  - Pixel-space re-encoded multi-turn self-forcing rollouts (p_vae_rt=0.50)
  - Shared frozen FLUX.2-klein-base backbone toggled between guided Teacher (adapters off)
    and trainable Auxiliary Critic (LoRA on)
  - Untouched-token per-channel teacher color-bias removal (median or Corollary 1 adaptive 1D Otsu)
  - Pixel-space re-encoding identity anchor (alpha_id=0.25)
  - Late-skewed exit-step sampling [0.10, 0.15, 0.30, 0.45]
  - Standard Diffusers-compatible LoRA export (`pytorch_lora_weights.safetensors`)
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from forceedit.debias import debias_teacher_prediction, sample_exit_step
from forceedit.engine_flux2 import (
    Flux2ForceEditEngine,
    export_diffusers_lora,
    m11_to_pil,
    pil_to_m11,
)
from forceedit.metrics import compute_gt_keep_and_edit_masks, pil_to_u8


def compute_latent_keep_mask(
    src_pil: Image.Image,
    gt_path: str,
    width: int,
    height: int,
    h_lat: int,
    w_lat: int,
    device: torch.device,
) -> Optional[torch.Tensor]:
    if not gt_path or not os.path.exists(gt_path):
        return None
    src_m11 = pil_to_m11(src_pil, width, height, torch.device("cpu"), torch.float32)
    gt_m11 = pil_to_m11(Image.open(gt_path).convert("RGB"), width, height, torch.device("cpu"), torch.float32)
    src_u8 = pil_to_u8(m11_to_pil(src_m11))
    gt_u8 = pil_to_u8(m11_to_pil(gt_m11))
    keep_px, _ = compute_gt_keep_and_edit_masks(src_u8, gt_u8, de_thresh=6.5, erode_px=17)
    m_t = torch.from_numpy(keep_px).unsqueeze(0).unsqueeze(0)
    keep_lat = 1.0 - F.adaptive_max_pool2d(1.0 - m_t, (h_lat, w_lat))
    keep_lat = (keep_lat > 0.99).float()
    if keep_lat.mean().item() < 0.15:
        return None
    return keep_lat.view(1, h_lat * w_lat, 1).to(device)


@torch.no_grad()
def collect_self_forcing_rollout(
    engine: Flux2ForceEditEngine,
    chain: Dict[str, Any],
    i0_packed: torch.Tensor,
    latent_ids: torch.Tensor,
    cond_ids: torch.Tensor,
    h_lat: int,
    w_lat: int,
    exit_step: int,
    num_steps: int,
    p_vae_rt: float,
    rng: random.Random,
) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], float, int]:
    """Run one detached multi-turn self-forcing rollout with stochastic pixel-space re-encoding."""
    turns = chain["turns"]
    n_turns = len(turns)
    sigmas = engine.get_sigmas(image_seq_len=i0_packed.shape[1], num_steps=num_steps)
    s_exit = float(sigmas[exit_step].item())
    s_after = float(sigmas[exit_step + 1].item())

    engine.student.eval()
    cur_cond = i0_packed
    cur_conds: List[torch.Tensor] = []
    x_s_list: List[torch.Tensor] = []
    xhat_list: List[torch.Tensor] = []
    vae_rts = 0

    for e_idx, turn in enumerate(turns):
        pe_c, ti_c = engine.get_prompt_embeds(turn["instruction"])
        x = torch.randn(i0_packed.shape, device=engine.device, dtype=torch.float32)

        for k in range(exit_step):
            s_cur, s_nxt = sigmas[k], sigmas[k + 1]
            v = engine.predict_velocity(
                engine.student, x.to(engine.dtype), latent_ids, s_cur.expand(1), cur_cond, cond_ids, pe_c, ti_c
            )
            x = x + (s_nxt - s_cur) * v.float()

        x_s = x.clone()
        v_s = engine.predict_velocity(
            engine.student, x_s.to(engine.dtype), latent_ids, sigmas[exit_step].expand(1), cur_cond, cond_ids, pe_c, ti_c
        ).float()
        xhat_e = x_s - s_exit * v_s

        cur_conds.append(cur_cond)
        x_s_list.append(x_s.to(engine.dtype))
        xhat_list.append(xhat_e)

        if e_idx + 1 < n_turns:
            x_next = x_s + (s_after - s_exit) * v_s
            for k in range(exit_step + 1, num_steps):
                s_cur, s_nxt = sigmas[k], sigmas[k + 1]
                v = engine.predict_velocity(
                    engine.student, x_next.to(engine.dtype), latent_ids, s_cur.expand(1), cur_cond, cond_ids, pe_c, ti_c
                )
                x_next = x_next + (s_nxt - s_cur) * v.float()
            i_next = x_next.to(engine.dtype)
            if p_vae_rt > 0.0 and rng.random() < p_vae_rt:
                i_next = engine.vae_roundtrip_packed(i_next, latent_ids, h_lat, w_lat)
                vae_rts += 1
            cur_cond = i_next

    return cur_conds, x_s_list, xhat_list, s_exit, vae_rts


def run_aux_update(
    engine: Flux2ForceEditEngine,
    opt_aux: torch.optim.Optimizer,
    chain: Dict[str, Any],
    i0_packed: torch.Tensor,
    latent_ids: torch.Tensor,
    cond_ids: torch.Tensor,
    h_lat: int,
    w_lat: int,
    num_steps: int,
    p_vae_rt: float,
    weighted_exit: bool,
    microbatch: int,
    grad_clip: float,
    rng: random.Random,
) -> Dict[str, float]:
    """Update the auxiliary critic LoRA to track the student's origin-conditioned rollout distribution."""
    turns = chain["turns"]
    n_turns = len(turns)
    exit_step = sample_exit_step(num_steps, weighted_exit, rng)

    _, _, xhat_list, _, vae_rts = collect_self_forcing_rollout(
        engine, chain, i0_packed, latent_ids, cond_ids, h_lat, w_lat, exit_step, num_steps, p_vae_rt, rng
    )

    engine.base_transformer.train()
    opt_aux.zero_grad(set_to_none=True)
    aux_losses = []

    for start in range(0, n_turns, microbatch):
        end = min(n_turns, start + microbatch)
        mb = end - start

        xhat_mb = torch.cat(xhat_list[start:end], dim=0).float()
        tau_mb = torch.empty((mb,), device=engine.device, dtype=torch.float32).uniform_(0.02, 0.98)
        eps_mb = torch.randn_like(xhat_mb)
        tau_v = tau_mb.view(mb, 1, 1)
        x_tau = (1.0 - tau_v) * xhat_mb + tau_v * eps_mb
        target_v = eps_mb - xhat_mb

        pe_hs, ti_hs = zip(*(engine.get_prompt_embeds(turns[idx]["compound"]) for idx in range(start, end)))
        pe_mb = torch.cat(pe_hs, dim=0)
        ti_mb = torch.cat(ti_hs, dim=0)
        i0_mb = i0_packed.expand(mb, -1, -1)
        l_mb = latent_ids.expand(mb, -1, -1)
        c_mb = cond_ids.expand(mb, -1, -1)

        v_aux = engine.aux_velocity(x_tau.to(engine.dtype), l_mb, tau_mb, i0_mb, c_mb, pe_mb, ti_mb).float()
        loss_mb = F.mse_loss(v_aux, target_v, reduction="mean")
        (loss_mb * (mb / n_turns)).backward()
        aux_losses.append(float(loss_mb.item()) * mb)

    grad_norm = float(torch.nn.utils.clip_grad_norm_(engine.aux_lora_params(), grad_clip).item())
    opt_aux.step()
    opt_aux.zero_grad(set_to_none=True)
    return {
        "aux_loss": float(sum(aux_losses) / n_turns),
        "aux_grad_norm": grad_norm,
        "aux_exit_step": float(exit_step),
        "aux_vae_rts": float(vae_rts),
    }


def run_student_update(
    engine: Flux2ForceEditEngine,
    opt_student: torch.optim.Optimizer,
    chain: Dict[str, Any],
    src_pil: Image.Image,
    i0_packed: torch.Tensor,
    latent_ids: torch.Tensor,
    cond_ids: torch.Tensor,
    h_lat: int,
    w_lat: int,
    width: int,
    height: int,
    num_steps: int,
    cfg_scale: float,
    p_vae_rt: float,
    keep_anchor_weight: float,
    teacher_dc_debias: bool,
    adaptive_otsu_debias: bool,
    vae_id_weight: float,
    weighted_exit: bool,
    microbatch: int,
    grad_clip: float,
    pe_empty: torch.Tensor,
    ti_empty: torch.Tensor,
    keep_mask_cache: Dict[str, Optional[torch.Tensor]],
    rng: random.Random,
) -> Dict[str, float]:
    """Update the student LoRA with debiased DMD gradients and pixel-space re-encoding identity loss."""
    turns = chain["turns"]
    n_turns = len(turns)
    exit_step = sample_exit_step(num_steps, weighted_exit, rng)

    cur_conds, x_s_list, xhat_det_list, s_exit, vae_rts = collect_self_forcing_rollout(
        engine, chain, i0_packed, latent_ids, cond_ids, h_lat, w_lat, exit_step, num_steps, p_vae_rt, rng
    )

    engine.student.train()
    engine.base_transformer.eval()
    opt_student.zero_grad(set_to_none=True)

    dmd_norms = []
    keep_losses = []
    s_exit_t = torch.tensor(s_exit, device=engine.device, dtype=torch.float32)

    for start in range(0, n_turns, microbatch):
        end = min(n_turns, start + microbatch)
        mb = end - start

        with torch.no_grad():
            xhat_det_mb = torch.cat(xhat_det_list[start:end], dim=0).float()
            tau_mb = torch.empty((mb,), device=engine.device, dtype=torch.float32).uniform_(0.02, 0.98)
            eps_mb = torch.randn_like(xhat_det_mb)
            tau_v = tau_mb.view(mb, 1, 1)
            x_tau = (1.0 - tau_v) * xhat_det_mb + tau_v * eps_mb

            pe_hs, ti_hs = zip(*(engine.get_prompt_embeds(turns[idx]["compound"]) for idx in range(start, end)))
            pe_h_mb = torch.cat(pe_hs, dim=0)
            ti_h_mb = torch.cat(ti_hs, dim=0)
            pe_e_mb = pe_empty.expand(mb, -1, -1)
            ti_e_mb = ti_empty.expand(mb, -1, -1)
            i0_mb = i0_packed.expand(mb, -1, -1)
            l_mb = latent_ids.expand(mb, -1, -1)
            c_mb = cond_ids.expand(mb, -1, -1)

            engine.base_transformer.disable_adapters()
            try:
                v_t_cond = engine.predict_velocity(
                    engine.base_transformer, x_tau.to(engine.dtype), l_mb, tau_mb, i0_mb, c_mb, pe_h_mb, ti_h_mb
                ).float()
                if abs(cfg_scale - 1.0) > 1e-6:
                    v_t_unc = engine.predict_velocity(
                        engine.base_transformer, x_tau.to(engine.dtype), l_mb, tau_mb, i0_mb, c_mb, pe_e_mb, ti_e_mb
                    ).float()
                    v_teacher = v_t_unc + cfg_scale * (v_t_cond - v_t_unc)
                else:
                    v_teacher = v_t_cond
            finally:
                engine.base_transformer.enable_adapters()

            v_aux = engine.aux_velocity(
                x_tau.to(engine.dtype), l_mb, tau_mb, i0_mb, c_mb, pe_h_mb, ti_h_mb
            ).float()

            x0_teacher = x_tau - tau_v * v_teacher
            if teacher_dc_debias:
                x0_teacher, _ = debias_teacher_prediction(
                    x0_teacher, i0_mb, adaptive_otsu=adaptive_otsu_debias
                )
            x0_aux = x_tau - tau_v * v_aux
            denom = torch.mean(torch.abs(xhat_det_mb - x0_teacher), dim=(1, 2), keepdim=True).clamp(min=1e-4)
            g_mb = ((x0_aux - x0_teacher) / denom).clamp(-20.0, 20.0)
            target_dmd_mb = xhat_det_mb - g_mb
            dmd_norms.append(float(g_mb.abs().mean().item()) * mb)

        x_s_mb = torch.cat(x_s_list[start:end], dim=0)
        cond_mb = torch.cat(cur_conds[start:end], dim=0)
        pe_cs, ti_cs = zip(*(engine.get_prompt_embeds(turns[idx]["instruction"]) for idx in range(start, end)))
        pe_c_mb = torch.cat(pe_cs, dim=0)
        ti_c_mb = torch.cat(ti_cs, dim=0)

        v_s_mb = engine.predict_velocity(
            engine.student, x_s_mb, l_mb, s_exit_t.expand(mb), cond_mb, c_mb, pe_c_mb, ti_c_mb
        ).float()
        xhat_mb = x_s_mb.float() - s_exit * v_s_mb

        loss_dmd = 0.5 * F.mse_loss(xhat_mb, target_dmd_mb, reduction="mean")
        loss_total = loss_dmd * (mb / n_turns)

        if keep_anchor_weight > 0.0 and (not weighted_exit or exit_step >= 2):
            for local_i, e_idx in enumerate(range(start, end)):
                gt_path = turns[e_idx].get("gt_path")
                if not gt_path:
                    continue
                cache_key = f"{chain['chain_id']}_{e_idx}"
                if cache_key not in keep_mask_cache:
                    km = compute_latent_keep_mask(src_pil, gt_path, width, height, h_lat, w_lat, engine.device)
                    keep_mask_cache[cache_key] = km.cpu() if km is not None else None
                km_cpu = keep_mask_cache[cache_key]
                if km_cpu is not None:
                    km = km_cpu.to(engine.device, non_blocking=True)
                    diff2 = (xhat_mb[local_i : local_i + 1] - i0_packed.float()) ** 2
                    loss_k = (diff2 * km).sum() / (km.sum() * xhat_mb.shape[-1] + 1e-5)
                    loss_total = loss_total + (keep_anchor_weight / n_turns) * loss_k
                    keep_losses.append(float(loss_k.item()))

        loss_total.backward()

    vae_id_val = 0.0
    if vae_id_weight > 0.0:
        keep_pool = [
            "Keep the image as is.",
            "Keep the image exactly as it is without changing anything.",
            "Do not change anything in the image; preserve all details identically.",
        ]
        id_exit = num_steps - 1 if weighted_exit else exit_step
        with torch.no_grad():
            n_rt = rng.choice([1, 1, 2])
            i0_rt = i0_packed
            for _ in range(n_rt):
                i0_rt = engine.vae_roundtrip_packed(i0_rt, latent_ids, h_lat, w_lat)
            pe_keep, ti_keep = engine.get_prompt_embeds(rng.choice(keep_pool))
            sigmas = engine.get_sigmas(image_seq_len=i0_packed.shape[1], num_steps=num_steps)
            s_id = float(sigmas[id_exit].item())
            x_id = torch.randn(i0_packed.shape, device=engine.device, dtype=torch.float32)
            for k in range(id_exit):
                s_cur, s_nxt = sigmas[k], sigmas[k + 1]
                v_tmp = engine.predict_velocity(
                    engine.student, x_id.to(engine.dtype), latent_ids, s_cur.expand(1), i0_rt, cond_ids, pe_keep, ti_keep
                )
                x_id = x_id + (s_nxt - s_cur) * v_tmp.float()
            x_id_s = x_id.to(engine.dtype)
        v_id = engine.predict_velocity(
            engine.student, x_id_s, latent_ids, torch.tensor([s_id], device=engine.device), i0_rt, cond_ids, pe_keep, ti_keep
        ).float()
        xhat_id = x_id_s.float() - s_id * v_id
        loss_id = F.mse_loss(xhat_id, i0_packed.float(), reduction="mean")
        (vae_id_weight * loss_id).backward()
        vae_id_val = float(loss_id.item())

    grad_norm = float(torch.nn.utils.clip_grad_norm_(engine.student_lora_params(), grad_clip).item())
    opt_student.step()
    opt_student.zero_grad(set_to_none=True)
    return {
        "dmd_g_abs": float(sum(dmd_norms) / n_turns),
        "keep_loss": float(np.mean(keep_losses)) if keep_losses else 0.0,
        "vae_id_loss": vae_id_val,
        "student_grad_norm": grad_norm,
        "student_exit_step": float(exit_step),
        "student_vae_rts": float(vae_rts),
    }


def save_student_checkpoint(engine: Flux2ForceEditEngine, ckpt_dir: Path, tag: str) -> Path:
    sub = ckpt_dir / tag
    sub.mkdir(parents=True, exist_ok=True)
    st_path = export_diffusers_lora(engine.student, sub, adapter_name="default")
    raw_sd = {n: p.detach().to(torch.bfloat16).cpu() for n, p in engine.student.named_parameters() if "lora_" in n}
    torch.save(raw_sd, sub / "peft_student_lora.pt")
    return st_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Train ForceEdit DSF LoRA on FLUX.2-klein (4B or 9B).")
    ap.add_argument("--train-json", required=True, help="Path to multi-turn training chains JSON.")
    ap.add_argument("--out-dir", default="checkpoints/forceedit_flux2", help="Output checkpoint directory.")
    ap.add_argument("--model-scale", choices=["4b", "9b"], default="4b")
    ap.add_argument("--student-model", default=None, help="Optional HF repo or local path for student model.")
    ap.add_argument("--teacher-model", default=None, help="Optional HF repo or local path for base teacher.")
    ap.add_argument("--local-files-only", action="store_true")
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--height", type=int, default=672)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--num-steps", type=int, default=4)
    ap.add_argument("--warmup-iters", type=int, default=5)
    ap.add_argument("--total-iters", type=int, default=380)
    ap.add_argument("--student-interval", type=int, default=5)
    ap.add_argument("--microbatch", type=int, default=4)
    ap.add_argument("--cfg-scale", type=float, default=2.0)
    ap.add_argument("--student-lr", type=float, default=4e-5)
    ap.add_argument("--aux-lr", type=float, default=8e-6)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=10.0)
    ap.add_argument("--p-vae-rt", type=float, default=0.50)
    ap.add_argument("--keep-anchor-weight", type=float, default=0.0)
    ap.add_argument("--teacher-dc-debias", action="store_true", default=True)
    ap.add_argument("--no-teacher-dc-debias", dest="teacher_dc_debias", action="store_false")
    ap.add_argument("--adaptive-otsu-debias", action="store_true", default=True)
    ap.add_argument("--vae-id-weight", type=float, default=0.25)
    ap.add_argument("--weighted-exit", action="store_true", default=True)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--prompt-cache", default=None, help="Optional .pt file to cache pre-encoded prompts.")
    ap.add_argument("--save-every-student", type=int, default=25)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    chains = json.loads(Path(args.train_json).read_text())
    print(f"Loaded {len(chains)} training chains ({sum(len(c['turns']) for c in chains)} turns) @ {args.width}x{args.height}.")

    all_prompts = [
        "",
        "Keep the image as is.",
        "Keep the image exactly as it is without changing anything.",
        "Do not change anything in the image; preserve all details identically.",
    ]
    for ch in chains:
        for t in ch["turns"]:
            all_prompts.append(t["instruction"])
            all_prompts.append(t["compound"])
    unique_prompts = set(all_prompts)

    cache_file = Path(args.prompt_cache) if args.prompt_cache else None
    loaded_cache = None
    if cache_file and cache_file.exists():
        loaded_cache = torch.load(str(cache_file), map_location="cpu", weights_only=False)
    need_te = loaded_cache is None or not unique_prompts.issubset(loaded_cache.keys())

    engine = Flux2ForceEditEngine(
        model_scale=args.model_scale,
        device="cuda",
        dtype=torch.bfloat16,
        load_base_teacher=False,
        student_lora_rank=args.lora_rank,
        aux_lora_rank=args.lora_rank,
        attach_student_lora=True,
        load_text_encoder=need_te,
        student_model=args.student_model,
        base_teacher_model=args.teacher_model,
        local_files_only=args.local_files_only,
    )
    if loaded_cache is not None:
        engine._prompt_cache.update(loaded_cache)

    if need_te:
        engine.encode_prompts_batch(all_prompts, batch_size=8 if args.model_scale == "9b" else 16)
        if cache_file:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            torch.save(engine._prompt_cache, str(cache_file))
        engine.offload_text_encoder()
        engine.pipe.text_encoder = None
        gc.collect()
        torch.cuda.empty_cache()

    pe_empty, ti_empty = engine.get_prompt_embeds("")
    engine.load_base_teacher(aux_lora_rank=args.lora_rank)
    if args.grad_ckpt:
        engine.student.enable_gradient_checkpointing()
        engine.base_transformer.enable_gradient_checkpointing()

    opt_student = torch.optim.AdamW(
        engine.student_lora_params(), lr=args.student_lr, betas=(0.0, 0.999), weight_decay=args.weight_decay
    )
    opt_aux = torch.optim.AdamW(
        engine.aux_lora_params(), lr=args.aux_lr, betas=(0.0, 0.999), weight_decay=args.weight_decay
    )

    src_cache: Dict[str, Tuple[Image.Image, torch.Tensor, torch.Tensor, torch.Tensor, int, int]] = {}
    keep_mask_cache: Dict[str, Optional[torch.Tensor]] = {}

    def get_source_packed(ch: Dict[str, Any]):
        sid = ch["sid"]
        if sid not in src_cache:
            pil = Image.open(ch["source_path"]).convert("RGB")
            img_m11 = pil_to_m11(pil, args.width, args.height, engine.device, engine.vae.dtype)
            i0_p, l_ids, c_ids, h_l, w_l = engine.encode_image_to_packed(img_m11)
            src_cache[sid] = (pil, i0_p.cpu(), l_ids.cpu(), c_ids.cpu(), h_l, w_l)
        pil, i0_c, l_c, c_c, h_l, w_l = src_cache[sid]
        return pil, i0_c.to(engine.device), l_c.to(engine.device), c_c.to(engine.device), h_l, w_l

    log_path = out_dir / "train_log.jsonl"
    student_updates = 0
    t_start = time.time()

    for it in range(1, args.total_iters + 1):
        t_it = time.time()
        rec: Dict[str, Any] = {"iter": it}

        do_student = (it > args.warmup_iters) and ((it - args.warmup_iters - 1) % args.student_interval == 0)
        if do_student:
            ch_s = rng.choice(chains)
            pil_s, i0_s, l_ids, c_ids, h_l, w_l = get_source_packed(ch_s)
            s_stats = run_student_update(
                engine=engine,
                opt_student=opt_student,
                chain=ch_s,
                src_pil=pil_s,
                i0_packed=i0_s,
                latent_ids=l_ids,
                cond_ids=c_ids,
                h_lat=h_l,
                w_lat=w_l,
                width=args.width,
                height=args.height,
                num_steps=args.num_steps,
                cfg_scale=args.cfg_scale,
                p_vae_rt=args.p_vae_rt,
                keep_anchor_weight=args.keep_anchor_weight,
                teacher_dc_debias=args.teacher_dc_debias,
                adaptive_otsu_debias=args.adaptive_otsu_debias,
                vae_id_weight=args.vae_id_weight,
                weighted_exit=args.weighted_exit,
                microbatch=args.microbatch,
                grad_clip=args.grad_clip,
                pe_empty=pe_empty,
                ti_empty=ti_empty,
                keep_mask_cache=keep_mask_cache,
                rng=rng,
            )
            student_updates += 1
            rec["student_update"] = student_updates
            rec.update(s_stats)

        ch_a = rng.choice(chains)
        _, i0_a, l_ids, c_ids, h_l, w_l = get_source_packed(ch_a)
        a_stats = run_aux_update(
            engine=engine,
            opt_aux=opt_aux,
            chain=ch_a,
            i0_packed=i0_a,
            latent_ids=l_ids,
            cond_ids=c_ids,
            h_lat=h_l,
            w_lat=w_l,
            num_steps=args.num_steps,
            p_vae_rt=args.p_vae_rt,
            weighted_exit=args.weighted_exit,
            microbatch=args.microbatch,
            grad_clip=args.grad_clip,
            rng=rng,
        )
        rec.update(a_stats)
        rec["iter_sec"] = round(time.time() - t_it, 2)
        rec["vram_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)

        with open(log_path, "a") as lf:
            lf.write(json.dumps(rec) + "\n")

        if do_student or it <= 5 or it % 20 == 0 or it == args.total_iters:
            s_part = (
                f" | STU#{student_updates:03d} g={rec['dmd_g_abs']:.3f} id={rec.get('vae_id_loss', 0.0):.4f}"
                if do_student
                else ""
            )
            print(
                f"[iter {it:03d}/{args.total_iters}] aux_loss={rec['aux_loss']:.4f}{s_part} | "
                f"{rec['iter_sec']:.2f}s/it | peak={rec['vram_peak_gb']:.1f}GB",
                flush=True,
            )

        if do_student and (student_updates % args.save_every_student == 0):
            ckpt_p = save_student_checkpoint(engine, out_dir, f"student_step{student_updates:03d}")
            print(f"  -> Saved checkpoint: {ckpt_p}", flush=True)

    final_p = save_student_checkpoint(engine, out_dir, "final")
    print(f"\nTraining complete: {student_updates} student updates in {(time.time() - t_start)/60:.1f}m -> {final_p}")


if __name__ == "__main__":
    main()
