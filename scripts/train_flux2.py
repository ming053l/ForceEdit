#!/usr/bin/env python3
"""Debiased Self-Forcing (DSF) LoRA trainer for FLUX.2-klein (4B and 9B).

Requires only source images and sequential instructions (no paired edit target images):
  - Pixel-space re-encoded self-forcing rollouts
  - Shared frozen FLUX.2-klein-base backbone toggled between guided Teacher and Auxiliary Critic
  - Untouched-token teacher color-bias removal (median or adaptive 1D Otsu)
  - Pixel-space re-encoding identity anchor and late-skewed exit-step sampling
"""
from __future__ import annotations

import argparse
import gc
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

from PIL import Image
import torch
import torch.nn.functional as F

from forceedit.config import DSFConfig
from forceedit.debias import compute_dmd_target, debias_teacher_prediction, sample_exit_step
from forceedit.flux2 import Flux2KleinBackend, export_diffusers_lora
from forceedit.image_ops import pil_to_tensor
from forceedit.training import (
    KEEP_PROMPTS,
    add_common_dsf_args,
    append_jsonl,
    load_training_chains,
    seed_everything,
    should_run_student,
)


@torch.no_grad()
def collect_rollout(
    backend: Flux2KleinBackend,
    chain: Dict[str, Any],
    z0_packed: torch.Tensor,
    latent_ids: torch.Tensor,
    cond_ids: torch.Tensor,
    h_lat: int,
    w_lat: int,
    exit_step: int,
    num_steps: int,
    p_pixel_rt: float,
    rng: random.Random,
) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], float, int]:
    """Run one detached multi-turn self-forcing rollout with stochastic pixel-space re-encoding."""
    turns = chain["turns"]
    n_turns = len(turns)
    sigmas = backend.get_sigmas(image_seq_len=z0_packed.shape[1], num_steps=num_steps)
    img_ids = torch.cat([latent_ids, cond_ids], dim=1)
    s_exit = float(sigmas[exit_step].item())
    s_after = float(sigmas[exit_step + 1].item())

    backend.student.eval()
    cur_cond = z0_packed
    cur_conds, x_s_list, xhat_list = [], [], []
    n_rts = 0

    for idx, turn in enumerate(turns):
        prompt_embeds, text_ids = backend.get_prompt_embeds(turn["instruction"])
        x = torch.randn(z0_packed.shape, device=backend.device, dtype=torch.float32)

        for k in range(exit_step):
            s_cur, s_nxt = sigmas[k], sigmas[k + 1]
            v = backend.predict_velocity(
                backend.student, x.to(backend.dtype), latent_ids, s_cur.expand(1), cur_cond, cond_ids, prompt_embeds, text_ids, img_ids=img_ids
            )
            x = x + (s_nxt - s_cur) * v.float()

        x_s = x.clone()
        v_s = backend.predict_velocity(
            backend.student, x_s.to(backend.dtype), latent_ids, sigmas[exit_step].expand(1), cur_cond, cond_ids, prompt_embeds, text_ids, img_ids=img_ids
        ).float()
        cur_conds.append(cur_cond)
        x_s_list.append(x_s.to(backend.dtype))
        xhat_list.append(x_s - s_exit * v_s)

        if idx + 1 < n_turns:
            x_next = x_s + (s_after - s_exit) * v_s
            for k in range(exit_step + 1, num_steps):
                s_cur, s_nxt = sigmas[k], sigmas[k + 1]
                v = backend.predict_velocity(
                    backend.student, x_next.to(backend.dtype), latent_ids, s_cur.expand(1), cur_cond, cond_ids, prompt_embeds, text_ids, img_ids=img_ids
                )
                x_next = x_next + (s_nxt - s_cur) * v.float()
            nxt = x_next.to(backend.dtype)
            if p_pixel_rt > 0.0 and rng.random() < p_pixel_rt:
                nxt = backend.pixel_roundtrip_packed(nxt, latent_ids, h_lat, w_lat)
                n_rts += 1
            cur_cond = nxt

    return cur_conds, x_s_list, xhat_list, s_exit, n_rts


def run_aux_step(
    backend: Flux2KleinBackend,
    optimizer: torch.optim.Optimizer,
    chain: Dict[str, Any],
    z0_packed: torch.Tensor,
    latent_ids: torch.Tensor,
    cond_ids: torch.Tensor,
    h_lat: int,
    w_lat: int,
    args: argparse.Namespace,
    rng: random.Random,
    cached_xhat_list: List[torch.Tensor] | None = None,
) -> Tuple[Dict[str, float], List[torch.Tensor]]:
    """Update the auxiliary critic LoRA to track the student's rollout distribution."""
    turns = chain["turns"]
    n_turns = len(turns)
    if cached_xhat_list is not None:
        xhat_list = cached_xhat_list
        n_rts = 0
    else:
        exit_step = sample_exit_step(args.num_steps, args.weighted_exit, rng)
        _, _, xhat_list, _, n_rts = collect_rollout(
            backend, chain, z0_packed, latent_ids, cond_ids, h_lat, w_lat, exit_step, args.num_steps, args.p_pixel_rt, rng
        )

    backend.base_transformer.train()
    optimizer.zero_grad(set_to_none=True)
    losses = []

    for start in range(0, n_turns, args.microbatch):
        end = min(n_turns, start + args.microbatch)
        mb = end - start

        xhat_mb = torch.cat(xhat_list[start:end], dim=0).float()
        tau = torch.empty((mb,), device=backend.device, dtype=torch.float32).uniform_(0.02, 0.98)
        eps = torch.randn_like(xhat_mb)
        tau_v = tau.view(mb, 1, 1)
        x_tau = (1.0 - tau_v) * xhat_mb + tau_v * eps

        compound_embeds, compound_ids = zip(*(backend.get_prompt_embeds(turns[i]["compound"]) for i in range(start, end)))
        v_aux = backend.predict_aux_velocity(
            x_tau.to(backend.dtype),
            latent_ids.expand(mb, -1, -1),
            tau,
            z0_packed.expand(mb, -1, -1),
            cond_ids.expand(mb, -1, -1),
            torch.cat(compound_embeds, dim=0),
            torch.cat(compound_ids, dim=0),
        ).float()
        loss = F.mse_loss(v_aux, eps - xhat_mb, reduction="mean")
        (loss * (mb / n_turns)).backward()
        losses.append(float(loss.item()) * mb)

    grad_norm = float(torch.nn.utils.clip_grad_norm_(backend.aux_lora_params(), args.grad_clip).item())
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return {"aux_loss": sum(losses) / n_turns, "aux_grad_norm": grad_norm, "aux_rts": float(n_rts)}, xhat_list


def run_student_step(
    backend: Flux2KleinBackend,
    optimizer: torch.optim.Optimizer,
    chain: Dict[str, Any],
    z0_packed: torch.Tensor,
    latent_ids: torch.Tensor,
    cond_ids: torch.Tensor,
    h_lat: int,
    w_lat: int,
    empty_embeds: torch.Tensor,
    empty_ids: torch.Tensor,
    args: argparse.Namespace,
    rng: random.Random,
) -> Dict[str, float]:
    """Update the student LoRA with debiased DMD gradients and pixel-space identity preservation."""
    turns = chain["turns"]
    n_turns = len(turns)
    exit_step = sample_exit_step(args.num_steps, args.weighted_exit, rng)
    cur_conds, x_s_list, xhat_det_list, s_exit, n_rts = collect_rollout(
        backend, chain, z0_packed, latent_ids, cond_ids, h_lat, w_lat, exit_step, args.num_steps, args.p_pixel_rt, rng
    )

    backend.student.train()
    backend.base_transformer.eval()
    optimizer.zero_grad(set_to_none=True)
    s_exit_t = torch.tensor(s_exit, device=backend.device, dtype=torch.float32)
    dmd_norms = []

    for start in range(0, n_turns, args.microbatch):
        end = min(n_turns, start + args.microbatch)
        mb = end - start
        latent_ids_mb = latent_ids.expand(mb, -1, -1)
        cond_ids_mb = cond_ids.expand(mb, -1, -1)

        with torch.no_grad():
            xhat_det = torch.cat(xhat_det_list[start:end], dim=0).float()
            tau = torch.empty((mb,), device=backend.device, dtype=torch.float32).uniform_(0.02, 0.98)
            eps = torch.randn_like(xhat_det)
            tau_v = tau.view(mb, 1, 1)
            x_tau = (1.0 - tau_v) * xhat_det + tau_v * eps

            compound_embeds, compound_ids = zip(*(backend.get_prompt_embeds(turns[i]["compound"]) for i in range(start, end)))
            compound_embeds_mb = torch.cat(compound_embeds, dim=0)
            compound_ids_mb = torch.cat(compound_ids, dim=0)
            z0_mb = z0_packed.expand(mb, -1, -1)

            backend.base_transformer.disable_adapters()
            try:
                use_cfg = abs(args.cfg_scale - 1.0) > 1e-6
                if use_cfg and args.batch_cfg:
                    x_both = torch.cat([x_tau, x_tau], dim=0).to(backend.dtype)
                    v_both = backend.predict_velocity(
                        backend.base_transformer,
                        x_both,
                        latent_ids.expand(2 * mb, -1, -1),
                        torch.cat([tau, tau], dim=0),
                        z0_packed.expand(2 * mb, -1, -1),
                        cond_ids.expand(2 * mb, -1, -1),
                        torch.cat([compound_embeds_mb, empty_embeds.expand(mb, -1, -1)], dim=0),
                        torch.cat([compound_ids_mb, empty_ids.expand(mb, -1, -1)], dim=0),
                    ).float()
                    v_cond, v_unc = v_both.chunk(2, dim=0)
                    v_teacher = v_unc + args.cfg_scale * (v_cond - v_unc)
                else:
                    v_cond = backend.predict_velocity(
                        backend.base_transformer,
                        x_tau.to(backend.dtype),
                        latent_ids_mb,
                        tau,
                        z0_mb,
                        cond_ids_mb,
                        compound_embeds_mb,
                        compound_ids_mb,
                    ).float()
                    if use_cfg:
                        v_unc = backend.predict_velocity(
                            backend.base_transformer,
                            x_tau.to(backend.dtype),
                            latent_ids_mb,
                            tau,
                            z0_mb,
                            cond_ids_mb,
                            empty_embeds.expand(mb, -1, -1),
                            empty_ids.expand(mb, -1, -1),
                        ).float()
                        v_teacher = v_unc + args.cfg_scale * (v_cond - v_unc)
                    else:
                        v_teacher = v_cond
            finally:
                backend.base_transformer.enable_adapters()

            v_aux = backend.predict_aux_velocity(
                x_tau.to(backend.dtype), latent_ids_mb, tau, z0_mb, cond_ids_mb, compound_embeds_mb, compound_ids_mb
            ).float()

            x0_teacher = x_tau - tau_v * v_teacher
            if args.debias_teacher:
                x0_teacher, _ = debias_teacher_prediction(
                    x0_teacher,
                    z0_mb,
                    adaptive_otsu=args.adaptive_otsu,
                    affine_strength=args.affine_debias_strength,
                )
            x0_aux = x_tau - tau_v * v_aux
            target_dmd, g_abs = compute_dmd_target(xhat_det, x0_teacher, x0_aux)
            dmd_norms.append(g_abs * mb)

        x_s_mb = torch.cat(x_s_list[start:end], dim=0)
        cond_mb = torch.cat(cur_conds[start:end], dim=0)
        inst_embeds, inst_ids = zip(*(backend.get_prompt_embeds(turns[i]["instruction"]) for i in range(start, end)))
        v_s = backend.predict_velocity(
            backend.student,
            x_s_mb,
            latent_ids_mb,
            s_exit_t.expand(mb),
            cond_mb,
            cond_ids_mb,
            torch.cat(inst_embeds, dim=0),
            torch.cat(inst_ids, dim=0),
        ).float()
        xhat = x_s_mb.float() - s_exit * v_s
        (0.5 * F.mse_loss(xhat, target_dmd, reduction="mean") * (mb / n_turns)).backward()

    id_loss_val = 0.0
    if args.identity_weight > 0.0:
        id_exit = args.num_steps - 1 if args.weighted_exit else exit_step
        with torch.no_grad():
            z0_rt = z0_packed
            for _ in range(rng.choice([1, 1, 2])):
                z0_rt = backend.pixel_roundtrip_packed(z0_rt, latent_ids, h_lat, w_lat)
            if args.keep_noise_std > 0.0:
                z0_rt = (z0_rt.float() + args.keep_noise_std * torch.randn_like(z0_rt, dtype=torch.float32)).to(z0_rt.dtype)
            keep_embeds, keep_ids = backend.get_prompt_embeds(rng.choice(KEEP_PROMPTS))
            sigmas = backend.get_sigmas(image_seq_len=z0_packed.shape[1], num_steps=args.num_steps)
            s_id = float(sigmas[id_exit].item())
            x_id = torch.randn(z0_packed.shape, device=backend.device, dtype=torch.float32)
            for k in range(id_exit):
                s_cur, s_nxt = sigmas[k], sigmas[k + 1]
                v_tmp = backend.predict_velocity(
                    backend.student, x_id.to(backend.dtype), latent_ids, s_cur.expand(1), z0_rt, cond_ids, keep_embeds, keep_ids
                )
                x_id = x_id + (s_nxt - s_cur) * v_tmp.float()
            x_id_s = x_id.to(backend.dtype)
        v_id = backend.predict_velocity(
            backend.student, x_id_s, latent_ids, torch.tensor([s_id], device=backend.device), z0_rt, cond_ids, keep_embeds, keep_ids
        ).float()
        loss_id = F.mse_loss(x_id_s.float() - s_id * v_id, z0_packed.float(), reduction="mean")
        (args.identity_weight * loss_id).backward()
        id_loss_val = float(loss_id.item())

    grad_norm = float(torch.nn.utils.clip_grad_norm_(backend.student_lora_params(), args.grad_clip).item())
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return {
        "dmd_grad_abs": sum(dmd_norms) / n_turns,
        "identity_loss": id_loss_val,
        "student_grad_norm": grad_norm,
        "exit_step": float(exit_step),
        "student_rts": float(n_rts),
    }


def save_checkpoint(backend: Flux2KleinBackend, out_dir: Path, tag: str) -> Path:
    sub = out_dir / tag
    return export_diffusers_lora(backend.student, sub, adapter_name="default")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Train ForceEdit DSF LoRA on FLUX.2-klein (4B or 9B).")
    add_common_dsf_args(ap, defaults=DSFConfig(), default_out_dir="checkpoints/forceedit_flux2")
    ap.add_argument("--model-scale", choices=["4b", "9b"], default="4b")
    ap.add_argument("--student-model", default=None)
    ap.add_argument("--teacher-model", default=None)
    ap.add_argument("--local-files-only", action="store_true")
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--height", type=int, default=672)
    ap.add_argument("--num-steps", type=int, default=4)
    ap.add_argument("--microbatch", type=int, default=4)
    ap.add_argument("--no-debias-teacher", dest="debias_teacher", action="store_false", default=True)
    ap.add_argument("--no-adaptive-otsu", dest="adaptive_otsu", action="store_false", default=True)
    ap.add_argument("--no-weighted-exit", dest="weighted_exit", action="store_false", default=True)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--prompt-cache", default=None)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    rng = seed_everything(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    chains = load_training_chains(args.train_json)
    all_prompts = ["", *KEEP_PROMPTS] + [
        p for ch in chains for t in ch["turns"] for p in (t["instruction"], t["compound"])
    ]
    unique_prompts = set(all_prompts)

    cache_path = Path(args.prompt_cache) if args.prompt_cache else None
    cached = torch.load(str(cache_path), map_location="cpu", weights_only=False) if (cache_path and cache_path.exists()) else None
    need_te = cached is None or not unique_prompts.issubset(cached.keys())

    backend = Flux2KleinBackend.from_pretrained(
        model_scale=args.model_scale,
        device="cuda",
        student_model=args.student_model,
        base_teacher_model=args.teacher_model,
        load_text_encoder=need_te,
        attach_student_lora=True,
        student_lora_rank=args.lora_rank,
        load_base_teacher=False,
        local_files_only=args.local_files_only,
    )
    if cached:
        backend._prompt_cache.update(cached)
    if need_te:
        backend.encode_prompts_batch(all_prompts, batch_size=8 if args.model_scale == "9b" else 16)
        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(backend._prompt_cache, str(cache_path))
        backend.offload_text_encoder()
        backend.pipe.text_encoder = None
        gc.collect()
        torch.cuda.empty_cache()

    empty_embeds, empty_ids = backend.get_prompt_embeds("")
    backend.load_base_teacher(aux_lora_rank=args.lora_rank)
    if args.grad_ckpt:
        backend.student.enable_gradient_checkpointing()
        backend.base_transformer.enable_gradient_checkpointing()

    opt_student = torch.optim.AdamW(
        backend.student_lora_params(), lr=args.student_lr, betas=(0.0, 0.999), weight_decay=args.weight_decay
    )
    opt_aux = torch.optim.AdamW(
        backend.aux_lora_params(), lr=args.aux_lr, betas=(0.0, 0.999), weight_decay=args.weight_decay
    )

    src_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]] = {}

    def get_source(ch: Dict[str, Any]):
        sid = str(ch.get("sid") or ch.get("chain_id") or ch["source_path"])
        if sid not in src_cache:
            img = pil_to_tensor(Image.open(ch["source_path"]), args.width, args.height, backend.device, backend.vae.dtype)
            _, z0, l_ids, c_ids, h_l, w_l = backend.encode_image(img)
            src_cache[sid] = (z0.cpu(), l_ids.cpu(), c_ids.cpu(), h_l, w_l)
        z0_c, l_c, c_c, h_l, w_l = src_cache[sid]
        return z0_c.to(backend.device), l_c.to(backend.device), c_c.to(backend.device), h_l, w_l

    log_path = out_dir / "train_log.jsonl"
    student_updates = 0
    t_start = time.time()
    # Frozen-student rollout replay slot (reused across consecutive aux iterations when rollout_reuse_steps > 1)
    replay_slot: Tuple[Dict[str, Any], torch.Tensor, torch.Tensor, torch.Tensor, int, int, List[torch.Tensor]] | None = None
    replay_uses = 0

    for it in range(1, args.total_iters + 1):
        t_it = time.time()
        rec: Dict[str, Any] = {"iter": it}

        do_stu = should_run_student(it, args.warmup_iters, args.student_interval)
        if do_stu:
            ch_s = rng.choice(chains)
            z0_s, latent_ids, cond_ids, h_lat, w_lat = get_source(ch_s)
            rec.update(
                run_student_step(
                    backend, opt_student, ch_s, z0_s, latent_ids, cond_ids, h_lat, w_lat, empty_embeds, empty_ids, args, rng
                )
            )
            student_updates += 1
            rec["student_update"] = student_updates
            replay_slot = None
            replay_uses = 0

        if args.rollout_reuse_steps > 1 and replay_slot is not None and replay_uses < args.rollout_reuse_steps:
            ch_a, z0_a, latent_ids, cond_ids, h_lat, w_lat, cached_xhats = replay_slot
            aux_rec, _ = run_aux_step(
                backend, opt_aux, ch_a, z0_a, latent_ids, cond_ids, h_lat, w_lat, args, rng, cached_xhat_list=cached_xhats
            )
            replay_uses += 1
        else:
            ch_a = rng.choice(chains)
            z0_a, latent_ids, cond_ids, h_lat, w_lat = get_source(ch_a)
            aux_rec, fresh_xhats = run_aux_step(backend, opt_aux, ch_a, z0_a, latent_ids, cond_ids, h_lat, w_lat, args, rng)
            if args.rollout_reuse_steps > 1:
                replay_slot = (ch_a, z0_a, latent_ids, cond_ids, h_lat, w_lat, fresh_xhats)
                replay_uses = 1
        rec.update(aux_rec)
        rec["iter_sec"] = round(time.time() - t_it, 2)
        rec["vram_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        append_jsonl(log_path, rec)

        if do_stu or it <= 5 or it % 20 == 0 or it == args.total_iters:
            stu_str = f" | STU#{student_updates:03d} g={rec['dmd_grad_abs']:.3f} id={rec['identity_loss']:.4f}" if do_stu else ""
            print(f"[iter {it:03d}/{args.total_iters}] aux={rec['aux_loss']:.4f}{stu_str} | {rec['iter_sec']:.2f}s/it", flush=True)

        if do_stu and (student_updates % args.save_every_student == 0):
            print(f"  -> Saved checkpoint: {save_checkpoint(backend, out_dir, f'student_step{student_updates:03d}')}", flush=True)

    final_p = save_checkpoint(backend, out_dir, "final")
    print(f"\nTraining complete: {student_updates} student updates in {(time.time() - t_start) / 60:.1f}m -> {final_p}")


if __name__ == "__main__":
    main()
