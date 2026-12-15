#!/usr/bin/env python3
"""Multi-turn image editing CLI using ForceEdit (DSF LoRA + PAB) or training-free PAB-only.

Supported inter-turn passing regimes:
  - `--passing pixel`  (default): 8-bit pixel-space re-encoding every turn (for stateless APIs,
    interactive UIs, cross-tool editing, and VAE-free or dual-encoder models).
  - `--passing latent` (`--latent-only`): closed latent-only passing (`ForceEdit*`) with zero
    inter-turn VAE re-encoding loss on single-backbone latent DiT chains (supports `--detector latent --lazy-decode`).

Optional accelerations:
  - `--revelio`: compose ForceEdit (FLUX.2-klein-9B DSF LoRA + PAB) with official Revelio
    (`chih-hao-lin/revelio-klein-9b`) for up to 4.44x DiT speedup at 1024px (502 ms/turn at 512px)
    while retaining clean progressive anchoring in both `pixel` and `latent` passing modes.
  - `--early-stop-tol`: optional curvature-based early stopping.
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import List

from diffusers import Flux2KleinPipeline
from PIL import Image
import torch

from forceedit import (
    DEFAULT_REVELIO_WEIGHTS,
    ForceEditRevelioSession,
    ForceEditSession,
    PABConfig,
    load_forceedit_lora,
    resolve_forceedit_subfolder,
)
from forceedit.flux2 import DEFAULT_STUDENT_MODELS
from forceedit.image_ops import save_turn_strip


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run ForceEdit multi-turn image editing.")
    ap.add_argument("--image", required=True, help="Path to source image I_0.")
    ap.add_argument("--prompts", nargs="+", default=None, help="Sequential editing instructions.")
    ap.add_argument("--chain-json", default=None, help="JSON file of instructions, a chain dict {'turns': [...]}, or a list of chain dicts.")
    ap.add_argument("--chain-index", type=int, default=0, help="Chain index to run when --chain-json holds a list of chains.")
    ap.add_argument("--out-dir", default="outputs/demo", help="Directory for output frames and strip.jpg.")
    ap.add_argument("--backbone", choices=["4b", "9b"], default=None, help="FLUX.2-klein scale (defaults to 9b with --revelio, else 4b).")
    ap.add_argument("--model-id", default=None, help="Optional custom HF repo ID or local path.")
    ap.add_argument("--mode", choices=["forceedit", "pab_only", "dsf_only", "vanilla"], default="pab_only")
    ap.add_argument("--lora-path", default=None, help="Local path or HF repo ID (e.g., ming0531/ForceEdit) for DSF LoRA.")
    ap.add_argument("--lora-subfolder", default=None, help="Optional HF subfolder (e.g., flux2_klein_9b).")
    ap.add_argument("--lora-scale", type=float, default=0.75)
    ap.add_argument(
        "--pab-preset",
        choices=["paper", "tight", "fast"],
        default="paper",
        help="PAB hyperparameter preset: 'paper' (dilate=24, beta=0.50), 'tight' (v1.1 dilate=10, beta=1.0), 'fast' (latent detector, beta=1.0).",
    )
    ap.add_argument("--lambda-anchor", type=float, default=0.90)
    ap.add_argument("--beta-flow", type=float, default=None, help="Eq. (6) Blended-Flow ODE anchoring weight (overrides preset).")
    ap.add_argument("--dilate-px", type=int, default=None, help="Mask dilation diameter in px (overrides preset).")
    ap.add_argument("--feather-px", type=int, default=None, help="Mask Gaussian feather width in px (overrides preset).")
    ap.add_argument("--no-dual-ref", action="store_true", help="Disable Eq. (7) dual-reference min(d_prev, d_anchor) mask guard.")
    ap.add_argument("--detector", choices=["lab", "latent"], default=None, help="Mask detector (overrides preset).")
    ap.add_argument(
        "--passing",
        choices=["pixel", "latent"],
        default="pixel",
        help="Inter-turn state passing: 'pixel' (pixel re-encoding, default) or 'latent' (closed latent-only).",
    )
    ap.add_argument("--latent-only", action="store_true", help="Convenience alias for --passing latent.")
    ap.add_argument(
        "--no-pixel-roundtrip",
        dest="legacy_no_pixel_rt",
        action="store_true",
        default=False,
        help="Deprecated alias for --passing latent.",
    )
    ap.add_argument("--lazy-decode", action="store_true", help="Skip intermediate VAE decodes in latent-only mode.")
    ap.add_argument("--revelio", action="store_true", help="Enable Revelio-compatible sparse acceleration (FLUX.2-klein-9B).")
    ap.add_argument("--revelio-weights", default=DEFAULT_REVELIO_WEIGHTS, help="HF repo ID or local dir for official Revelio weights.")
    ap.add_argument("--revelio-merge", action="store_true", help="Use Revelio MergedLoRA (~3%% faster, higher VRAM).")
    ap.add_argument("--early-stop-tol", type=float, default=0.0, help="Curvature early-stop RMS tolerance (e.g., 0.08).")
    ap.add_argument("--min-steps", type=int, default=2, help="Minimum denoising steps when --early-stop-tol > 0.")
    ap.add_argument("--adaptive-lambda", action="store_true", help="Enable spatially-varying age/confidence anchor blending.")
    ap.add_argument("--soft-mask", action="store_true", help="Enable continuous sigmoid edit-mask updates.")
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--height", type=int, default=512)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    return ap.parse_args()


def load_instructions(args: argparse.Namespace) -> List[str]:
    if args.prompts:
        return list(args.prompts)
    if args.chain_json:
        obj = json.loads(Path(args.chain_json).read_text())
        if isinstance(obj, dict) and "turns" in obj:
            return [str(t["instruction"]) for t in obj["turns"]]
        if isinstance(obj, list) and obj:
            if isinstance(obj[0], dict) and "turns" in obj[0]:
                idx = getattr(args, "chain_index", 0)
                if not 0 <= idx < len(obj):
                    raise IndexError(f"--chain-index {idx} out of range for {len(obj)} chains in {args.chain_json}.")
                return [str(t["instruction"]) for t in obj[idx]["turns"]]
            return [str(x["instruction"] if isinstance(x, dict) else x) for x in obj]
    raise ValueError("Provide either --prompts or --chain-json.")


def main() -> None:
    args = parse_args()
    instructions = load_instructions(args)

    backbone = args.backbone or ("9b" if args.revelio else "4b")
    if args.revelio and backbone != "9b":
        raise ValueError("Official Revelio sparse weights (`chih-hao-lin/revelio-klein-9b`) require --backbone 9b.")

    passing = "latent" if (args.latent_only or args.legacy_no_pixel_rt) else args.passing
    model_id = args.model_id or DEFAULT_STUDENT_MODELS[backbone]

    pipe = Flux2KleinPipeline.from_pretrained(model_id, torch_dtype=torch.bfloat16).to(args.device)
    pipe.set_progress_bar_config(disable=True)

    if args.mode in ("forceedit", "dsf_only"):
        if not args.lora_path:
            raise ValueError(f"--lora-path is required for --mode {args.mode}.")
        inferred_sub = (
            f"flux2_klein_{backbone}"
            if args.lora_subfolder is None and str(args.lora_path).strip("/") == "ming0531/ForceEdit"
            else args.lora_subfolder
        )
        resolved_sub = resolve_forceedit_subfolder(inferred_sub)
        load_forceedit_lora(pipe, args.lora_path, scale=args.lora_scale, fuse=True, subfolder=resolved_sub)

    use_pab = args.mode in ("forceedit", "pab_only")
    preset_fn = {"paper": PABConfig.paper, "tight": PABConfig.tight, "fast": PABConfig.fast}[args.pab_preset]
    pab_overrides = dict(
        lambda_anchor=args.lambda_anchor if use_pab else 0.0,
        dual_ref_mask=not args.no_dual_ref,
        passing=passing,
        adaptive_lambda=args.adaptive_lambda if use_pab else False,
        soft_mask=args.soft_mask,
    )
    if not use_pab:
        pab_overrides["beta_flow"] = 0.0
    elif args.beta_flow is not None:
        pab_overrides["beta_flow"] = args.beta_flow
    if args.detector is not None:
        pab_overrides["detector"] = args.detector
    if args.dilate_px is not None:
        pab_overrides["dilate_px"] = args.dilate_px
    if args.feather_px is not None:
        pab_overrides["feather_px"] = args.feather_px
    pab_cfg = preset_fn(**pab_overrides)
    source_pil = Image.open(args.image).convert("RGB")

    if args.revelio:
        if args.early_stop_tol > 0.0:
            warnings.warn(
                "--early-stop-tol is ignored in --revelio mode (Revelio uses a fixed sparse execution schedule).",
                stacklevel=1,
            )
        session = ForceEditRevelioSession(
            pipe=pipe,
            source_pil=source_pil,
            revelio_weights=args.revelio_weights,
            pab_config=pab_cfg,
            revelio_merge=args.revelio_merge,
            width=args.width,
            height=args.height,
        )
        frames = session.run_chain(
            instructions,
            seed=args.seed,
            decode_intermediate=not args.lazy_decode,
        )
    else:
        session = ForceEditSession(
            pipe=pipe,
            source_pil=source_pil,
            width=args.width,
            height=args.height,
            pab_config=pab_cfg,
        )
        frames = session.run_chain(
            instructions,
            num_inference_steps=args.steps,
            seed=args.seed,
            early_stop_tol=args.early_stop_tol,
            min_steps=args.min_steps,
            decode_intermediate=not args.lazy_decode,
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for idx, frame in enumerate(frames):
        frame.save(out_dir / f"turn_{idx:02d}.png")

    labels = ["Source (T0)"] + (
        [f"Final (T{len(instructions)})"]
        if args.lazy_decode and len(frames) == 2
        else [f"T{i + 1}: {inst}" for i, inst in enumerate(instructions)]
    )
    save_turn_strip(frames, labels, out_dir / "strip.jpg")
    tag = f"revelio+{args.mode}" if args.revelio else args.mode
    print(f"Saved {len(frames)} frames and strip.jpg to {out_dir} (mode={tag}, passing={passing})")
    if session.reset_turns:
        print(f"Global-edit reset triggered at turns: {session.reset_turns}")


if __name__ == "__main__":
    main()
