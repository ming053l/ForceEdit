#!/usr/bin/env python3
"""Multi-turn image editing CLI using ForceEdit (DSF LoRA + PAB) or training-free PAB-only.

Free-lunch optimizations are enabled by default in `ForceEditSession`:
  - Pure-GPU CIE Lab PAB (56.8x faster than CPU OpenCV, 52.15 dB fidelity)
  - Bit-exact GPU 8-bit quantization (zero CPU PIL->numpy->GPU bounce)
  - Prompt-embedding LRU cache (zero extra VRAM) and static sigma/ID caching
Optional speedups: `--detector latent --no-pixel-roundtrip --lazy-decode` (1.17x),
`--early-stop-tol 0.08` (1.25x, auto 4-step edits / 3-step keeps).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

from diffusers import Flux2KleinPipeline
from PIL import Image
import torch

from forceedit import ForceEditSession, PABConfig, load_forceedit_lora
from forceedit.flux2 import DEFAULT_STUDENT_MODELS
from forceedit.image_ops import save_turn_strip


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run ForceEdit multi-turn image editing.")
    ap.add_argument("--image", required=True, help="Path to source image I_0.")
    ap.add_argument("--prompts", nargs="+", default=None, help="Sequential editing instructions.")
    ap.add_argument("--chain-json", default=None, help="JSON file of instructions or {'turns': [{'instruction': ...}]}.")
    ap.add_argument("--out-dir", default="outputs/demo", help="Directory for output frames and strip.jpg.")
    ap.add_argument("--backbone", choices=["4b", "9b"], default="4b")
    ap.add_argument("--model-id", default=None, help="Optional custom HF repo ID or local path.")
    ap.add_argument("--mode", choices=["forceedit", "pab_only", "dsf_only", "vanilla"], default="pab_only")
    ap.add_argument("--lora-path", default=None, help="Path to trained ForceEdit DSF LoRA checkpoint.")
    ap.add_argument("--lora-scale", type=float, default=0.75)
    ap.add_argument("--lambda-anchor", type=float, default=0.90)
    ap.add_argument("--detector", choices=["lab", "latent"], default="lab")
    ap.add_argument("--no-pixel-roundtrip", dest="pixel_roundtrip", action="store_false", default=True)
    ap.add_argument("--lazy-decode", action="store_true", help="Skip intermediate VAE decodes in latent-pass mode.")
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
        if isinstance(obj, list):
            return [str(x["instruction"] if isinstance(x, dict) else x) for x in obj]
        if isinstance(obj, dict) and "turns" in obj:
            return [str(t["instruction"]) for t in obj["turns"]]
    raise ValueError("Provide either --prompts or --chain-json.")


def main() -> None:
    args = parse_args()
    instructions = load_instructions(args)
    model_id = args.model_id or DEFAULT_STUDENT_MODELS[args.backbone]

    pipe = Flux2KleinPipeline.from_pretrained(model_id, torch_dtype=torch.bfloat16).to(args.device)
    pipe.set_progress_bar_config(disable=True)

    if args.mode in ("forceedit", "dsf_only"):
        if not args.lora_path:
            raise ValueError(f"--lora-path is required for --mode {args.mode}.")
        load_forceedit_lora(pipe, args.lora_path, scale=args.lora_scale, fuse=True)

    pab_cfg = PABConfig(
        lambda_anchor=args.lambda_anchor if args.mode in ("forceedit", "pab_only") else 0.0,
        detector=args.detector,
        pixel_roundtrip=args.pixel_roundtrip,
        adaptive_lambda=args.adaptive_lambda,
        soft_mask=args.soft_mask,
    )
    session = ForceEditSession(
        pipe=pipe,
        source_pil=Image.open(args.image).convert("RGB"),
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
        [f"Final (T{len(instructions)})"] if args.lazy_decode and len(frames) == 2
        else [f"T{i + 1}: {inst}" for i, inst in enumerate(instructions)]
    )
    save_turn_strip(frames, labels, out_dir / "strip.jpg")
    print(f"Saved {len(frames)} frames and strip.jpg to {out_dir}")
    if session.reset_turns:
        print(f"Global-edit reset triggered at turns: {session.reset_turns}")


if __name__ == "__main__":
    main()
