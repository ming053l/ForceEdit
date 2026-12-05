#!/usr/bin/env python3
"""Multi-turn editing CLI using ForceEdit (DSF LoRA + PAB) or training-free PAB-only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from diffusers import Flux2KleinPipeline
from PIL import Image
import torch

from forceedit import ForceEditSession
from forceedit.engine_flux2 import DEFAULT_STUDENT_MODELS
from forceedit.metrics import save_turn_strip
from forceedit.session import load_forceedit_lora


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run ForceEdit multi-turn image editing.")
    ap.add_argument("--image", required=True, help="Path to source image I_0.")
    ap.add_argument(
        "--prompts",
        nargs="+",
        default=None,
        help="Sequential editing instructions (alternative to --chain-json).",
    )
    ap.add_argument(
        "--chain-json",
        default=None,
        help="JSON file containing a list of instruction strings or {'turns': [{'instruction': ...}]}.",
    )
    ap.add_argument("--out-dir", default="outputs/demo", help="Output directory for frames and contact strip.")
    ap.add_argument("--backbone", choices=["4b", "9b"], default="4b", help="FLUX.2-klein backbone scale.")
    ap.add_argument("--model-id", default=None, help="Optional custom HF repo ID or local path.")
    ap.add_argument(
        "--mode",
        choices=["forceedit", "pab_only", "dsf_only", "vanilla"],
        default="pab_only",
        help="Operating mode ('forceedit' requires --lora-path; 'pab_only' is training-free).",
    )
    ap.add_argument("--lora-path", default=None, help="Path to trained ForceEdit DSF LoRA checkpoint.")
    ap.add_argument("--lora-scale", type=float, default=0.75, help="DSF LoRA scale (default: 0.75).")
    ap.add_argument("--lambda-anchor", type=float, default=0.90, help="PAB blending weight (default: 0.90).")
    ap.add_argument("--detector", choices=["lab", "latent"], default="lab", help="PAB edit-mask detector.")
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--height", type=int, default=512)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    return ap.parse_args()


def load_instructions(args: argparse.Namespace):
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

    lambda_anchor = args.lambda_anchor if args.mode in ("forceedit", "pab_only") else 0.0
    src_pil = Image.open(args.image).convert("RGB")

    session = ForceEditSession(
        pipe=pipe,
        source_pil=src_pil,
        width=args.width,
        height=args.height,
        lambda_anchor=lambda_anchor,
        detector=args.detector,
        pixel_roundtrip=True,
    )
    frames = session.run_chain(instructions, num_inference_steps=args.steps, seed=args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for idx, frame in enumerate(frames):
        frame.save(out_dir / f"turn_{idx:02d}.png")

    labels = ["Source (T0)"] + [f"T{i+1}: {inst}" for i, inst in enumerate(instructions)]
    save_turn_strip(frames, labels, out_dir / "strip.jpg")
    print(f"Saved {len(frames)} frames and strip.jpg to {out_dir}")
    if session.reset_turns:
        print(f"Global-edit reset triggered at turns: {session.reset_turns}")


if __name__ == "__main__":
    main()
