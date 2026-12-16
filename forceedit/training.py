"""Shared DSF training utilities across all backbones."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from .config import DSFConfig

KEEP_PROMPTS: tuple[str, ...] = (
    "Keep the image as is.",
    "Keep the image exactly as it is without changing anything.",
    "Do not change anything in the image; preserve all details identically.",
)


def seed_everything(seed: int) -> random.Random:
    """Seed Python, NumPy, and PyTorch (CPU + CUDA) RNGs and return an isolated `random.Random`."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return random.Random(seed)


def load_training_chains(path: str | Path, max_turns: Optional[int] = None) -> List[Dict[str, Any]]:
    """Load multi-turn training chains JSON, resolving relative `source_path` entries against the JSON directory."""
    json_path = Path(path)
    json_dir = json_path.parent
    chains = json.loads(json_path.read_text())
    for ch in chains:
        sp = ch.get("source_path")
        if sp:
            sp_path = Path(sp)
            if not sp_path.is_absolute() and not sp_path.exists():
                candidate = json_dir / sp_path
                if candidate.exists():
                    ch["source_path"] = str(candidate)
        if max_turns is not None:
            ch["turns"] = ch["turns"][:max_turns]
    return chains


def should_run_student(iteration: int, warmup_iters: int, student_interval: int) -> bool:
    """Return True on iterations scheduled for a student DSF update."""
    return (iteration > warmup_iters) and ((iteration - warmup_iters - 1) % student_interval == 0)


def append_jsonl(path: Path, record: Dict[str, Any]) -> None:
    """Append a single JSON record line to `path`."""
    with open(path, "a") as fh:
        fh.write(json.dumps(record) + "\n")


def add_common_dsf_args(
    parser: argparse.ArgumentParser,
    defaults: Optional[DSFConfig] = None,
    default_out_dir: str = "checkpoints/forceedit",
) -> None:
    """Register uniform `--kebab-case` DSF training arguments across all backbone trainers."""
    cfg = defaults or DSFConfig()
    parser.add_argument("--train-json", required=True, help="Path to multi-turn training chains JSON.")
    parser.add_argument("--out-dir", default=default_out_dir, help="Output checkpoint directory.")
    parser.add_argument("--lora-rank", type=int, default=cfg.lora_rank)
    parser.add_argument("--warmup-iters", type=int, default=cfg.warmup_iters)
    parser.add_argument("--total-iters", type=int, default=cfg.total_iters)
    parser.add_argument("--student-interval", type=int, default=cfg.student_interval)
    parser.add_argument("--cfg-scale", type=float, default=cfg.cfg_scale)
    parser.add_argument("--student-lr", type=float, default=cfg.student_lr)
    parser.add_argument("--aux-lr", type=float, default=cfg.aux_lr)
    parser.add_argument("--weight-decay", type=float, default=cfg.weight_decay)
    parser.add_argument("--grad-clip", type=float, default=cfg.grad_clip)
    parser.add_argument("--p-pixel-rt", type=float, default=cfg.p_pixel_rt)
    parser.add_argument("--identity-weight", type=float, default=cfg.identity_weight)
    parser.add_argument("--affine-debias-strength", type=float, default=cfg.affine_debias_strength)
    parser.add_argument("--keep-noise-std", type=float, default=cfg.keep_noise_std)
    parser.add_argument("--batch-cfg", action=argparse.BooleanOptionalAction, default=cfg.batch_cfg)
    parser.add_argument("--rollout-reuse-steps", type=int, default=cfg.rollout_reuse_steps)
    parser.add_argument("--save-every-student", type=int, default=cfg.save_every_student)
    parser.add_argument("--seed", type=int, default=cfg.seed)


def reject_unsupported_dsf_args(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
    unsupported: tuple[str, ...],
) -> None:
    """Error out when a trainer is given a shared DSF flag it does not implement (instead of silently ignoring it)."""
    bad = [
        "--" + name.replace("_", "-")
        for name in unsupported
        if hasattr(args, name) and getattr(args, name) != parser.get_default(name)
    ]
    if bad:
        parser.error(f"{', '.join(bad)} not supported by this trainer (only by scripts/train_flux2.py).")
