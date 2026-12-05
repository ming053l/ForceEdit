<div align="center">

# ForceEdit: Debiased Self-Forcing and Progressive Anchoring for Multi-Turn Image Editing

**Chia-Ming Lee<sup>1,2</sup> &nbsp;&middot;&nbsp; Ming-Ching Chang<sup>1</sup> &nbsp;&middot;&nbsp; Xin Li<sup>1</sup> &nbsp;&middot;&nbsp; Yu-Lun Liu<sup>2</sup> &nbsp;&middot;&nbsp; Chih-Chung Hsu<sup>2</sup>**

<sup>1</sup>University at Albany, SUNY &nbsp;&nbsp;&nbsp; <sup>2</sup>National Yang Ming Chiao Tung University

[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-green.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-ee4c2c.svg)](https://pytorch.org/)

</div>

---

<p align="center">
  <img src="assets/teaser.png" width="100%" alt="ForceEdit Teaser: Error Accumulation vs Preservation-Editing Trade-Off vs ForceEdit"/>
</p>

## Overview

Modern few-step rectified-flow instruction editors (**FLUX.2-klein-4B/9B**, **Qwen-Image-Edit-2511**, **SenseNova-U1.5-8B-MoT**) produce crisp single-turn edits in 4–8 steps, yet chaining them across multi-turn sessions triggers severe color drift, over-saturation, and structural erosion. Conversely, statically conditioning every turn on the source image halts background drift but creates a competing prior that resurrects deleted objects and resists global edits.

**ForceEdit** shows that these two failures live at distinct levels of the autoregressive editing loop and resolves them with two lightweight, decoupled, backbone-agnostic mechanisms:

1. **Debiased Self-Forcing (DSF) — Training-Time Operator Correction** (`forceedit/debias.py`, `scripts/train_dsf_*.py`)
   - Trains a compact rank-16 LoRA (<1.5 GPU-hours on a single GPU, no paired edit targets) directly on pixel-space re-encoded multi-turn rollouts.
   - Estimates and subtracts the guided teacher's uniform color/luminance bias strictly over untouched tokens (median or Corollary 1 adaptive 1D Otsu selection), paired with a pixel-space re-encoding identity anchor and late-skewed exit-step sampling.
   - Merges directly into the student weights at **zero inference latency**.
2. **Progressive Anchor Blending (PAB) — Inference-Time State Anchoring** (`forceedit/pab.py`, `forceedit/session.py`)
   - Replaces static source conditioning with a **single-write canvas** initialized at $z_0$: each local edit commits once via a drift-invariant edit mask (CIE Lab or zero-decode latent RMS+Sobel), while a global-edit reset gate triggers cleanly on relighting/style shifts.
   - Blends into the existing conditioning stream *before* denoising at **zero extra transformer tokens** (`1.00–1.02×` vanilla latency) and also works standalone as a **training-free** plug-in.

<p align="center">
  <img src="assets/architecture.png" width="100%" alt="ForceEdit Architecture Overview"/>
</p>

---

## Highlights & Key Results

- **Cross-Architecture Generality:** Validated zero-shot across four distinct backbones spanning latent MMDiTs (`FLUX.2-klein-4B`, `FLUX.2-klein-9B`), dual-encoder editors (`Qwen-Image-Edit-2511`), and VAE-free unified models (`SenseNova-U1.5-8B-MoT`) without modifying attention layers.
- **51–78% Lower 15-Turn Drift (LME-Local-15):** Strongest perceptual stability, MTEdit DRS, and blind VLM quality/preservation/edit adherence ratings across architectures while preserving global MSE-Bench edits.
- **Flat 10-Turn Add & Preserve Plateau:** Lifts Turn-10 outside-box PSNR by **+12.7 dB** (`16.13 → 28.83 dB`) and reduces Turn-10 DINOv2 drift by **45×** (`0.2329 → 0.0052`) on `FLUX.2-klein-9B` at matched inside-box edit accuracy (`COA@10 = 10.20%`).
- **6.6–23.0× Faster Than Rollout-Tuned & Video-Prior Editors:** Outperforms 30–50-step `MT-OPSD`, `TailSteer`, and 10M-video `VINCIE-3B` at 4–8 steps (`0.91–1.32 s/turn` vs. `6.0–26.9 s/turn`) and <1.5 GPU-h training.

### 30-Turn Visual Progression (`FLUX.2-klein-4B`, 5 Cumulative Edits + 25 Keep Turns)

<p align="center">
  <img src="assets/qualitative_30turn.png" width="100%" alt="30-Turn Qualitative Comparison on FLUX.2-klein-4B"/>
</p>

### Zero-Shot Cross-Backbone Summary (LME-Local-15 & Efficiency)

| Backbone | Method | Steps | LME PSNR ↑ | LME LPIPS ↓ | LME ΔE ↓ | T15 DINO ↓ | DRS ↑ | Per-Turn Latency |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **FLUX.2-klein-4B** | Vanilla | 4 | 28.01 | 0.0330 | 5.45 | 0.3805 | 3.93 | 767 ms |
| | PAB only (training-free) | 4 | 32.53 | 0.0143 | 3.42 | 0.3014 | 4.47 | 781 ms |
| | **ForceEdit (Ours)** | **4** | **36.48** | **0.0072** | **2.09** | **0.2749** | **4.50** | **781 ms (1.02×)** |
| **FLUX.2-klein-9B** | Vanilla | 4 | 29.07 | 0.0279 | 4.51 | 0.3906 | 4.11 | 1.13 s |
| | MT-OPSD (30-step LoRA) | 30 | 30.54 | 0.0349 | 4.00 | 0.4182 | 3.65 | 14.34 s (12.7×) |
| | TailSteer (50-step full) | 50 | 32.83 | 0.0190 | 2.75 | 0.3758 | 4.35 | 26.02 s (23.0×) |
| | **ForceEdit (Ours)** | **4** | **35.79** | **0.0069** | **2.32** | **0.3316** | **4.46** | **1.13 s (1.0×)** |
| **Qwen-Image-Edit-2511** | Vanilla | 4 | 23.57 | 0.1835 | 7.70 | 0.4227 | 4.31 | 1.32 s |
| | MT-OPSD (30-step LoRA) | 30 | 27.75 | 0.0598 | 4.85 | 0.4428 | 4.35 | 17.94 s (13.6×) |
| | **ForceEdit (Ours)** | **4** | **28.95** | **0.0905** | **4.82** | **0.3762** | **4.44** | **1.32 s (1.0×)** |
| **SenseNova-U1.5-8B** | Vanilla | 8 | 29.47 | 0.0496 | 3.73 | 0.4695 | 4.14 | 0.91 s |
| | TailSteer (50-step full) | 50 | 27.06 | 0.0910 | 5.24 | 0.6134 | 2.97 | 6.00 s (6.6×) |
| | **ForceEdit (Ours)** | **8** | **33.56** | **0.0202** | **2.16** | **0.3213** | **4.51** | **0.91 s (1.0×)** |
| **VINCIE-3B** (video) | Video-prior (10M videos) | 50 | 28.02 | 0.0711 | 4.94 | 0.5022 | 2.56 | 26.90 s (>20×) |

---

## Installation

```bash
git clone https://github.com/ming053l/ForceEdit.git
cd ForceEdit
pip install -e .
```

Or install dependencies directly via `pip install -r requirements.txt`.

---

## Quickstart

### 1. Drop-In Python API (Works Directly on `diffusers.Flux2KleinPipeline`)

```python
import torch
from PIL import Image
from diffusers import Flux2KleinPipeline
from forceedit import ForceEditSession, PABConfig, load_forceedit_lora

pipe = Flux2KleinPipeline.from_pretrained(
    "black-forest-labs/FLUX.2-klein-4B",
    torch_dtype=torch.bfloat16,
).to("cuda")

# Optional: fuse a trained DSF LoRA checkpoint (zero extra inference cost).
# Omit this call to run in pure training-free PAB-only mode!
# load_forceedit_lora(pipe, "checkpoints/forceedit_klein4b/final", scale=0.75, fuse=True)

source = Image.open("source.png").convert("RGB")
session = ForceEditSession(
    pipe=pipe,
    source_pil=source,
    width=512,
    height=512,
    pab_config=PABConfig(
        lambda_anchor=0.90,
        detector="lab",          # or "latent" for zero-decode latent edit detection
        pixel_roundtrip=True,
    ),
)

frames = session.run_chain([
    "Add a red umbrella leaning against the wooden bench.",
    "Keep the image as is.",
    "Remove the coffee cup from the table.",
    "Change the lighting to warm golden sunset.",  # triggers global reset automatically
])
```

### 2. Command-Line Multi-Turn Inference

```bash
# Training-free PAB-only mode on FLUX.2-klein-4B
python scripts/infer.py \
  --image path/to/source.png \
  --backbone 4b \
  --mode pab_only \
  --prompts \
    "Add a small potted fern on the wooden table." \
    "Keep the image as is." \
    "Change the sofa pillow to terracotta linen." \
  --out-dir outputs/demo_pab

# Full ForceEdit (DSF LoRA + PAB)
python scripts/infer.py \
  --image path/to/source.png \
  --backbone 9b \
  --mode forceedit \
  --lora-path checkpoints/forceedit_klein9b/final \
  --lora-scale 0.75 \
  --chain-json examples/example_chain.json \
  --out-dir outputs/demo_forceedit
```

---

## Training Debiased Self-Forcing (DSF) LoRAs

DSF requires only source images and sequential instructions (with cumulative compound prompts — no paired edit target images). See [`examples/example_chain.json`](examples/example_chain.json) for the training JSON schema. All training scripts share uniform `--kebab-case` CLI arguments (`forceedit/training.py`).

### FLUX.2-klein-4B / FLUX.2-klein-9B (<1.5 GPU-hours on 1 GPU)

```bash
# FLUX.2-klein-4B
python scripts/train_flux2.py \
  --model-scale 4b \
  --train-json path/to/train_chains.json \
  --out-dir checkpoints/forceedit_klein4b \
  --width 512 --height 672 \
  --total-iters 380 --lora-rank 16 \
  --p-pixel-rt 0.50 --identity-weight 0.25

# FLUX.2-klein-9B (enable --grad-ckpt for lower VRAM)
python scripts/train_flux2.py \
  --model-scale 9b \
  --train-json path/to/train_chains.json \
  --out-dir checkpoints/forceedit_klein9b \
  --width 512 --height 512 \
  --total-iters 380 --lora-rank 16 \
  --p-pixel-rt 0.50 --identity-weight 0.25 --grad-ckpt
```

### Dual-Encoder Qwen-Image-Edit-2511 (1 GPU, shared 20B backbone + toggleable adapters)

```bash
python scripts/train_qwen2511.py \
  --train-json path/to/train_chains.json \
  --out-dir checkpoints/forceedit_qwen2511
```

### VAE-Free SenseNova-U1.5-8B-MoT

```bash
# Requires SenseNova-U1 codebase on PYTHONPATH or SENSENOVA_U1_SRC=/path/to/SenseNova-U1/src
python scripts/train_sensenova.py \
  --train-json path/to/train_chains.json \
  --out-dir checkpoints/forceedit_sensenova_u15
```

---

## Repository Structure

```text
ForceEdit/
├── assets/                       # Teaser, architecture, and 30-turn comparison figures
├── examples/
│   └── example_chain.json        # Sample multi-turn chain JSON schema
├── forceedit/
│   ├── config.py                 # Typed PABConfig and DSFConfig dataclasses
│   ├── debias.py                 # Exit-step sampling, 1D Otsu bias removal, DMD targets
│   ├── flux2.py                  # Unified FLUX.2-klein (4B/9B) backend (VAE, Euler, LoRA)
│   ├── image_ops.py              # Image/tensor/CIE-Lab conversions and turn strips
│   ├── metrics.py                # Masked PSNR, CIE Lab ΔE, LPIPS, and DINOv2
│   ├── pab.py                    # Progressive Anchor Blending (Lab/latent detectors & dual-encoder sync)
│   ├── session.py                # Drop-in ForceEditSession for diffusers.Flux2KleinPipeline
│   └── training.py               # Shared DSF training CLI, seeding, keep prompts, logging
├── scripts/
│   ├── baselines.py              # Training-free baselines (Emu Edit, VAE-LFA, FreqEdit)
│   ├── infer.py                  # Single-command multi-turn inference CLI
│   ├── train_flux2.py            # DSF LoRA trainer for FLUX.2-klein-4B & 9B
│   ├── train_qwen2511.py         # DSF LoRA trainer for Qwen-Image-Edit-2511
│   └── train_sensenova.py        # DSF LoRA trainer for SenseNova-U1.5-8B-MoT
└── tests/
    └── test_core.py              # Unit tests for DSF debiasing, PAB anchoring, and metrics
```

---

## Release Checklist

- [x] Core `forceedit` package (DSF debiasing, Lab & zero-decode latent PAB, dual-encoder canvas sync, drop-in `ForceEditSession`)
- [x] Multi-backbone DSF LoRA training scripts (`FLUX.2-klein-4B/9B`, `Qwen-Image-Edit-2511`, `SenseNova-U1.5-8B-MoT`)
- [x] Training-free baseline implementations (`Emu Edit`, `VAE-LFA`, `FreqEdit`)
- [ ] Pretrained ForceEdit DSF LoRA checkpoints on Hugging Face Hub

---

## Citation

If you find ForceEdit useful in your research, please consider citing:

```bibtex
@article{lee2026forceedit,
  title={ForceEdit: Debiased Self-Forcing and Progressive Anchoring for Multi-Turn Image Editing},
  author={Lee, Chia-Ming and Chang, Ming-Ching and Li, Xin and Liu, Yu-Lun and Hsu, Chih-Chung},
  year={2026}
}
```

## License

This repository is released under the [Apache-2.0 License](LICENSE). Base editing models (`FLUX.2-klein`, `Qwen-Image-Edit-2511`, `SenseNova-U1.5`) are subject to their respective licenses.
