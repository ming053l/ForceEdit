<p align="center"><img src="docs/logo.svg" width="88" alt="ForceEdit logo"></p>
<h1 align="center">ForceEdit</h1>
<p align="center"><b>Scaling Multi-Turn Image Editing to 1,000 Turns</b></p>
<p align="center">
  <a href="https://ming053l.github.io/">Chia-Ming Lee</a><sup>1,2</sup> &nbsp;
  <a href="https://mingching.github.io/">Ming-Ching Chang</a><sup>1</sup> &nbsp;
  <a href="https://scholar.google.com/citations?user=gMBvzGoAAAAJ&hl=en">Xin Li</a><sup>1</sup> &nbsp;
  <a href="https://yulunalexliu.github.io/">Yu-Lun Liu</a><sup>2</sup> &nbsp;
  <a href="https://cchsu.info/">Chih-Chung Hsu</a><sup>2</sup>
</p>
<p align="center">
  <sup>1</sup>University at Albany, SUNY &nbsp;&nbsp;
  <sup>2</sup>National Yang Ming Chiao Tung University
</p>
<p align="center">
  <a href="https://ming053l.github.io/ForceEdit/"><img src="https://img.shields.io/badge/Project-Page-1D5B9E" alt="Project Page"></a>
  <a href="https://ming053l.github.io/ForceEdit/#leaderboard"><img src="https://img.shields.io/badge/Live-Leaderboard-C6011F" alt="Interactive Leaderboard"></a>
  <a href="https://github.com/ming053l/ForceEdit"><img src="https://img.shields.io/badge/Code-GitHub-24292e" alt="GitHub Code"></a>
  <a href="https://huggingface.co/ming0531/ForceEdit"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Weights-ForceEdit-FFD21E" alt="Hugging Face Weights"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue" alt="Apache-2.0 License"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776ab" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-2.4%2B-ee4c2c" alt="PyTorch 2.4+">
</p>

<p align="center">
  <img src="docs/witch_1000t_strip.jpg" width="920" alt="1,000 consecutive active edits on FLUX.2-klein-9B comparing Vanilla vs. ForceEdit from Turn 0 to Turn 1,000">
</p>
<p align="center">
  <sub><b>1,000 consecutive active edits (0 keep turns, 768x768 pixel-space re-encoding on FLUX.2-klein-9B):</b> Across five causally linked narrative acts, Vanilla (Wall ΔE 53.9), Emu Edit (32.8), VAE-LFA (43.6), FreqEdit (45.2), ConsLoRA (38.4), and DSF only (44.3) burn out or crop the hat top by Turn 1,000, whereas training-free PAB only (23.9) and full <b>ForceEdit (20.1)</b> preserve room paneling, wooden floorboards, hat geometry, and crisp anime linework through Turn 1,000. Watch the live 1,000-turn hero reel and 6-method grid video on the <a href="https://ming053l.github.io/ForceEdit/">project page</a>.</sub>
</p>
<details>
<summary><b>Click to expand all 8 methods across 1,000 consecutive active edits (T0 -> T1,000)</b></summary>
<p align="center">
  <img src="docs/witch_1000t_8method_strip.jpg" width="920" alt="8-method comparison across 1,000 consecutive active edits on FLUX.2-klein-9B">
</p>
</details>

<p align="center">
  <img src="docs/teaser_30turn.gif" width="900" alt="30-turn multi-edit progression on FLUX.2-klein-4B comparing Vanilla, Source conditioning, Emu Edit, and ForceEdit">
</p>
<p align="center">
  <sub><b>30-turn progression (5 cumulative edits + 25 keep turns, pixel-space re-encoding):</b> Vanilla drifts into severe over-saturation, static source conditioning resurrects the removed scarf and bunny charm, Emu Edit degrades edited clothing, and <b>ForceEdit</b> preserves both photorealism and every cumulative edit at <b>O(1)</b> memory and near-vanilla speed. Explore interactive turn-by-turn scrubbers on the <a href="https://ming053l.github.io/ForceEdit/">project page</a>.</sub>
</p>

<p align="center">
  <img src="docs/lme_drift.gif" width="860" alt="15-turn LME-Local-15 wildlife comparison: Vanilla FLUX.2-klein-4B drifts neon while ForceEdit stays photorealistic">
</p>

Chain 15–1,000 sequential image edits without color drift, neon over-saturation, or resurrected deletions. **ForceEdit** decouples training-time operator correction (**Debiased Self-Forcing**, a rank-16 LoRA trained in <1.5 GPU-hours and merged at zero runtime cost) from inference-time progressive anchoring (**Blended-Flow Progressive Anchor Blending**, zero extra transformer tokens, unifying dual-reference hysteresis, pre-write spectral gating, and rectified-flow trajectory anchoring across all four architectures).

| Capability | What ForceEdit Does |
|---|---|
| 🎯 **Eliminates teacher color bias** | Subtracts uniform CFG darkening/cooling strictly over unedited tokens (median or adaptive 1D Otsu) with no paired edit targets |
| 🔁 **Pixel-space re-encoding resilience** | Trains directly on decoded, 8-bit quantized, re-encoded rollouts (PNG & lossy JPEG-90 robust) |
| ⚓ **Progressive Anchor Blending (PAB)** | Blends an evolving progressive anchor *before* denoising at $O(1)$ token cost: deletions stay gone, seams harmonize via self-attention |
| 🔄 **Automatic global reset** | Detects scene-wide relighting, style transfers, and background replacements and resets the anchor cleanly |
| ⚡ **Lightweight, constant-memory** | Runs at **4–8 steps** with zero extra tokens (`0.78–1.30 s/turn` over 100 turns) and negligible overhead across long horizons |
| 🧩 **Backbone-agnostic plug-in** | Verified zero-shot across latent MMDiTs (`FLUX.2-klein-4B/9B`), dual-encoder (`Qwen-Image-Edit-2511`), and VAE-free (`SenseNova-U1.5-8B-MoT`) |

### News

- **2026-12** Released the `forceedit` Python package, multi-backbone DSF training scripts, training-free PAB plug-in, and interactive [Project Page](https://ming053l.github.io/ForceEdit/).

### Release Checklist

- ✅ Core `forceedit` package (DSF debiasing, Lab & zero-decode latent PAB, dual-encoder anchor sync, drop-in `ForceEditSession`)
- ✅ Multi-backbone DSF LoRA trainers (`FLUX.2-klein-4B/9B`, `flux-3-image-klein`, `FLUX.1-Kontext-dev`, `Fibo-2.0-edit-turbo`, `Qwen-Image-2.1-Turbo`, `Qwen-Image-Edit-2511`, `JoyAI-Image-Edit`, `SenseNova-U1.5/U1.6-8B-MoT`, `GLM-Image`)
- ✅ Training-free baselines (`Emu Edit`, `VAE-LFA`, `FreqEdit`) and unit test suite (`tests/test_core.py`)
- ✅ Pretrained ForceEdit DSF LoRA weights for **all 11 backbones across 4 architecture families** on [Hugging Face Hub (`ming0531/ForceEdit`)](https://huggingface.co/ming0531/ForceEdit) (`FLUX.2-klein-4B/9B`, `Fibo-2.0-edit-turbo`, `flux-3-image-klein`, `FLUX.1-Kontext-dev`, `Qwen-Image-Edit-2511`, `Qwen-Image-2.1-Turbo`, `JoyAI-Image-Edit`, `SenseNova-U1.5/U1.6-8B-MoT`, `GLM-Image`)

---

## Quick Start

```bash
git clone https://github.com/ming053l/ForceEdit.git && cd ForceEdit
pip install -e .
# or: pip install -r requirements.txt
```

### 1. Drop-In Python API (`diffusers.Flux2KleinPipeline`)

```python
import torch
from PIL import Image
from diffusers import Flux2KleinPipeline
from forceedit import ForceEditSession, PABConfig, load_forceedit_lora

pipe = Flux2KleinPipeline.from_pretrained(
    "black-forest-labs/FLUX.2-klein-4B",
    torch_dtype=torch.bfloat16,
).to("cuda")

# Optional: load & merge a pretrained DSF LoRA from Hugging Face (`ming0531/ForceEdit`) at zero extra latency.
# Omit these lines to run in pure training-free PAB-only mode.
# from huggingface_hub import hf_hub_download
# lora_path = hf_hub_download("ming0531/ForceEdit", "flux2_klein_4b/pytorch_lora_weights.safetensors")
# load_forceedit_lora(pipe, lora_path, scale=0.75, fuse=True)

source = Image.open("source.png").convert("RGB")
session = ForceEditSession(
    pipe=pipe,
    source_pil=source,
    width=512,
    height=512,
    pab_config=PABConfig(
        lambda_anchor=0.90,
        detector="lab",        # or "latent" for zero-decode latent mask detection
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

### 2. Command-Line Inference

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

# Full ForceEdit (DSF LoRA + PAB) on FLUX.2-klein-9B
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

## How It Works

<p align="center"><img src="docs/architecture.png" width="900" alt="ForceEdit architecture: (a) Debiased Self-Forcing training and (b) Progressive Anchor Blending inference"></p>

Viewing multi-turn editing as an autoregressive process reveals two orthogonal failures at different levels: **operator-level error accumulation** (codec residuals plus uniform CFG teacher color bias compounding linearly across turns) and **state-level transport conflict** (static source conditioning resurrecting removed objects and stalling global edits).

- **Training: Debiased Self-Forcing (DSF)** (`forceedit/debias.py`, `scripts/train_*.py`): Runs pixel-space re-encoded multi-turn rollouts from the clean origin $z_0$, queries an origin-conditioned guided teacher and auxiliary critic at a randomly sampled denoising exit step $s$, and subtracts the uniform teacher shift estimated strictly over unedited tokens (median or adaptive 1D Otsu). A compact rank-16 LoRA adapts with minimal data and compute (<1.5 GPU-hours) and merges directly into the base weights $\theta^\star$ at zero inference overhead.
- **Inference: Progressive Anchor Blending (PAB)** (`forceedit/pab.py`, `forceedit/session.py`): Maintains a single progressive anchor initialized at $z_0$. Before each turn, PAB blends the anchor into the single conditioning state ($\lambda_{\text{anchor}} = 0.90$, zero extra transformer tokens) so self-attention harmonizes seams; afterward, a drift-invariant edit mask (CIE Lab or zero-decode latent RMS+Sobel) commits newly edited tokens, while a global reset gate refreshes the anchor cleanly on scene-wide edits.

<p align="center"><img src="docs/toy_dynamics.png" width="900" alt="Autoregressive drift diagnosis: Vanilla over-saturation vs Source conditioning resurrection vs ForceEdit"></p>

---

## Quantitative Highlights

Zero-shot evaluation across our four core backbones (`512×512`, pixel-space re-encoding) on **LME-Local-15** (15 turns, 10 categories) and **10-Turn Add & Preserve** (100 images × 10 cumulative edits):

| Backbone | Method | Steps | LME PSNR ↑ | LME LPIPS ↓ | LME ΔE ↓ | T15 DINO ↓ | DRS ↑ | Per-Turn Latency |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **FLUX.2-klein-4B** | Vanilla | 4 | 28.01 | 0.0330 | 5.45 | 0.3805 | 3.93 | 689 ms (100t) |
| | PAB only (training-free) | 4 | 32.53 | 0.0143 | 3.42 | 0.3014 | **4.47** | 701 ms (100t) |
| | **ForceEdit (Ours)** | **4** | **41.31** | **0.0038** | **1.23** | **0.2805** | **4.47** | **782 ms (1.13×)** |
| **FLUX.2-klein-9B** | Vanilla | 4 | 29.07 | 0.0279 | 4.51 | 0.3906 | 4.11 | - |
| | MT-OPSD (30-step LoRA) | 30 | 30.54 | 0.0349 | 4.00 | 0.4182 | 3.65 | 14.30 s (15.9×, 30t) |
| | TailSteer (50-step full) | 50 | 32.83 | 0.0190 | 2.75 | 0.3758 | 4.35 | 19.68 s (21.8×, 30t) |
| | **ForceEdit (Ours)** | **4** | **41.76** | **0.0029** | **1.19** | **0.3143** | **4.47** | **0.90 s (1.0×, 100t)** |
| **Qwen-Image-Edit-2511** | Vanilla | 4 | 23.57 | 0.1835 | 7.70 | 0.4227 | 4.31 | - |
| | MT-OPSD (30-step LoRA) | 30 | 27.75 | 0.0598 | 4.85 | 0.4428 | 4.35 | 17.77 s (13.7×, 30t) |
| | **ForceEdit (Ours)** | **4** | **32.87** | **0.0546** | **3.32** | **0.3711** | **4.44** | **1.30 s (1.0×, 100t)** |
| **SenseNova-U1.5-8B** | Vanilla | 8 | 29.47 | 0.0496 | 3.73 | 0.4695 | 4.14 | - |
| | TailSteer (50-step full) | 50 | 27.06 | 0.0910 | 5.24 | 0.6134 | 2.97 | 5.91 s (5.4×, 100t) |
| | MT Forcing (8-step full, FIFO8 KV) | 8 | 25.39 | 0.0824 | 4.55 | **0.2956** | 4.34 | 1.33 s (1.2×, 100t) |
| | **ForceEdit (Ours)** | **8** | **43.82** | **0.0051** | **0.88** | 0.3206 | **4.40** | **1.09 s (1.0×, 100t)** |
| **VINCIE-3B** (video) | Video-prior (10M videos) | 50 | 28.02 | 0.0711 | 4.94 | 0.5022 | 2.56 | 26.40 s (>18×, 30t; 49.1 s @ T30) |

On **10-Turn Add & Preserve** (100 images × 10 cumulative edits), ForceEdit holds a flat #1 plateau on both `FLUX.2-klein-9B` (**+15.9 dB** over vanilla: `16.13 → 32.04 dB`, **3.852 DRS**, **9.96 CC**, `3.58 ΔE` at `9.80% COA@10`) and `SenseNova-U1.5-8B-MoT` (**+13.0 dB** over vanilla and **+3.02 dB** over MT Forcing: `29.15 dB` PSNR, **4.170 DRS**, `9.35 CC`, `0.877` SSIM at `78.00% COA@10` vs. MT Forcing's `10.10%`). On **ActiveEdit-1000** (1,000 consecutive active edits on `FLUX.2-klein-9B`), ForceEdit sustains `23.51 dB` PSNR, `0.813` SSIM, `0.068` DINOv2, `100.0%` edit adherence, and `4.13` DRS at Turn 1,000, while vanilla (`0.168` SSIM), MT Forcing (`0.253`), and Emu Edit (`0.517`) collapse.

<p align="center"><img src="docs/activeedit_1000.png" width="900" alt="ActiveEdit-1000: 1,000 consecutive active edits on FLUX.2-klein-9B"></p>

---

### Architecture-Agnostic Model Zoo (11 Backbones Across 4 Architecture Families, 7-Method Comparison & 200-Turn Stress Verified)

Full side-by-side 7-method comparisons (`Vanilla`, training-free baselines `Emu Edit` / `VAE-LFA` / `FreqEdit`, ablations `DSF only` / `PAB only`, and `ForceEdit`), exclusive-GPU timings, and 200-turn 7-row visual strips across all 11 open-weight editors spanning **Latent DiT/MMDiT**, **Dual-Encoder DiT**, **VAE-Free Unified MoT**, and **Hybrid AR + DiT** are live on the [ForceEdit Interactive Model Zoo Benchmark](https://ming053l.github.io/ForceEdit/#leaderboard) and [Hugging Face Hub (`ming0531/ForceEdit`)](https://huggingface.co/ming0531/ForceEdit). Because pixel-wise PSNR over-penalizes harmless 1–2 px sub-pixel framing shifts over 200 turns, we report **LPIPS ↓**, **CLIP-I ↑** (ViT-L/14), **DINOv2 ↓**, and local **Qwen3-VL-8B-Instruct Quality / Preservation (1–5)** alongside PSNR.

| Architecture & Base Model | Steps | LME-15 LPIPS ↓ (Van → FE) | LME-15 PSNR ↑ (Van → FE) | T200 LPIPS ↓ (Van → FE) | T200 CLIP-I ↑ (Van → FE) | T200 DINO ↓ (Van → FE) | VLM Qual/Pres ↑ (FE) | Exclusive Latency (FE) | HF LoRA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Latent DiT / MMDiT** | | | | | | | | | |
| [`FLUX.2-klein-4B`](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) | 4 | 0.0330 → **0.0038** | 28.01 → **41.31** | 0.5124 → **0.0008** | 0.4464 → **0.9958** | 0.9672 → **0.2202** | **5.00 / 5.00** | 529 ms · 15.8 GiB | [`flux2_klein_4b/`](https://huggingface.co/ming0531/ForceEdit/tree/main/flux2_klein_4b) |
| [`FLUX.2-klein-9B`](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B) | 4 | 0.0279 → **0.0029** | 29.07 → **41.76** | 0.4958 → **0.0004** | 0.4270 → **0.9985** | 0.9042 → **0.2155** | **5.00 / 5.00** | 935 ms · 32.9 GiB | [`flux2_klein_9b/`](https://huggingface.co/ming0531/ForceEdit/tree/main/flux2_klein_9b) |
| [`Fibo-2.0-edit-turbo`](https://huggingface.co/briaai/Fibo-2.0-edit-turbo) | 4 | 0.0332 → **0.0020** | 28.83 → **43.49** | 0.6870 → **0.0005** | 0.4353 → **0.9976** | 0.9209 → **0.2045** | **5.00 / 4.00** | 1299 ms · 24.5 GiB | [`fibo_20_edit_turbo/`](https://huggingface.co/ming0531/ForceEdit/tree/main/fibo_20_edit_turbo) |
| [`flux-3-image-klein`](https://huggingface.co/black-forest-labs/flux-3-image-klein) | 16 | 0.0496 → **0.0055** | 26.94 → **40.02** | 1.0610 → **0.1082** | 0.3948 → **0.8962** | 1.0041 → **0.1782** | **5.00 / 4.75** | 2353 ms · 19.9 GiB | [`flux3_image_klein/`](https://huggingface.co/ming0531/ForceEdit/tree/main/flux3_image_klein) |
| [`FLUX.1-Kontext-dev`](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev) | 16 | 0.1834 → **0.1570** | 20.69 → **26.91** | 0.6769 → **0.3415** | 0.3974 → **0.8676** | 0.9986 → **0.3382** | **5.00 / 4.00** | 4167 ms · 32.4 GiB | [`flux1_kontext_dev/`](https://huggingface.co/ming0531/ForceEdit/tree/main/flux1_kontext_dev) |
| **Dual-Encoder DiT** | | | | | | | | | |
| [`Qwen-Image-Edit-2511`](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) | 4 | 0.1835 → **0.0546** | 23.57 → **32.87** | 0.5234 → **0.4079** | 0.5581 → **0.8047** | 0.7124 → **0.2559** | **4.50 / 4.00** | 1366 ms · 55.4 GiB | [`qwen_image_edit_2511/`](https://huggingface.co/ming0531/ForceEdit/tree/main/qwen_image_edit_2511) |
| [`Qwen-Image-2.1-Turbo`](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo) | 8 | 0.0988 → **0.0186** | 25.27 → **39.17** | 0.7428 → **0.0956** | 0.4428 → **0.8854** | 0.9965 → **0.1875** | **4.75 / 3.75** | 1920 ms · 32.2 GiB | [`qwen_image_21_turbo/`](https://huggingface.co/ming0531/ForceEdit/tree/main/qwen_image_21_turbo) |
| [`JoyAI-Image-Edit`](https://huggingface.co/jdopensource/JoyAI-Image-Edit-Diffusers) | 16 | 0.0446 → **0.0016** | 26.04 → **46.62** | 0.7287 → **0.0003** | 0.3257 → **0.9956** | 0.9660 → **0.2164** | **5.00 / 5.00** | 8595 ms · 48.5 GiB | [`joyai_image_edit/`](https://huggingface.co/ming0531/ForceEdit/tree/main/joyai_image_edit) |
| **VAE-Free Unified MoT** | | | | | | | | | |
| [`SenseNova-U1.5-8B-MoT`](https://huggingface.co/sensenova/SenseNova-U1.5-8B-MoT) | 8 | 0.0496 → **0.0051** | 29.47 → **43.82** | 0.8037 → **0.0235** | 0.2435 → **0.9804** | 0.9304 → **0.1793** | **5.00 / 4.00** | 694 ms · 33.1 GiB | [`sensenova_u15_8b/`](https://huggingface.co/ming0531/ForceEdit/tree/main/sensenova_u15_8b) |
| [`SenseNova-U1.6-8B-MoT`](https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT) | 8 | 0.1118 → **0.0079** | 21.92 → **39.62** | 0.7615 → **0.0634** | 0.4457 → **0.9618** | 0.9555 → **0.1907** | **5.00 / 4.00** | 681 ms · 33.5 GiB | [`sensenova_u16_8b/`](https://huggingface.co/ming0531/ForceEdit/tree/main/sensenova_u16_8b) |
| **Hybrid AR + DiT** | | | | | | | | | |
| [`GLM-Image`](https://huggingface.co/zai-org/GLM-Image) (9B AR+7B DiT, 1024px) | 16 | 0.2045 → **0.1085** | 21.94 → **34.17** | 0.7024 → **0.0024** | 0.3932 → **0.9969** | 0.9909 → **0.0875** | **5.00 / 5.00** | 55605 ms · 40.0 GiB | [`glm_image/`](https://huggingface.co/ming0531/ForceEdit/tree/main/glm_image) |

#### 200-Turn Stress Test vs. Training-Free Baselines (`Emu Edit`, `VAE-LFA`, `FreqEdit`)

Across all 11 open-weight backbones (4 architecture families), training-free filters collapse or severely degrade over 200 turns while **ForceEdit** preserves identity and photorealism (`VAE-LFA*` denotes pixel-space EMA on VAE-free SenseNova):

| Backbone | Emu Edit (LPIPS ↓ / CLIP-I ↑ / VLM Q) | VAE-LFA (LPIPS ↓ / CLIP-I ↑ / VLM Q) | FreqEdit (LPIPS ↓ / CLIP-I ↑ / VLM Q) | **ForceEdit (Ours)** (LPIPS ↓ / CLIP-I ↑ / VLM Q) |
|---|---|---|---|---|
| `FLUX.2-klein-4B` | 0.2798 / 0.6621 / 3.75 | 0.8211 / 0.4352 / 1.25 | 0.5201 / 0.4294 / 1.00 | **0.0008 / 0.9958 / 5.00** |
| `FLUX.2-klein-9B` | 0.1283 / 0.8611 / 4.50 | 0.5905 / 0.4760 / 1.25 | 0.5102 / 0.4492 / 1.00 | **0.0004 / 0.9985 / 5.00** |
| `Fibo-2.0-edit-turbo` | 0.3679 / 0.6141 / 3.75 | 0.7216 / 0.4411 / 2.00 | 0.7586 / 0.4121 / 1.75 | **0.0005 / 0.9976 / 5.00** |
| `flux-3-image-klein` | 0.4618 / 0.5478 / 2.00 | 1.0814 / 0.4297 / 2.50 | 0.9982 / 0.3776 / 1.00 | **0.1082 / 0.8962 / 5.00** |
| `FLUX.1-Kontext-dev` | 0.3513 / 0.8352 / 3.00 | 0.8074 / 0.4750 / 1.00 | 0.6456 / 0.3667 / 1.25 | **0.3415 / 0.8676 / 5.00** |
| `Qwen-Image-Edit-2511` | 0.5483 / 0.5914 / 4.00 | 0.6081 / 0.6134 / 3.00 | 0.6099 / 0.5699 / 2.50 | **0.4079 / 0.8047 / 4.50** |
| `Qwen-Image-2.1-Turbo` | 0.3914 / 0.4624 / 3.00 | 0.7654 / 0.4830 / 1.75 | 0.7802 / 0.4188 / 1.75 | **0.0956 / 0.8854 / 4.75** |
| `JoyAI-Image-Edit` | 0.3062 / 0.6051 / 3.00 | 0.6811 / 0.2975 / 2.25 | 0.6213 / 0.3387 / 2.25 | **0.0003 / 0.9956 / 5.00** |
| `SenseNova-U1.5-8B-MoT` | 0.2249 / 0.5717 / 3.00 | 0.8121 / 0.2774 / 1.50 | 0.8318 / 0.2685 / 2.00 | **0.0235 / 0.9804 / 5.00** |
| `SenseNova-U1.6-8B-MoT` | 0.4547 / 0.3563 / 1.75 | 0.7552 / 0.4440 / 1.75 | 0.7736 / 0.4476 / 1.75 | **0.0634 / 0.9618 / 5.00** |
| `GLM-Image` | 0.5687 / 0.6672 / 3.25 | 0.8916 / 0.3870 / 1.75 | 0.8950 / 0.4682 / 2.75 | **0.0024 / 0.9969 / 5.00** |

---

## Training DSF LoRAs

DSF requires only source images and sequential instructions (plus compound prompts, with no paired edit targets). See [`examples/example_chain.json`](examples/example_chain.json) for the training JSON format.

```bash
# FLUX.2-klein-4B (<1.5 GPU-h on 1 GPU)
python scripts/train_flux2.py \
  --model-scale 4b \
  --train-json path/to/train_chains.json \
  --out-dir checkpoints/forceedit_klein4b \
  --width 512 --height 672 --total-iters 380 --lora-rank 16 \
  --p-pixel-rt 0.50 --identity-weight 0.25

# FLUX.2-klein-9B (enable --grad-ckpt for lower VRAM)
python scripts/train_flux2.py \
  --model-scale 9b \
  --train-json path/to/train_chains.json \
  --out-dir checkpoints/forceedit_klein9b \
  --width 512 --height 512 --total-iters 380 --lora-rank 16 \
  --p-pixel-rt 0.50 --identity-weight 0.25 --grad-ckpt

# Dual-encoder Qwen-Image-Edit-2511
python scripts/train_qwen2511.py --train-json path/to/train_chains.json --out-dir checkpoints/forceedit_qwen2511

# VAE-free SenseNova-U1.5-8B-MoT
python scripts/train_sensenova.py --train-json path/to/train_chains.json --out-dir checkpoints/forceedit_sensenova_u15
```

---

## Repository Structure

```text
ForceEdit/
├── docs/                         # Logo, animated GIFs, and publication figures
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
│   ├── solvers.py                # Rectified-flow ODE solvers (Euler, AB2) & curvature early stopping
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

Run the unit test suite:

```bash
PYTHONPATH=. python tests/test_core.py
```

---

## Citation

If you find ForceEdit useful in your research, code, or applications, please cite our paper:

```bibtex
@misc{lee2026forceedit,
  title   = {ForceEdit: Scaling Multi-Turn Image Editing to 1,000 Turns},
  author  = {Lee, Chia-Ming and Chang, Ming-Ching and Li, Xin and Liu, Yu-Lun and Hsu, Chih-Chung},
  year    = {2026},
  url     = {https://github.com/ming053l/ForceEdit}
}
```

## License

This repository is released under the [Apache-2.0 License](LICENSE). **If you use our code, method, or pretrained weights in your research or derivative works, please cite our paper above.** Base editing backbones (`FLUX.2-klein`, `Qwen-Image-Edit-2511`, `SenseNova-U1.5`) remain subject to their respective model licenses.
