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
  <a href="https://arxiv.org/abs/2612.16323"><img src="https://img.shields.io/badge/arXiv-2612.16323-B31B1B" alt="arXiv 2612.16323"></a>
  <a href="https://huggingface.co/papers/2612.16323"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20HF-Paper-FFD21E" alt="Hugging Face Paper"></a>
  <a href="https://ming053l.github.io/ForceEdit/"><img src="https://img.shields.io/badge/Project-Page-1D5B9E" alt="Project Page"></a>
  <a href="https://huggingface.co/spaces/ming0531/ForceEdit"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Live_Demo-Space-FF9D00" alt="Live Demo Space"></a>
  <a href="https://huggingface.co/collections/ming0531/forceedit-6b1a75d1be8386b11617dc6f"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20HF-Collection-FFD21E" alt="Hugging Face Collection"></a>
  <a href="https://ming053l.github.io/ForceEdit/#leaderboard"><img src="https://img.shields.io/badge/Live-Leaderboard-C6011F" alt="Interactive Leaderboard"></a>
  <a href="https://github.com/ming053l/ForceEdit"><img src="https://img.shields.io/badge/Code-GitHub-24292e" alt="GitHub Code"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue" alt="Apache-2.0 License"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776ab" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-2.4%2B-ee4c2c" alt="PyTorch 2.4+">
</p>

<p align="center">
  <img src="docs/witch_1000t_8method.webp" width="920" alt="1,000 consecutive active edits (8-method comparison on FLUX.2-klein-9B): Vanilla, Emu Edit, VAE-LFA, FreqEdit, SpotEdit, Revelio, PAB only, and ForceEdit (Ours)">
</p>
<p align="center">
  <sub><b>1,000 consecutive active edits (0 keep turns, 768×768 pixel-space re-encoding on FLUX.2-klein-9B, 8-Method Comparison):</b> Vanilla, Emu Edit, VAE-LFA, FreqEdit, and sparse-token editors (<b>SpotEdit</b> &amp; <b>Revelio</b>) burn out, shift into neon artifacts, or lose room geometry under pixel re-encoding; training-free <b>PAB only</b> stabilizes structure with mild tone shift, while full <b>ForceEdit (Ours)</b> preserves room paneling, wooden floorboards, hat geometry, and crisp linework through Turn 1,000 at <b>O(1)</b> memory. Explore interactive demos on the <a href="https://ming053l.github.io/ForceEdit/">project page</a>.</sub>
</p>

Few-step rectified-flow editors break down when one image is edited over many turns: chaining edits through pixel-space re-encoding compounds reconstruction error and guidance bias until scenes collapse, whereas conditioning every turn on the source keeps the background only by reverting deletions and blocking global edits. **ForceEdit** separates these failures into **operator-level error accumulation** and a **state-level transport conflict**, addressing each independently via **Debiased Self-Forcing (DSF)** (a mergeable rank-16 LoRA trained via on-policy re-encoded rollouts in <1.5 GPU-hours from source images and prompts) and **Progressive Anchor Blending (PAB)** (one constant-memory evolving anchor with zero extra transformer tokens)—scaling 11 open-weight editors across four architecture families to **1,000 turns**, composing orthogonally with sparse acceleration (`Revelio`, `4.44×` DiT speed-up), and transferring zero-shot to 3D video editing (`Wan2.2-5B`, `LTX-2.5 22B`).

| Capability | What ForceEdit Does |
|---|---|
| 🎯 **Eliminates teacher color bias** | Subtracts uniform CFG darkening/cooling strictly over unedited tokens (median or adaptive 1D Otsu) with no paired edit targets |
| 🔁 **Pixel-space re-encoding resilience** | Trains directly on decoded, 8-bit quantized, re-encoded rollouts (PNG & lossy JPEG-90 robust) |
| ⚓ **Progressive Anchor Blending (PAB)** | Blends an evolving anchor *before* denoising (`Eq. 5`), guides unedited ODE paths via **Blended-Flow Anchoring** (`Eq. 6`, `β=0.50`), and commits edits via a **dual-reference guarded mask** (`Eq. 7`) at $O(1)$ token cost |
| 🔄 **Automatic global reset** | Detects scene-wide relighting, style transfers, and background replacements and resets the anchor cleanly |
| ⚡ **4–8 steps, O(1) cost + 4.4× sparse** | Runs at **4–8 steps** with zero extra VRAM (`0.78–1.30 s/turn`), composes with **Revelio** for **`502 ms/turn`** (`0.56×` at 512px) / **`4.44×` DiT speed-up** at 1024px, and outpaces 30–50-step rollout/video baselines by **5.4–22×** |
| 🧩 **11 editors + zero-shot 3D video** | Verified across **11 open-weight image editors** (4 architecture families: latent, dual-encoder, VAE-free, hybrid AR+DiT) and zero-shot **3D video editing** (`Wan2.2-5B`, `LTX-2.5 22B`) |

### News

- **2026-12** Added **Blended-Flow ODE anchoring** (`Eq. 6`) & 2D **dual-reference guarded mask** (`Eq. 7`) to `ForceEditSession`, and fixed several minor CLI and `diffusers` compatibility bugs.
- **2026-12** Community **ComfyUI nodes** ([`drphero/ComfyUI-ForceEdit`](https://github.com/drphero/ComfyUI-ForceEdit), installable via ComfyUI-Manager) and **ComfyUI-format LoRAs** ([`theunlikely/ForceEdit-ComfyUI`](https://huggingface.co/theunlikely/ForceEdit-ComfyUI)) for 10 backbones are now available—thank you [@theunlikely](https://huggingface.co/theunlikely)!
- **2026-12** Paper is live on **[arXiv (`2612.16323`)](https://arxiv.org/abs/2612.16323)**! Launched our **[Live ZeroGPU Demo Space](https://huggingface.co/spaces/ming0531/ForceEdit)** and full **[16-item Hugging Face Collection](https://huggingface.co/collections/ming0531/forceedit-6b1a75d1be8386b11617dc6f)** (Paper, Live Space, unified 11-backbone Model Zoo, 11 standalone per-backbone repos, `ForceEdit-Video-3D-PAB`, and `MagicBrush-80` Dataset Viewer).
- **2026-12** Added **full 3-way Revelio compatibility** (`ForceEditRevelioSession` for `FLUX.2-klein-9B`, `ForceEditRevelioKontextSession` for `FLUX.1-Kontext-dev`, and zero-shot `ForceEditRevelioVideoSession` / `Progressive3DAnchor` for `LTX-2.5 22B` EditAnything v2) plus first-class **`--passing pixel | latent`** mode (`ForceEdit*`).
- **2026-12** Released the `forceedit` Python package, multi-backbone DSF training scripts, training-free PAB plug-in, and interactive [Project Page](https://ming053l.github.io/ForceEdit/).

### Release Checklist

- ✅ Core `forceedit` package (DSF debiasing, Lab & zero-decode latent PAB, dual-encoder anchor sync, drop-in `ForceEditSession` with `passing="pixel" | "latent"`)
- ✅ **Zero-shot 3D Video PAB** (`forceedit/video_pab.py`: `Progressive3DAnchor`, `compute_3d_lab_dual_mask`, `ForceEditRevelioVideoSession` for `Wan2.2-5B` & `LTX-2.5 22B`)
- ✅ **Full 3-way Revelio-compatible sparse acceleration** (`Klein-9B` up to `4.44×` DiT, `Kontext-dev`, and `LTX-2.5` Video `1.78×–1.83×` DiT with clean progressive anchoring)
- ✅ Core-backbone on-policy DSF LoRA trainers (`scripts/train_flux2.py`, `scripts/train_qwen2511.py`, `scripts/train_sensenova.py`) + pretrained LoRA weights for all 11 open-weight editors
- ✅ Training-free baselines (`Emu Edit`, `VAE-LFA`, `FreqEdit`) and unit test suite (`tests/test_core.py`)
- ✅ Complete [Hugging Face Collection](https://huggingface.co/collections/ming0531/forceedit-6b1a75d1be8386b11617dc6f): [Live ZeroGPU Space](https://huggingface.co/spaces/ming0531/ForceEdit), all **11 open-weight LoRAs** ([`ming0531/ForceEdit`](https://huggingface.co/ming0531/ForceEdit)), standalone core & video repos, and [`MagicBrush-80`](https://huggingface.co/datasets/ming0531/ForceEdit-MagicBrush-80) dataset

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

# Optional: download & fuse a pretrained DSF LoRA from Hugging Face (`ming0531/ForceEdit`) at zero extra latency.
# Omit this line to run in pure training-free PAB-only mode.
# load_forceedit_lora(pipe, "ming0531/ForceEdit", subfolder="flux2_klein_4b", scale=0.75, fuse=True)

source = Image.open("source.png").convert("RGB")
session = ForceEditSession(
    pipe=pipe,
    source_pil=source,
    width=512,
    height=512,
    pab_config=PABConfig(
        lambda_anchor=0.90,
        beta_flow=0.50,        # Eq. (6) Blended-Flow ODE anchoring (set 0.0 for pre-DiT blend only)
        dual_ref_mask=True,    # Eq. (7) dual-reference guarded mask min(d_prev, d_anchor)
        detector="lab",        # or "latent" for zero-decode latent mask detection
        passing="pixel",       # "pixel" (default pixel re-encoding) or "latent" (closed latent-only)
    ),
)

frames = session.run_chain([
    "Add a red umbrella leaning against the wooden bench.",
    "Keep the image as is.",
    "Remove the coffee cup from the table.",
    "Change the lighting to warm golden sunset.",  # triggers global reset automatically
])
```

### 2. Command-Line Inference (`pixel`, `latent`, and `--revelio`)

```bash
# 1) Training-free PAB-only mode (pixel re-encoding, default)
python scripts/infer.py \
  --image path/to/source.png \
  --backbone 4b \
  --mode pab_only \
  --passing pixel \
  --prompts \
    "Add a small potted fern on the wooden table." \
    "Keep the image as is." \
    "Change the sofa pillow to terracotta linen." \
  --out-dir outputs/demo_pab

# 2) Full ForceEdit directly from Hugging Face Hub (FLUX.2-klein-9B, pixel re-encoding)
python scripts/infer.py \
  --image path/to/source.png \
  --backbone 9b \
  --mode forceedit \
  --lora-path ming0531/ForceEdit \
  --lora-subfolder flux2_klein_9b \
  --passing pixel \
  --chain-json examples/example_chain.json \
  --out-dir outputs/demo_forceedit_pixel

# 3) Closed Latent-Only Passing (ForceEdit*, zero inter-turn VAE loss; add --lazy-decode for max speed)
python scripts/infer.py \
  --image path/to/source.png \
  --backbone 9b \
  --mode forceedit \
  --lora-path ming0531/ForceEdit \
  --lora-subfolder flux2_klein_9b \
  --passing latent \
  --detector latent \
  --chain-json examples/example_chain.json \
  --out-dir outputs/demo_forceedit_latent

# 4) Revelio-Compatible Sparse Acceleration (ForceEdit + Revelio, up to 4.44x DiT speed-up)
python scripts/infer.py \
  --image path/to/source.png \
  --backbone 9b \
  --mode forceedit \
  --lora-path ming0531/ForceEdit \
  --lora-subfolder flux2_klein_9b \
  --revelio \
  --passing pixel \
  --chain-json examples/example_chain.json \
  --out-dir outputs/demo_forceedit_revelio
```

### 3. ComfyUI Support (Community)

Prefer ComfyUI over `diffusers`? A community port by [@theunlikely](https://huggingface.co/theunlikely) provides native ComfyUI nodes (Multi-Turn Sampler + single-turn PAB Init/Blend/Commit) and ComfyUI-format LoRAs across 10 backbones (`FLUX.2-klein-4B/9B`, `flux-3-image-klein`, `FLUX.1-Kontext-dev`, `Fibo-2.0-edit-turbo`, `Qwen-Image-Edit-2511`, `Qwen-Image-2.1-Turbo`, `JoyAI-Image-Edit`, `SenseNova-U1.5/U1.6-8B`):

- **Custom Nodes (ComfyUI-Manager):** [`drphero/ComfyUI-ForceEdit`](https://github.com/drphero/ComfyUI-ForceEdit) (`comfy node install comfyui-forceedit` or search `"ForceEdit"` in ComfyUI-Manager)
- **ComfyUI-Format DSF LoRAs:** [`theunlikely/ForceEdit-ComfyUI`](https://huggingface.co/theunlikely/ForceEdit-ComfyUI) *(community-converted weights; see repo README for licensing and attribution)*

---

## Choosing Between Pixel Re-Encoding (`pixel`) and Latent-Only (`latent`)

ForceEdit supports **both** inter-turn passing regimes via `PABConfig(passing="pixel" | "latent")` (or CLI `--passing pixel` / `--passing latent` / `--latent-only`):

| Criterion | `passing="pixel"` (Pixel Re-Encoding, **Default**) | `passing="latent"` (Closed Latent-Only, `ForceEdit*`) |
|---|---|---|
| **Inter-turn boundary** | `decode -> 8-bit PNG/RGB -> VAE encode` every turn | Stays inside VAE latent space (encode $I_0$ once; zero inter-turn VAE re-encoding) |
| **Keep-turn background fidelity** | **41.8 dB PSNR / 0.0029 LPIPS** (LME-15, Klein-9B) | **59.9 dB PSNR / 0.0000 LPIPS** (lossless untouched tokens) |
| **Add & Preserve (100×10)** | 32.04 dB PSNR · 0.929 SSIM · 0.016 LPIPS · 9.8% COA | **32.37 dB PSNR · 0.931 SSIM · 0.014 LPIPS · 10.2% COA** |
| **Compatible architectures** | **All 4 families** (Latent DiT, Dual-Encoder, VAE-Free, Hybrid AR+DiT) | **Latent DiTs only** (`FLUX.2-klein-4B/9B`, `Fibo-2.0`, `FLUX.1-Kontext`) |
| **Stateless APIs / UIs / external tools** | ✅ Full support (users can inspect, save PNG/JPEG, crop, inpaint, or switch models mid-chain) | ❌ Requires keeping the latent tensor live in memory on the same backbone & VAE |
| **Speed** | Standard (`901 ms/turn` dense; `502 ms/turn` with `--revelio`) | **1.15–1.3× faster** dense (with `--detector latent --lazy-decode`), or **up to 4.4× DiT** with `--revelio` |

**When to choose `passing="pixel"` (recommended default):**
- **Interactive apps, web UIs, and stateless REST APIs**, where each turn receives a user-visible PNG/JPEG and returns a saved image without server-side latent session state.
- **Human-in-the-loop or multi-tool pipelines**, where a user may crop, composite, paint masks, apply external filters, or switch between different editing models between turns.
- **VAE-free or dual-encoder editors** (`SenseNova-U1.5/1.6`, `Qwen-Image-Edit`, `JoyAI`, `GLM-Image`), whose conditioning streams inherently consume pixel RGB inputs.
- **Ultra-long mixed local + global chains (100–1,000+ turns)**, where CIE Lab dual-reference gating and codec-hardened DSF guarantee clean global resets and zero silent latent drift.

**When to choose `passing="latent"` (`--latent-only`):**
- **Automated, agentic, or batch single-backbone chains** on a latent DiT (`FLUX.2-klein-4B/9B`), where all turns execute inside one persistent GPU process and intermediate PNG/JPEG export is not required.
- **Zero-codec-loss background preservation** on fine text, architectural lines, or product details where even a single VAE decode/encode cycle is undesirable (`~60 dB` keep PSNR, `0.0000` keep LPIPS).
- **Lowest per-turn latency** when combined with `--detector latent --lazy-decode` (skips intermediate VAE encode & decode completely) and/or `--revelio`.

> **Important caveat for `passing="latent"`:** Bypassing VAE re-encoding removes background codec noise, **not** operator-level color bias inside edited tokens. Over 1,000 consecutive active edits that revisit the foreground, uncalibrated latent-only editors (including closed latent `Revelio*`) still drift into orange burnout and purple skin — keep ForceEdit's **DSF LoRA** enabled in `latent` mode for long active chains.

---

## Revelio-Compatible Sparse Acceleration (Image & 3D Video)

Sparse-token routing (e.g. [Revelio](https://github.com/chih-hao-lin/revelio)) skips DiT compute on untouched tokens, while **ForceEdit** removes operator bias (DSF) and keeps the untouched copy source clean across pixel re-encoding (PAB / 3D-PAB). ForceEdit is **1-to-1 compatible with all three official Revelio models**—fusing our DSF LoRA linearly into base weights before attaching Revelio's predictor/executor LoRAs (or plugging in training-free 3D-PAB on video), with **zero extra training** and **zero third-party weight redistribution**:

| Modality | Official Revelio Repo | ForceEdit Companion Repo | Python Session Class | Inter-Turn Passing | Key Speed-up & Stabilization |
|---|---|---|---|---|---|
| **Image (4-step)** | [`chih-hao-lin/revelio-klein-9b`](https://huggingface.co/chih-hao-lin/revelio-klein-9b) | [`ming0531/ForceEdit-FLUX2-klein-9B`](https://huggingface.co/ming0531/ForceEdit-FLUX2-klein-9B) | `ForceEditRevelioSession` | `pixel` / `latent` | **4.44× DiT** (`482 ms` @ 1024px; `502 ms` @ 512px) · **+12.73 dB** A&P PSNR |
| **Image (28-step)** | [`chih-hao-lin/revelio-kontext-dev`](https://huggingface.co/chih-hao-lin/revelio-kontext-dev) | [`ming0531/ForceEdit-FLUX1-Kontext-dev`](https://huggingface.co/ming0531/ForceEdit-FLUX1-Kontext-dev) | `ForceEditRevelioKontextSession` | `pixel` / `latent` | Fused DSF LoRA + PAB clean copy source (`T200 CLIP-I 0.397 → 0.868`) |
| **Video (73f, 8-step)** | [`chih-hao-lin/revelio-ltx2-editanything`](https://huggingface.co/chih-hao-lin/revelio-ltx2-editanything) | [`ming0531/ForceEdit-Video-3D-PAB`](https://huggingface.co/ming0531/ForceEdit-Video-3D-PAB) | `ForceEditRevelioVideoSession` | `pixel` / `latent` | **1.78×–1.83× DiT** (`4.08 s`) · **+19.23 dB** T100 PSNR · **-92.5%** flicker (**0 extra weights**) |

### Image: `FLUX.2-klein-9B` (`ForceEdit + Revelio`, 1024px)

| Method (`FLUX.2-klein-9B`, 4 Steps, Pixel Re-Encoding) | 1024px DiT (Speed-up) | Active Tokens | VRAM | A&P PSNR@10 ↑ | A&P LPIPS@10 ↓ | COA@10 ↑ | Witch-1000 Wall ΔE ↓ | Witch-1000 T1k LPIPS ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense ForceEdit (Ref.) | 2,139 ms (1.00×) | 100.0% | **34.2 GiB** | 32.21 | 0.0156 | **9.33%** | 20.11 | **0.576** |
| Zero-Shot Sparse-PAB (`s1`, training-free) | 962 ms (2.22×) | 5.1% | 35.0 GiB | 32.67 | 0.0144 | 8.67% | — | — |
| Official Revelio (`chih-hao-lin/revelio-klein-9b`) | 496 ms (4.31×) | 2.3% | 35.3 GiB | 20.17 | 0.3084 | **9.33%** | 37.07 | 0.735 |
| Revelio + PAB (training-free) | 484 ms (4.42×) | **1.5%** | 35.3 GiB | **32.90** | **0.0140** | **9.33%** | **14.47** | 0.605 |
| **ForceEdit + Revelio (Ours)** | **482 ms (4.44×)** | **1.5%** | 35.3 GiB | **32.90** | **0.0140** | **9.33%** | 14.91 | 0.598 |

### Video: Zero-Shot 3D-PAB + Revelio Video (`LTX-2.5 22B` EditAnything v2, 73f × 704×384)

| Method (`LTX-2.5 22B`, Pixel Re-Encoding, `painter` 0 Keep Turns) | DiT Time (Speed-up) | Active Tokens | Peak VRAM | T10 PSNR ↑ / LPIPS ↓ | T100 PSNR ↑ / LPIPS ↓ | T100 Flicker ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Dense EditAnything v2 (Vanilla) | 7.46 s (1.00×) | 100.0% | 24.4 GiB | 18.67 / 0.1489 | 6.86 / 0.4535 | 46.84 |
| Dense EditAnything v2 + **3D-PAB (Ours)** | 7.47 s (1.00×) | 100.0% | **24.5 GiB** | **30.65 / 0.0086** | 25.19 / 0.0253 | 2.66 |
| Official Revelio Video (`revelio-ltx2-editanything`) | 4.28 s (1.74×) | 42.7% | 25.5 GiB | 19.83 / 0.1297 | 8.40 / 0.3572 | 31.71 |
| **Revelio Video + 3D-PAB (Ours, Training-Free)** | **4.08 s (1.83×)** | **41.5%** | 25.5 GiB | 29.59 / 0.0110 | **27.63 / 0.0140** | **2.39** |

```python
from PIL import Image
from forceedit import (
    ForceEditRevelioSession,
    ForceEditRevelioKontextSession,
    ForceEditRevelioVideoSession,
    PABConfig,
)

# 1) Image: FLUX.2-klein-9B (4 steps, up to 4.44x DiT speed-up)
session = ForceEditRevelioSession.from_pretrained(
    source_pil=Image.open("source.png").convert("RGB"),
    forceedit_lora="ming0531/ForceEdit-FLUX2-klein-9B",
    revelio_weights="chih-hao-lin/revelio-klein-9b",
    pab_config=PABConfig(lambda_anchor=0.90, passing="pixel"),  # or passing="latent"
)
frames = session.run_chain(["Add a red umbrella.", "Keep the image as is.", "Remove the coffee cup."])

# 2) Image: FLUX.1-Kontext-dev (28 steps)
ksess = ForceEditRevelioKontextSession.from_pretrained(
    source_pil=Image.open("source.png").convert("RGB"),
    forceedit_lora="ming0531/ForceEdit-FLUX1-Kontext-dev",
    revelio_weights="chih-hao-lin/revelio-kontext-dev",
    pab_config=PABConfig(lambda_anchor=0.90, passing="pixel"),
)
kframes = ksess.run_chain(["Add sunglasses to the portrait.", "Change the jacket to olive green."])

# 3) Video: Zero-shot 3D-PAB on LTX-2.5 22B EditAnything v2 (73 frames, 1.83x DiT, 0 extra weights)
vsess = ForceEditRevelioVideoSession.from_pretrained(
    source_video="input.mp4",
    revelio_weights="chih-hao-lin/revelio-ltx2-editanything",
    pab_config=PABConfig(lambda_anchor=0.90, passing="pixel"),  # or passing="latent"
)
clips = vsess.run_chain([
    "Change the easel painting to a starry night sky.",
    "Change the painter's apron to cobalt blue.",
])
vsess.save_current("edited_t2.mp4")
```

---

## How It Works

<p align="center"><img src="docs/architecture.png" width="900" alt="ForceEdit architecture: (a) Debiased Self-Forcing training and (b) Progressive Anchor Blending inference"></p>

Multi-turn collapse is not a single failure, but two distinct effects at different levels of the autoregressive loop—**operator-level error accumulation** and a **state-level transport conflict**. ForceEdit resolves each at its own level cleanly and independently:

### 1. Operator Level (Training): Debiased Self-Forcing (DSF)
*Code: [`forceedit/debias.py`](forceedit/debias.py), [`scripts/train_flux2.py`](scripts/train_flux2.py), [`scripts/train_qwen2511.py`](scripts/train_qwen2511.py), [`scripts/train_sensenova.py`](scripts/train_sensenova.py)*

Chaining edits across pixel-space re-encoding exposes a subtle distillation trap: an origin-conditioned guided teacher injects uniform CFG darkening and color shift that compounds linearly across turns.
- **On-policy pixel rollouts:** Unrolls multi-turn pixel-re-encoded chains from clean $z_0$ so the student learns to absorb real codec and quantization residuals.
- **Unedited-token bias subtraction:** Estimates and subtracts the uniform teacher offset strictly over untouched background tokens (median or adaptive 1D Otsu) before distilling—with **no paired edit targets**.
- **Mergeable lightweight adaptation:** Trains a compact rank-16 LoRA in **<1.5 GPU-hours** and folds it directly into base weights at **zero runtime latency**.

### 2. State Level (Inference): Progressive Anchor Blending (PAB)
*Code: [`forceedit/pab.py`](forceedit/pab.py), [`forceedit/session.py`](forceedit/session.py), [`forceedit/revelio_compat.py`](forceedit/revelio_compat.py)*

Static source conditioning halts background drift only by fighting every edit—resurrecting deletions and stalling global changes. PAB replaces growing frame histories with a single evolving anchor at **$O(1)$ memory**:
- **Pre-denoiser & ODE steering:** Blends the progressive anchor into the single conditioning state ($\lambda_{\text{anchor}} = 0.90$, **zero extra transformer tokens**) and gently guides untouched regions along the anchor's rectified-flow trajectory.
- **Guarded local commit & global reset:** Dual-reference gating (`min(d_prev, d_anchor)`) and connected-component filtering commit verified local edits while rejecting keep-turn noise, and a global reset gate refreshes the anchor cleanly on relighting or style shifts.
- **Universal & composable:** Supports both `pixel` re-encoding and `latent`-only passing, pairs orthogonally with sparse-token routers (**Revelio**, `4.44×` DiT speed-up), and lifts zero-shot to 3D video latents (`Wan2.2-5B`, `LTX-2.5 22B`).

> **Why both levels are required:** *DSF only* cancels directional color bias, yet zero-mean codec residuals still random-walk over long chains; *PAB only* bounds spatial variance, yet an uncalibrated operator slowly bakes tint into the anchor. Combining both holds a flat fidelity plateau across **1,000 turns**.

<details>
<summary><b>Paper Abstract</b></summary>

> Few-step rectified-flow editors break down when one image is edited over many turns. Chaining edits through pixel-space re-encoding compounds reconstruction error and guidance bias until the scene collapses, whereas conditioning every turn on the source keeps the background only by reverting deletions and blocking global edits. We trace these failures to two separate causes, *operator-level error accumulation* and a *state-level transport conflict*, and introduce **ForceEdit**, which addresses each with its own module. **Debiased Self-Forcing (DSF)** fine-tunes a small LoRA via on-policy re-encoded rollouts and removes the teacher's uniform color bias on unedited tokens, training from source images and prompts in under 1.5 GPU-hours. **Progressive Anchor Blending (PAB)** keeps a single constant-memory anchor that pulls unedited regions back during denoising, absorbs verified local edits, and resets on global edits. Across 11 open-weight editors from four architecture families, ForceEdit outperforms filtering, rollout-tuning, KV-cache, and sparse-token baselines at nearly unchanged cost. It keeps edits and backgrounds stable for **1,000 turns**, combines with sparse-token acceleration, and transfers without retraining to multi-turn video editing on Wan2.2-5B and LTX-2.5 22B for 100 turns.

</details>

<p align="center"><img src="docs/toy_dynamics.png" width="900" alt="Autoregressive drift diagnosis: Vanilla over-saturation vs Source conditioning resurrection vs ForceEdit"></p>

---

## Quantitative Highlights

Zero-shot evaluation across our four core backbones (`512×512`, pixel-space re-encoding) on **LME-Local-15** (15 turns, 10 categories) and **10-Turn Add & Preserve** (100 images × 10 cumulative edits):

| Backbone | Method | Steps | LME PSNR ↑ | LME LPIPS ↓ | LME ΔE ↓ | T15 DINO ↓ | DRS ↑ | Per-Turn Latency |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **FLUX.2-klein-4B** | Vanilla | 4 | 28.01 | 0.0330 | 5.45 | 0.3805 | 3.93 | 689 ms (100t) |
| | PAB only (training-free) | 4 | 32.53 | 0.0143 | 3.42 | 0.3014 | **4.47** | 701 ms (100t) |
| | **ForceEdit (Ours)** | **4** | **41.31** | **0.0038** | **1.23** | **0.2805** | **4.47** | **782 ms (1.13×)** |
| **FLUX.2-klein-9B** | Vanilla | 4 | 29.07 | 0.0279 | 4.51 | 0.3906 | 4.11 | — |
| | SpotEdit (Pixel) | 4 | 34.65 | 0.0148 | 2.57 | 0.3754 | 4.20 | — |
| | Revelio (Pixel) | 4 | 35.17 | 0.0147 | 2.47 | 0.3791 | 4.28 | — |
| | MT-OPSD (30-step LoRA) | 30 | 30.54 | 0.0349 | 4.00 | 0.4182 | 3.65 | 14.30 s (15.9×, 30t) |
| | TailSteer (50-step full) | 50 | 32.83 | 0.0190 | 2.75 | 0.3758 | 4.35 | 19.68 s (21.8×, 30t) |
| | **ForceEdit (Ours, Pixel)** | **4** | **41.76** | **0.0029** | **1.19** | **0.3143** | **4.47** | **0.90 s (1.0×, 100t)** |
| | **ForceEdit + Revelio (Ours)** | **4** | — | — | — | — | — | **0.50 s (0.56×)** |
| | **ForceEdit\* (Ours, Latent\*)** | **4** | **59.94** | **0.0000** | **0.02** | **0.3217** | **4.50** | — |
| **Qwen-Image-Edit-2511** | Vanilla | 4 | 23.57 | 0.1835 | 7.70 | 0.4227 | 4.31 | — |
| | MT-OPSD (30-step LoRA) | 30 | 27.75 | 0.0598 | 4.85 | 0.4428 | 4.35 | 17.77 s (13.7×, 30t) |
| | **ForceEdit (Ours)** | **4** | **32.87** | **0.0546** | **3.32** | **0.3711** | **4.44** | **1.30 s (1.0×, 100t)** |
| **SenseNova-U1.5-8B** | Vanilla | 8 | 29.47 | 0.0496 | 3.73 | 0.4695 | 4.14 | — |
| | TailSteer (50-step full) | 50 | 27.06 | 0.0910 | 5.24 | 0.6134 | 2.97 | 5.91 s (5.4×, 100t) |
| | MT Forcing (8-step full, FIFO8 KV) | 8 | 25.39 | 0.0824 | 4.55 | **0.2956** | 4.34 | 1.33 s (1.2×, 100t) |
| | **ForceEdit (Ours)** | **8** | **43.82** | **0.0051** | **0.88** | 0.3206 | **4.40** | **1.09 s (1.0×, 100t)** |
| **VINCIE-3B** (video) | Video-prior (10M videos) | 50 | 28.02 | 0.0711 | 4.94 | 0.5022 | 2.56 | 26.40 s (>18×, 30t; 49.1 s @ T30) |

On **10-Turn Add & Preserve** (100 images × 10 cumulative pixel-re-encoded edits), ForceEdit holds a flat #1 plateau on both `FLUX.2-klein-9B` (**+15.9 dB** over vanilla: `16.13 → 32.04 dB`, **3.83 DRS**, **10.00 CC**, `3.58 ΔE` at `9.80% COA@10`) and `SenseNova-U1.5-8B-MoT` (**+13.0 dB** over vanilla and **+3.02 dB** over MT Forcing: `29.15 dB` PSNR, **4.170 DRS**, `9.35 CC`, `0.877` SSIM at `78.00% COA@10` vs. MT Forcing's `10.10%`). On **ActiveEdit-1000** (1,000 consecutive active edits on `SenseNova-U1.5-8B-MoT`), ForceEdit sustains `17.57 dB` PSNR (`23.21 dB` at Turn 500), `0.809` SSIM, `100.0%` edit adherence, and `4.13` DRS at Turn 1,000 (training-free `PAB only`: `19.57 dB` PSNR, `0.830` SSIM), while vanilla (`0.173` SSIM), MT Forcing (`0.253`), and Emu Edit (`0.520`) collapse. Lifting PAB zero-shot to 3D video latents (`Wan2.2-5B` and `LTX-2.5 22B` / EditAnything v2) likewise eliminates spatial collapse and flicker through 100 consecutive active video edits at constant VRAM, and composes orthogonally with Revelio Video (`1.78×–1.83×` DiT speed-up).

<p align="center"><img src="docs/activeedit_1000.png" width="900" alt="ActiveEdit-1000: 1,000 consecutive active edits"></p>

---

### Architecture-Agnostic Model Zoo (11 Backbones Across 4 Architecture Families, 7-Method Comparison & 200-Turn Stress Verified)

Full side-by-side 7-method comparisons (`Vanilla`, training-free baselines `Emu Edit` / `VAE-LFA` / `FreqEdit`, ablations `DSF only` / `PAB only`, and `ForceEdit`), exclusive-GPU timings, and 200-turn 7-row visual strips across all 11 open-weight editors spanning **Latent DiT/MMDiT**, **Dual-Encoder DiT**, **VAE-Free Unified MoT**, and **Hybrid AR + DiT** are live on the [ForceEdit Interactive Model Zoo Benchmark](https://ming053l.github.io/ForceEdit/#leaderboard) and [Hugging Face Hub (`ming0531/ForceEdit`)](https://huggingface.co/ming0531/ForceEdit). Because pixel-wise PSNR over-penalizes harmless 1–2 px sub-pixel framing shifts over 200 turns, we report **LPIPS ↓**, **CLIP-I ↑** (ViT-L/14), **DINOv2 ↓**, and local **Qwen3-VL-8B-Instruct Quality / Preservation (1–5)** alongside PSNR.

| Architecture & Base Model | Steps | LME-15 LPIPS ↓ (Van → FE) | LME-15 PSNR ↑ (Van → FE) | T200 LPIPS ↓ (Van → FE) | T200 CLIP-I ↑ (Van → FE) | T200 DINO ↓ (Van → FE) | VLM Qual/Pres ↑ (FE) | Exclusive Latency (FE) | HF LoRA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Latent DiT / MMDiT** | | | | | | | | | |
| [`FLUX.2-klein-4B`](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) | 4 | 0.0330 → **0.0038** | 28.01 → **41.31** | 0.5124 → **0.0008** | 0.4464 → **0.9958** | 0.9672 → **0.2202** | **5.00 / 5.00** | 529 ms · 15.8 GiB | [`ForceEdit-FLUX2-klein-4B`](https://huggingface.co/ming0531/ForceEdit-FLUX2-klein-4B) |
| [`FLUX.2-klein-9B`](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B) | 4 | 0.0279 → **0.0029** | 29.07 → **41.76** | 0.4958 → **0.0004** | 0.4270 → **0.9985** | 0.9042 → **0.2155** | **5.00 / 5.00** | 935 ms · 32.9 GiB | [`ForceEdit-FLUX2-klein-9B`](https://huggingface.co/ming0531/ForceEdit-FLUX2-klein-9B) |
| [`Fibo-2.0-edit-turbo`](https://huggingface.co/briaai/Fibo-2.0-edit-turbo) | 4 | 0.0332 → **0.0020** | 28.83 → **43.49** | 0.6870 → **0.0005** | 0.4353 → **0.9976** | 0.9209 → **0.2045** | **5.00 / 4.00** | 1299 ms · 24.5 GiB | [`ForceEdit-Fibo-2.0-edit-turbo`](https://huggingface.co/ming0531/ForceEdit-Fibo-2.0-edit-turbo) |
| [`flux-3-image-klein`](https://huggingface.co/black-forest-labs/flux-3-image-klein) | 16 | 0.0496 → **0.0055** | 26.94 → **40.02** | 1.0610 → **0.1082** | 0.3948 → **0.8962** | 1.0041 → **0.1782** | **5.00 / 4.75** | 2353 ms · 19.9 GiB | [`ForceEdit-flux-3-image-klein`](https://huggingface.co/ming0531/ForceEdit-flux-3-image-klein) |
| [`FLUX.1-Kontext-dev`](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev) | 16 | 0.1834 → **0.1570** | 20.69 → **26.91** | 0.6769 → **0.3415** | 0.3974 → **0.8676** | 0.9986 → **0.3382** | **5.00 / 4.00** | 4167 ms · 32.4 GiB | [`ForceEdit-FLUX1-Kontext-dev`](https://huggingface.co/ming0531/ForceEdit-FLUX1-Kontext-dev) |
| **Dual-Encoder DiT** | | | | | | | | | |
| [`Qwen-Image-Edit-2511`](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) | 4 | 0.1835 → **0.0546** | 23.57 → **32.87** | 0.5234 → **0.4079** | 0.5581 → **0.8047** | 0.7124 → **0.2559** | **4.50 / 4.00** | 1366 ms · 55.4 GiB | [`ForceEdit-Qwen-Image-Edit-2511`](https://huggingface.co/ming0531/ForceEdit-Qwen-Image-Edit-2511) |
| [`Qwen-Image-2.1-Turbo`](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo) | 8 | 0.0988 → **0.0186** | 25.27 → **39.17** | 0.7428 → **0.0956** | 0.4428 → **0.8854** | 0.9965 → **0.1875** | **4.75 / 3.75** | 1920 ms · 32.2 GiB | [`ForceEdit-Qwen-Image-2.1-Turbo`](https://huggingface.co/ming0531/ForceEdit-Qwen-Image-2.1-Turbo) |
| [`JoyAI-Image-Edit`](https://huggingface.co/jdopensource/JoyAI-Image-Edit-Diffusers) | 16 | 0.0446 → **0.0016** | 26.04 → **46.62** | 0.7287 → **0.0003** | 0.3257 → **0.9956** | 0.9660 → **0.2164** | **5.00 / 5.00** | 8595 ms · 48.5 GiB | [`ForceEdit-JoyAI-Image-Edit`](https://huggingface.co/ming0531/ForceEdit-JoyAI-Image-Edit) |
| **VAE-Free Unified MoT** | | | | | | | | | |
| [`SenseNova-U1.5-8B-MoT`](https://huggingface.co/sensenova/SenseNova-U1.5-8B-MoT) | 8 | 0.0496 → **0.0051** | 29.47 → **43.82** | 0.8037 → **0.0235** | 0.2435 → **0.9804** | 0.9304 → **0.1793** | **5.00 / 4.00** | 694 ms · 33.1 GiB | [`ForceEdit-SenseNova-U1.5-8B`](https://huggingface.co/ming0531/ForceEdit-SenseNova-U1.5-8B) |
| [`SenseNova-U1.6-8B-MoT`](https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT) | 8 | 0.1118 → **0.0079** | 21.92 → **39.62** | 0.7615 → **0.0634** | 0.4457 → **0.9618** | 0.9555 → **0.1907** | **5.00 / 4.00** | 681 ms · 33.5 GiB | [`ForceEdit-SenseNova-U1.6-8B`](https://huggingface.co/ming0531/ForceEdit-SenseNova-U1.6-8B) |
| **Hybrid AR + DiT** | | | | | | | | | |
| [`GLM-Image`](https://huggingface.co/zai-org/GLM-Image) (9B AR+7B DiT, 1024px) | 16 | 0.2045 → **0.1085** | 21.94 → **34.17** | 0.7024 → **0.0024** | 0.3932 → **0.9969** | 0.9909 → **0.0875** | **5.00 / 5.00** | 55605 ms · 40.0 GiB | [`ForceEdit-GLM-Image`](https://huggingface.co/ming0531/ForceEdit-GLM-Image) |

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

DSF trains on-policy using only source images and sequential instructions (plus compound prompts—no paired edit target images). We provide a ready-to-train **open-domain 80-chain bundle** (`400 turns`, `30 MB`) built from the public [MagicBrush](https://osu-nlp-group.github.io/MagicBrush/) training split as a standalone Hugging Face dataset with Dataset Viewer ([`ming0531/ForceEdit-MagicBrush-80`](https://huggingface.co/datasets/ming0531/ForceEdit-MagicBrush-80), also mirrored under [`ming0531/ForceEdit/training_data`](https://huggingface.co/ming0531/ForceEdit/tree/main/training_data)). You can train DSF LoRAs directly on **MagicBrush-80** (or extend it with your own source images and multi-turn instructions following [`examples/example_chain.json`](examples/example_chain.json)); the remaining 160 internal portrait/garment chains are not released.

```bash
# 0) Download and unpack the open-domain MagicBrush-80 training bundle (30 MB)
python -c "from huggingface_hub import hf_hub_download; print(hf_hub_download('ming0531/ForceEdit', 'training_data/forceedit_train_magicbrush_80.tar.gz'))" \
  | xargs -I{} tar -xzf {} -C data/

# 1) FLUX.2-klein-4B (<1.5 GPU-h on 1 GPU)
python scripts/train_flux2.py \
  --model-scale 4b \
  --train-json data/forceedit_train_magicbrush_80/train_chains.json \
  --out-dir checkpoints/forceedit_klein4b \
  --width 512 --height 512 --total-iters 380 --lora-rank 16 \
  --p-pixel-rt 0.50 --identity-weight 0.25

# 2) FLUX.2-klein-9B (enable --grad-ckpt for lower VRAM)
python scripts/train_flux2.py \
  --model-scale 9b \
  --train-json data/forceedit_train_magicbrush_80/train_chains.json \
  --out-dir checkpoints/forceedit_klein9b \
  --width 512 --height 512 --total-iters 380 --lora-rank 16 \
  --p-pixel-rt 0.50 --identity-weight 0.25 --grad-ckpt

# 3) Dual-encoder Qwen-Image-Edit-2511
python scripts/train_qwen2511.py \
  --train-json data/forceedit_train_magicbrush_80/train_chains.json \
  --out-dir checkpoints/forceedit_qwen2511

# 4) VAE-free SenseNova-U1.5-8B-MoT
python scripts/train_sensenova.py \
  --train-json data/forceedit_train_magicbrush_80/train_chains.json \
  --out-dir checkpoints/forceedit_sensenova_u15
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
│   ├── revelio_compat.py         # Revelio-compatible image acceleration (Klein-9B & Kontext-dev)
│   ├── session.py                # Drop-in ForceEditSession (pixel re-encoding & closed latent-only)
│   ├── solvers.py                # Rectified-flow ODE solvers (Euler, AB2) & curvature early stopping
│   ├── training.py               # Shared DSF training CLI, seeding, keep prompts, logging
│   └── video_pab.py              # Zero-shot 3D-PAB & Revelio Video session (Wan2.2-5B, LTX-2.5 22B)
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
  title         = {ForceEdit: Scaling Multi-Turn Image Editing to 1,000 Turns},
  author        = {Lee, Chia-Ming and Chang, Ming-Ching and Li, Xin and Liu, Yu-Lun and Hsu, Chih-Chung},
  year          = {2026},
  eprint        = {2612.16323},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.16323}
}
```

## License

This repository is released under the [Apache-2.0 License](LICENSE). **If you use our code, method, or pretrained weights in your research or derivative works, please cite our paper above.** Base editing backbones (`FLUX.2-klein`, `Qwen-Image-Edit-2511`, `SenseNova-U1.5`) remain subject to their respective model licenses.
