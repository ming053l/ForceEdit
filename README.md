<p align="center"><img src="docs/logo.svg" width="84" alt="ForceEdit logo"></p>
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
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue" alt="Apache-2.0 License"></a>
</p>

<p align="center">
  <img src="docs/witch_1000t_8method.webp" width="900" alt="1,000 consecutive active edits (8-method comparison on FLUX.2-klein-9B)">
</p>
<p align="center">
  <sub><b>1,000 consecutive active edits (0 keep turns, 768×768 pixel re-encoding, FLUX.2-klein-9B):</b> Unanchored, filtering, and sparse-token baselines burn out or drift, while <b>ForceEdit</b> keeps structure, lighting, and linework intact through Turn 1,000 at <b>O(1)</b> memory. See interactive comparisons on the <a href="https://ming053l.github.io/ForceEdit/">project page</a>.</sub>
</p>

**ForceEdit** decouples multi-turn editing collapse into two independent fixes:
- **Debiased Self-Forcing (DSF, training):** An on-policy rank-16 LoRA (`<1.5 GPU-h`, source images + prompts only) that removes uniform teacher color bias over unedited tokens and absorbs pixel-space re-encoding error—merged into base weights at **zero inference cost**.
- **Progressive Anchor Blending (PAB, training-free inference):** A single **$O(1)$-memory** evolving anchor blended before denoising (`Eq. 5`), steered along unedited ODE paths (`Eq. 6`, `β=0.50`), updated via a dual-reference guarded mask (`Eq. 7`), and reset automatically on global edits (`Eq. 8`).

Verified across **11 open-weight image editors** (4 architecture families), orthogonal **Revelio** sparse acceleration (`4.44×` DiT speed-up), and **zero-shot 3D video editing** (`Wan2.2-5B`, `LTX-2.5 22B`).

### News
- **2026-12 (v1.1)** Added **`PABConfig.tight()`** (`--pab-preset tight`: matched tight mask `dilate=10, feather=9` + exact geodesic landing `β=1.0`, cutting long-horizon boundary widening with zero small-object side effects) and **`PABConfig.fast()`** (`~1.02×` vanilla latency).
- **2026-12** Added **Blended-Flow ODE anchoring** (`Eq. 6`) & 2D **dual-reference guarded mask** (`Eq. 7`) to `ForceEditSession`, and fixed several minor CLI and `diffusers` compatibility bugs.
- **2026-12** Community **ComfyUI nodes** ([`drphero/ComfyUI-ForceEdit`](https://github.com/drphero/ComfyUI-ForceEdit)) and **ComfyUI LoRAs** ([`theunlikely/ForceEdit-ComfyUI`](https://huggingface.co/theunlikely/ForceEdit-ComfyUI)) for 10 backbones are live—thank you [@theunlikely](https://huggingface.co/theunlikely)!
- **2026-12** Released **[arXiv:2612.16323](https://arxiv.org/abs/2612.16323)**, **[Live ZeroGPU Space](https://huggingface.co/spaces/ming0531/ForceEdit)**, **[16-item HF Collection](https://huggingface.co/collections/ming0531/forceedit-6b1a75d1be8386b11617dc6f)** (11 standalone LoRA repos + 3D Video PAB + `MagicBrush-80`), and 3-way **Revelio** compatibility.

---

## Quick Start

```bash
git clone https://github.com/ming053l/ForceEdit.git && cd ForceEdit
pip install -e .
```

### Python API (`diffusers.Flux2KleinPipeline`)

```python
import torch
from PIL import Image
from diffusers import Flux2KleinPipeline
from forceedit import ForceEditSession, PABConfig, load_forceedit_lora

pipe = Flux2KleinPipeline.from_pretrained("black-forest-labs/FLUX.2-klein-9B", torch_dtype=torch.bfloat16).to("cuda")
# Optional: fuse pretrained DSF LoRA (omit for pure training-free PAB-only mode)
load_forceedit_lora(pipe, "ming0531/ForceEdit", subfolder="flux2_klein_9b", scale=0.75, fuse=True)

session = ForceEditSession(
    pipe=pipe,
    source_pil=Image.open("source.png").convert("RGB"),
    width=512, height=512,
    pab_config=PABConfig.tight(passing="pixel"),  # v1.1 recommended (or PABConfig.paper() for exact paper defaults)
)
frames = session.run_chain([
    "Add a red umbrella leaning against the wooden bench.",
    "Keep the image as is.",
    "Change the lighting to warm golden sunset.",  # auto global reset
])
```

### CLI & ComfyUI

```bash
# Full ForceEdit (pixel re-encoding; add --pab-preset tight for v1.1 tighter anchoring)
python scripts/infer.py --image source.png --backbone 9b --mode forceedit \
  --lora-path ming0531/ForceEdit --passing pixel --pab-preset tight --chain-json examples/example_chain.json

# Closed latent-only (ForceEdit*) or Revelio sparse acceleration (add --revelio)
python scripts/infer.py --image source.png --backbone 9b --mode forceedit \
  --lora-path ming0531/ForceEdit --passing latent --detector latent --lazy-decode \
  --chain-json examples/example_chain.json
```

> **Passing modes:** Use **`passing="pixel"`** (default) for web UIs, stateless APIs, cross-tool editing, or dual-encoder / VAE-free editors; use **`passing="latent"`** (`--latent-only`) for automated single-backbone latent DiT chains seeking lossless background passing (`59.9 dB` keep PSNR; keep DSF LoRA enabled to stop foreground bias).
>
> **ComfyUI (Community):** Install [`drphero/ComfyUI-ForceEdit`](https://github.com/drphero/ComfyUI-ForceEdit) (`comfy node install comfyui-forceedit`) with converted LoRAs at [`theunlikely/ForceEdit-ComfyUI`](https://huggingface.co/theunlikely/ForceEdit-ComfyUI).

---

## Revelio-Compatible Sparse Acceleration (Image & 3D Video)

ForceEdit composes orthogonally with all three official [Revelio](https://github.com/chih-hao-lin/revelio) models with zero retraining (fusing our DSF LoRA before attaching Revelio's sparse LoRAs, or plugging in zero-shot 3D-PAB on video):

| Modality | Official Revelio Repo | ForceEdit Companion | Session Class | Speed-up & Stabilization (Pixel Re-Encoding) |
|---|---|---|---|---|
| **Image (4-step)** | [`revelio-klein-9b`](https://huggingface.co/chih-hao-lin/revelio-klein-9b) | [`ForceEdit-FLUX2-klein-9B`](https://huggingface.co/ming0531/ForceEdit-FLUX2-klein-9B) | `ForceEditRevelioSession` | **4.44× DiT** (`482 ms` @ 1024px) · **+12.73 dB** A&P PSNR |
| **Image (28-step)** | [`revelio-kontext-dev`](https://huggingface.co/chih-hao-lin/revelio-kontext-dev) | [`ForceEdit-FLUX1-Kontext-dev`](https://huggingface.co/ming0531/ForceEdit-FLUX1-Kontext-dev) | `ForceEditRevelioKontextSession` | Fused DSF LoRA + PAB clean anchor (`T200 CLIP-I 0.397 → 0.868`) |
| **Video (73f, 8-step)** | [`revelio-ltx2-editanything`](https://huggingface.co/chih-hao-lin/revelio-ltx2-editanything) | [`ForceEdit-Video-3D-PAB`](https://huggingface.co/ming0531/ForceEdit-Video-3D-PAB) | `ForceEditRevelioVideoSession` | **1.83× DiT** (`4.08 s`) · **+19.23 dB** T100 PSNR · **-92.5%** flicker |

```python
from PIL import Image
from forceedit import ForceEditRevelioSession, ForceEditRevelioVideoSession, PABConfig

# Image (FLUX.2-klein-9B + Revelio, up to 4.44x DiT speed-up)
sess = ForceEditRevelioSession.from_pretrained(
    source_pil=Image.open("source.png").convert("RGB"),
    forceedit_lora="ming0531/ForceEdit-FLUX2-klein-9B",
    revelio_weights="chih-hao-lin/revelio-klein-9b",
    pab_config=PABConfig(lambda_anchor=0.90, passing="pixel"),
)
frames = sess.run_chain(["Add a red umbrella.", "Keep the image as is."])

# Video (LTX-2.5 22B EditAnything v2 + Revelio Video + zero-shot 3D-PAB)
vsess = ForceEditRevelioVideoSession.from_pretrained(
    source_video="input.mp4",
    revelio_weights="chih-hao-lin/revelio-ltx2-editanything",
    pab_config=PABConfig(lambda_anchor=0.90, passing="pixel"),
)
vsess.run_chain(["Change the easel painting to a starry night sky."])
vsess.save_current("edited.mp4")
```

---

## Model Zoo & Highlights (11 Open-Weight Editors)

All pretrained rank-16 DSF LoRAs are hosted in [`ming0531/ForceEdit`](https://huggingface.co/ming0531/ForceEdit) and as standalone per-backbone repos (full 7-method tables and 200-turn strips on the [Interactive Leaderboard](https://ming053l.github.io/ForceEdit/#leaderboard)):

| Base Editor | Family | Steps | LME-15 PSNR ↑ (Van → FE) | T200 CLIP-I ↑ (Van → FE) | Standalone HF Repo |
|---|---|---:|---:|---:|---|
| `FLUX.2-klein-4B` | Latent DiT | 4 | 28.01 → **41.31** | 0.4464 → **0.9958** | [`ForceEdit-FLUX2-klein-4B`](https://huggingface.co/ming0531/ForceEdit-FLUX2-klein-4B) |
| `FLUX.2-klein-9B` | Latent DiT | 4 | 29.07 → **41.76** | 0.4270 → **0.9985** | [`ForceEdit-FLUX2-klein-9B`](https://huggingface.co/ming0531/ForceEdit-FLUX2-klein-9B) |
| `Fibo-2.0-edit-turbo` | Latent DiT | 4 | 28.83 → **43.49** | 0.4353 → **0.9976** | [`ForceEdit-Fibo-2.0-edit-turbo`](https://huggingface.co/ming0531/ForceEdit-Fibo-2.0-edit-turbo) |
| `flux-3-image-klein` | Latent MMDiT | 16 | 26.94 → **40.02** | 0.3948 → **0.8962** | [`ForceEdit-flux-3-image-klein`](https://huggingface.co/ming0531/ForceEdit-flux-3-image-klein) |
| `FLUX.1-Kontext-dev` | Latent MMDiT | 16 | 20.69 → **26.91** | 0.3974 → **0.8676** | [`ForceEdit-FLUX1-Kontext-dev`](https://huggingface.co/ming0531/ForceEdit-FLUX1-Kontext-dev) |
| `Qwen-Image-Edit-2511` | Dual-Encoder | 4 | 23.57 → **32.87** | 0.5581 → **0.8047** | [`ForceEdit-Qwen-Image-Edit-2511`](https://huggingface.co/ming0531/ForceEdit-Qwen-Image-Edit-2511) |
| `Qwen-Image-2.1-Turbo` | Dual-Encoder | 8 | 25.27 → **39.17** | 0.4428 → **0.8854** | [`ForceEdit-Qwen-Image-2.1-Turbo`](https://huggingface.co/ming0531/ForceEdit-Qwen-Image-2.1-Turbo) |
| `JoyAI-Image-Edit` | Dual-Encoder | 16 | 26.04 → **46.62** | 0.3257 → **0.9956** | [`ForceEdit-JoyAI-Image-Edit`](https://huggingface.co/ming0531/ForceEdit-JoyAI-Image-Edit) |
| `SenseNova-U1.5-8B-MoT` | VAE-Free MoT | 8 | 29.47 → **43.82** | 0.2435 → **0.9804** | [`ForceEdit-SenseNova-U1.5-8B`](https://huggingface.co/ming0531/ForceEdit-SenseNova-U1.5-8B) |
| `SenseNova-U1.6-8B-MoT` | VAE-Free MoT | 8 | 21.92 → **39.62** | 0.4457 → **0.9618** | [`ForceEdit-SenseNova-U1.6-8B`](https://huggingface.co/ming0531/ForceEdit-SenseNova-U1.6-8B) |
| `GLM-Image` | Hybrid AR+DiT | 16 | 21.94 → **34.17** | 0.3932 → **0.9969** | [`ForceEdit-GLM-Image`](https://huggingface.co/ming0531/ForceEdit-GLM-Image) |

---

## Method Overview & On-Policy Training

<p align="center"><img src="docs/architecture.png" width="880" alt="ForceEdit architecture: (a) Debiased Self-Forcing training and (b) Progressive Anchor Blending inference"></p>

<details>
<summary><b>Paper Abstract</b></summary>

> Few-step rectified-flow editors break down when one image is edited over many turns. Chaining edits through pixel-space re-encoding compounds reconstruction error and guidance bias until the scene collapses, whereas conditioning every turn on the source keeps the background only by reverting deletions and blocking global edits. We trace these failures to two separate causes, *operator-level error accumulation* and a *state-level transport conflict*, and introduce **ForceEdit**, which addresses each with its own module. **Debiased Self-Forcing (DSF)** fine-tunes a small LoRA via on-policy re-encoded rollouts and removes the teacher's uniform color bias on unedited tokens, training from source images and prompts in under 1.5 GPU-hours. **Progressive Anchor Blending (PAB)** keeps a single constant-memory anchor that pulls unedited regions back during denoising, absorbs verified local edits, and resets on global edits. Across 11 open-weight editors from four architecture families, ForceEdit outperforms filtering, rollout-tuning, KV-cache, and sparse-token baselines at nearly unchanged cost. It keeps edits and backgrounds stable for **1,000 turns**, combines with sparse-token acceleration, and transfers without retraining to multi-turn video editing on Wan2.2-5B and LTX-2.5 22B for 100 turns.

</details>

Train a rank-16 DSF LoRA on-policy (`<1.5 GPU-h` on 1 GPU) using the public **[`MagicBrush-80`](https://huggingface.co/datasets/ming0531/ForceEdit-MagicBrush-80)** dataset (80 source images + 400 sequential prompts; `train_flux2.py`, `train_qwen2511.py`, `train_sensenova.py`):

```bash
# Download MagicBrush-80 (30 MB) and train FLUX.2-klein-4B/9B
mkdir -p data
python -c "from huggingface_hub import hf_hub_download; print(hf_hub_download('ming0531/ForceEdit', 'training_data/forceedit_train_magicbrush_80.tar.gz'))" \
  | xargs -I{} tar -xzf {} -C data/

python scripts/train_flux2.py --model-scale 9b \
  --train-json data/forceedit_train_magicbrush_80/train_chains.json \
  --out-dir checkpoints/forceedit_klein9b --total-iters 380 --lora-rank 16 --grad-ckpt

# Run unit tests
PYTHONPATH=. python tests/test_core.py
```

---

## Citation & License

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

Released under the [Apache-2.0 License](LICENSE). Base editing backbones remain subject to their respective model licenses.
