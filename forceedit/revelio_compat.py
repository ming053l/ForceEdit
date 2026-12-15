"""Revelio-compatible sparse-token acceleration for ForceEdit on FLUX.2-klein-9B.

Composes ForceEdit's merged rank-16 Debiased Self-Forcing (DSF) LoRA and Progressive Anchor
Blending (PAB) with official Revelio (`chih-hao-lin/revelio-klein-9b`) sparse execution:
  1. Fuse ForceEdit's DSF LoRA (`ming0531/ForceEdit`, `flux2_klein_9b`) directly into the base
     `FLUX.2-klein-9B` transformer weights before attaching Revelio's predictor/executor LoRAs.
  2. Blend the clean progressive anchor into Revelio's conditioning latents before predicting
     the sparse edit map `k_t`.
  3. Replace Revelio's untouched-token copy source with the clean progressive anchor `z_anchor`
     (instead of noisy pixel-re-encoded `x_src`), eliminating VAE re-encoding collapse while
     keeping Revelio's full ~4.4x DiT speedup at 1024px (`502 ms/turn` end-to-end at 512px).

Supports both inter-turn passing regimes via `PABConfig(passing="pixel" | "latent")`:
  - `passing="pixel"` (default): pixel-space re-encoding every turn (`+12.73 dB` A&P PSNR and
    `22x` lower LPIPS over standalone pixel-re-encoded Revelio).
  - `passing="latent"`: closed latent-only passing (`latents=self.cur_latents`) with zero
    inter-turn full-res VAE re-encoding plus DSF-debiased foreground tokens.

Note: Third-party Revelio weights (`chih-hao-lin/revelio-klein-9b`) and the `revelio` package
are loaded directly from their official upstream repositories and are not redistributed here.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
from PIL import Image
import torch

from .config import PABConfig
from .flux2 import DEFAULT_STUDENT_MODELS, load_forceedit_lora
from .pab import ProgressiveAnchor

DEFAULT_REVELIO_WEIGHTS = "chih-hao-lin/revelio-klein-9b"
DEFAULT_REVELIO_KONTEXT_WEIGHTS = "chih-hao-lin/revelio-kontext-dev"
DEFAULT_FORCEEDITED_LORA_REPO = "ming0531/ForceEdit"
DEFAULT_FORCEEDITED_SUBFOLDER = "flux2_klein_9b"

# Alias map so HF manifest subfolder names resolve cleanly to the actual DSF LoRA subfolder
_SUBFOLDER_ALIASES = {
    "flux2_klein_9b_revelio_compat": "flux2_klein_9b",
    "flux1_kontext_dev_revelio_compat": "flux1_kontext_dev",
}


def resolve_forceedit_subfolder(subfolder: Optional[str]) -> Optional[str]:
    """Resolve compatibility manifest subfolder aliases to their canonical DSF LoRA subfolder."""
    if subfolder is None:
        return None
    cleaned = subfolder.strip().strip("/")
    return _SUBFOLDER_ALIASES.get(cleaned, cleaned)


def compose_sparse_anchor(
    z_anchor: torch.Tensor,
    z_raw: torch.Tensor,
    active_mask: torch.Tensor,
    beta_flow: float = 1.0,
) -> torch.Tensor:
    """Write sparse executor updates on active tokens while anchoring untouched tokens to `z_anchor`.

    Args:
        z_anchor: `(1, N, C)` clean progressive anchor latents.
        z_raw: `(1, N, C)` sparse executor output latents.
        active_mask: `(N,)` or `(1, N)` bool/uint8 mask where non-zero marks active edited tokens.
        beta_flow: Untouched-token anchoring strength in `[0, 1]` (`0.0`: keep `z_raw`,
            `1.0`: exact `z_anchor` copy, `(0, 1)`: linear blend `lerp(z_raw, z_anchor, beta_flow)`).

    Returns:
        `(1, N, C)` composed latent tensor matching `z_raw.device` and `z_raw.dtype`.
    """
    beta = float(beta_flow)
    if not 0.0 <= beta <= 1.0:
        raise ValueError(f"beta_flow must be in [0, 1], got {beta_flow}.")
    mask = torch.as_tensor(active_mask, device=z_raw.device).reshape(-1) > 0
    if mask.numel() != z_raw.shape[1]:
        raise ValueError(
            f"active_mask length ({mask.numel()}) does not match token count ({z_raw.shape[1]})."
        )
    if beta <= 0.0:
        return z_raw.clone()
    anc = z_anchor.to(device=z_raw.device, dtype=z_raw.dtype)
    if beta >= 1.0:
        z_out = anc.clone()
        if mask.any():
            z_out[:, mask] = z_raw[:, mask]
        return z_out
    z_out = z_raw.clone()
    inactive = ~mask
    if inactive.any():
        z_out[:, inactive] = torch.lerp(z_raw[:, inactive].float(), anc[:, inactive].float(), beta).to(z_raw.dtype)
    return z_out


def _import_revelio():
    """Lazy-import official Revelio modules with an actionable install hint."""
    try:
        from revelio.klein.dit import RefKVSource
        from revelio.klein.executor import sparse_execute
        from revelio.klein.mixref import half_ids, mix_ref
        from revelio.klein.pipeline import Prepared, RevelioPipeline, Source, _weights_dir
    except ImportError as exc:
        raise ImportError(
            "ForceEditRevelioSession requires the optional `revelio` package "
            "(https://github.com/chih-hao-lin/revelio). Install it or add it to PYTHONPATH, "
            f"and ensure access to `{DEFAULT_REVELIO_WEIGHTS}` on Hugging Face Hub."
        ) from exc
    return {
        "RefKVSource": RefKVSource,
        "sparse_execute": sparse_execute,
        "half_ids": half_ids,
        "mix_ref": mix_ref,
        "Prepared": Prepared,
        "RevelioPipeline": RevelioPipeline,
        "Source": Source,
        "_weights_dir": _weights_dir,
    }


class ForceEditRevelioSession:
    """Multi-turn FLUX.2-klein-9B session combining ForceEdit (DSF + PAB) with Revelio sparse execution.

    To run full **ForceEdit + Revelio**, fuse ForceEdit's DSF LoRA into `pipe` before creating this
    session, or use the convenience constructor `ForceEditRevelioSession.from_pretrained(...)`.
    Omitting the DSF LoRA runs training-free **Revelio + PAB**.
    """

    def __init__(
        self,
        pipe,
        source_pil: Image.Image,
        revelio_weights: str | Path = DEFAULT_REVELIO_WEIGHTS,
        pab_config: Optional[PABConfig] = None,
        revelio_merge: bool = False,
        noise_gpu: Optional[str] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
        return_original_size: bool = False,
    ):
        rev = _import_revelio()
        self._rev = rev
        self.pipe = pipe
        self.cfg = pab_config or PABConfig()
        self.return_original_size = bool(return_original_size)
        self.orig_size = source_pil.size

        wd = rev["_weights_dir"](str(revelio_weights))
        self.rpipe = rev["RevelioPipeline"](
            pipe,
            wd,
            merge=bool(revelio_merge),
            noise_gpu=noise_gpu,
        )
        self.device = self.rpipe.device

        src_rgb = source_pil.convert("RGB")
        if width is not None or height is not None:
            w = width if width is not None else (src_rgb.size[0] // 16) * 16
            h = height if height is not None else (src_rgb.size[1] // 16) * 16
            if w % 16 != 0 or h % 16 != 0:
                raise ValueError(f"width ({w}) and height ({h}) must be divisible by 16.")
            if src_rgb.size != (w, h):
                src_rgb = src_rgb.resize((w, h), Image.Resampling.LANCZOS)

        p0 = self.rpipe.prepare(src_rgb)
        self.width, self.height = int(p0.W), int(p0.H)
        self.h_lat, self.w_lat = int(p0.h), int(p0.w)
        self.cur_pil = Image.fromarray(p0.src_rgb)
        self.cur_latents = p0.x_src.clone()
        self._anc_pil: Optional[Image.Image] = None
        self.turn_idx = 0
        self.last_active_frac: float = 0.0
        self.last_dit_ms: float = 0.0

        self.anchor = ProgressiveAnchor(
            z0_packed=p0.x_src.clone(),
            height=self.height,
            width=self.width,
            h_lat=self.h_lat,
            w_lat=self.w_lat,
            config=self.cfg,
        )

    @classmethod
    def from_pretrained(
        cls,
        source_pil: Image.Image,
        base_model: str = DEFAULT_STUDENT_MODELS["9b"],
        forceedit_lora: Optional[str | Path] = DEFAULT_FORCEEDITED_LORA_REPO,
        forceedit_subfolder: Optional[str] = None,
        forceedit_scale: float = 0.75,
        revelio_weights: str | Path = DEFAULT_REVELIO_WEIGHTS,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        pab_config: Optional[PABConfig] = None,
        revelio_merge: bool = False,
        noise_gpu: Optional[str] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
        return_original_size: bool = False,
        local_files_only: bool = False,
    ) -> "ForceEditRevelioSession":
        """Load FLUX.2-klein-9B, fuse ForceEdit DSF LoRA into base weights, and attach Revelio."""
        from diffusers import Flux2KleinPipeline

        pipe = Flux2KleinPipeline.from_pretrained(
            base_model,
            torch_dtype=dtype,
            local_files_only=local_files_only,
        ).to(device)
        pipe.set_progress_bar_config(disable=True)
        for mod in (pipe.transformer, pipe.vae, pipe.text_encoder):
            mod.requires_grad_(False).eval()

        if forceedit_lora is not None:
            inferred_sub = (
                DEFAULT_FORCEEDITED_SUBFOLDER
                if forceedit_subfolder is None and str(forceedit_lora) == DEFAULT_FORCEEDITED_LORA_REPO
                else forceedit_subfolder
            )
            resolved_sub = resolve_forceedit_subfolder(inferred_sub)
            load_forceedit_lora(
                pipe,
                forceedit_lora,
                scale=float(forceedit_scale),
                fuse=True,
                subfolder=resolved_sub,
            )

        return cls(
            pipe=pipe,
            source_pil=source_pil,
            revelio_weights=revelio_weights,
            pab_config=pab_config,
            revelio_merge=revelio_merge,
            noise_gpu=noise_gpu,
            width=width,
            height=height,
            return_original_size=return_original_size,
        )

    @property
    def passing(self) -> str:
        """Active inter-turn passing regime (`'pixel'` or `'latent'`)."""
        return self.cfg.passing

    @property
    def reset_turns(self) -> List[int]:
        """1-based turn indices where the global-edit reset gate fired."""
        return list(self.anchor.reset_turns)

    def _pab_enabled(self) -> bool:
        return bool(self.cfg.adaptive_lambda or self.cfg.lambda_anchor > 0.0 or self.cfg.beta_flow > 0.0)

    @torch.no_grad()
    def decode_current(self) -> Image.Image:
        """Decode the current latent canvas on demand."""
        _, latent_ids = self.rpipe.noise(0, self.height, self.width)
        out_pil = Image.fromarray(self.rpipe.decode(self.cur_latents, latent_ids))
        self.cur_pil = out_pil
        if self.return_original_size and out_pil.size != self.orig_size:
            return out_pil.resize(self.orig_size, Image.Resampling.LANCZOS)
        return out_pil

    @torch.no_grad()
    def step(
        self,
        prompt: str,
        seed: int = 42,
        k: Optional[np.ndarray] = None,
        decode_output: bool = True,
    ) -> Optional[Image.Image]:
        """Run one sparse Revelio turn anchored by ForceEdit's progressive anchor."""
        rev = self._rev
        Prepared = rev["Prepared"]
        Source = rev["Source"]
        RefKVSource = rev["RefKVSource"]
        half_ids = rev["half_ids"]
        mix_ref = rev["mix_ref"]
        sparse_execute = rev["sparse_execute"]

        use_pab = self._pab_enabled()
        if self.cfg.passing == "pixel":
            p_cur = self.rpipe.prepare(self.cur_pil)
        else:
            p_cur = self.rpipe.prepare(self.cur_pil, latents=self.cur_latents)

        if use_pab and self.turn_idx > 0:
            z_cond = self.anchor.blend_conditioning(p_cur.x_src, self.turn_idx).float()
            p_in = Prepared(
                p_cur.key,
                p_cur.cond,
                p_cur.src_rgb,
                p_cur.H,
                p_cur.W,
                z_cond,
                p_cur.ref_ids,
                p_cur.x_half,
            )
        else:
            p_in = p_cur

        pr = self.rpipe.encode_text(prompt)
        src = Source(self.rpipe, p_in, p_in.x_half, half_ids(p_in.ref_ids, p_in.h, p_in.w))

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()

        k_arr = self.rpipe.predict(p_in, prompt, int(seed)) if k is None else np.asarray(k, dtype=np.uint8).reshape(-1)
        k_t = torch.as_tensor(k_arr, device=self.device, dtype=torch.uint8)
        self.last_active_frac = float((k_t > 0).float().mean().item())

        has_active = bool((k_t > 0).any().item())
        if has_active:
            src.set_ref(*mix_ref(p_in.x_src, p_in.ref_ids, p_in.x_half, k_t, p_in.h, p_in.w))
            eps = src.noise(int(seed))
            with self.rpipe._active("executor"):
                z_raw = sparse_execute(RefKVSource(src), pr, eps, k_t)
            z_out = (
                compose_sparse_anchor(self.anchor.z_anchor, z_raw, k_t, beta_flow=self.cfg.beta_flow)
                if (use_pab and self.cfg.beta_flow > 0.0)
                else z_raw
            )
        else:
            z_src_bf16 = p_in.x_src.to(device=self.device, dtype=torch.bfloat16)
            z_out = (
                compose_sparse_anchor(self.anchor.z_anchor, z_src_bf16, k_t, beta_flow=self.cfg.beta_flow)
                if (use_pab and self.cfg.beta_flow > 0.0)
                else z_src_bf16.clone()
            )

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.last_dit_ms = (time.perf_counter() - t0) * 1000.0

        if not has_active:
            # Zero-edit / keep turn: avoid touching the anchor or adding VAE noise
            can_reuse_anc_pil = (
                self.cfg.passing == "latent"
                and self._anc_pil is not None
                and (not use_pab or self.cfg.beta_flow >= 1.0)
            )
            if can_reuse_anc_pil:
                out_pil = self._anc_pil
            else:
                out_pil = Image.fromarray(self.rpipe.decode(z_out, src.latent_ids))
                if not use_pab or self.cfg.beta_flow >= 1.0:
                    self._anc_pil = out_pil
            self.cur_pil = out_pil
            self.cur_latents = z_out.float()
            self.turn_idx += 1
            if not decode_output:
                return None
            if self.return_original_size and out_pil.size != self.orig_size:
                return out_pil.resize(self.orig_size, Image.Resampling.LANCZOS)
            return out_pil

        cand_pil = Image.fromarray(self.rpipe.decode(z_out, src.latent_ids))
        if self.cfg.passing == "pixel":
            if use_pab:
                p_out = self.rpipe.prepare(cand_pil)
                self.anchor.commit_turn(
                    turn_num=self.turn_idx + 1,
                    z_prev=p_cur.x_src,
                    z_cur=p_out.x_src,
                    prev_pil=self.cur_pil,
                    cur_pil=cand_pil,
                )
                self.cur_latents = p_out.x_src.clone()
            else:
                self.cur_latents = z_out.float().clone()
            out_pil = cand_pil
            self._anc_pil = None
        else:
            z_out_f32 = z_out.float()
            if use_pab:
                is_reset = self.anchor.commit_turn(
                    turn_num=self.turn_idx + 1,
                    z_prev=self.cur_latents,
                    z_cur=z_out_f32,
                    prev_pil=self.cur_pil,
                    cur_pil=cand_pil,
                )
                if self.cfg.latent_anchor_commit:
                    self.cur_latents = self.anchor.z_anchor.clone()
                    if is_reset:
                        out_pil = cand_pil
                        self._anc_pil = cand_pil
                    elif self.anchor.last_edit_frac <= 0.0 and self._anc_pil is not None:
                        out_pil = self._anc_pil
                    else:
                        out_pil = Image.fromarray(self.rpipe.decode(self.cur_latents, src.latent_ids))
                        self._anc_pil = out_pil
                        self.anchor.sync_reference_frame(cur_pil=out_pil)
                else:
                    self.cur_latents = z_out_f32.clone()
                    out_pil = cand_pil
            else:
                self.cur_latents = z_out_f32.clone()
                out_pil = cand_pil

        self.cur_pil = out_pil
        self.turn_idx += 1

        if not decode_output:
            return None
        if self.return_original_size and out_pil.size != self.orig_size:
            return out_pil.resize(self.orig_size, Image.Resampling.LANCZOS)
        return out_pil

    @torch.no_grad()
    def run_chain(
        self,
        instructions: Sequence[str],
        seed: int = 42,
        decode_intermediate: bool = True,
    ) -> List[Image.Image]:
        """Run a full sequence of instructions with Revelio sparse execution + ForceEdit PAB."""
        frames = [self.cur_pil]
        n = len(instructions)
        for idx, inst in enumerate(instructions):
            is_last = idx == n - 1
            im = self.step(
                prompt=inst,
                seed=seed + idx * 1009,
                decode_output=decode_intermediate or is_last,
            )
            if im is not None:
                frames.append(im)
        return frames


def _import_revelio_kontext():
    try:
        from revelio.klein.mixref import half_ids, mix_ref
        from revelio.klein.pipeline import _weights_dir
        from revelio.kontext.kv import RefreshSource
        from revelio.kontext.pipeline import Prepared, RevelioPipeline, Source, sparse_execute
    except ImportError as exc:
        raise ImportError(
            "ForceEditRevelioKontextSession requires the optional `revelio` package "
            "(https://github.com/chih-hao-lin/revelio) and official Kontext weights "
            f"(`{DEFAULT_REVELIO_KONTEXT_WEIGHTS}`)."
        ) from exc
    return {
        "RefreshSource": RefreshSource,
        "sparse_execute": sparse_execute,
        "half_ids": half_ids,
        "mix_ref": mix_ref,
        "Prepared": Prepared,
        "RevelioPipeline": RevelioPipeline,
        "Source": Source,
        "_weights_dir": _weights_dir,
    }


class ForceEditRevelioKontextSession:
    """Multi-turn FLUX.1-Kontext-dev session composing ForceEdit (DSF + PAB) with official Revelio Kontext.

    Fuses `ming0531/ForceEdit-FLUX1-Kontext-dev` (or `ming0531/ForceEdit`, subfolder `flux1_kontext_dev`)
    linearly into `FluxKontextPipeline.transformer` before attaching `chih-hao-lin/revelio-kontext-dev`,
    then replaces Revelio's untouched-token copy source with PAB's clean progressive anchor.
    """

    def __init__(
        self,
        pipe,
        source_pil: Image.Image,
        revelio_weights: str | Path = DEFAULT_REVELIO_KONTEXT_WEIGHTS,
        pab_config: Optional[PABConfig] = None,
        revelio_merge: bool = False,
        noise_gpu: Optional[str] = None,
        return_original_size: bool = False,
    ):
        rev = _import_revelio_kontext()
        self._rev = rev
        self.pipe = pipe
        self.cfg = pab_config or PABConfig()
        self.return_original_size = bool(return_original_size)
        self.orig_size = source_pil.size

        wd = rev["_weights_dir"](str(revelio_weights))
        self.rpipe = rev["RevelioPipeline"](pipe, wd, merge=bool(revelio_merge), noise_gpu=noise_gpu)
        self.device = self.rpipe.device

        p0 = self.rpipe.prepare(source_pil.convert("RGB"))
        self.width, self.height = int(p0.W), int(p0.H)
        self.h_lat, self.w_lat = int(p0.h), int(p0.w)
        self.cur_pil = Image.fromarray(p0.src_rgb)
        self.cur_latents = p0.x_src.clone()
        self._anc_pil: Optional[Image.Image] = None
        self.turn_idx = 0
        self.last_active_frac: float = 0.0
        self.last_dit_ms: float = 0.0

        self.anchor = ProgressiveAnchor(
            z0_packed=p0.x_src.clone(),
            height=self.height,
            width=self.width,
            h_lat=self.h_lat,
            w_lat=self.w_lat,
            config=self.cfg,
        )

    @classmethod
    def from_pretrained(
        cls,
        source_pil: Image.Image,
        base_model: str = "black-forest-labs/FLUX.1-Kontext-dev",
        forceedit_lora: Optional[str | Path] = "ming0531/ForceEdit-FLUX1-Kontext-dev",
        forceedit_subfolder: Optional[str] = None,
        forceedit_scale: float = 1.0,
        revelio_weights: str | Path = DEFAULT_REVELIO_KONTEXT_WEIGHTS,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        pab_config: Optional[PABConfig] = None,
        revelio_merge: bool = False,
        noise_gpu: Optional[str] = None,
        return_original_size: bool = False,
        local_files_only: bool = False,
    ) -> "ForceEditRevelioKontextSession":
        """Load FLUX.1-Kontext-dev, fuse ForceEdit DSF LoRA into base weights, and attach Revelio Kontext."""
        from diffusers import FluxKontextPipeline

        pipe = FluxKontextPipeline.from_pretrained(
            base_model,
            torch_dtype=dtype,
            local_files_only=local_files_only,
        ).to(device)
        pipe.set_progress_bar_config(disable=True)
        for mod in (pipe.transformer, pipe.vae, pipe.text_encoder, pipe.text_encoder_2):
            mod.requires_grad_(False).eval()

        if forceedit_lora is not None:
            inferred_sub = (
                "flux1_kontext_dev"
                if forceedit_subfolder is None and str(forceedit_lora) == DEFAULT_FORCEEDITED_LORA_REPO
                else forceedit_subfolder
            )
            resolved_sub = resolve_forceedit_subfolder(inferred_sub)
            load_forceedit_lora(
                pipe,
                forceedit_lora,
                scale=float(forceedit_scale),
                fuse=True,
                subfolder=resolved_sub,
            )

        return cls(
            pipe=pipe,
            source_pil=source_pil,
            revelio_weights=revelio_weights,
            pab_config=pab_config,
            revelio_merge=revelio_merge,
            noise_gpu=noise_gpu,
            return_original_size=return_original_size,
        )

    @property
    def passing(self) -> str:
        return self.cfg.passing

    @property
    def reset_turns(self) -> List[int]:
        return list(self.anchor.reset_turns)

    def _pab_enabled(self) -> bool:
        return bool(self.cfg.adaptive_lambda or self.cfg.lambda_anchor > 0.0 or self.cfg.beta_flow > 0.0)

    @torch.no_grad()
    def step(
        self,
        prompt: str,
        seed: int = 42,
        k: Optional[np.ndarray] = None,
        decode_output: bool = True,
    ) -> Optional[Image.Image]:
        """Run one Revelio Kontext sparse turn anchored by ForceEdit's progressive anchor."""
        rev = self._rev
        Prepared = rev["Prepared"]
        Source = rev["Source"]
        RefreshSource = rev["RefreshSource"]
        half_ids = rev["half_ids"]
        mix_ref = rev["mix_ref"]
        sparse_execute = rev["sparse_execute"]

        use_pab = self._pab_enabled()
        p_cur = self.rpipe.prepare(self.cur_pil)
        x_base = p_cur.x_src if self.cfg.passing == "pixel" else self.cur_latents

        if use_pab and self.turn_idx > 0:
            z_cond = self.anchor.blend_conditioning(x_base, self.turn_idx).float()
        else:
            z_cond = x_base.float()
        p_in = Prepared(p_cur.key, p_cur.cond, p_cur.src_rgb, p_cur.H, p_cur.W, z_cond, p_cur.ref_ids, p_cur.x_half)

        pr = self.rpipe.encode_text(prompt)
        src = Source(self.rpipe, p_in, p_in.x_half, half_ids(p_in.ref_ids, p_in.h, p_in.w))

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()

        k_arr = self.rpipe.predict(p_in, prompt, int(seed)) if k is None else np.asarray(k, dtype=np.uint8).reshape(-1)
        k_t = torch.as_tensor(k_arr, device=self.device, dtype=torch.uint8)
        self.last_active_frac = float((k_t > 0).float().mean().item())

        has_active = bool((k_t > 0).any().item())
        if has_active:
            src.set_ref(*mix_ref(p_in.x_src, p_in.ref_ids, p_in.x_half, k_t, p_in.h, p_in.w))
            eps = self.rpipe.noise(int(seed), p_in.H, p_in.W)
            with self.rpipe._active("executor"):
                z_raw = sparse_execute(RefreshSource(src, self.rpipe.refresh), pr, eps, k_t)
            z_out = (
                compose_sparse_anchor(self.anchor.z_anchor, z_raw, k_t, beta_flow=self.cfg.beta_flow)
                if (use_pab and self.cfg.beta_flow > 0.0)
                else z_raw
            )
        else:
            z_src_bf16 = p_in.x_src.to(device=self.device, dtype=torch.bfloat16)
            z_out = (
                compose_sparse_anchor(self.anchor.z_anchor, z_src_bf16, k_t, beta_flow=self.cfg.beta_flow)
                if (use_pab and self.cfg.beta_flow > 0.0)
                else z_src_bf16.clone()
            )

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.last_dit_ms = (time.perf_counter() - t0) * 1000.0

        if not has_active:
            can_reuse_anc_pil = (
                self.cfg.passing == "latent"
                and self._anc_pil is not None
                and (not use_pab or self.cfg.beta_flow >= 1.0)
            )
            if can_reuse_anc_pil:
                out_pil = self._anc_pil
            else:
                out_pil = Image.fromarray(self.rpipe.decode(z_out, self.height, self.width))
                if not use_pab or self.cfg.beta_flow >= 1.0:
                    self._anc_pil = out_pil
            self.cur_pil = out_pil
            self.cur_latents = z_out.float()
            self.turn_idx += 1
            if not decode_output:
                return None
            return out_pil.resize(self.orig_size, Image.Resampling.LANCZOS) if (self.return_original_size and out_pil.size != self.orig_size) else out_pil

        cand_pil = Image.fromarray(self.rpipe.decode(z_out, self.height, self.width))
        if self.cfg.passing == "pixel":
            if use_pab:
                p_out = self.rpipe.prepare(cand_pil)
                self.anchor.commit_turn(
                    turn_num=self.turn_idx + 1,
                    z_prev=x_base,
                    z_cur=p_out.x_src,
                    prev_pil=self.cur_pil,
                    cur_pil=cand_pil,
                )
                self.cur_latents = p_out.x_src.clone()
            else:
                self.cur_latents = z_out.float().clone()
            out_pil = cand_pil
            self._anc_pil = None
        else:
            z_out_f32 = z_out.float()
            if use_pab:
                is_reset = self.anchor.commit_turn(
                    turn_num=self.turn_idx + 1,
                    z_prev=self.cur_latents,
                    z_cur=z_out_f32,
                    prev_pil=self.cur_pil,
                    cur_pil=cand_pil,
                )
                if self.cfg.latent_anchor_commit:
                    self.cur_latents = self.anchor.z_anchor.clone()
                    if is_reset:
                        out_pil = cand_pil
                        self._anc_pil = cand_pil
                    elif self.anchor.last_edit_frac <= 0.0 and self._anc_pil is not None:
                        out_pil = self._anc_pil
                    else:
                        out_pil = Image.fromarray(self.rpipe.decode(self.cur_latents, self.height, self.width))
                        self._anc_pil = out_pil
                        self.anchor.sync_reference_frame(cur_pil=out_pil)
                else:
                    self.cur_latents = z_out_f32.clone()
                    out_pil = cand_pil
            else:
                self.cur_latents = z_out_f32.clone()
                out_pil = cand_pil

        self.cur_pil = out_pil
        self.turn_idx += 1
        if not decode_output:
            return None
        return out_pil.resize(self.orig_size, Image.Resampling.LANCZOS) if (self.return_original_size and out_pil.size != self.orig_size) else out_pil

    @torch.no_grad()
    def run_chain(
        self,
        instructions: Sequence[str],
        seed: int = 42,
        decode_intermediate: bool = True,
    ) -> List[Image.Image]:
        frames = [self.cur_pil]
        n = len(instructions)
        for idx, inst in enumerate(instructions):
            im = self.step(prompt=inst, seed=seed + idx * 1009, decode_output=decode_intermediate or (idx == n - 1))
            if im is not None:
                frames.append(im)
        return frames
