"""Drop-in ForceEdit multi-turn editing session for any `diffusers.Flux2KleinPipeline`.

Works in both modes:
  1. Training-free PAB-only mode: attach directly to a vanilla `Flux2KleinPipeline` (zero training).
  2. Full ForceEdit mode: fuse a DSF LoRA checkpoint (`load_forceedit_lora`) + PAB (zero extra tokens).
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import torch
from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu

from .engine_flux2 import m11_to_pil, pil_to_m11
from .pab import ProgressiveAnchorCanvas


def load_forceedit_lora(pipe, lora_path: str | Path, scale: float = 0.75, fuse: bool = True) -> None:
    """Load and optionally fuse a ForceEdit DSF LoRA into a `Flux2KleinPipeline`."""
    p = Path(lora_path)
    if p.is_file():
        pipe.load_lora_weights(str(p.parent), weight_name=p.name, adapter_name="forceedit")
    else:
        pipe.load_lora_weights(str(p), adapter_name="forceedit")
    pipe.set_adapters(["forceedit"], adapter_weights=[float(scale)])
    if fuse:
        pipe.fuse_lora(lora_scale=float(scale))
        pipe.unload_lora_weights()


class ForceEditSession:
    """Zero-extra-token Progressive Anchor Blending session on `diffusers.Flux2KleinPipeline`.

    Create one session per source image `I_0`, then call `.step(instruction)` sequentially.
    """

    def __init__(
        self,
        pipe,
        source_pil: Image.Image,
        width: Optional[int] = None,
        height: Optional[int] = None,
        lambda_anchor: float = 0.90,
        detector: str = "lab",
        de_thresh: float = 8.5,
        tau_lat: float = 0.45,
        global_area_thresh: float = 0.55,
        global_med_de_thresh: float = 14.0,
        pixel_roundtrip: bool = True,
        return_original_size: bool = False,
    ):
        self.pipe = pipe
        self.device = next(pipe.transformer.parameters()).device
        self.dtype = next(pipe.transformer.parameters()).dtype
        self.pixel_roundtrip = bool(pixel_roundtrip)
        self.return_original_size = bool(return_original_size)

        self.orig_size = source_pil.size
        w = width if width is not None else (self.orig_size[0] // 16) * 16
        h = height if height is not None else (self.orig_size[1] // 16) * 16
        if w % 16 != 0 or h % 16 != 0:
            raise ValueError(f"width ({w}) and height ({h}) must be divisible by 16.")
        self.width = int(w)
        self.height = int(h)

        vae = self.pipe.vae
        self._bn_mean = vae.bn.running_mean.view(1, -1, 1, 1).to(self.device, vae.dtype)
        self._bn_std = torch.sqrt(
            vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps
        ).to(self.device, vae.dtype)

        img0_m11 = pil_to_m11(source_pil, self.width, self.height, self.device, vae.dtype)
        self.cur_grid, self.cur_packed, self.latent_ids = self._encode_m11(img0_m11)
        self.h_lat, self.w_lat = int(self.cur_grid.shape[2]), int(self.cur_grid.shape[3])
        self.cur_pil = m11_to_pil(img0_m11)
        self.turn_idx = 0

        self.canvas = ProgressiveAnchorCanvas(
            z0_packed=self.cur_packed,
            height=self.height,
            width=self.width,
            h_lat=self.h_lat,
            w_lat=self.w_lat,
            lambda_anchor=lambda_anchor,
            detector=detector,
            de_thresh=de_thresh,
            tau_lat=tau_lat,
            global_area_thresh=global_area_thresh,
            global_med_de_thresh=global_med_de_thresh,
        )

    @property
    def reset_turns(self) -> List[int]:
        """Turn indices (1-based) where the global-edit reset gate fired."""
        return list(self.canvas.reset_turns)

    @torch.no_grad()
    def _encode_m11(self, img_m11: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        vae = self.pipe.vae
        z = vae.encode(img_m11.to(self.device, vae.dtype)).latent_dist.mode()
        z = self.pipe._patchify_latents(z)
        z_norm = (z - self._bn_mean) / self._bn_std
        latent_ids = self.pipe._prepare_latent_ids(z_norm).to(self.device)
        packed = self.pipe._pack_latents(z_norm).to(self.dtype)
        return z_norm, packed, latent_ids

    @torch.no_grad()
    def _decode_packed(self, packed: torch.Tensor) -> Image.Image:
        vae = self.pipe.vae
        z_norm = self.pipe._unpack_latents_with_ids(packed.to(vae.dtype), self.latent_ids, self.h_lat, self.w_lat)
        z = z_norm * self._bn_std + self._bn_mean
        z = self.pipe._unpatchify_latents(z)
        img = vae.decode(z, return_dict=False)[0].float().clamp(-1.0, 1.0)
        return m11_to_pil(img)

    @torch.no_grad()
    def _get_sigmas(self, num_steps: int) -> torch.Tensor:
        sigmas_np = np.linspace(1.0, 1.0 / num_steps, num_steps)
        mu = compute_empirical_mu(image_seq_len=self.cur_packed.shape[1], num_steps=num_steps)
        self.pipe.scheduler.set_timesteps(sigmas=sigmas_np, mu=mu, device=self.device)
        return self.pipe.scheduler.sigmas.to(device=self.device, dtype=torch.float32)

    @torch.no_grad()
    def step(
        self,
        prompt: Optional[str] = None,
        prompt_embeds: Optional[torch.Tensor] = None,
        text_ids: Optional[torch.Tensor] = None,
        refs: Sequence[Image.Image] = (),
        external_edit_mask: Optional[np.ndarray] = None,
        num_inference_steps: int = 4,
        seed: int = 42,
    ) -> Image.Image:
        """Execute one anchored edit turn and update the progressive canvas."""
        if prompt_embeds is None:
            if prompt is None:
                raise ValueError("Provide either `prompt` or `prompt_embeds`.")
            pe, ti = self.pipe.encode_prompt(prompt=prompt, device=self.device)
        else:
            pe = prompt_embeds.to(device=self.device, dtype=self.dtype)
            ti = (
                text_ids.to(self.device)
                if text_ids is not None
                else self.pipe._prepare_text_ids(pe).to(self.device)
            )

        anchored_packed = self.canvas.blend_conditioning(self.cur_packed, self.turn_idx)

        cond_grids = [self.cur_grid]
        cond_packed_list = [anchored_packed]
        for ref_im in refs:
            rw = max(16, (ref_im.size[0] // 16) * 16)
            rh = max(16, (ref_im.size[1] // 16) * 16)
            rm11 = pil_to_m11(ref_im, rw, rh, self.device, self.pipe.vae.dtype)
            rg, rp, _ = self._encode_m11(rm11)
            cond_grids.append(rg)
            cond_packed_list.append(rp)

        cond_packed = torch.cat(cond_packed_list, dim=1)
        cond_ids = self.pipe._prepare_image_ids(cond_grids).to(self.device)

        bsz, n_tgt, ch = self.cur_packed.shape
        sigmas = self._get_sigmas(num_steps=int(num_inference_steps))
        gen = torch.Generator(device=self.device).manual_seed(int(seed))
        x = torch.randn((bsz, n_tgt, ch), device=self.device, dtype=torch.float32, generator=gen)

        for k in range(int(num_inference_steps)):
            s_cur, s_nxt = sigmas[k], sigmas[k + 1]
            hs = torch.cat([x.to(self.dtype), cond_packed], dim=1)
            img_ids = torch.cat([self.latent_ids, cond_ids], dim=1)
            v = self.pipe.transformer(
                hidden_states=hs,
                timestep=s_cur.expand(bsz).to(self.dtype),
                guidance=None,
                encoder_hidden_states=pe.to(self.dtype),
                txt_ids=ti,
                img_ids=img_ids,
                return_dict=False,
            )[0][:, :n_tgt]
            x = x + (s_nxt - s_cur) * v.float()

        out_packed = x.to(self.dtype)
        out_pil = self._decode_packed(out_packed)

        if self.pixel_roundtrip:
            nxt_m11 = pil_to_m11(out_pil, self.width, self.height, self.device, self.pipe.vae.dtype)
            next_grid, next_packed, _ = self._encode_m11(nxt_m11)
        else:
            next_packed = out_packed
            next_grid = self.pipe._unpack_latents_with_ids(
                out_packed.to(self.pipe.vae.dtype), self.latent_ids, self.h_lat, self.w_lat
            )

        self.canvas.commit_turn(
            turn_num=self.turn_idx + 1,
            z_prev=self.cur_packed,
            z_cur=next_packed,
            prev_pil=self.cur_pil,
            cur_pil=out_pil,
            external_edit_mask=external_edit_mask,
        )

        self.cur_grid = next_grid
        self.cur_packed = next_packed
        self.cur_pil = out_pil
        self.turn_idx += 1

        if self.return_original_size and out_pil.size != self.orig_size:
            return out_pil.resize(self.orig_size, Image.LANCZOS)
        return out_pil

    @torch.no_grad()
    def run_chain(
        self,
        instructions: Sequence[str],
        num_inference_steps: int = 4,
        seed: int = 42,
    ) -> List[Image.Image]:
        """Run an entire sequence of editing instructions, returning `[I_0, I_1, ..., I_E]`."""
        frames = [self.cur_pil]
        for idx, inst in enumerate(instructions):
            out = self.step(
                prompt=inst,
                num_inference_steps=num_inference_steps,
                seed=seed + idx * 1009,
            )
            frames.append(out)
        return frames
