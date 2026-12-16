"""Training-free multi-turn stabilization baselines built on `Flux2KleinBackend`:
  - Emu Edit (Sheynin et al., CVPR 2024): post-hoc RGB pixel thresholding.
  - VAE-LFA (Wang et al., 2026): low-frequency latent EMA alignment.
  - FreqEdit (Liao et al., CVPR 2026): 2-level 2D Haar DWT high-frequency velocity injection.
"""
from __future__ import annotations

import math
from typing import List, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from forceedit.flux2 import Flux2KleinBackend
from forceedit.image_ops import pil_to_tensor, tensor_to_pil


def emu_edit_blend(prev_pil: Image.Image, cur_pil: Image.Image, sigma: float = 3.0, alpha: float = 0.03) -> Image.Image:
    """Revert pixels whose Gaussian-blurred L1 difference from `prev_pil` is below `alpha`."""
    prev_rgb = np.asarray(prev_pil.convert("RGB"), dtype=np.float32) / 255.0
    cur_rgb = np.asarray(cur_pil.convert("RGB"), dtype=np.float32) / 255.0
    k = int(2 * round(3 * sigma) + 1)
    diff_blur = cv2.GaussianBlur(np.mean(np.abs(cur_rgb - prev_rgb), axis=-1), (k, k), sigmaX=sigma, sigmaY=sigma)
    mask = (diff_blur >= alpha).astype(np.float32)[..., None]
    out = mask * cur_rgb + (1.0 - mask) * prev_rgb
    return Image.fromarray((out * 255.0).round().clip(0, 255).astype(np.uint8))


@torch.no_grad()
def run_emu_edit_chain(
    backend: Flux2KleinBackend,
    source_pil: Image.Image,
    instructions: Sequence[str],
    width: int = 512,
    height: int = 512,
    num_steps: int = 4,
    seed: int = 42,
    sigma: float = 3.0,
    alpha: float = 0.03,
) -> List[Image.Image]:
    img0 = pil_to_tensor(source_pil, width, height, backend.device, backend.vae.dtype)
    _, cur_packed, latent_ids, cond_ids, h_lat, w_lat = backend.encode_image(img0)
    img_ids = torch.cat([latent_ids, cond_ids], dim=1)
    cur_pil = tensor_to_pil(img0)
    frames = [cur_pil]
    for idx, inst in enumerate(instructions):
        prompt_embeds, text_ids = backend.get_prompt_embeds(inst)
        out_packed = backend.sample_euler(
            cur_packed, latent_ids, cond_ids, prompt_embeds, text_ids, num_steps=num_steps, seed=seed + idx * 1009, img_ids=img_ids
        )
        raw_pil = tensor_to_pil(backend.decode_packed(out_packed, latent_ids, h_lat, w_lat))
        cur_pil = emu_edit_blend(cur_pil, raw_pil, sigma=sigma, alpha=alpha)
        frames.append(cur_pil)
        if idx + 1 < len(instructions):
            _, cur_packed = backend.encode_image_packed(
                pil_to_tensor(cur_pil, width, height, backend.device, backend.vae.dtype)
            )
    return frames


def _lowpass_avg(z_32: torch.Tensor, kernel: int = 9) -> torch.Tensor:
    pad = kernel // 2
    return F.avg_pool2d(F.pad(z_32.float(), (pad, pad, pad, pad), mode="replicate"), kernel_size=kernel, stride=1)


@torch.no_grad()
def run_vae_lfa_chain(
    backend: Flux2KleinBackend,
    source_pil: Image.Image,
    instructions: Sequence[str],
    width: int = 512,
    height: int = 512,
    num_steps: int = 4,
    seed: int = 42,
    pixel_roundtrip: bool = True,
    alpha_mu: float = 0.95,
    alpha_sigma: float = 0.85,
    kernel: int = 9,
) -> List[Image.Image]:
    img0 = pil_to_tensor(source_pil, width, height, backend.device, backend.vae.dtype)
    _, cur_packed, latent_ids, cond_ids, h_lat, w_lat = backend.encode_image(img0)
    img_ids = torch.cat([latent_ids, cond_ids], dim=1)
    frames = [tensor_to_pil(img0)]

    def packed_to_z32(pk: torch.Tensor) -> torch.Tensor:
        z_norm = backend.unpack_latents(pk, latent_ids, h_lat, w_lat, dtype=backend.vae.dtype)
        return backend.pipe._unpatchify_latents(z_norm * backend.bn_std + backend.bn_mean).float()

    def z32_to_packed(z32: torch.Tensor) -> torch.Tensor:
        z_norm = (backend.pipe._patchify_latents(z32.to(backend.vae.dtype)) - backend.bn_mean) / backend.bn_std
        return backend.pipe._pack_latents(z_norm).to(backend.dtype)

    l0 = _lowpass_avg(packed_to_z32(cur_packed), kernel=kernel)
    m_mu = l0.mean(dim=(2, 3), keepdim=True)
    m_log_std = torch.log(l0.std(dim=(2, 3), keepdim=True).clamp(min=1e-6))

    for idx, inst in enumerate(instructions):
        prompt_embeds, text_ids = backend.get_prompt_embeds(inst)
        out_packed = backend.sample_euler(
            cur_packed, latent_ids, cond_ids, prompt_embeds, text_ids, num_steps=num_steps, seed=seed + idx * 1009, img_ids=img_ids
        )
        z_cur = packed_to_z32(out_packed)
        l_cur = _lowpass_avg(z_cur, kernel=kernel)
        h_cur = z_cur - l_cur
        mu_cur = l_cur.mean(dim=(2, 3), keepdim=True)
        std_cur = l_cur.std(dim=(2, 3), keepdim=True).clamp(min=1e-6)

        z_hat = m_mu + (torch.exp(m_log_std) / (std_cur + 1e-6)) * (l_cur - mu_cur) + h_cur if idx >= 1 else z_cur
        m_mu = alpha_mu * m_mu + (1.0 - alpha_mu) * mu_cur
        m_log_std = alpha_sigma * m_log_std + (1.0 - alpha_sigma) * torch.log(std_cur)

        aligned_packed = z32_to_packed(z_hat)
        out_pil = tensor_to_pil(backend.decode_packed(aligned_packed, latent_ids, h_lat, w_lat))
        frames.append(out_pil)
        if idx + 1 < len(instructions):
            if pixel_roundtrip:
                _, cur_packed = backend.encode_image_packed(
                    pil_to_tensor(out_pil, width, height, backend.device, backend.vae.dtype)
                )
            else:
                cur_packed = aligned_packed
    return frames


def _haar_dwt2d(x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    _, _, h, w = x.shape
    if (h % 2) or (w % 2):
        x = F.pad(x, (0, w % 2, 0, h % 2), mode="reflect")
    x00, x01 = x[:, :, 0::2, 0::2], x[:, :, 0::2, 1::2]
    x10, x11 = x[:, :, 1::2, 0::2], x[:, :, 1::2, 1::2]
    return 0.5 * (x00 + x01 + x10 + x11), (
        0.5 * (x00 - x01 + x10 - x11),
        0.5 * (x00 + x01 - x10 - x11),
        0.5 * (x00 - x01 - x10 + x11),
    )


def _haar_idwt2d(
    ll: torch.Tensor,
    details: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    orig_hw: Tuple[int, int],
) -> torch.Tensor:
    lh, hl, hh = details
    bsz, ch, h2, w2 = ll.shape
    out = torch.empty((bsz, ch, h2 * 2, w2 * 2), device=ll.device, dtype=ll.dtype)
    out[:, :, 0::2, 0::2] = 0.5 * (ll + lh + hl + hh)
    out[:, :, 0::2, 1::2] = 0.5 * (ll - lh + hl - hh)
    out[:, :, 1::2, 0::2] = 0.5 * (ll + lh - hl - hh)
    out[:, :, 1::2, 1::2] = 0.5 * (ll - lh - hl + hh)
    return out[:, :, : orig_hw[0], : orig_hw[1]]


def freqedit_wavelet_inject(
    v_pred_grid: torch.Tensor,
    v_ref_grid: torch.Tensor,
    base_alpha: float = 0.45,
    gamma: float = 1.0,
    levels: int = 2,
) -> torch.Tensor:
    vp, vr = v_pred_grid.float(), v_ref_grid.float()
    diff = (vp - vr).pow(2).sum(dim=1, keepdim=True).sqrt()
    dmin, dmax = diff.amin(dim=(2, 3), keepdim=True), diff.amax(dim=(2, 3), keepdim=True)
    dnorm = 1.0 - (diff - dmin) / (dmax - dmin + 1e-8)
    alpha_map = (base_alpha * (torch.exp(dnorm * gamma) - 1.0) / (math.e - 1.0)).clamp(0.0, 0.85)

    p_cur, r_cur = vp, vr
    p_details, r_details, shapes = [], [], []
    for _ in range(levels):
        shapes.append(p_cur.shape[-2:])
        p_cur, pd = _haar_dwt2d(p_cur)
        r_cur, rd = _haar_dwt2d(r_cur)
        p_details.append(pd)
        r_details.append(rd)

    rec = p_cur
    for lvl in reversed(range(levels)):
        am = F.interpolate(alpha_map, size=p_details[lvl][0].shape[-2:], mode="bilinear", align_corners=False)
        blended = tuple((1.0 - am) * a + am * b for a, b in zip(p_details[lvl], r_details[lvl]))
        rec = _haar_idwt2d(rec, blended, shapes[lvl])
    return rec.to(v_pred_grid.dtype)


@torch.no_grad()
def run_freqedit_chain(
    backend: Flux2KleinBackend,
    source_pil: Image.Image,
    instructions: Sequence[str],
    width: int = 512,
    height: int = 512,
    num_steps: int = 4,
    seed: int = 42,
    pixel_roundtrip: bool = True,
    inject_steps: int = 3,
    base_alpha: float = 0.45,
) -> List[Image.Image]:
    img0 = pil_to_tensor(source_pil, width, height, backend.device, backend.vae.dtype)
    _, cur_packed, latent_ids, cond_ids, h_lat, w_lat = backend.encode_image(img0)
    img_ids = torch.cat([latent_ids, cond_ids], dim=1)
    frames = [tensor_to_pil(img0)]
    bsz, n_tok, ch = cur_packed.shape
    sigmas = backend.get_sigmas(image_seq_len=n_tok, num_steps=num_steps)

    for idx, inst in enumerate(instructions):
        prompt_embeds, text_ids = backend.get_prompt_embeds(inst)
        gen = torch.Generator(device=backend.device).manual_seed(int(seed + idx * 1009))
        x = torch.randn((bsz, n_tok, ch), device=backend.device, dtype=torch.float32, generator=gen)
        for k in range(num_steps):
            s_cur, s_nxt = sigmas[k], sigmas[k + 1]
            v_pred = backend.predict_velocity(
                backend.student, x.to(backend.dtype), latent_ids, s_cur.expand(bsz), cur_packed, cond_ids, prompt_embeds, text_ids, img_ids=img_ids
            ).float()
            if k < inject_steps and float(s_cur.item()) > 1e-4:
                v_ref = (x - cur_packed.float()) / s_cur
                vp_g = backend.unpack_latents(v_pred, latent_ids, h_lat, w_lat)
                vr_g = backend.unpack_latents(v_ref, latent_ids, h_lat, w_lat)
                v_pred = backend.pipe._pack_latents(
                    freqedit_wavelet_inject(vp_g, vr_g, base_alpha=base_alpha, gamma=1.0, levels=2)
                ).float()
            x = x + (s_nxt - s_cur) * v_pred

        out_packed = x.to(backend.dtype)
        out_pil = tensor_to_pil(backend.decode_packed(out_packed, latent_ids, h_lat, w_lat))
        frames.append(out_pil)
        if idx + 1 < len(instructions):
            if pixel_roundtrip:
                _, cur_packed = backend.encode_image_packed(
                    pil_to_tensor(out_pil, width, height, backend.device, backend.vae.dtype)
                )
            else:
                cur_packed = out_packed
    return frames


if __name__ == "__main__":
    print(__doc__)
    print("This module has no CLI. Import it (from the repo root) and call one of:")
    print("  run_emu_edit_chain, run_vae_lfa_chain, run_freqedit_chain")
    print("e.g.  PYTHONPATH=. python -c 'from scripts.baselines import run_freqedit_chain'")
