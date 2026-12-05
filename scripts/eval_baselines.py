"""Training-free multi-turn stabilization baselines on FLUX.2-klein:
  1. Emu Edit (Sheynin et al., CVPR 2024): post-hoc RGB pixel thresholding (sigma=3.0, alpha=0.03).
  2. VAE-LFA (Wang et al., 2026): low-frequency latent EMA alignment (9x9 AvgPool, alpha_mu=0.95, alpha_sigma=0.85).
  3. FreqEdit (Liao et al., CVPR 2026): 2-level 2D Haar DWT high-frequency velocity injection.
"""
from __future__ import annotations

import math
from typing import List, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from forceedit.engine_flux2 import Flux2ForceEditEngine, m11_to_pil, pil_to_m11


def emu_edit_blend(
    prev_pil: Image.Image,
    cur_pil: Image.Image,
    sigma: float = 3.0,
    alpha: float = 0.03,
) -> Image.Image:
    """Revert pixels whose Gaussian-blurred L1 difference from `prev_pil` is below `alpha`."""
    a = np.asarray(prev_pil.convert("RGB"), dtype=np.float32) / 255.0
    b = np.asarray(cur_pil.convert("RGB"), dtype=np.float32) / 255.0
    diff = np.mean(np.abs(b - a), axis=-1)
    k = int(2 * round(3 * sigma) + 1)
    diff_blur = cv2.GaussianBlur(diff, (k, k), sigmaX=sigma, sigmaY=sigma)
    mask = (diff_blur >= alpha).astype(np.float32)[..., None]
    out = mask * b + (1.0 - mask) * a
    return Image.fromarray((out * 255.0).round().clip(0, 255).astype(np.uint8))


@torch.no_grad()
def run_emu_edit_chain(
    engine: Flux2ForceEditEngine,
    source_pil: Image.Image,
    instructions: Sequence[str],
    width: int = 512,
    height: int = 512,
    num_steps: int = 4,
    seed: int = 42,
    sigma: float = 3.0,
    alpha: float = 0.03,
) -> List[Image.Image]:
    img0_m11 = pil_to_m11(source_pil, width, height, engine.device, engine.vae.dtype)
    cur_packed, latent_ids, cond_ids, h_lat, w_lat = engine.encode_image_to_packed(img0_m11)
    cur_pil = m11_to_pil(img0_m11)
    frames = [cur_pil]
    for idx, inst in enumerate(instructions):
        pe, ti = engine.get_prompt_embeds(inst)
        out_packed = engine.edit_once_packed(
            cur_packed, latent_ids, cond_ids, pe, ti, num_steps=num_steps, seed=seed + idx * 1009
        )
        raw_pil = m11_to_pil(engine.decode_packed_to_m11(out_packed, latent_ids, h_lat, w_lat))
        blended_pil = emu_edit_blend(cur_pil, raw_pil, sigma=sigma, alpha=alpha)
        frames.append(blended_pil)
        cur_pil = blended_pil
        if idx + 1 < len(instructions):
            next_m11 = pil_to_m11(cur_pil, width, height, engine.device, engine.vae.dtype)
            cur_packed, _, _, _, _ = engine.encode_image_to_packed(next_m11)
    return frames


def _vae_lfa_lowpass(z_32: torch.Tensor, kernel: int = 9) -> torch.Tensor:
    pad = kernel // 2
    z_pad = F.pad(z_32.float(), (pad, pad, pad, pad), mode="replicate")
    return F.avg_pool2d(z_pad, kernel_size=kernel, stride=1)


@torch.no_grad()
def run_vae_lfa_chain(
    engine: Flux2ForceEditEngine,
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
    img0_m11 = pil_to_m11(source_pil, width, height, engine.device, engine.vae.dtype)
    cur_packed, latent_ids, cond_ids, h_lat, w_lat = engine.encode_image_to_packed(img0_m11)
    frames = [m11_to_pil(img0_m11)]

    def packed_to_z32(pk: torch.Tensor) -> torch.Tensor:
        z_norm = engine.pipe._unpack_latents_with_ids(pk.to(engine.vae.dtype), latent_ids, h_lat, w_lat)
        z_pat = z_norm * engine.bn_std.to(z_norm.dtype) + engine.bn_mean.to(z_norm.dtype)
        return engine.pipe._unpatchify_latents(z_pat).float()

    def z32_to_packed(z32: torch.Tensor) -> torch.Tensor:
        z_pat = engine.pipe._patchify_latents(z32.to(engine.vae.dtype))
        z_norm = (z_pat - engine.bn_mean.to(z_pat.dtype)) / engine.bn_std.to(z_pat.dtype)
        return engine.pipe._pack_latents(z_norm).to(engine.dtype)

    z0_32 = packed_to_z32(cur_packed)
    l0 = _vae_lfa_lowpass(z0_32, kernel=kernel)
    m_mu = l0.mean(dim=(2, 3), keepdim=True)
    m_log_std = torch.log(l0.std(dim=(2, 3), keepdim=True).clamp(min=1e-6))

    for idx, inst in enumerate(instructions):
        pe, ti = engine.get_prompt_embeds(inst)
        out_packed = engine.edit_once_packed(
            cur_packed, latent_ids, cond_ids, pe, ti, num_steps=num_steps, seed=seed + idx * 1009
        )
        z_cur = packed_to_z32(out_packed)
        l_cur = _vae_lfa_lowpass(z_cur, kernel=kernel)
        h_cur = z_cur - l_cur
        mu_cur = l_cur.mean(dim=(2, 3), keepdim=True)
        std_cur = l_cur.std(dim=(2, 3), keepdim=True).clamp(min=1e-6)

        if idx >= 1:
            l_align = m_mu + (torch.exp(m_log_std) / (std_cur + 1e-6)) * (l_cur - mu_cur)
            z_hat = l_align + h_cur
        else:
            z_hat = z_cur

        m_mu = alpha_mu * m_mu + (1.0 - alpha_mu) * mu_cur
        m_log_std = alpha_sigma * m_log_std + (1.0 - alpha_sigma) * torch.log(std_cur)

        aligned_packed = z32_to_packed(z_hat)
        out_pil = m11_to_pil(engine.decode_packed_to_m11(aligned_packed, latent_ids, h_lat, w_lat))
        frames.append(out_pil)
        if idx + 1 < len(instructions):
            if pixel_roundtrip:
                next_m11 = pil_to_m11(out_pil, width, height, engine.device, engine.vae.dtype)
                cur_packed, _, _, _, _ = engine.encode_image_to_packed(next_m11)
            else:
                cur_packed = aligned_packed
    return frames


def _haar_dwt2d(x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    _, _, h, w = x.shape
    pad_h, pad_w = h % 2, w % 2
    if pad_h or pad_w:
        x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
    x00, x01 = x[:, :, 0::2, 0::2], x[:, :, 0::2, 1::2]
    x10, x11 = x[:, :, 1::2, 0::2], x[:, :, 1::2, 1::2]
    ll = 0.5 * (x00 + x01 + x10 + x11)
    lh = 0.5 * (x00 - x01 + x10 - x11)
    hl = 0.5 * (x00 + x01 - x10 - x11)
    hh = 0.5 * (x00 - x01 - x10 + x11)
    return ll, (lh, hl, hh)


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
    dmin = diff.amin(dim=(2, 3), keepdim=True)
    dmax = diff.amax(dim=(2, 3), keepdim=True)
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
        pd, rd = p_details[lvl], r_details[lvl]
        am = F.interpolate(alpha_map, size=pd[0].shape[-2:], mode="bilinear", align_corners=False)
        blended = tuple((1.0 - am) * a + am * b for a, b in zip(pd, rd))
        rec = _haar_idwt2d(rec, blended, shapes[lvl])
    return rec.to(v_pred_grid.dtype)


@torch.no_grad()
def run_freqedit_chain(
    engine: Flux2ForceEditEngine,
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
    img0_m11 = pil_to_m11(source_pil, width, height, engine.device, engine.vae.dtype)
    cur_packed, latent_ids, cond_ids, h_lat, w_lat = engine.encode_image_to_packed(img0_m11)
    frames = [m11_to_pil(img0_m11)]
    bsz, n_tok, ch = cur_packed.shape
    sigmas = engine.get_sigmas(image_seq_len=n_tok, num_steps=num_steps)

    for idx, inst in enumerate(instructions):
        pe, ti = engine.get_prompt_embeds(inst)
        gen = torch.Generator(device=engine.device).manual_seed(int(seed + idx * 1009))
        x = torch.randn((bsz, n_tok, ch), device=engine.device, dtype=torch.float32, generator=gen)
        for k in range(num_steps):
            s_cur, s_nxt = sigmas[k], sigmas[k + 1]
            v_pred = engine.predict_velocity(
                engine.student, x.to(engine.dtype), latent_ids, s_cur.expand(bsz), cur_packed, cond_ids, pe, ti
            ).float()
            if k < inject_steps and float(s_cur.item()) > 1e-4:
                v_ref = (x - cur_packed.float()) / s_cur
                vp_grid = engine.pipe._unpack_latents_with_ids(v_pred, latent_ids, h_lat, w_lat)
                vr_grid = engine.pipe._unpack_latents_with_ids(v_ref, latent_ids, h_lat, w_lat)
                v_corr_grid = freqedit_wavelet_inject(vp_grid, vr_grid, base_alpha=base_alpha, gamma=1.0, levels=2)
                v_pred = engine.pipe._pack_latents(v_corr_grid).float()
            x = x + (s_nxt - s_cur) * v_pred

        out_packed = x.to(engine.dtype)
        out_pil = m11_to_pil(engine.decode_packed_to_m11(out_packed, latent_ids, h_lat, w_lat))
        frames.append(out_pil)
        if idx + 1 < len(instructions):
            if pixel_roundtrip:
                next_m11 = pil_to_m11(out_pil, width, height, engine.device, engine.vae.dtype)
                cur_packed, _, _, _, _ = engine.encode_image_to_packed(next_m11)
            else:
                cur_packed = out_packed
    return frames
