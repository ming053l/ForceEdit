"""Quantitative reference and perceptual evaluation metrics for multi-turn editing."""
from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from .image_ops import rgb_to_lab


def _prepare_mask(mask: np.ndarray, spatial_shape: Tuple[int, int]) -> Tuple[Optional[np.ndarray], float]:
    """Validate and normalize a spatial mask to float64 `(H, W)` in `[0, 1]` and return `(weights, weight_sum)`.

    Returns `(None, 0.0)` when the mask is empty (zero total weight or zero spatial area).
    """
    if isinstance(mask, torch.Tensor):
        mask = mask.detach().cpu().numpy()
    raw = np.asarray(mask)
    if np.iscomplexobj(raw):
        raise ValueError("mask must be real-valued.")
    m = raw.astype(np.float64, copy=False)
    h, w = spatial_shape
    if m.shape == (h, w):
        pass
    elif m.ndim == 3 and m.shape == (h, w, 1):
        m = m[:, :, 0]
    elif m.ndim == 3 and m.shape == (1, h, w):
        m = m[0, :, :]
    elif m.ndim == 4 and m.shape == (1, 1, h, w):
        m = m[0, 0, :, :]
    elif m.ndim == 4 and m.shape == (1, h, w, 1):
        m = m[0, :, :, 0]
    else:
        raise ValueError(
            f"mask shape {tuple(m.shape)} is incompatible with image spatial shape {(h, w)}."
        )

    if m.size == 0:
        return None, 0.0

    m_min = float(m.min())
    m_max = float(m.max())
    if not (math.isfinite(m_min) and math.isfinite(m_max)):
        raise ValueError("mask must contain only finite values.")
    if m_min < 0.0:
        raise ValueError(f"mask must be non-negative, got minimum {m_min}.")
    if m_max == 0.0:
        return None, 0.0

    if m_max != 1.0:
        m = m / m_max
    weight_sum = float(m.sum(dtype=np.float64))
    if weight_sum <= 0.0:
        return None, 0.0
    return m, weight_sum


def psnr(a_u8: np.ndarray, b_u8: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    """Peak signal-to-noise ratio (dB) on uint8 RGB arrays (optionally masked)."""
    a = np.asarray(a_u8)
    b = np.asarray(b_u8)
    if a.shape != b.shape:
        raise ValueError(f"Input arrays must have matching shapes, got {a.shape} and {b.shape}.")
    if a.ndim == 3:
        spatial_shape = (a.shape[0], a.shape[1])
        channels = a.shape[2]
        if channels == 0:
            return float("nan")
    elif a.ndim == 2:
        spatial_shape = (a.shape[0], a.shape[1])
        channels = 1
    else:
        raise ValueError(f"Expected 2D (H, W) or 3D (H, W, C) arrays, got shape {a.shape}.")

    m: Optional[np.ndarray] = None
    weight_sum = 0.0
    if mask is not None:
        m, weight_sum = _prepare_mask(mask, spatial_shape)
        if m is None:
            return float("nan")
    if a.size == 0:
        return float("nan")

    is_u8 = a.dtype == np.uint8 and b.dtype == np.uint8
    if is_u8:
        diff = a.astype(np.float32) - b.astype(np.float32)
        diff *= diff
    else:
        diff = a.astype(np.float64) - b.astype(np.float64)
        diff *= diff

    if m is not None:
        if is_u8:
            if diff.ndim == 3:
                err_px = (
                    diff[..., 0] + diff[..., 1] + diff[..., 2]
                    if channels == 3
                    else diff.sum(axis=-1, dtype=np.float64)
                )
            else:
                err_px = diff
            mse = float(np.sum(err_px * m, dtype=np.float64) / (weight_sum * channels))
        else:
            nz = m > 0.0
            err_nz = diff[nz].sum(axis=-1, dtype=np.float64) if diff.ndim == 3 else diff[nz]
            mse = float(np.dot(err_nz, m[nz]) / (weight_sum * channels))
    else:
        mse = float(diff.mean(dtype=np.float64))
    return 60.0 if mse <= 1e-10 else float(10.0 * math.log10((255.0 ** 2) / mse))


def delta_e_lab(a_u8: np.ndarray, b_u8: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    """Mean Euclidean CIE Lab color distance DeltaE (optionally masked)."""
    a = np.asarray(a_u8)
    b = np.asarray(b_u8)
    if a.shape != b.shape:
        raise ValueError(f"Input arrays must have matching shapes, got {a.shape} and {b.shape}.")
    if a.ndim != 3 or a.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB arrays, got shape {a.shape}.")

    spatial_shape = (a.shape[0], a.shape[1])
    m: Optional[np.ndarray] = None
    weight_sum = 0.0
    if mask is not None:
        m, weight_sum = _prepare_mask(mask, spatial_shape)
        if m is None:
            return float("nan")
    if a.size == 0:
        return float("nan")

    d = rgb_to_lab(a) - rgb_to_lab(b)
    de = np.sqrt(d[..., 0] * d[..., 0] + d[..., 1] * d[..., 1] + d[..., 2] * d[..., 2], dtype=np.float32)
    if m is not None:
        return float(np.sum(de * m, dtype=np.float64) / weight_sum)
    return float(de.mean(dtype=np.float64))


class PerceptualMetrics:
    """GPU-accelerated LPIPS (AlexNet) and DINOv2-base cosine distance."""

    def __init__(self, device: str = "cuda", dinov2_model_id: str = "facebook/dinov2-base"):
        import lpips
        from transformers import AutoImageProcessor, AutoModel

        self.device = torch.device(device)
        self.lpips_fn = lpips.LPIPS(net="alex").to(self.device).eval()
        self.lpips_fn.requires_grad_(False)

        self.dino_proc = AutoImageProcessor.from_pretrained(dinov2_model_id)
        self.dino_model = AutoModel.from_pretrained(dinov2_model_id).to(self.device).eval()
        self.dino_model.requires_grad_(False)

    @torch.no_grad()
    def lpips_dist(self, a_u8: np.ndarray, b_u8: np.ndarray) -> float:
        ta = torch.from_numpy(a_u8).permute(2, 0, 1).unsqueeze(0).float().to(self.device) / 127.5 - 1.0
        tb = torch.from_numpy(b_u8).permute(2, 0, 1).unsqueeze(0).float().to(self.device) / 127.5 - 1.0
        return float(self.lpips_fn(ta, tb).item())

    @torch.no_grad()
    def dino_dist(self, a_pil: Image.Image, b_pil: Image.Image) -> float:
        pv = self.dino_proc(
            images=[a_pil.convert("RGB"), b_pil.convert("RGB")], return_tensors="pt"
        )["pixel_values"].to(self.device)
        feats = F.normalize(self.dino_model(pixel_values=pv).last_hidden_state[:, 0].float(), dim=-1)
        return float(1.0 - (feats[0] * feats[1]).sum().item())
