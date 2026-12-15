"""Quantitative reference and perceptual evaluation metrics for multi-turn editing."""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from .image_ops import rgb_to_lab


def psnr(a_u8: np.ndarray, b_u8: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    """Peak signal-to-noise ratio (dB) on uint8 RGB arrays (optionally masked)."""
    diff = (a_u8.astype(np.float32) - b_u8.astype(np.float32)) ** 2
    if mask is not None:
        m = np.asarray(mask, dtype=np.float32).squeeze()[..., None]
        denom = float(m.sum()) * 3.0
        if denom < 1.0:
            return float("nan")
        mse = float((diff * m).sum() / denom)
    else:
        mse = float(diff.mean())
    return 60.0 if mse <= 1e-10 else float(10.0 * math.log10((255.0 ** 2) / mse))


def delta_e_lab(a_u8: np.ndarray, b_u8: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    """Mean Euclidean CIE Lab color distance DeltaE (optionally masked)."""
    d = rgb_to_lab(a_u8) - rgb_to_lab(b_u8)
    de = np.sqrt(d[..., 0] * d[..., 0] + d[..., 1] * d[..., 1] + d[..., 2] * d[..., 2], dtype=np.float32)
    if mask is not None:
        m = np.asarray(mask, dtype=np.float32).squeeze()
        denom = float(m.sum())
        if denom < 1.0:
            return float("nan")
        return float((de * m).sum() / denom)
    return float(de.mean())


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
