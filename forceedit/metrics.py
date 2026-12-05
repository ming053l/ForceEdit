"""Quantitative multi-turn preservation metrics and contact-strip visualization."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F


def pil_to_u8(im: Image.Image) -> np.ndarray:
    return np.asarray(im.convert("RGB"), dtype=np.uint8)


def rgb_to_lab_f32(u8: np.ndarray) -> np.ndarray:
    """Convert RGB uint8 -> standard CIE Lab float32 (L in [0, 100], a/b in [-128, 127])."""
    lab_u8 = cv2.cvtColor(u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    l_ch = lab_u8[..., 0] * (100.0 / 255.0)
    a_ch = lab_u8[..., 1] - 128.0
    b_ch = lab_u8[..., 2] - 128.0
    return np.stack([l_ch, a_ch, b_ch], axis=-1)


def delta_e_lab(a_u8: np.ndarray, b_u8: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    """Mean Euclidean CIE Lab color distance DeltaE (optionally masked)."""
    la = rgb_to_lab_f32(a_u8)
    lb = rgb_to_lab_f32(b_u8)
    de = np.sqrt(np.sum((la - lb) ** 2, axis=-1))
    if mask is not None:
        m = mask.astype(np.float32)
        if m.sum() < 1.0:
            return float("nan")
        return float((de * m).sum() / m.sum())
    return float(de.mean())


def psnr_u8(a_u8: np.ndarray, b_u8: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    """Peak signal-to-noise ratio in dB over uint8 RGB arrays (optionally masked)."""
    diff = (a_u8.astype(np.float32) - b_u8.astype(np.float32)) ** 2
    if mask is not None:
        m = mask.astype(np.float32)[..., None]
        denom = m.sum() * 3.0
        if denom < 1.0:
            return float("nan")
        mse = float((diff * m).sum() / denom)
    else:
        mse = float(diff.mean())
    if mse <= 1e-10:
        return 60.0
    return float(10.0 * math.log10((255.0 ** 2) / mse))


def compute_gt_keep_and_edit_masks(
    src_u8: np.ndarray,
    gt_u8: np.ndarray,
    de_thresh: float = 7.0,
    erode_px: int = 15,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute conservative untouched-region and edited-region masks from aligned (I_0, I_gt)."""
    la = rgb_to_lab_f32(src_u8)
    lb = rgb_to_lab_f32(gt_u8)
    de = np.sqrt(np.sum((la - lb) ** 2, axis=-1))
    raw_keep = (de < de_thresh).astype(np.uint8)
    raw_edit = (de >= de_thresh * 1.5).astype(np.uint8)
    k_keep = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_px, erode_px))
    k_edit = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    keep_mask = cv2.erode(raw_keep, k_keep)
    edit_mask = cv2.morphologyEx(raw_edit, cv2.MORPH_OPEN, k_edit)
    return keep_mask.astype(np.float32), edit_mask.astype(np.float32)


class PerceptualMetricSuite:
    """GPU-accelerated LPIPS (AlexNet) + DINOv2-base cosine distance."""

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
    def dino_embed(self, im_pil: Image.Image) -> torch.Tensor:
        inp = self.dino_proc(images=im_pil.convert("RGB"), return_tensors="pt")
        pv = inp["pixel_values"].to(self.device)
        out = self.dino_model(pixel_values=pv)
        cls = out.last_hidden_state[:, 0]
        return F.normalize(cls.float(), dim=-1)

    @torch.no_grad()
    def dino_dist(self, a_pil: Image.Image, b_pil: Image.Image) -> float:
        ea = self.dino_embed(a_pil)
        eb = self.dino_embed(b_pil)
        return float(1.0 - (ea * eb).sum().item())


def save_turn_strip(
    images: Sequence[Image.Image],
    labels: Sequence[str],
    out_path: str | Path,
    tile_h: int = 384,
    pad: int = 6,
) -> None:
    """Save a horizontal contact strip of multi-turn outputs with captions."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header_h = 34
    resized = []
    for im in images:
        w, h = im.size
        nw = max(1, int(round(w * tile_h / h)))
        resized.append(im.convert("RGB").resize((nw, tile_h), Image.LANCZOS))
    total_w = sum(im.size[0] for im in resized) + pad * (len(resized) + 1)
    total_h = tile_h + header_h + pad * 2
    canvas = Image.new("RGB", (total_w, total_h), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    x = pad
    for im, lbl in zip(resized, labels):
        canvas.paste(im, (x, header_h + pad))
        draw.text((x + 4, 8), lbl[:38], fill=(240, 240, 245))
        x += im.size[0] + pad
    canvas.save(out_path, quality=92)
