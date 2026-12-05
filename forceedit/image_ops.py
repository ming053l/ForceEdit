"""Shared image, color-space, tensor-conversion, and visualization helpers."""
from __future__ import annotations

import io
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch


def pil_to_rgb_u8(image: Image.Image) -> np.ndarray:
    """Convert PIL Image to `(H, W, 3)` uint8 RGB numpy array."""
    return np.asarray(image.convert("RGB"), dtype=np.uint8)


def rgb_to_lab(rgb_u8: np.ndarray) -> np.ndarray:
    """Convert `(H, W, 3)` uint8 RGB to float32 CIE Lab (`L` in [0, 100], `a/b` in [-128, 127])."""
    # In-place scaling avoids extra HxWx3 copies from np.stack.
    lab = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 0] *= np.float32(100.0 / 255.0)
    lab[..., 1:] -= np.float32(128.0)
    return lab


def rgb_tensor_to_lab(rgb: torch.Tensor, value_range: str = "-1_1") -> torch.Tensor:
    """Pure-PyTorch vectorized D65 sRGB -> CIE L*a*b* on `(B, 3, H, W)` tensors (zero CPU sync).

    Args:
        rgb: Float tensor of shape `(B, 3, H, W)`.
        value_range: `"-1_1"` for tensors in `[-1, 1]` (VAE outputs) or `"0_1"` for `[0, 1]`.

    Returns:
        Float32 CIE Lab tensor of shape `(B, 3, H, W)` with `L* in [0, 100]` and `a*, b* in [-128, 127]`.
    """
    x = rgb.float()
    if value_range == "-1_1":
        x = (x + 1.0) * 0.5
    x = x.clamp(0.0, 1.0)

    # Exact sRGB inverse companding (IEC 61966-2-1)
    lin = torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055).clamp(min=0.0).pow(2.4))

    r, g, b = lin[:, 0], lin[:, 1], lin[:, 2]
    # D65 sRGB -> CIE XYZ normalized by reference white (Xn=0.95047, Yn=1.0, Zn=1.08883)
    x_n = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) * (1.0 / 0.95047)
    y_n = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
    z_n = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) * (1.0 / 1.08883)

    eps = 216.0 / 24389.0  # (6/29)^3 = 0.00885645...
    kappa = 24389.0 / 27.0  # (29/3)^3

    def _f(t: torch.Tensor) -> torch.Tensor:
        return torch.where(t > eps, t.clamp(min=eps).pow(1.0 / 3.0), (kappa * t + 16.0) / 116.0)

    fx, fy, fz = _f(x_n), _f(y_n), _f(z_n)
    l_star = 116.0 * fy - 16.0
    a_star = 500.0 * (fx - fy)
    b_star = 200.0 * (fy - fz)
    return torch.stack((l_star, a_star, b_star), dim=1)


def quantize_tensor_u8(tensor: torch.Tensor) -> torch.Tensor:
    """Bit-exact 8-bit PNG quantization in `[-1, 1]` directly on tensor device (zero CPU bounce)."""
    return (((tensor.float().clamp(-1.0, 1.0) + 1.0) * 127.5).round().clamp(0.0, 255.0) / 127.5) - 1.0


def pil_to_tensor(
    image: Image.Image,
    width: int,
    height: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    center_crop: bool = True,
) -> torch.Tensor:
    """Resize PIL image to `(width, height)` and convert to `(1, 3, H, W)` tensor in `[-1, 1]`."""
    img = image.convert("RGB")
    if img.size != (width, height):
        if center_crop:
            w0, h0 = img.size
            scale = max(width / w0, height / h0)
            nw, nh = int(round(w0 * scale)), int(round(h0 * scale))
            img = img.resize((nw, nh), Image.LANCZOS)
            left, top = max(0, (nw - width) // 2), max(0, (nh - height) // 2)
            img = img.crop((left, top, left + width, top + height))
        else:
            img = img.resize((width, height), Image.LANCZOS)
    arr = np.asarray(img, dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=dtype)


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    """Convert `(1, 3, H, W)` tensor in `[-1, 1]` to RGB PIL Image."""
    x = tensor[0].detach().float().clamp(-1.0, 1.0)
    arr = ((x.permute(1, 2, 0).cpu().numpy() + 1.0) * 127.5).round().clip(0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def jpeg_roundtrip(image: Image.Image, quality: int = 90) -> Image.Image:
    """Simulate lossy JPEG save/reload between turns."""
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def save_turn_strip(
    images: Sequence[Image.Image],
    labels: Sequence[str],
    out_path: str | Path,
    tile_h: int = 384,
    pad: int = 6,
) -> None:
    """Render a horizontal multi-turn contact strip with header captions."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header_h = 34
    resized = [
        im.convert("RGB").resize((max(1, int(round(im.size[0] * tile_h / im.size[1]))), tile_h), Image.LANCZOS)
        for im in images
    ]
    total_w = sum(im.size[0] for im in resized) + pad * (len(resized) + 1)
    total_h = tile_h + header_h + pad * 2
    canvas = Image.new("RGB", (total_w, total_h), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    x = pad
    for im, label in zip(resized, labels):
        canvas.paste(im, (x, header_h + pad))
        draw.text((x + 4, 8), label[:38], fill=(240, 240, 245))
        x += im.size[0] + pad
    canvas.save(out_path, quality=92)
