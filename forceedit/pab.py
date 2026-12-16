"""Progressive Anchor Blending (PAB): zero-extra-token progressive anchoring.

Maintains a single progressive anchor initialized to the clean origin `z_0`:
  1. Pre-denoiser conditioning blend (Eq. 5, zero extra tokens):
         z_cond^(e) = (1 - lambda_anchor) * z_{e-1} + lambda_anchor * z_anchor^(e-1)
  2. In-denoiser Blended-Flow ODE anchoring (Eq. 6, late steps K-2 and K-1):
         x_{k+1} <- alpha_e * x_{k+1} + (1 - alpha_e) * x_geo(sigma_{k+1})
         v_theta <- (1 - beta_flow * (1 - alpha_e)) * v_theta + beta_flow * (1 - alpha_e) * v_anchor
  3. Dual-reference guarded local anchor update (Eqs. 7-8, unless global reset fires):
         alpha_e = Pool(M(min(d_prev, d_anchor)))
         z_anchor^(e) = (1 - alpha_e) * z_anchor^(e-1) + alpha_e * z_e
  4. Global-edit reset gate:
         if area(DeltaE > 12.0) > 0.55 or median_shift > 14.0:  z_anchor^(e) <- z_e
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from .config import PABConfig
from .image_ops import pil_to_rgb_u8, rgb_tensor_to_lab, rgb_to_lab

# Cached tiny static kernels keyed by (device, key) to avoid per-turn allocations.
_KERNEL_CACHE: Dict[Tuple[torch.device, str], Any] = {}



# Soft-mask confidences below this are treated as exactly 0: unchanged regions then stay bit-exact in the
# anchor (instead of creeping ~0.3%/turn toward each candidate) and no-edit turns take the zero-decode path.
SOFT_MASK_FLOOR = 0.01

def _get_static_kernels(device: torch.device) -> Dict[str, torch.Tensor]:
    key = (device, "latent_pab_v1")
    if key not in _KERNEL_CACHE:
        # 1D Gaussian sigma=0.7 (ksize=3) matching cv2.GaussianBlur(..., (3, 3), 0.7)
        g07 = torch.tensor([math.exp(-0.5 / (0.7 ** 2)), 1.0, math.exp(-0.5 / (0.7 ** 2))], device=device, dtype=torch.float32)
        g07 = g07 / g07.sum()
        # 1D binomial kernel matching cv2.GaussianBlur(..., (3, 3), 0)
        g00 = torch.tensor([0.25, 0.50, 0.25], device=device, dtype=torch.float32)
        sobel_x = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=device, dtype=torch.float32
        ) / 8.0
        sobel_xy = torch.stack((sobel_x, sobel_x.t()), dim=0).view(1, 2, 1, 3, 3)
        # 8-neighbor box for exact min_tokens=2 connected-component pruning
        ones_3x3 = torch.ones((1, 1, 3, 3), device=device, dtype=torch.float32)
        # 4-neighbor cross matching cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        cross_3x3 = torch.tensor(
            [[[[0.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 0.0]]]], device=device, dtype=torch.float32
        )
        _KERNEL_CACHE[key] = {
            "g07_h": g07.view(1, 1, 1, 3),
            "g07_v": g07.view(1, 1, 3, 1),
            "g00_h": g00.view(1, 1, 1, 3),
            "g00_v": g00.view(1, 1, 3, 1),
            "sobel_xy": sobel_xy,
            "ones_3x3": ones_3x3,
            "cross_3x3": cross_3x3,
        }
    return _KERNEL_CACHE[key]


def _gaussian_1d_kernel(ksize: int, sigma: float, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    k = int(ksize) | 1
    sig = float(sigma) if sigma > 0 else 0.3 * ((k - 1) * 0.5 - 1.0) + 0.8
    ckey = (device, f"g1d_{k}_{sig:.4f}")
    if ckey not in _KERNEL_CACHE:
        half = k // 2
        xs = torch.arange(-half, half + 1, device=device, dtype=torch.float32)
        w = torch.exp(-0.5 * (xs / sig).pow(2))
        w = w / w.sum()
        _KERNEL_CACHE[ckey] = (w.view(1, 1, 1, k), w.view(1, 1, k, 1))
    return _KERNEL_CACHE[ckey]


def _separable_blur_2d(x: torch.Tensor, k_h: torch.Tensor, k_v: torch.Tensor) -> torch.Tensor:
    """Separable 2D Gaussian convolution with replicate border padding on `(1, 1, H, W)`."""
    pad_w = k_h.shape[-1] // 2
    pad_h = k_v.shape[-2] // 2
    out = F.conv2d(F.pad(x, (pad_w, pad_w, 0, 0), mode="replicate"), k_h)
    out = F.conv2d(F.pad(out, (0, 0, pad_h, pad_h), mode="replicate"), k_v)
    return out


def _filter_cc_lut(raw_u8: np.ndarray, min_px: int) -> np.ndarray:
    """O(H*W) vectorized connected-component area filter via LUT indexing."""
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(raw_u8, connectivity=8)
    if n_lbl <= 1:
        return np.zeros_like(raw_u8)
    keep = stats[:, cv2.CC_STAT_AREA] >= min_px
    keep[0] = False
    return keep[labels].astype(np.uint8)


def _centered_lab_dist_np(diff: np.ndarray, med: Optional[np.ndarray] = None) -> np.ndarray:
    """Compute median-centered per-pixel CIE Lab Euclidean distance."""
    if med is None:
        sub = diff[::4, ::4] if (diff.shape[0] >= 128 and diff.shape[1] >= 128) else diff
        med = np.median(sub.reshape(-1, 3), axis=0)
    d0 = diff[..., 0] - med[0]
    d1 = diff[..., 1] - med[1]
    d2 = diff[..., 2] - med[2]
    return np.sqrt(d0 * d0 + d1 * d1 + d2 * d2, dtype=np.float32)


def _dist_to_mask_np(
    dist: np.ndarray,
    height: int,
    width: int,
    h_lat: int,
    w_lat: int,
    de_thresh: float = 8.5,
    min_area_frac: float = 0.0002,
    dilate_px: int = 24,
    feather_px: int = 21,
    soft_mask: bool = False,
    soft_temp: float = 1.5,
) -> Tuple[np.ndarray, np.ndarray, torch.Tensor]:
    """Convert a per-pixel CIE Lab distance map into `(dilated_px, soft_px, turn_lat_2d)`."""
    smoothed = cv2.GaussianBlur(dist, (3, 3), 0.8)
    if soft_mask:
        z = np.clip((smoothed - de_thresh) / max(1e-4, soft_temp), -20.0, 20.0)
        soft_px = (1.0 / (1.0 + np.exp(-z))).astype(np.float32)
        if feather_px > 1:
            fk = feather_px | 1
            soft_px = cv2.GaussianBlur(soft_px, (fk, fk), 0)
        soft_px[soft_px < SOFT_MASK_FLOOR] = 0.0
        dilated = (soft_px > 0.1).astype(np.float32)
    else:
        raw = (smoothed > de_thresh).astype(np.uint8)
        min_px = max(16, int(height * width * min_area_frac))
        clean = _filter_cc_lut(raw, min_px)
        if clean.any():
            if dilate_px >= 2:
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px, dilate_px))
                dilated = cv2.dilate(clean, kernel).astype(np.float32)
            else:
                dilated = clean.astype(np.float32)
            if feather_px > 1:
                soft_px = cv2.GaussianBlur(dilated, (feather_px | 1, feather_px | 1), 0)
            else:
                soft_px = dilated
        else:
            dilated = np.zeros((height, width), dtype=np.float32)
            soft_px = dilated

    turn_lat_2d = F.interpolate(
        torch.from_numpy(soft_px).unsqueeze(0).unsqueeze(0),
        size=(h_lat, w_lat),
        mode="area",
    )
    return dilated, soft_px, turn_lat_2d


def _lab_diff_to_mask_np(
    diff: np.ndarray,
    height: int,
    width: int,
    h_lat: int,
    w_lat: int,
    de_thresh: float = 8.5,
    min_area_frac: float = 0.0002,
    dilate_px: int = 24,
    feather_px: int = 21,
    soft_mask: bool = False,
    soft_temp: float = 1.5,
    med: Optional[np.ndarray] = None,
    diff_anc: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, torch.Tensor]:
    """Compute drift-invariant Lab edit mask from `diff = cur_lab - prev_lab` (optionally dual-ref)."""
    dist = _centered_lab_dist_np(diff, med=med)
    if diff_anc is not None:
        dist = np.minimum(dist, _centered_lab_dist_np(diff_anc))
    return _dist_to_mask_np(
        dist,
        height=height,
        width=width,
        h_lat=h_lat,
        w_lat=w_lat,
        de_thresh=de_thresh,
        min_area_frac=min_area_frac,
        dilate_px=dilate_px,
        feather_px=feather_px,
        soft_mask=soft_mask,
        soft_temp=soft_temp,
    )


def detect_lab_dual_edit_mask(
    prev_pil: Image.Image,
    anc_pil: Image.Image,
    cur_pil: Image.Image,
    height: int,
    width: int,
    h_lat: int,
    w_lat: int,
    de_thresh: float = 8.5,
    min_area_frac: float = 0.0002,
    dilate_px: int = 24,
    feather_px: int = 21,
    raw_de_thresh: float = 12.0,
    area_thresh: float = 0.55,
    med_de_thresh: float = 14.0,
    soft_mask: bool = False,
    soft_temp: float = 1.5,
) -> Tuple[torch.Tensor, bool, np.ndarray]:
    """Eq. (7) dual-reference guarded CIE Lab edit-mask detector & global reset gate.

    A pixel counts as edited only if its median-centered Lab color differs from BOTH the
    previous output (`d_prev`) and the progressive anchor (`d_anchor`), rejecting keep-turn
    oscillations and reversions back toward the anchor.

    Returns:
        `(turn_lat_2d, is_reset, soft_px)` with shapes `(1, 1, h_lat, w_lat)`, `bool`, `(H, W)`.
    """
    cur_lab = rgb_to_lab(pil_to_rgb_u8(cur_pil))
    prev_lab = rgb_to_lab(pil_to_rgb_u8(prev_pil))
    diff_prev = cur_lab - prev_lab
    is_reset, _, _, med_vec = _check_global_reset_from_diff_np(
        diff_prev,
        raw_de_thresh=raw_de_thresh,
        area_thresh=area_thresh,
        med_de_thresh=med_de_thresh,
    )
    if is_reset:
        return (
            torch.ones((1, 1, h_lat, w_lat), dtype=torch.float32),
            True,
            np.ones((height, width), dtype=np.float32),
        )
    diff_anc = cur_lab - rgb_to_lab(pil_to_rgb_u8(anc_pil))
    _, soft_px, turn_lat_2d = _lab_diff_to_mask_np(
        diff_prev,
        height=height,
        width=width,
        h_lat=h_lat,
        w_lat=w_lat,
        de_thresh=de_thresh,
        min_area_frac=min_area_frac,
        dilate_px=dilate_px,
        feather_px=feather_px,
        soft_mask=soft_mask,
        soft_temp=soft_temp,
        med=med_vec,
        diff_anc=diff_anc,
    )
    return turn_lat_2d, False, soft_px


def detect_lab_edit_mask(
    prev_pil: Image.Image,
    cur_pil: Image.Image,
    height: int,
    width: int,
    h_lat: int,
    w_lat: int,
    de_thresh: float = 8.5,
    min_area_frac: float = 0.0002,
    dilate_px: int = 24,
    feather_px: int = 21,
    soft_mask: bool = False,
    soft_temp: float = 1.5,
) -> Tuple[np.ndarray, np.ndarray, torch.Tensor]:
    """Single-turn drift-invariant CIE Lab edit-mask detector.

    Removes the global median Lab shift before thresholding so uniform color drift
    does not trigger spurious commits.

    Returns:
        `(dilated_px, soft_px, turn_lat_2d)` with shapes `(H, W)`, `(H, W)`, `(1, 1, h_lat, w_lat)`.
    """
    diff = rgb_to_lab(pil_to_rgb_u8(cur_pil)) - rgb_to_lab(pil_to_rgb_u8(prev_pil))
    return _lab_diff_to_mask_np(
        diff,
        height=height,
        width=width,
        h_lat=h_lat,
        w_lat=w_lat,
        de_thresh=de_thresh,
        min_area_frac=min_area_frac,
        dilate_px=dilate_px,
        feather_px=feather_px,
        soft_mask=soft_mask,
        soft_temp=soft_temp,
    )


def should_reset_global_anchor(
    prev_pil: Image.Image,
    cur_pil: Image.Image,
    raw_de_thresh: float = 12.0,
    area_thresh: float = 0.55,
    med_de_thresh: float = 14.0,
) -> Tuple[bool, float, float]:
    """Detect intentional global edits (relighting, style, weather/season shifts)."""
    diff_raw = rgb_to_lab(pil_to_rgb_u8(cur_pil)) - rgb_to_lab(pil_to_rgb_u8(prev_pil))
    return _check_global_reset_from_diff_np(diff_raw, raw_de_thresh, area_thresh, med_de_thresh)[:3]


def _check_global_reset_from_diff_np(
    diff_raw: np.ndarray,
    raw_de_thresh: float = 12.0,
    area_thresh: float = 0.55,
    med_de_thresh: float = 14.0,
) -> Tuple[bool, float, float, np.ndarray]:
    """Single-pass reset check avoiding redundant sqrt and returning reusable median vector."""
    d0, d1, d2 = diff_raw[..., 0], diff_raw[..., 1], diff_raw[..., 2]
    de_raw_sq = d0 * d0 + d1 * d1 + d2 * d2
    sub = diff_raw[::4, ::4] if (diff_raw.shape[0] >= 128 and diff_raw.shape[1] >= 128) else diff_raw
    med_vec = np.median(sub.reshape(-1, 3), axis=0)
    med_shift = float(np.linalg.norm(med_vec))
    changed_frac = float((de_raw_sq > (raw_de_thresh * raw_de_thresh)).mean())
    return (changed_frac > area_thresh) or (med_shift > med_de_thresh), changed_frac, med_shift, med_vec


def compute_lab_pab_tensor(
    prev_lab: torch.Tensor,
    cur_lab: torch.Tensor,
    h_lat: int,
    w_lat: int,
    de_thresh: float = 8.5,
    min_area_frac: float = 0.0002,
    dilate_px: int = 24,
    feather_px: int = 21,
    raw_de_thresh: float = 12.0,
    area_thresh: float = 0.55,
    med_de_thresh: float = 14.0,
    soft_mask: bool = False,
    soft_temp: float = 1.5,
    anc_lab: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch single-pass CIE Lab PAB detector & reset gate on `(1, 3, H, W)` tensors.

    Runs 100% on `cur_lab.device` (zero OpenCV, zero CPU-GPU transfer, zero `.item()` sync):
      - Single-pass Lab difference & median for both global reset gate and local edit mask.
      - Optional Eq. (7) dual-reference guard `min(d_prev, d_anchor)` when `anc_lab` is supplied.
      - Separable 1D Gaussian smoothing & feathering (`O(K)` vs `O(K^2)` ops).
      - Separable `O(r)` max-pool dilation and morphological speck opening.

    Returns:
        `(alpha_lat, reset_tensor)` where `alpha_lat` has shape `(1, h_lat * w_lat, 1)` and
        `reset_tensor` is a scalar bool tensor on `cur_lab.device`.
    """
    device = cur_lab.device
    _, _, h, w = cur_lab.shape
    diff = cur_lab.float() - prev_lab.float()  # (1, 3, H, W)
    de_raw_sq = diff.pow(2).sum(dim=1)  # (1, H, W)

    # Channel-wise spatial median (stride-4 on >=128px gives >27k samples -> <0.03 dE DKW error at 16x speed)
    sub = diff[:, :, ::4, ::4] if (h >= 128 and w >= 128) else diff
    med = sub.flatten(2).median(dim=2).values  # (1, 3)
    med_shift = torch.sqrt(med.pow(2).sum(dim=1) + 1e-12)[0]
    changed_frac = (de_raw_sq > (raw_de_thresh * raw_de_thresh)).float().mean()
    reset_t = (changed_frac > area_thresh) | (med_shift > med_de_thresh)

    # Drift-centered Lab distance (+ optional Eq. 7 dual-reference min(d_prev, d_anchor))
    dc = diff - med.view(1, 3, 1, 1)
    dist = torch.sqrt(dc.pow(2).sum(dim=1, keepdim=True) + 1e-12)  # (1, 1, H, W)
    if anc_lab is not None:
        diff_a = cur_lab.float() - anc_lab.float()
        sub_a = diff_a[:, :, ::4, ::4] if (h >= 128 and w >= 128) else diff_a
        med_a = sub_a.flatten(2).median(dim=2).values
        dc_a = diff_a - med_a.view(1, 3, 1, 1)
        dist_a = torch.sqrt(dc_a.pow(2).sum(dim=1, keepdim=True) + 1e-12)
        dist = torch.minimum(dist, dist_a)
    k3h, k3v = _gaussian_1d_kernel(3, 0.8, device)
    smoothed = _separable_blur_2d(dist, k3h, k3v)

    if soft_mask:
        soft_px = torch.sigmoid(((smoothed - de_thresh) / max(1e-4, soft_temp)).clamp(-20.0, 20.0))
        if feather_px > 1:
            kfh, kfv = _gaussian_1d_kernel(feather_px, 0.0, device)
            soft_px = _separable_blur_2d(soft_px, kfh, kfv)
        soft_px = soft_px.masked_fill(soft_px < SOFT_MASK_FLOOR, 0.0)
    else:
        raw = (smoothed > de_thresh).float()
        # Pure-tensor speck suppression via separable 1D local support density (O(k) vs O(k^2))
        min_px = max(16, int(h * w * min_area_frac))
        r_open = max(1, min(4, int(round(math.sqrt(min_px) * 0.5))))
        k_open = 2 * r_open + 1
        support = F.avg_pool2d(
            F.avg_pool2d(raw, kernel_size=(1, k_open), stride=1, padding=(0, r_open)),
            kernel_size=(k_open, 1),
            stride=1,
            padding=(r_open, 0),
        ) * (k_open * k_open)
        clean = raw * (support >= min(min_px, max(4, (k_open * k_open) // 2))).float()

        # Separable 1D max-pool dilation with a SQUARE (2*(d//2)+1) footprint: 2*k_dil ops instead of k_dil^2.
        # Note: this is not identical to the numpy path's cv2.MORPH_ELLIPSE(d) kernel; the square covers
        # slightly more area (~+16% for a 16x16 edit at d=24). The session's default commit uses this path.
        if int(dilate_px) >= 2:
            rad = int(dilate_px) // 2
            k_dil = 2 * rad + 1
            dil_h = F.max_pool2d(F.pad(clean, (rad, rad, 0, 0), mode="replicate"), kernel_size=(1, k_dil), stride=1)
            dilated = F.max_pool2d(F.pad(dil_h, (0, 0, rad, rad), mode="replicate"), kernel_size=(k_dil, 1), stride=1)
        else:
            dilated = clean
        if feather_px > 1:
            kfh, kfv = _gaussian_1d_kernel(feather_px, 0.0, device)
            soft_px = _separable_blur_2d(dilated, kfh, kfv)
        else:
            soft_px = dilated

    alpha_2d = F.interpolate(soft_px, size=(h_lat, w_lat), mode="area").clamp(0.0, 1.0)
    alpha_lat = alpha_2d.view(1, h_lat * w_lat, 1)
    ones = torch.ones_like(alpha_lat)
    alpha_lat = torch.where(reset_t, ones, alpha_lat)
    return alpha_lat, reset_t


def _prune_small_cc_tensor(raw_2d: torch.Tensor, min_tokens: int, ones_3x3: torch.Tensor) -> torch.Tensor:
    """Pure-tensor 8-connected component area filter on `(1, 1, h_lat, w_lat)` binary float mask.

    For `min_tokens == 2`, a foreground pixel belongs to an 8-connected component of size >= 2
    if and only if its 3x3 neighborhood contains at least 2 foreground pixels (bit-exact identity).
    """
    if min_tokens <= 1:
        return raw_2d
    if min_tokens == 2:
        nbr_count = F.conv2d(raw_2d, ones_3x3, padding=1)
        return raw_2d * (nbr_count >= 1.5).float()
    # General k > 2 fallback via vectorized O(H*W) LUT
    raw_u8 = (raw_2d[0, 0].detach().cpu().numpy() > 0.5).astype(np.uint8)
    clean_u8 = _filter_cc_lut(raw_u8, min_tokens)
    return torch.from_numpy(clean_u8.astype(np.float32)).view(1, 1, *raw_u8.shape).to(raw_2d.device)


def _latent_centered_score(
    dz_c: torch.Tensor,
    h_lat: int,
    w_lat: int,
    use_edge: bool,
    edge_weight: float,
    sobel_xy: torch.Tensor,
) -> torch.Tensor:
    """Compute per-token RMS (+ optional fused Sobel XY edge energy) on median-centered `(1, N, C)` diff."""
    ch = dz_c.shape[-1]
    d_tok = torch.sqrt(dz_c.pow(2).mean(dim=-1) + 1e-12).view(1, 1, h_lat, w_lat)
    if not use_edge:
        return d_tok
    dz_grid = dz_c.transpose(1, 2).reshape(1, ch, h_lat, w_lat)
    dz_pad = F.pad(dz_grid, (1, 1, 1, 1), mode="replicate")
    # Single fused depthwise conv computes both gx and gy in one memory pass
    w_xy = sobel_xy.expand(ch, 2, 1, 3, 3).reshape(2 * ch, 1, 3, 3)
    g_xy = F.conv2d(dz_pad, w_xy, groups=ch).view(1, ch, 2, h_lat, w_lat)
    g_tok = torch.sqrt(g_xy.pow(2).sum(dim=2).mean(dim=1, keepdim=True) + 1e-12)
    return torch.sqrt(d_tok.pow(2) + (edge_weight * g_tok).pow(2) + 1e-12)


def detect_latent_edit_mask_tensor(
    z_prev: torch.Tensor,
    z_cur: torch.Tensor,
    h_lat: int,
    w_lat: int,
    tau_lat: float = 0.45,
    use_edge: bool = True,
    edge_weight: float = 0.65,
    min_tokens: int = 2,
    global_area_thresh: float = 0.55,
    tau_glob_lat: float = 0.60,
    tau_med_lat: float = 0.38,
    soft_mask: bool = False,
    soft_temp: float = 0.08,
    z_anchor: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Zero-sync, 100% pure-PyTorch latent-space edit-mask detector & global reset gate.

    Executes completely on `z_cur.device` with zero OpenCV calls, zero `.cpu()` transfers,
    and zero `.item()` stream synchronizations. Supports optional Eq. (7) dual-reference
    `min(d_prev, d_anchor)` filtering when `z_anchor` is supplied.

    Returns:
        `(alpha_lat, reset_tensor, (raw_rms_med_t, raw_changed_frac_t, edit_tok_frac_t))`.
    """
    bsz, n_tok, _ = z_cur.shape
    if bsz != 1 or n_tok != h_lat * w_lat:
        raise ValueError(f"Expected (1, {h_lat * w_lat}, C), got {tuple(z_cur.shape)}")

    device = z_cur.device
    ker = _get_static_kernels(device)

    dz = z_cur.float() - z_prev.float()
    med_c = dz.median(dim=1, keepdim=True).values
    dz_c = dz - med_c

    d_raw = torch.sqrt(dz.pow(2).mean(dim=-1) + 1e-12)
    raw_rms_med_t = torch.sqrt(med_c.pow(2).mean() + 1e-12)
    raw_changed_frac_t = (d_raw > tau_glob_lat).float().mean()
    reset_t = (raw_changed_frac_t > global_area_thresh) | (raw_rms_med_t > tau_med_lat)

    score = _latent_centered_score(dz_c, h_lat, w_lat, use_edge, edge_weight, ker["sobel_xy"])
    if z_anchor is not None:
        dz_a = z_cur.float() - z_anchor.float()
        dz_ac = dz_a - dz_a.median(dim=1, keepdim=True).values
        score_a = _latent_centered_score(dz_ac, h_lat, w_lat, use_edge, edge_weight, ker["sobel_xy"])
        score = torch.minimum(score, score_a)

    smoothed = _separable_blur_2d(score, ker["g07_h"], ker["g07_v"])
    if soft_mask:
        soft_lat = torch.sigmoid(((smoothed - tau_lat) / max(1e-4, soft_temp)).clamp(-20.0, 20.0))
        soft_lat = _separable_blur_2d(soft_lat, ker["g00_h"], ker["g00_v"]).clamp(0.0, 1.0)
        soft_lat = soft_lat.masked_fill(soft_lat < SOFT_MASK_FLOOR, 0.0)
        edit_tok_frac_t = (soft_lat > 0.5).float().mean()
    else:
        raw_2d = (smoothed > tau_lat).float()
        clean_2d = _prune_small_cc_tensor(raw_2d, min_tokens=min_tokens, ones_3x3=ker["ones_3x3"])
        edit_tok_frac_t = clean_2d.mean()
        # Bit-exact cv2.MORPH_ELLIPSE (3,3) dilation (4-connected cross) + separable binomial feather
        dilated_2d = (F.conv2d(clean_2d, ker["cross_3x3"], padding=1) > 0.5).float()
        soft_lat = _separable_blur_2d(dilated_2d, ker["g00_h"], ker["g00_v"]).clamp(0.0, 1.0)

    alpha_lat = soft_lat.view(1, n_tok, 1)
    ones = torch.ones_like(alpha_lat)
    alpha_lat = torch.where(reset_t, ones, alpha_lat)
    edit_tok_frac_t = torch.where(reset_t, torch.ones_like(edit_tok_frac_t), edit_tok_frac_t)
    return alpha_lat, reset_t, (raw_rms_med_t, raw_changed_frac_t, edit_tok_frac_t)


def detect_latent_edit_mask(
    z_prev: torch.Tensor,
    z_cur: torch.Tensor,
    h_lat: int,
    w_lat: int,
    tau_lat: float = 0.45,
    use_edge: bool = True,
    edge_weight: float = 0.65,
    min_tokens: int = 2,
    global_area_thresh: float = 0.55,
    tau_glob_lat: float = 0.60,
    tau_med_lat: float = 0.38,
    soft_mask: bool = False,
    soft_temp: float = 0.08,
    z_anchor: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, bool, Dict[str, float]]:
    """Zero-decode latent-space edit-mask detector and global reset gate on packed `(1, N, C)` tokens."""
    alpha_lat, reset_t, (raw_rms_med_t, raw_changed_frac_t, edit_tok_frac_t) = detect_latent_edit_mask_tensor(
        z_prev=z_prev,
        z_cur=z_cur,
        h_lat=h_lat,
        w_lat=w_lat,
        tau_lat=tau_lat,
        use_edge=use_edge,
        edge_weight=edge_weight,
        min_tokens=min_tokens,
        global_area_thresh=global_area_thresh,
        tau_glob_lat=tau_glob_lat,
        tau_med_lat=tau_med_lat,
        soft_mask=soft_mask,
        soft_temp=soft_temp,
        z_anchor=z_anchor,
    )
    return alpha_lat, bool(reset_t.item()), {
        "raw_rms_med": float(raw_rms_med_t.item()),
        "raw_changed_frac": float(raw_changed_frac_t.item()),
        "edit_tok_frac": float(edit_tok_frac_t.item()),
    }


def blend_dual_encoder_rgb(
    anchor_rgb_f32: np.ndarray,
    cur_pil: Image.Image,
    lambda_anchor: float = 0.90,
) -> Image.Image:
    """Blend RGB anchor for dual-encoder editors (e.g., Qwen2.5-VL semantic branch)."""
    cur_f32 = pil_to_rgb_u8(cur_pil).astype(np.float32)
    blended = ((1.0 - lambda_anchor) * cur_f32 + lambda_anchor * anchor_rgb_f32).round().clip(0, 255).astype(np.uint8)
    return Image.fromarray(blended)


def update_dual_encoder_anchors(
    anchor_rgb_f32: np.ndarray,
    anchor_lat: torch.Tensor,
    prev_pil: Image.Image,
    cur_pil: Image.Image,
    cur_lat: torch.Tensor,
    config: Optional[PABConfig] = None,
) -> Tuple[np.ndarray, torch.Tensor, bool]:
    """Synchronized dual-encoder PAB update for RGB (`I_anchor`) and 4D/5D VAE latents (`z_anchor`)."""
    cfg = config or PABConfig()
    cur_u8 = pil_to_rgb_u8(cur_pil)
    cur_f32 = cur_u8.astype(np.float32)

    # Single-pass CIE Lab conversion shared by both global reset gate and local mask
    cur_lab = rgb_to_lab(cur_u8)
    diff_lab = cur_lab - rgb_to_lab(pil_to_rgb_u8(prev_pil))
    reset, _, _, med_vec = _check_global_reset_from_diff_np(
        diff_lab,
        raw_de_thresh=cfg.global_raw_de_thresh,
        area_thresh=cfg.global_area_thresh,
        med_de_thresh=cfg.global_med_de_thresh,
    )
    if reset:
        return cur_f32.copy(), cur_lat.clone(), True

    h, w = cur_f32.shape[:2]
    h_lat, w_lat = int(cur_lat.shape[-2]), int(cur_lat.shape[-1])
    diff_anc = (
        cur_lab - rgb_to_lab(anchor_rgb_f32.round().clip(0, 255).astype(np.uint8))
        if cfg.dual_ref_mask
        else None
    )
    c_dil = cfg.dilate_px if cfg.commit_dilate_px is None else cfg.commit_dilate_px
    c_fea = cfg.feather_px if cfg.commit_feather_px is None else cfg.commit_feather_px
    dilated_px, soft_px, turn_lat_2d = _lab_diff_to_mask_np(
        diff_lab,
        height=h,
        width=w,
        h_lat=h_lat,
        w_lat=w_lat,
        de_thresh=cfg.de_thresh,
        min_area_frac=cfg.min_area_frac,
        dilate_px=c_dil,
        feather_px=c_fea,
        soft_mask=cfg.soft_mask,
        soft_temp=cfg.soft_temp,
        med=med_vec,
        diff_anc=diff_anc,
    )
    if not dilated_px.any():
        return anchor_rgb_f32, anchor_lat, False

    w_px = np.clip(soft_px, 0.0, 1.0)[..., None]
    new_rgb = (1.0 - w_px) * anchor_rgb_f32 + w_px * cur_f32

    w_lat = turn_lat_2d.to(device=cur_lat.device, dtype=torch.float32).clamp(0.0, 1.0)
    if cur_lat.ndim == 5:
        w_lat = w_lat.unsqueeze(2)
    new_lat = torch.lerp(anchor_lat.float(), cur_lat.float(), w_lat).to(cur_lat.dtype)
    return new_rgb, new_lat, False


class ProgressiveAnchor:
    """Stateful progressive PAB anchor manager for packed-token rectified-flow editors."""

    def __init__(
        self,
        z0_packed: torch.Tensor,
        height: int,
        width: int,
        h_lat: int,
        w_lat: int,
        config: Optional[PABConfig] = None,
        init_tensor: Optional[torch.Tensor] = None,
    ):
        self.cfg = config or PABConfig()
        self.z_anchor = z0_packed.clone()
        self.height = int(height)
        self.width = int(width)
        self.h_lat = int(h_lat)
        self.w_lat = int(w_lat)
        self.reset_turns: List[int] = []
        self.last_edit_frac: float = 0.0
        self._prev_lab_np: Optional[np.ndarray] = None
        self._anc_lab_np: Optional[np.ndarray] = None
        self._prev_pil: Optional[Image.Image] = None  # frame `_prev_lab_np` was computed from (compared with `is`)
        self._prev_lab_tensor: Optional[torch.Tensor] = (
            rgb_tensor_to_lab(init_tensor, value_range="-1_1") if init_tensor is not None else None
        )
        self._anc_lab_tensor: Optional[torch.Tensor] = (
            self._prev_lab_tensor.clone() if self._prev_lab_tensor is not None else None
        )
        # Per-token anchor confidence in [0, 1] for spatially varying adaptive_lambda blending
        self.token_confidence: torch.Tensor = torch.ones(
            (1, self.h_lat * self.w_lat, 1), device=z0_packed.device, dtype=torch.float32
        )

    def sync_reference_frame(
        self,
        cur_pil: Optional[Image.Image] = None,
        cur_tensor: Optional[torch.Tensor] = None,
        sync_anchor: bool = True,
    ) -> None:
        """Refresh cached CIE Lab reference after emitting a committed latent anchor frame."""
        if cur_tensor is not None:
            lab_t = rgb_tensor_to_lab(cur_tensor, value_range="-1_1")
            self._prev_lab_tensor = lab_t
            if sync_anchor:
                self._anc_lab_tensor = lab_t.clone()
        if cur_pil is not None:
            lab_np = rgb_to_lab(pil_to_rgb_u8(cur_pil))
            self._prev_lab_np = lab_np
            self._prev_pil = cur_pil
            if sync_anchor:
                self._anc_lab_np = lab_np.copy()

    def estimate_live_mask(
        self,
        z_prev: torch.Tensor,
        z_est: torch.Tensor,
        prev_pil: Optional[Image.Image] = None,
        est_pil: Optional[Image.Image] = None,
        est_tensor: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, bool]:
        """Read-only online mask & global-reset estimate at denoising step K-2 for Eq. (6) Blended-Flow.

        Does not mutate anchor state or cached previous-turn Lab references.
        """
        if self.cfg.detector == "latent":
            alpha_lat, reset_t, _ = detect_latent_edit_mask_tensor(
                z_prev=z_prev,
                z_cur=z_est,
                h_lat=self.h_lat,
                w_lat=self.w_lat,
                tau_lat=self.cfg.tau_lat,
                use_edge=True,
                edge_weight=self.cfg.edge_weight,
                global_area_thresh=self.cfg.global_area_thresh,
                soft_mask=self.cfg.soft_mask,
                soft_temp=self.cfg.soft_temp,
                z_anchor=self.z_anchor if self.cfg.dual_ref_mask else None,
            )
            return alpha_lat, bool(reset_t.item())

        if est_tensor is not None and self._prev_lab_tensor is not None:
            est_lab_t = rgb_tensor_to_lab(est_tensor, value_range="-1_1")
            anc_lab_t = self._anc_lab_tensor if self.cfg.dual_ref_mask else None
            alpha_lat, reset_t = compute_lab_pab_tensor(
                prev_lab=self._prev_lab_tensor,
                cur_lab=est_lab_t,
                h_lat=self.h_lat,
                w_lat=self.w_lat,
                de_thresh=self.cfg.de_thresh,
                min_area_frac=self.cfg.min_area_frac,
                dilate_px=self.cfg.dilate_px,
                feather_px=self.cfg.feather_px,
                raw_de_thresh=self.cfg.global_raw_de_thresh,
                area_thresh=self.cfg.global_area_thresh,
                med_de_thresh=self.cfg.global_med_de_thresh,
                soft_mask=self.cfg.soft_mask,
                soft_temp=self.cfg.soft_temp,
                anc_lab=anc_lab_t,
            )
            return alpha_lat, bool(reset_t.item())

        if prev_pil is None or est_pil is None:
            raise ValueError("`prev_pil` and `est_pil` (or `est_tensor`) are required for live Lab mask estimation.")

        prev_lab = (
            self._prev_lab_np
            if (self._prev_lab_np is not None and self._prev_pil is prev_pil)
            else rgb_to_lab(pil_to_rgb_u8(prev_pil))
        )
        est_lab = rgb_to_lab(pil_to_rgb_u8(est_pil))
        diff_lab = est_lab - prev_lab
        is_reset, _, _, med_vec = _check_global_reset_from_diff_np(
            diff_lab,
            raw_de_thresh=self.cfg.global_raw_de_thresh,
            area_thresh=self.cfg.global_area_thresh,
            med_de_thresh=self.cfg.global_med_de_thresh,
        )
        if is_reset:
            return torch.ones((1, self.h_lat * self.w_lat, 1), device=z_est.device, dtype=torch.float32), True

        diff_anc = (est_lab - self._anc_lab_np) if (self.cfg.dual_ref_mask and self._anc_lab_np is not None) else None
        _, _, turn_lat_2d = _lab_diff_to_mask_np(
            diff_lab,
            height=self.height,
            width=self.width,
            h_lat=self.h_lat,
            w_lat=self.w_lat,
            de_thresh=self.cfg.de_thresh,
            min_area_frac=self.cfg.min_area_frac,
            dilate_px=self.cfg.dilate_px,
            feather_px=self.cfg.feather_px,
            soft_mask=self.cfg.soft_mask,
            soft_temp=self.cfg.soft_temp,
            med=med_vec,
            diff_anc=diff_anc,
        )
        return turn_lat_2d.view(1, self.h_lat * self.w_lat, 1).to(z_est.device, dtype=torch.float32), False

    def _update_confidence(self, alpha_lat: torch.Tensor, is_reset: bool) -> None:
        """Update per-token confidence after each turn."""
        if not self.cfg.adaptive_lambda:
            return
        if is_reset:
            self.token_confidence.fill_(1.0)
            return
        conf = self.token_confidence.to(device=alpha_lat.device)
        # Untouched tokens relax toward 1.0 (lambda_max); freshly edited tokens drop toward 0.0 (lambda_min)
        recovered = conf + self.cfg.age_decay * (1.0 - conf)
        self.token_confidence = ((1.0 - alpha_lat.clamp(0.0, 1.0)) * recovered).clamp(0.0, 1.0)

    def _apply_commit(
        self,
        turn_num: int,
        z_cur: torch.Tensor,
        alpha_lat: torch.Tensor,
        is_reset: bool,
        edit_frac: Optional[float] = None,
    ) -> bool:
        """Apply fused anchor update, confidence tracking, and reset logging."""
        self.z_anchor = torch.lerp(self.z_anchor.float(), z_cur.float(), alpha_lat).to(z_cur.dtype)
        self.last_edit_frac = 1.0 if is_reset else (float(alpha_lat.mean().item()) if edit_frac is None else edit_frac)
        self._update_confidence(alpha_lat, is_reset)
        if is_reset:
            self.reset_turns.append(turn_num)
        return is_reset

    @staticmethod
    def _sync_reset_and_frac(reset_t: torch.Tensor, alpha_lat: torch.Tensor) -> Tuple[bool, float]:
        """Single packed D2H transfer for `(is_reset, edit_frac)` instead of two stream syncs."""
        rst_f, frac_f = torch.stack((reset_t.to(torch.float32), alpha_lat.mean().to(torch.float32))).tolist()
        return bool(rst_f > 0.5), float(frac_f)

    def blend_conditioning(self, z_prev: torch.Tensor, turn_idx: int) -> torch.Tensor:
        """Blend previous output and progressive anchor before denoising (zero extra tokens)."""
        if turn_idx == 0 or (not self.cfg.adaptive_lambda and self.cfg.lambda_anchor <= 0.0):
            return z_prev
        if self.cfg.adaptive_lambda:
            conf = self.token_confidence.to(device=z_prev.device, dtype=torch.float32)
            lam = self.cfg.lambda_min + (self.cfg.lambda_max - self.cfg.lambda_min) * conf
            return torch.lerp(z_prev.float(), self.z_anchor.float(), lam).to(z_prev.dtype)
        return torch.lerp(z_prev.float(), self.z_anchor.float(), self.cfg.lambda_anchor).to(z_prev.dtype)

    def _external_mask_np(self, external_edit_mask) -> np.ndarray:
        """Normalize a user-supplied edit mask to float32 `(height, width)` in `[0, 1]`."""
        if isinstance(external_edit_mask, torch.Tensor):
            external_edit_mask = external_edit_mask.detach().float().cpu().numpy()
        ext = np.asarray(external_edit_mask, dtype=np.float32)
        ext = np.squeeze(ext)
        if ext.ndim == 3:
            ext = ext[..., 0]
        if ext.ndim != 2:
            raise ValueError(f"external_edit_mask must be 2D (H, W), got shape {np.shape(external_edit_mask)}.")
        if ext.shape != (self.height, self.width):
            ext = cv2.resize(ext, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
        return np.clip(ext, 0.0, 1.0)

    def _external_mask_tensors(self, external_edit_mask, device) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return `(ext_px (1,1,H,W), ext_lat (1,N,1))` float32 tensors for an external edit mask."""
        ext_px = torch.from_numpy(self._external_mask_np(external_edit_mask)).to(device)[None, None]
        ext_lat = F.interpolate(ext_px, size=(self.h_lat, self.w_lat), mode="area")
        return ext_px, ext_lat.view(1, self.h_lat * self.w_lat, 1)

    def commit_turn(
        self,
        turn_num: int,
        z_prev: torch.Tensor,
        z_cur: torch.Tensor,
        prev_pil: Optional[Image.Image] = None,
        cur_pil: Optional[Image.Image] = None,
        external_edit_mask: Optional[np.ndarray] = None,
        cur_tensor: Optional[torch.Tensor] = None,
    ) -> bool:
        """Commit local edits into `z_anchor`, or reset on global edits. Returns True on reset."""
        if self.cfg.detector == "latent" and external_edit_mask is None:
            alpha_lat, reset_t, _ = detect_latent_edit_mask_tensor(
                z_prev=z_prev,
                z_cur=z_cur,
                h_lat=self.h_lat,
                w_lat=self.w_lat,
                tau_lat=self.cfg.tau_lat,
                use_edge=True,
                edge_weight=self.cfg.edge_weight,
                global_area_thresh=self.cfg.global_area_thresh,
                soft_mask=self.cfg.soft_mask,
                soft_temp=self.cfg.soft_temp,
                z_anchor=self.z_anchor if self.cfg.dual_ref_mask else None,
            )
            is_reset, edit_frac = self._sync_reset_and_frac(reset_t, alpha_lat)
            return self._apply_commit(turn_num, z_cur, alpha_lat, is_reset, edit_frac=edit_frac)

        if cur_tensor is not None and self._prev_lab_tensor is not None:
            cur_lab_t = rgb_tensor_to_lab(cur_tensor, value_range="-1_1")
            anc_lab_t = self._anc_lab_tensor if self.cfg.dual_ref_mask else None
            c_dil = self.cfg.dilate_px if self.cfg.commit_dilate_px is None else self.cfg.commit_dilate_px
            c_fea = self.cfg.feather_px if self.cfg.commit_feather_px is None else self.cfg.commit_feather_px
            alpha_lat, reset_t = compute_lab_pab_tensor(
                prev_lab=self._prev_lab_tensor,
                cur_lab=cur_lab_t,
                h_lat=self.h_lat,
                w_lat=self.w_lat,
                de_thresh=self.cfg.de_thresh,
                min_area_frac=self.cfg.min_area_frac,
                dilate_px=c_dil,
                feather_px=c_fea,
                raw_de_thresh=self.cfg.global_raw_de_thresh,
                area_thresh=self.cfg.global_area_thresh,
                med_de_thresh=self.cfg.global_med_de_thresh,
                soft_mask=self.cfg.soft_mask,
                soft_temp=self.cfg.soft_temp,
                anc_lab=anc_lab_t,
            )
            ext_px_t: Optional[torch.Tensor] = None
            if external_edit_mask is not None:
                ext_px_t, ext_lat = self._external_mask_tensors(external_edit_mask, cur_lab_t.device)
                alpha_lat = torch.maximum(alpha_lat, ext_lat)
            is_reset, edit_frac = self._sync_reset_and_frac(reset_t, alpha_lat)
            self._prev_lab_tensor = cur_lab_t
            if self._anc_lab_tensor is None or is_reset:
                self._anc_lab_tensor = cur_lab_t.clone()
            else:
                w_px = F.interpolate(
                    alpha_lat.view(1, 1, self.h_lat, self.w_lat),
                    size=cur_lab_t.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                ).clamp(0.0, 1.0)
                if ext_px_t is not None and ext_px_t.shape[-2:] == w_px.shape[-2:]:
                    w_px = torch.maximum(w_px, ext_px_t)
                self._anc_lab_tensor = torch.lerp(self._anc_lab_tensor, cur_lab_t, w_px)
            return self._apply_commit(turn_num, z_cur, alpha_lat, is_reset, edit_frac=edit_frac)

        if prev_pil is None or cur_pil is None:
            raise ValueError("`prev_pil` and `cur_pil` (or `cur_tensor`) are required when detector='lab'.")

        if self._prev_lab_np is not None and self._prev_pil is prev_pil:
            prev_lab = self._prev_lab_np
        else:
            prev_lab = rgb_to_lab(pil_to_rgb_u8(prev_pil))
        if self._anc_lab_np is None:
            # First numpy-path commit: seed the anchor reference from the cached anchor frame when one
            # exists (tensor path ran before), otherwise prev frame == anchor frame on the first turn.
            if self._anc_lab_tensor is not None and tuple(self._anc_lab_tensor.shape[-2:]) == prev_lab.shape[:2]:
                self._anc_lab_np = self._anc_lab_tensor[0].permute(1, 2, 0).float().cpu().numpy()
            else:
                self._anc_lab_np = prev_lab.copy()
        cur_lab = rgb_to_lab(pil_to_rgb_u8(cur_pil))
        self._prev_lab_np = cur_lab
        self._prev_pil = cur_pil

        diff_lab = cur_lab - prev_lab
        reset, _, _, med_vec = _check_global_reset_from_diff_np(
            diff_lab,
            raw_de_thresh=self.cfg.global_raw_de_thresh,
            area_thresh=self.cfg.global_area_thresh,
            med_de_thresh=self.cfg.global_med_de_thresh,
        )
        if reset:
            self._anc_lab_np = cur_lab.copy()
            if cur_tensor is not None:
                self._prev_lab_tensor = rgb_tensor_to_lab(cur_tensor, value_range="-1_1")
                self._anc_lab_tensor = self._prev_lab_tensor.clone()
            ones = torch.ones((1, self.h_lat * self.w_lat, 1), device=z_cur.device, dtype=torch.float32)
            return self._apply_commit(turn_num, z_cur, ones, is_reset=True)

        diff_anc = (cur_lab - self._anc_lab_np) if self.cfg.dual_ref_mask else None
        c_dil = self.cfg.dilate_px if self.cfg.commit_dilate_px is None else self.cfg.commit_dilate_px
        c_fea = self.cfg.feather_px if self.cfg.commit_feather_px is None else self.cfg.commit_feather_px
        _, soft_px, turn_lat_2d = _lab_diff_to_mask_np(
            diff_lab,
            height=self.height,
            width=self.width,
            h_lat=self.h_lat,
            w_lat=self.w_lat,
            de_thresh=self.cfg.de_thresh,
            min_area_frac=self.cfg.min_area_frac,
            dilate_px=c_dil,
            feather_px=c_fea,
            soft_mask=self.cfg.soft_mask,
            soft_temp=self.cfg.soft_temp,
            med=med_vec,
            diff_anc=diff_anc,
        )
        alpha_lat = turn_lat_2d.view(1, self.h_lat * self.w_lat, 1).to(z_cur.device, dtype=torch.float32)

        if external_edit_mask is not None:
            ext_clip = self._external_mask_np(external_edit_mask)
            soft_px = np.maximum(soft_px, ext_clip)
            ext_lat = F.interpolate(
                torch.from_numpy(ext_clip).unsqueeze(0).unsqueeze(0),
                size=(self.h_lat, self.w_lat),
                mode="area",
            ).view(1, self.h_lat * self.w_lat, 1).to(z_cur.device, dtype=torch.float32)
            alpha_lat = torch.maximum(alpha_lat, ext_lat)

        w_px_np = np.clip(soft_px, 0.0, 1.0)[..., None]
        self._anc_lab_np = ((1.0 - w_px_np) * self._anc_lab_np + w_px_np * cur_lab).astype(np.float32)
        if cur_tensor is not None:
            # Keep the GPU Lab caches in step so a later tensor-path turn compares against this frame.
            cur_lab_t = rgb_tensor_to_lab(cur_tensor, value_range="-1_1")
            self._prev_lab_tensor = cur_lab_t
            if self._anc_lab_tensor is None:
                self._anc_lab_tensor = cur_lab_t.clone()
            else:
                w_px_t = torch.from_numpy(np.clip(soft_px, 0.0, 1.0).astype(np.float32)).to(cur_lab_t.device)
                if w_px_t.shape == cur_lab_t.shape[-2:]:
                    self._anc_lab_tensor = torch.lerp(self._anc_lab_tensor, cur_lab_t, w_px_t[None, None])
                else:
                    self._anc_lab_tensor = cur_lab_t.clone()
        return self._apply_commit(turn_num, z_cur, alpha_lat, is_reset=False)
