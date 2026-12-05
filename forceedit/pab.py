"""Progressive Anchor Blending (PAB): zero-extra-token single-write canvas anchoring.

Maintains a living anchor initialized to clean `z_0`:
  1. Pre-denoiser conditioning blend (zero extra tokens):
         z_cond^(e) = (1 - lambda_anchor) * z_{e-1} + lambda_anchor * z_anchor^(e-1)
  2. Single-write local commit after turn e (unless the global-edit reset gate fires):
         z_anchor^(e) = (1 - alpha_e) * z_anchor^(e-1) + alpha_e * z_e
  3. Global-edit reset gate:
         if area(DeltaE > 12.0) > 0.55 or median_shift > 14.0:  z_anchor^(e) <- z_e
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from .config import PABConfig
from .image_ops import pil_to_rgb_u8, rgb_to_lab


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
) -> Tuple[np.ndarray, np.ndarray, torch.Tensor]:
    """Single-turn drift-invariant CIE Lab edit-mask detector.

    Removes the global median Lab shift before thresholding so uniform color drift
    does not trigger spurious commits.

    Returns:
        `(dilated_px, soft_px, turn_lat_2d)` with shapes `(H, W)`, `(H, W)`, `(1, 1, h_lat, w_lat)`.
    """
    diff = rgb_to_lab(pil_to_rgb_u8(cur_pil)) - rgb_to_lab(pil_to_rgb_u8(prev_pil))
    med = np.median(diff.reshape(-1, 3), axis=0).reshape(1, 1, 3)
    dist = np.sqrt(np.sum((diff - med) ** 2, axis=-1))

    raw = (cv2.GaussianBlur(dist, (3, 3), 0.8) > de_thresh).astype(np.uint8)
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(raw, connectivity=8)
    min_px = max(16, int(height * width * min_area_frac))

    clean = np.zeros_like(raw)
    for lbl in range(1, n_lbl):
        if stats[lbl, cv2.CC_STAT_AREA] >= min_px:
            clean[labels == lbl] = 1

    if clean.sum() > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px, dilate_px))
        dilated = cv2.dilate(clean, kernel).astype(np.float32)
        soft_px = cv2.GaussianBlur(dilated, (feather_px | 1, feather_px | 1), 0)
    else:
        dilated = np.zeros((height, width), dtype=np.float32)
        soft_px = dilated

    turn_lat_2d = F.interpolate(
        torch.from_numpy(soft_px).unsqueeze(0).unsqueeze(0),
        size=(h_lat, w_lat),
        mode="area",
    )
    return dilated, soft_px, turn_lat_2d


def should_reset_global_anchor(
    prev_pil: Image.Image,
    cur_pil: Image.Image,
    raw_de_thresh: float = 12.0,
    area_thresh: float = 0.55,
    med_de_thresh: float = 14.0,
) -> Tuple[bool, float, float]:
    """Detect intentional global edits (relighting, style, weather/season shifts)."""
    diff_raw = rgb_to_lab(pil_to_rgb_u8(cur_pil)) - rgb_to_lab(pil_to_rgb_u8(prev_pil))
    de_raw = np.sqrt(np.sum(diff_raw ** 2, axis=-1))
    med_shift = float(np.linalg.norm(np.median(diff_raw.reshape(-1, 3), axis=0)))
    changed_frac = float((de_raw > raw_de_thresh).mean())
    return (changed_frac > area_thresh) or (med_shift > med_de_thresh), changed_frac, med_shift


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
) -> Tuple[torch.Tensor, bool, Dict[str, float]]:
    """Zero-decode latent-space edit-mask detector and global reset gate on packed `(1, N, C)` tokens."""
    bsz, n_tok, ch = z_cur.shape
    if bsz != 1 or n_tok != h_lat * w_lat:
        raise ValueError(f"Expected (1, {h_lat * w_lat}, C), got {tuple(z_cur.shape)}")

    dz = z_cur.float() - z_prev.float()
    med_c = dz.median(dim=1, keepdim=True).values
    dz_c = dz - med_c

    d_raw = torch.sqrt(dz.pow(2).mean(dim=-1) + 1e-12)
    raw_rms_med = float(torch.sqrt(med_c.pow(2).mean() + 1e-12).item())
    raw_changed_frac = float((d_raw > tau_glob_lat).float().mean().item())
    if (raw_changed_frac > global_area_thresh) or (raw_rms_med > tau_med_lat):
        ones = torch.ones((1, n_tok, 1), device=z_cur.device, dtype=torch.float32)
        return ones, True, {
            "raw_rms_med": raw_rms_med,
            "raw_changed_frac": raw_changed_frac,
            "edit_tok_frac": 1.0,
        }

    d_tok = torch.sqrt(dz_c.pow(2).mean(dim=-1) + 1e-12).view(h_lat, w_lat)
    if use_edge:
        dz_grid = dz_c.transpose(1, 2).reshape(1, ch, h_lat, w_lat)
        kx = (
            torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=dz.device)
            / 8.0
        )
        dz_pad = F.pad(dz_grid, (1, 1, 1, 1), mode="replicate")
        gx = F.conv2d(dz_pad, kx.view(1, 1, 3, 3).expand(ch, 1, 3, 3), groups=ch)
        gy = F.conv2d(dz_pad, kx.t().view(1, 1, 3, 3).expand(ch, 1, 3, 3), groups=ch)
        g_tok = torch.sqrt((gx.pow(2) + gy.pow(2)).mean(dim=1) + 1e-12)[0]
        score = torch.sqrt(d_tok.pow(2) + (edge_weight * g_tok).pow(2) + 1e-12)
    else:
        score = d_tok

    raw = (cv2.GaussianBlur(score.detach().cpu().numpy().astype(np.float32), (3, 3), 0.7) > tau_lat).astype(np.uint8)
    n_lbl, labels, stats_cc, _ = cv2.connectedComponentsWithStats(raw, connectivity=8)
    clean = np.zeros_like(raw)
    for lbl in range(1, n_lbl):
        if stats_cc[lbl, cv2.CC_STAT_AREA] >= min_tokens:
            clean[labels == lbl] = 1

    if clean.sum() > 0:
        dilated = cv2.dilate(clean, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))).astype(np.float32)
        soft_lat = cv2.GaussianBlur(dilated, (3, 3), 0)
    else:
        soft_lat = np.zeros((h_lat, w_lat), dtype=np.float32)

    turn_lat = torch.from_numpy(soft_lat).view(1, n_tok, 1).to(z_cur.device, dtype=torch.float32)
    return turn_lat, False, {
        "raw_rms_med": raw_rms_med,
        "raw_changed_frac": raw_changed_frac,
        "edit_tok_frac": float(clean.mean()),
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
    cur_f32 = pil_to_rgb_u8(cur_pil).astype(np.float32)
    reset, _, _ = should_reset_global_anchor(
        prev_pil,
        cur_pil,
        raw_de_thresh=cfg.global_raw_de_thresh,
        area_thresh=cfg.global_area_thresh,
        med_de_thresh=cfg.global_med_de_thresh,
    )
    if reset:
        return cur_f32.copy(), cur_lat.clone(), True

    h, w = cur_f32.shape[:2]
    h_lat, w_lat = int(cur_lat.shape[-2]), int(cur_lat.shape[-1])
    dilated_px, soft_px, turn_lat_2d = detect_lab_edit_mask(
        prev_pil,
        cur_pil,
        height=h,
        width=w,
        h_lat=h_lat,
        w_lat=w_lat,
        de_thresh=cfg.de_thresh,
        min_area_frac=cfg.min_area_frac,
        dilate_px=cfg.dilate_px,
        feather_px=cfg.feather_px,
    )
    if dilated_px.sum() == 0:
        return anchor_rgb_f32, anchor_lat, False

    w_px = np.clip(soft_px, 0.0, 1.0)[..., None]
    new_rgb = (1.0 - w_px) * anchor_rgb_f32 + w_px * cur_f32

    w_lat = turn_lat_2d.to(device=cur_lat.device, dtype=torch.float32).clamp(0.0, 1.0)
    if cur_lat.ndim == 5:
        w_lat = w_lat.unsqueeze(2)
    new_lat = ((1.0 - w_lat) * anchor_lat.float() + w_lat * cur_lat.float()).to(cur_lat.dtype)
    return new_rgb, new_lat, False


class ProgressiveAnchorCanvas:
    """Stateful single-write PAB anchor manager for packed-token rectified-flow editors."""

    def __init__(
        self,
        z0_packed: torch.Tensor,
        height: int,
        width: int,
        h_lat: int,
        w_lat: int,
        config: Optional[PABConfig] = None,
    ):
        self.cfg = config or PABConfig()
        self.z_anchor = z0_packed.clone()
        self.height = int(height)
        self.width = int(width)
        self.h_lat = int(h_lat)
        self.w_lat = int(w_lat)
        self.reset_turns: List[int] = []

    def blend_conditioning(self, z_prev: torch.Tensor, turn_idx: int) -> torch.Tensor:
        """Blend previous output and living anchor before denoising (zero extra tokens)."""
        if turn_idx == 0 or self.cfg.lambda_anchor <= 0.0:
            return z_prev
        w = self.cfg.lambda_anchor
        return ((1.0 - w) * z_prev.float() + w * self.z_anchor.float()).to(z_prev.dtype)

    def commit_turn(
        self,
        turn_num: int,
        z_prev: torch.Tensor,
        z_cur: torch.Tensor,
        prev_pil: Optional[Image.Image] = None,
        cur_pil: Optional[Image.Image] = None,
        external_edit_mask: Optional[np.ndarray] = None,
    ) -> bool:
        """Commit local edits once into `z_anchor`, or reset on global edits. Returns True on reset."""
        if self.cfg.detector == "latent" and external_edit_mask is None:
            alpha_lat, reset, _ = detect_latent_edit_mask(
                z_prev,
                z_cur,
                h_lat=self.h_lat,
                w_lat=self.w_lat,
                tau_lat=self.cfg.tau_lat,
                use_edge=True,
                edge_weight=self.cfg.edge_weight,
                global_area_thresh=self.cfg.global_area_thresh,
            )
            if reset:
                self.z_anchor = z_cur.clone()
                self.reset_turns.append(turn_num)
                return True
            if float(alpha_lat.max().item()) > 0.0:
                self.z_anchor = ((1.0 - alpha_lat) * self.z_anchor.float() + alpha_lat * z_cur.float()).to(z_cur.dtype)
            return False

        if prev_pil is None or cur_pil is None:
            raise ValueError("`prev_pil` and `cur_pil` are required when detector='lab'.")

        reset, _, _ = should_reset_global_anchor(
            prev_pil,
            cur_pil,
            raw_de_thresh=self.cfg.global_raw_de_thresh,
            area_thresh=self.cfg.global_area_thresh,
            med_de_thresh=self.cfg.global_med_de_thresh,
        )
        if reset:
            self.z_anchor = z_cur.clone()
            self.reset_turns.append(turn_num)
            return True

        _, _, turn_lat_2d = detect_lab_edit_mask(
            prev_pil,
            cur_pil,
            height=self.height,
            width=self.width,
            h_lat=self.h_lat,
            w_lat=self.w_lat,
            de_thresh=self.cfg.de_thresh,
            min_area_frac=self.cfg.min_area_frac,
            dilate_px=self.cfg.dilate_px,
            feather_px=self.cfg.feather_px,
        )
        alpha_lat = turn_lat_2d.view(1, self.h_lat * self.w_lat, 1).to(z_cur.device, dtype=torch.float32)

        if external_edit_mask is not None:
            ext = np.asarray(external_edit_mask, dtype=np.float32)
            if ext.ndim == 3:
                ext = ext[..., 0]
            if ext.shape != (self.height, self.width):
                ext = cv2.resize(ext, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
            ext_lat = F.interpolate(
                torch.from_numpy(np.clip(ext, 0.0, 1.0)).unsqueeze(0).unsqueeze(0),
                size=(self.h_lat, self.w_lat),
                mode="area",
            ).view(1, self.h_lat * self.w_lat, 1).to(z_cur.device, dtype=torch.float32)
            alpha_lat = torch.maximum(alpha_lat, ext_lat)

        if float(alpha_lat.max().item()) > 0.0:
            self.z_anchor = ((1.0 - alpha_lat) * self.z_anchor.float() + alpha_lat * z_cur.float()).to(z_cur.dtype)
        return False
