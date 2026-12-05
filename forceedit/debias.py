"""Debiased Self-Forcing (DSF) primitives: exit-step sampling, Otsu color-bias removal, and DMD targets."""
from __future__ import annotations

import random
from typing import Tuple

import torch


def sample_exit_step(num_steps: int, weighted: bool, rng: random.Random) -> int:
    """Sample a denoising exit step for DSF rollouts.

    Supports late-skewed weighting for both 4-step editors (`[0.10, 0.15, 0.30, 0.45]`)
    and 8-step editors (steps `{4, 5, 6, 7}` with `[0.10, 0.20, 0.30, 0.40]`).
    """
    if weighted and num_steps == 4:
        r = rng.random()
        if r < 0.10:
            return 0
        if r < 0.25:
            return 1
        if r < 0.55:
            return 2
        return 3
    if weighted and num_steps == 8:
        r = rng.random()
        if r < 0.10:
            return 4
        if r < 0.30:
            return 5
        if r < 0.60:
            return 6
        return 7
    return rng.randrange(num_steps)


def compute_otsu_background_mask(
    token_diff: torch.Tensor,
    n_bins: int = 64,
    eta_min: float = 0.25,
    q_min: float = 0.15,
    q_max: float = 0.75,
    q_fallback: float = 0.50,
) -> torch.Tensor:
    """Adaptive bimodal 1D Otsu background mask on `log(d_n + 1e-6)` (Corollary 1).

    Separates untouched background tokens from edited tokens across both localized edits
    (`|S| < 0.5`) and large-area edits (`|S| > 0.5`). Falls back to `q_fallback` when
    the log-energy histogram is unimodal (`eta < eta_min`).

    Args:
        token_diff: Per-token squared discrepancy of shape `(B, N)`.

    Returns:
        Binary float background mask of shape `(B, N, 1)`.
    """
    bsz, _ = token_diff.shape
    masks = []
    for b in range(bsz):
        d = token_diff[b].detach().float()
        ld = torch.log(d + 1e-6)
        lo, hi = float(ld.min().item()), float(ld.max().item())
        q_star = q_fallback
        if (hi - lo) >= 1e-5:
            hist = torch.histc(ld, bins=n_bins, min=lo, max=hi)
            prob = hist / (hist.sum() + 1e-12)
            centers = torch.linspace(lo, hi, n_bins, device=d.device)
            w0 = torch.cumsum(prob, dim=0)
            w1 = 1.0 - w0
            mu_k = torch.cumsum(prob * centers, dim=0)
            mu_t = mu_k[-1]
            var_tot = ((centers - mu_t).pow(2) * prob).sum().clamp(min=1e-12)
            valid = (w0 > 1e-5) & (w1 > 1e-5)
            if valid.any():
                var_b = torch.where(
                    valid,
                    (mu_t * w0 - mu_k).pow(2) / (w0 * w1 + 1e-12),
                    torch.zeros_like(w0),
                )
                best_k = int(torch.argmax(var_b).item())
                eta = float((var_b[best_k] / var_tot).item())
                if eta >= eta_min:
                    frac = float((ld <= float(centers[best_k].item())).float().mean().item())
                    q_star = float(min(max(frac, q_min), q_max))
        q_val = torch.quantile(d, q_star)
        masks.append((d <= q_val).float())
    return torch.stack(masks, dim=0).unsqueeze(-1)


def debias_teacher_prediction(
    x0_teacher: torch.Tensor,
    z0: torch.Tensor,
    adaptive_otsu: bool = True,
    quantile: float = 0.50,
    rgb_patch_mode: bool = False,
    eps: float = 1e-5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Subtract the guided teacher's uniform color/luminance bias estimated on untouched tokens.

    Args:
        x0_teacher: Teacher one-step clean estimate `(B, N, C)`.
        z0: Clean source tokens `(B, N, C)`.
        adaptive_otsu: Use Corollary 1 adaptive 1D Otsu background selection (else fixed `quantile`).
        quantile: Quantile fallback when `adaptive_otsu=False`.
        rgb_patch_mode: For VAE-free pixel-patch editors (e.g., SenseNova-U1.5 where `C = P*P*3`),
            pool bias spatially into a uniform 3-channel RGB offset to prevent patch-grid artifacts.
        eps: Numerical stability constant.

    Returns:
        `(x0_debiased, mu_bias)`.
    """
    x0_f = x0_teacher.float()
    z0_f = z0.float()
    diff = x0_f - z0_f
    token_diff = diff.pow(2).mean(dim=-1)

    if adaptive_otsu:
        bg_mask = compute_otsu_background_mask(token_diff)
    else:
        q_val = torch.quantile(token_diff, quantile, dim=1, keepdim=True)
        bg_mask = (token_diff <= q_val).unsqueeze(-1).float()

    if rgb_patch_mode:
        bsz, n_tok, ch = x0_f.shape
        diff_rgb = diff.view(bsz, n_tok, -1, 3)
        bg_mask_4d = bg_mask.unsqueeze(-1)
        mu_rgb = (diff_rgb * bg_mask_4d).sum(dim=(1, 2), keepdim=True) / (
            bg_mask_4d.sum(dim=(1, 2), keepdim=True) * diff_rgb.shape[2] + eps
        )
        debiased = (x0_f.view(bsz, n_tok, -1, 3) - mu_rgb).view(bsz, n_tok, ch)
        return debiased, mu_rgb

    mu_bias = (diff * bg_mask).sum(dim=1, keepdim=True) / (bg_mask.sum(dim=1, keepdim=True) + eps)
    return x0_f - mu_bias, mu_bias


def compute_dmd_target(
    xhat_student: torch.Tensor,
    x0_teacher: torch.Tensor,
    x0_aux: torch.Tensor,
    eps: float = 1e-4,
    clamp: float = 20.0,
) -> Tuple[torch.Tensor, float]:
    """Compute normalized distribution-matching distillation target `xhat - g`."""
    denom = torch.mean(torch.abs(xhat_student - x0_teacher), dim=(1, 2), keepdim=True).clamp(min=eps)
    grad = ((x0_aux - x0_teacher) / denom).clamp(-clamp, clamp)
    return xhat_student - grad, float(grad.abs().mean().item())
