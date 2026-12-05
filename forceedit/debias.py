"""Debiased Self-Forcing (DSF) primitives: exit-step sampling, vectorized Otsu debiasing, and DMD targets."""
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
    """Batch-vectorized, zero-sync 1D Otsu background mask on `log(d_n + 1e-6)` (Corollary 1).

    Separates unedited background tokens from edited tokens across both localized edits
    (`|S| < 0.5`) and large-area edits (`|S| > 0.5`). Falls back to `q_fallback` when
    the log-energy histogram is unimodal (`eta < eta_min`). Runs strictly on `token_diff.device`
    with zero Python batch loops and zero `.item()` host synchronizations.

    Args:
        token_diff: Per-token squared discrepancy of shape `(B, N)`.

    Returns:
        Binary float background mask of shape `(B, N, 1)`.
    """
    d = token_diff.detach().float()
    bsz, n_tok = d.shape
    device = d.device

    ld = torch.log(d + 1e-6)
    lo = ld.amin(dim=1, keepdim=True)
    hi = ld.amax(dim=1, keepdim=True)
    span = hi - lo
    non_degenerate = span.squeeze(1) >= 1e-5
    safe_span = torch.where(span >= 1e-5, span, torch.ones_like(span))

    # Vectorized B x n_bins uniform histogram via scatter_add_ (matches torch.histc)
    bin_idx = ((ld - lo) / safe_span * n_bins).floor().long().clamp(0, n_bins - 1)
    hist = torch.zeros((bsz, n_bins), device=device, dtype=torch.float32)
    hist.scatter_add_(1, bin_idx, torch.ones_like(ld))
    prob = hist / (hist.sum(dim=1, keepdim=True) + 1e-12)

    grid = (torch.arange(n_bins, device=device, dtype=torch.float32) + 0.5) / n_bins
    centers = lo + grid.unsqueeze(0) * safe_span  # (B, n_bins)

    w0 = torch.cumsum(prob, dim=1)
    w1 = 1.0 - w0
    mu_k = torch.cumsum(prob * centers, dim=1)
    mu_t = mu_k[:, -1:]
    var_tot = ((centers - mu_t).pow(2) * prob).sum(dim=1).clamp(min=1e-12)

    valid = (w0 > 1e-5) & (w1 > 1e-5)
    var_b = torch.where(
        valid,
        (mu_t * w0 - mu_k).pow(2) / (w0 * w1 + 1e-12),
        torch.zeros_like(w0),
    )
    best_var, best_k = var_b.max(dim=1)  # (B,)
    eta = best_var / var_tot
    use_otsu = non_degenerate & valid.any(dim=1) & (eta >= eta_min)

    # w0[best_k] is the exact cumulative background fraction in bins 0..best_k
    frac = w0.gather(1, best_k.unsqueeze(1)).squeeze(1).clamp(min=q_min, max=q_max)
    q_star = torch.where(use_otsu, frac, torch.full_like(frac, q_fallback))

    # Vectorized linear-interpolated per-row quantile (matches torch.quantile with zero host sync)
    sorted_d = torch.sort(d, dim=1).values
    pos = q_star * (n_tok - 1)
    idx_lo = pos.floor().long().clamp(0, n_tok - 1)
    idx_hi = (idx_lo + 1).clamp(0, n_tok - 1)
    alpha = (pos - idx_lo.float()).unsqueeze(1)
    q_val = sorted_d.gather(1, idx_lo.unsqueeze(1)) * (1.0 - alpha) + sorted_d.gather(1, idx_hi.unsqueeze(1)) * alpha
    return (d <= q_val).float().unsqueeze(-1)


def debias_teacher_prediction(
    x0_teacher: torch.Tensor,
    z0: torch.Tensor,
    adaptive_otsu: bool = True,
    quantile: float = 0.50,
    rgb_patch_mode: bool = False,
    affine_strength: float = 0.0,
    eps: float = 1e-5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Remove the guided teacher's unedited-region bias estimated on Otsu background tokens.

    By default (`affine_strength=0.0`), performs exact 1st-order DC centering (Eq. 2).
    When `affine_strength > 0` (in `(0, 1]`), additionally matches per-channel 2nd-order
    standard deviation on the unedited background region to suppress contrast/saturation inflation.

    Args:
        x0_teacher: Teacher one-step clean estimate `(B, N, C)`.
        z0: Clean source tokens `(B, N, C)`.
        adaptive_otsu: Use Corollary 1 adaptive 1D Otsu background selection (else fixed `quantile`).
        quantile: Quantile fallback when `adaptive_otsu=False`.
        rgb_patch_mode: For VAE-free pixel-patch editors (e.g., SenseNova-U1.5 where `C = P*P*3`),
            pool bias spatially into a uniform 3-channel RGB offset to prevent patch-grid artifacts.
        affine_strength: Optional 2nd-order per-channel variance matching blend in `[0, 1]`.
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
        x_rgb = x0_f.view(bsz, n_tok, -1, 3)
        z_rgb = z0_f.view(bsz, n_tok, -1, 3)
        bg_mask_4d = bg_mask.unsqueeze(-1)
        denom = bg_mask_4d.sum(dim=(1, 2), keepdim=True) * x_rgb.shape[2] + eps
        mu_x = (x_rgb * bg_mask_4d).sum(dim=(1, 2), keepdim=True) / denom
        mu_z = (z_rgb * bg_mask_4d).sum(dim=(1, 2), keepdim=True) / denom
        mu_rgb = mu_x - mu_z
        if affine_strength > 0.0:
            std_x = torch.sqrt(((x_rgb - mu_x).pow(2) * bg_mask_4d).sum(dim=(1, 2), keepdim=True) / denom + eps)
            std_z = torch.sqrt(((z_rgb - mu_z).pow(2) * bg_mask_4d).sum(dim=(1, 2), keepdim=True) / denom + eps)
            scale = (std_z / (std_x + eps)).clamp(0.5, 2.0)
            gamma = (1.0 - affine_strength) + affine_strength * scale
            debiased = (gamma * (x_rgb - mu_x) + mu_z).view(bsz, n_tok, ch)
        else:
            debiased = (x_rgb - mu_rgb).view(bsz, n_tok, ch)
        return debiased, mu_rgb

    denom = bg_mask.sum(dim=1, keepdim=True) + eps
    mu_x = (x0_f * bg_mask).sum(dim=1, keepdim=True) / denom
    mu_z = (z0_f * bg_mask).sum(dim=1, keepdim=True) / denom
    mu_bias = mu_x - mu_z
    if affine_strength > 0.0:
        std_x = torch.sqrt(((x0_f - mu_x).pow(2) * bg_mask).sum(dim=1, keepdim=True) / denom + eps)
        std_z = torch.sqrt(((z0_f - mu_z).pow(2) * bg_mask).sum(dim=1, keepdim=True) / denom + eps)
        scale = (std_z / (std_x + eps)).clamp(0.5, 2.0)
        gamma = (1.0 - affine_strength) + affine_strength * scale
        return gamma * (x0_f - mu_x) + mu_z, mu_bias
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
