"""Debiased Self-Forcing (DSF) primitives: exit-step sampling, 1D Otsu debiasing, and DMD targets."""
from __future__ import annotations

import random
from typing import Tuple

import torch


def sample_exit_step(num_steps: int, weighted: bool, rng: random.Random) -> int:
    """Sample a denoising exit step, optionally skewed toward late steps."""
    if weighted and num_steps == 4:
        return rng.choices((0, 1, 2, 3), weights=(0.10, 0.15, 0.30, 0.45), k=1)[0]
    if weighted and num_steps == 8:
        return rng.choices((4, 5, 6, 7), weights=(0.10, 0.20, 0.30, 0.40), k=1)[0]
    return rng.randrange(num_steps)


def compute_otsu_background_mask(
    token_diff: torch.Tensor,
    n_bins: int = 64,
    eta_min: float = 0.25,
    q_min: float = 0.15,
    q_max: float = 0.75,
    q_fallback: float = 0.50,
) -> torch.Tensor:
    """Vectorized 1D Otsu background mask on `log(d_n + 1e-6)`.

    Separates unedited background tokens from edited tokens for both local and
    large-area edits, falling back to `q_fallback` when the log-energy histogram
    is unimodal (`eta < eta_min`).

    Args:
        token_diff: Per-token squared discrepancy of shape `(B, N)`.

    Returns:
        Binary float background mask of shape `(B, N, 1)`.
    """
    diff_sq = token_diff.detach().float()
    batch_size, num_tokens = diff_sq.shape
    device = diff_sq.device

    log_diff = torch.log(diff_sq + 1e-6)
    lo = log_diff.amin(dim=1, keepdim=True)
    hi = log_diff.amax(dim=1, keepdim=True)
    span = hi - lo
    non_degenerate = span.squeeze(1) >= 1e-5
    safe_span = torch.where(span >= 1e-5, span, torch.ones_like(span))

    bin_idx = ((log_diff - lo) / safe_span * n_bins).floor().long().clamp(0, n_bins - 1)
    hist = torch.zeros((batch_size, n_bins), device=device, dtype=torch.float32)
    hist.scatter_add_(1, bin_idx, torch.ones_like(log_diff))
    prob = hist / (hist.sum(dim=1, keepdim=True) + 1e-12)

    grid = (torch.arange(n_bins, device=device, dtype=torch.float32) + 0.5) / n_bins
    centers = lo + grid.unsqueeze(0) * safe_span

    w0 = torch.cumsum(prob, dim=1)
    w1 = 1.0 - w0
    mu_k = torch.cumsum(prob * centers, dim=1)
    mu_total = mu_k[:, -1:]
    var_total = ((centers - mu_total).pow(2) * prob).sum(dim=1).clamp(min=1e-12)

    valid = (w0 > 1e-5) & (w1 > 1e-5)
    var_between = torch.where(
        valid,
        (mu_total * w0 - mu_k).pow(2) / (w0 * w1 + 1e-12),
        torch.zeros_like(w0),
    )
    best_var, best_k = var_between.max(dim=1)
    use_otsu = non_degenerate & valid.any(dim=1) & ((best_var / var_total) >= eta_min)

    bg_frac = w0.gather(1, best_k.unsqueeze(1)).squeeze(1).clamp(min=q_min, max=q_max)
    q_star = torch.where(use_otsu, bg_frac, torch.full_like(bg_frac, q_fallback))

    sorted_diff = torch.sort(diff_sq, dim=1).values
    pos = q_star * (num_tokens - 1)
    idx_lo = pos.floor().long().clamp(0, num_tokens - 1)
    idx_hi = (idx_lo + 1).clamp(0, num_tokens - 1)
    frac = (pos - idx_lo.float()).unsqueeze(1)
    q_val = sorted_diff.gather(1, idx_lo.unsqueeze(1)) * (1.0 - frac) + sorted_diff.gather(1, idx_hi.unsqueeze(1)) * frac
    return (diff_sq <= q_val).float().unsqueeze(-1)


def _apply_masked_debias(
    x: torch.Tensor,
    ref: torch.Tensor,
    mask: torch.Tensor,
    reduce_dims: Tuple[int, ...],
    denom: torch.Tensor,
    affine_strength: float,
    eps: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Subtract masked mean bias (and optionally match background std when `affine_strength > 0`)."""
    mu_x = (x * mask).sum(dim=reduce_dims, keepdim=True) / denom
    mu_ref = (ref * mask).sum(dim=reduce_dims, keepdim=True) / denom
    bias = mu_x - mu_ref
    if affine_strength > 0.0:
        std_x = torch.sqrt(((x - mu_x).pow(2) * mask).sum(dim=reduce_dims, keepdim=True) / denom + eps)
        std_ref = torch.sqrt(((ref - mu_ref).pow(2) * mask).sum(dim=reduce_dims, keepdim=True) / denom + eps)
        scale = (std_ref / (std_x + eps)).clamp(0.5, 2.0)
        gamma = (1.0 - affine_strength) + affine_strength * scale
        return gamma * (x - mu_x) + mu_ref, bias
    return x - bias, bias


def debias_teacher_prediction(
    x0_teacher: torch.Tensor,
    z0: torch.Tensor,
    adaptive_otsu: bool = True,
    quantile: float = 0.50,
    rgb_patch_mode: bool = False,
    affine_strength: float = 0.0,
    eps: float = 1e-5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Remove the guided teacher's uniform color bias estimated strictly over unedited tokens.

    Args:
        x0_teacher: Teacher clean estimate of shape `(B, N, C)`.
        z0: Clean source tokens of shape `(B, N, C)`.
        adaptive_otsu: Use 1D Otsu background selection (else fixed `quantile`).
        quantile: Quantile used when `adaptive_otsu=False`.
        rgb_patch_mode: Pool bias into a uniform 3-channel RGB shift for VAE-free patch models.
        affine_strength: Optional background standard-deviation matching weight in `[0, 1]`.
        eps: Numerical stability constant.

    Returns:
        `(x0_debiased, mu_bias)`.
    """
    x0_f = x0_teacher.float()
    z0_f = z0.float()
    token_diff = (x0_f - z0_f).pow(2).mean(dim=-1)

    if adaptive_otsu:
        bg_mask = compute_otsu_background_mask(token_diff)
    else:
        q_val = torch.quantile(token_diff, quantile, dim=1, keepdim=True)
        bg_mask = (token_diff <= q_val).unsqueeze(-1).float()

    if rgb_patch_mode:
        batch_size, num_tokens, channels = x0_f.shape
        if channels % 3 != 0:
            raise ValueError(f"rgb_patch_mode=True requires channel dim divisible by 3, got {channels}.")
        x_rgb = x0_f.reshape(batch_size, num_tokens, -1, 3)
        z_rgb = z0_f.reshape(batch_size, num_tokens, -1, 3)
        mask_4d = bg_mask.unsqueeze(-1)
        denom = mask_4d.sum(dim=(1, 2), keepdim=True) * x_rgb.shape[2] + eps
        debiased, mu_rgb = _apply_masked_debias(
            x_rgb, z_rgb, mask_4d, reduce_dims=(1, 2), denom=denom, affine_strength=affine_strength, eps=eps
        )
        return debiased.reshape(batch_size, num_tokens, channels), mu_rgb

    denom = bg_mask.sum(dim=1, keepdim=True) + eps
    return _apply_masked_debias(
        x0_f, z0_f, bg_mask, reduce_dims=(1,), denom=denom, affine_strength=affine_strength, eps=eps
    )


def compute_dmd_target(
    xhat_student: torch.Tensor,
    x0_teacher: torch.Tensor,
    x0_aux: torch.Tensor,
    eps: float = 1e-4,
    clamp: float = 20.0,
) -> Tuple[torch.Tensor, float]:
    """Compute the normalized distribution-matching distillation target `xhat - g`."""
    denom = torch.mean(torch.abs(xhat_student - x0_teacher), dim=(1, 2), keepdim=True).clamp(min=eps)
    grad = ((x0_aux - x0_teacher) / denom).clamp(-clamp, clamp)
    return xhat_student - grad, float(grad.abs().mean().item())
