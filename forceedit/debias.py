"""Debiased Self-Forcing (DSF) primitives: untouched-token teacher bias removal and exit-step sampling."""
from __future__ import annotations

import random
from typing import Tuple

import torch


def sample_exit_step(num_steps: int, weighted: bool, rng: random.Random) -> int:
    """Sample a denoising exit step for DSF rollouts.

    For 4-step rectified-flow editors, late-skewed weights [0.10, 0.15, 0.30, 0.45]
    concentrate 75% of updates on the final two high-leverage Euler intervals while
    still visiting every step.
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
    return rng.randrange(num_steps)


def compute_adaptive_otsu_bg_mask(
    tok_diff: torch.Tensor,
    n_bins: int = 64,
    eta_min: float = 0.25,
    q_min: float = 0.15,
    q_max: float = 0.75,
    q_fallback: float = 0.50,
) -> torch.Tensor:
    """Adaptive bimodal 1D Otsu background mask on log(d_n + 1e-6) (Corollary 1).

    Separates unedited background tokens from edited tokens in both localized edits
    (|S| < 0.5) and large-area scene/background edits (|S| > 0.5). Falls back to
    fixed quantile `q_fallback` when the log-energy histogram is unimodal (eta < eta_min).

    Args:
        tok_diff: Per-token squared discrepancy of shape `(B, N)`.
        n_bins: Number of histogram bins for 1D Otsu thresholding.
        eta_min: Minimum between-class variance ratio required to accept the Otsu split.
        q_min: Minimum fraction of tokens retained as background.
        q_max: Maximum fraction of tokens retained as background.
        q_fallback: Fallback quantile when distribution is unimodal.

    Returns:
        Binary float background mask of shape `(B, N, 1)` on `tok_diff.device`.
    """
    bsz, _ = tok_diff.shape
    masks = []
    for b in range(bsz):
        d = tok_diff[b].detach().float()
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
                    thresh_log = float(centers[best_k].item())
                    frac = float((ld <= thresh_log).float().mean().item())
                    q_star = float(min(max(frac, q_min), q_max))
        q_val = torch.quantile(d, q_star)
        masks.append((d <= q_val).float())
    return torch.stack(masks, dim=0).unsqueeze(-1)


def debias_teacher_prediction(
    x0_teacher: torch.Tensor,
    z0: torch.Tensor,
    adaptive_otsu: bool = True,
    quantile: float = 0.50,
    eps: float = 1e-5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Subtract the guided teacher's uniform color/luminance bias estimated over untouched tokens.

    Args:
        x0_teacher: Teacher one-step clean estimate `(B, N, C)` (float32).
        z0: Clean source latents `(B, N, C)`.
        adaptive_otsu: If True, uses adaptive 1D Otsu background selection; otherwise fixed quantile.
        quantile: Quantile used when `adaptive_otsu=False`.
        eps: Numerical stability epsilon.

    Returns:
        `(x0_debiased, mu_bias)` where `mu_bias` has shape `(B, 1, C)`.
    """
    z0_f = z0.float()
    diff = x0_teacher.float() - z0_f
    tok_diff = diff.pow(2).mean(dim=-1)  # (B, N)
    if adaptive_otsu:
        m_bg = compute_adaptive_otsu_bg_mask(tok_diff)
    else:
        q_val = torch.quantile(tok_diff, quantile, dim=1, keepdim=True)
        m_bg = (tok_diff <= q_val).unsqueeze(-1).float()
    mu_bias = (diff * m_bg).sum(dim=1, keepdim=True) / (m_bg.sum(dim=1, keepdim=True) + eps)
    return x0_teacher.float() - mu_bias, mu_bias
