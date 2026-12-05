"""Architecture-agnostic rectified-flow ODE solvers and curvature-based early stopping.

Implements:
  - First-order Euler (`solver="euler"`, default for exact paper reproduction).
  - Second-order variable-step Adams-Bashforth (`solver="ab2"`): reuses `v_{k-1}` at zero extra
    NFE for O(h^3) local accuracy on smooth continuous-flow models (20-50 steps). Note: few-step
    distilled Euler checkpoints (e.g., 4-step FLUX.2-klein) should keep `solver="euler"`.
  - Curvature-based adaptive early stopping (`early_stop_tol > 0`): halts when successive 1-step
    clean estimates `x0_hat^(k) = x_k - sigma_k * v_k` converge within relative RMS tolerance.
"""
from __future__ import annotations

from typing import Callable, Tuple

import torch


@torch.no_grad()
def integrate_rectified_flow(
    velocity_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    x0: torch.Tensor,
    sigmas: torch.Tensor,
    solver: str = "euler",
    early_stop_tol: float = 0.0,
    min_steps: int = 2,
) -> Tuple[torch.Tensor, int]:
    """Integrate rectified-flow ODE `dx/dsigma = v(x, sigma)` from `sigmas[0]` to `sigmas[-1]`.

    Args:
        velocity_fn: Callable `(x_k, sigma_k) -> v_k` returning velocity tensor of shape like `x0`.
        x0: Initial noise tensor `(B, ...)` in float32 (or cast internally to float32).
        sigmas: 1D monotonic descending schedule of length `num_steps + 1` (ending at `0.0`).
        solver: `"euler"` (1st-order) or `"ab2"` (2nd-order variable-step Adams-Bashforth, 0 extra NFE).
        early_stop_tol: If `> 0`, terminate early once `rms(x0_hat^(k) - x0_hat^(k-1)) / rms(x0_hat^(k)) < tol`.
        min_steps: Minimum number of NFEs before early stopping may trigger (at least 2).

    Returns:
        `(x_final, steps_executed)` with `x_final` in float32.
    """
    if solver not in ("euler", "ab2"):
        raise ValueError(f"Unsupported solver '{solver}'; expected 'euler' or 'ab2'.")

    num_steps = int(sigmas.shape[0]) - 1
    if num_steps <= 0:
        raise ValueError(f"sigmas must have length >= 2, got {sigmas.shape[0]}.")

    x = x0.float()
    v_prev: torch.Tensor | None = None
    h_prev: torch.Tensor | None = None
    x0_hat_prev: torch.Tensor | None = None
    min_k = max(1, int(min_steps) - 1)

    for k in range(num_steps):
        s_cur = sigmas[k]
        s_nxt = sigmas[k + 1]
        h_cur = s_nxt - s_cur  # negative along descending sigma schedule

        v = velocity_fn(x, s_cur).float()

        if early_stop_tol > 0.0:
            x0_hat = x - s_cur * v
            if x0_hat_prev is not None and k >= min_k and k < num_steps - 1:
                diff_rms = torch.sqrt((x0_hat - x0_hat_prev).pow(2).mean() + 1e-12)
                ref_rms = torch.sqrt(x0_hat.pow(2).mean() + 1e-12)
                if float((diff_rms / (ref_rms + 1e-6)).item()) < early_stop_tol:
                    return x0_hat, k + 1
            x0_hat_prev = x0_hat

        if solver == "ab2" and v_prev is not None and h_prev is not None:
            # Exact variable-step Adams-Bashforth 2: h_k * [(1 + h_k/(2*h_{k-1})) v_k - (h_k/(2*h_{k-1})) v_{k-1}]
            ratio = h_cur / (2.0 * h_prev)
            x = x + h_cur * ((1.0 + ratio) * v - ratio * v_prev)
        else:
            x = x + h_cur * v

        v_prev = v
        h_prev = h_cur

    return x, num_steps
