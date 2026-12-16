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

from typing import Callable, Optional, Tuple

import torch


@torch.no_grad()
def integrate_rectified_flow(
    velocity_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    x0: torch.Tensor,
    sigmas: torch.Tensor,
    solver: str = "euler",
    early_stop_tol: float = 0.0,
    min_steps: int = 2,
    z_anchor: Optional[torch.Tensor] = None,
    beta_flow: float = 0.0,
    live_mask_fn: Optional[Callable[[torch.Tensor], Tuple[Optional[torch.Tensor], bool]]] = None,
) -> Tuple[torch.Tensor, int]:
    """Integrate rectified-flow ODE `dx/dsigma = v(x, sigma)` from `sigmas[0]` to `sigmas[-1]`.

    Args:
        velocity_fn: Callable `(x_k, sigma_k) -> v_k` returning velocity tensor of shape like `x0`.
        x0: Initial noise tensor `(B, ...)` in float32 (or cast internally to float32).
        sigmas: 1D monotonic descending schedule of length `num_steps + 1` (ending at `0.0`).
        solver: `"euler"` (1st-order) or `"ab2"` (2nd-order variable-step Adams-Bashforth, 0 extra NFE).
        early_stop_tol: If `> 0`, terminate early once `rms(x0_hat^(k) - x0_hat^(k-1)) / rms(x0_hat^(k)) < tol`.
        min_steps: Minimum number of NFEs before early stopping may trigger (at least 2).
        z_anchor: Optional clean progressive anchor tensor matching `x0` for Eq. (6) Blended-Flow Anchoring.
        beta_flow: Velocity-anchoring weight in `[0, 1]` on unedited tokens at the final step (`0.50` default in PAB).
        live_mask_fn: Optional callback `(x0_hat) -> (alpha_live, is_global)` invoked at step `num_steps - 2`.

    Returns:
        `(x_final, steps_executed)` with `x_final` in float32.
    """
    if solver not in ("euler", "ab2"):
        raise ValueError(f"Unsupported solver '{solver}'; expected 'euler' or 'ab2'.")

    num_steps = int(sigmas.shape[0]) - 1
    if num_steps <= 0:
        raise ValueError(f"sigmas must have length >= 2, got {sigmas.shape[0]}.")

    eps0 = x0.float()
    x = eps0.clone()
    v_prev: torch.Tensor | None = None
    h_prev: torch.Tensor | None = None
    x0_hat_prev: torch.Tensor | None = None
    min_k = max(1, int(min_steps) - 1)

    use_blended_flow = (
        z_anchor is not None
        and live_mask_fn is not None
        and float(beta_flow) > 0.0
        and num_steps >= 2
    )
    z_anc_f = z_anchor.float() if use_blended_flow else None
    alpha_live: Optional[torch.Tensor] = None
    is_global_live = False
    live_mask_evaluated = False

    def _eval_live_mask(x0_est: torch.Tensor) -> None:
        nonlocal alpha_live, is_global_live, live_mask_evaluated
        if live_mask_evaluated:
            return
        live_mask_evaluated = True
        alpha_live, is_global_live = live_mask_fn(x0_est)
        if alpha_live is not None and not is_global_live:
            alpha_live = alpha_live.to(device=x0_est.device, dtype=torch.float32).clamp(0.0, 1.0)

    for k in range(num_steps):
        s_cur = sigmas[k]
        s_nxt = sigmas[k + 1]
        h_cur = s_nxt - s_cur  # negative along descending sigma schedule

        v = velocity_fn(x, s_cur).float()

        if use_blended_flow and k == num_steps - 2:
            _eval_live_mask(x - s_cur * v)

        if (
            use_blended_flow
            and k == num_steps - 1
            and alpha_live is not None
            and not is_global_live
            and float(s_cur.item()) > 1e-4
        ):
            v_anc = (x - z_anc_f) / s_cur
            w_vel = float(beta_flow) * (1.0 - alpha_live)
            v = (1.0 - w_vel) * v + w_vel * v_anc

        if early_stop_tol > 0.0:
            x0_hat = x - s_cur * v
            if x0_hat_prev is not None and k >= min_k and k < num_steps - 1:
                diff_rms = torch.sqrt((x0_hat - x0_hat_prev).pow(2).mean() + 1e-12)
                ref_rms = torch.sqrt(x0_hat.pow(2).mean() + 1e-12)
                if float((diff_rms / (ref_rms + 1e-6)).item()) < early_stop_tol:
                    if use_blended_flow:
                        # Equivalent 1-step clean landing of velocity anchoring:
                        # x - s * ((1 - w) v + w (x - z_anc)/s) = (1 - w) * x0_hat + w * z_anc
                        _eval_live_mask(x0_hat)
                        if alpha_live is not None and not is_global_live:
                            w_vel = float(beta_flow) * (1.0 - alpha_live)
                            x0_hat = torch.lerp(x0_hat, z_anc_f, w_vel)
                    return x0_hat, k + 1
            x0_hat_prev = x0_hat

        # Under Blended-Flow anchoring the last update must be a single Euler step so that
        # `x - s * v_anc` lands exactly on `z_anchor` for unedited tokens (AB2 would mix in the
        # stale, un-anchored `v_prev`, which also predates the step-K-2 geodesic blend).
        anchored_last = use_blended_flow and k == num_steps - 1
        if solver == "ab2" and v_prev is not None and h_prev is not None and not anchored_last:
            # Exact variable-step Adams-Bashforth 2: h_k * [(1 + h_k/(2*h_{k-1})) v_k - (h_k/(2*h_{k-1})) v_{k-1}]
            ratio = h_cur / (2.0 * h_prev)
            x = x + h_cur * ((1.0 + ratio) * v - ratio * v_prev)
        else:
            x = x + h_cur * v

        if use_blended_flow and k == num_steps - 2 and alpha_live is not None and not is_global_live:
            x_geo = (1.0 - s_nxt) * z_anc_f + s_nxt * eps0
            x = alpha_live * x + (1.0 - alpha_live) * x_geo

        v_prev = v
        h_prev = h_cur

    return x, num_steps
