"""ForceEdit: Debiased Self-Forcing and Progressive Anchoring for Multi-Turn Image Editing."""
from __future__ import annotations

from .debias import (
    compute_adaptive_otsu_bg_mask,
    debias_teacher_prediction,
    sample_exit_step,
)
from .pab import (
    ProgressiveAnchorCanvas,
    blend_dual_encoder_rgb_canvas,
    check_global_reset_gate,
    compute_latent_turn_mask,
    compute_turn_edit_masks,
    update_dual_encoder_canvases,
)
from .session import ForceEditSession

__version__ = "1.0.0"

__all__ = [
    "ForceEditSession",
    "ProgressiveAnchorCanvas",
    "blend_dual_encoder_rgb_canvas",
    "check_global_reset_gate",
    "compute_adaptive_otsu_bg_mask",
    "compute_latent_turn_mask",
    "compute_turn_edit_masks",
    "debias_teacher_prediction",
    "sample_exit_step",
    "update_dual_encoder_canvases",
]
