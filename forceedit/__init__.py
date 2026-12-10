"""ForceEdit: Scaling Multi-Turn Image Editing to 1,000 Turns."""
from __future__ import annotations

from .config import DSFConfig, PABConfig
from .debias import (
    compute_dmd_target,
    compute_otsu_background_mask,
    debias_teacher_prediction,
    sample_exit_step,
)
from .flux2 import Flux2KleinBackend, export_diffusers_lora, load_forceedit_lora
from .pab import (
    ProgressiveAnchor,
    blend_dual_encoder_rgb,
    compute_lab_pab_tensor,
    detect_lab_edit_mask,
    detect_latent_edit_mask,
    detect_latent_edit_mask_tensor,
    should_reset_global_anchor,
    update_dual_encoder_anchors,
)
from .revelio_compat import (
    DEFAULT_REVELIO_WEIGHTS,
    ForceEditRevelioSession,
    compose_sparse_anchor,
    resolve_forceedit_subfolder,
)
from .session import ForceEditSession
from .solvers import integrate_rectified_flow

__version__ = "1.0.0"

__all__ = [
    "DEFAULT_REVELIO_WEIGHTS",
    "DSFConfig",
    "Flux2KleinBackend",
    "ForceEditRevelioSession",
    "ForceEditSession",
    "PABConfig",
    "ProgressiveAnchor",
    "blend_dual_encoder_rgb",
    "compose_sparse_anchor",
    "compute_dmd_target",
    "compute_lab_pab_tensor",
    "compute_otsu_background_mask",
    "debias_teacher_prediction",
    "detect_lab_edit_mask",
    "detect_latent_edit_mask",
    "detect_latent_edit_mask_tensor",
    "export_diffusers_lora",
    "integrate_rectified_flow",
    "load_forceedit_lora",
    "resolve_forceedit_subfolder",
    "sample_exit_step",
    "should_reset_global_anchor",
    "update_dual_encoder_anchors",
]
