"""Typed configuration dataclasses for ForceEdit DSF training and PAB inference."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class PABConfig:
    """Hyperparameters for Progressive Anchor Blending (PAB).

    Passing regimes:
      - `passing="pixel"` (default): inter-turn 8-bit pixel re-encoding (required for stateless
        APIs/UIs, cross-tool editing, and VAE-free or dual-encoder backbones).
      - `passing="latent"`: closed latent-only passing (`ForceEdit*`) with zero inter-turn VAE
        encode/decode loss on single-backbone latent DiT chains.
    """

    lambda_anchor: float = 0.90
    beta_flow: float = 0.50  # Eq. (6) Blended-Flow ODE anchoring weight (0.0 disables in-denoiser pull)
    dual_ref_mask: bool = True  # Eq. (7) dual-reference guarded mask min(d_prev, d_anchor)
    detector: str = "lab"  # "lab" or "latent"
    passing: str = "pixel"  # "pixel" (pixel re-encoding) or "latent" (closed latent-only)
    de_thresh: float = 8.5
    min_area_frac: float = 0.0002
    dilate_px: int = 24
    feather_px: int = 21
    commit_dilate_px: Optional[int] = None  # Anchor commit dilation (defaults to dilate_px when None)
    commit_feather_px: Optional[int] = None  # Anchor commit feather (defaults to feather_px when None)
    tau_lat: float = 0.45
    edge_weight: float = 0.65
    global_raw_de_thresh: float = 12.0
    global_area_thresh: float = 0.55
    global_med_de_thresh: float = 14.0
    latent_anchor_commit: bool = True  # In passing="latent", emit clean anchor z_anchor on local/keep turns
    pixel_roundtrip: Optional[bool] = None  # Deprecated alias synced with `passing`
    soft_mask: bool = False  # Continuous sigmoid confidence update (opt-in)
    soft_temp: Optional[float] = None  # Sigmoid temp (defaults to 1.5 for 'lab', 0.08 for 'latent')
    adaptive_lambda: bool = False  # Spatially-varying age/confidence-weighted blending (opt-in)
    lambda_min: float = 0.70  # Blending weight on freshly edited tokens when adaptive_lambda=True
    lambda_max: float = 0.96  # Blending weight on long-static background when adaptive_lambda=True
    age_decay: float = 0.50  # Per-turn confidence recovery rate toward lambda_max
    # Internal: values auto-derived by __post_init__, so `dataclasses.replace(cfg, passing=..., detector=...)`
    # re-derives them instead of treating them as explicit (conflicting) user inputs.
    _auto_pixel_roundtrip: Optional[bool] = field(default=None, repr=False, compare=False)
    _auto_soft_temp: Optional[float] = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.passing not in ("pixel", "latent"):
            raise ValueError(f"Unsupported passing mode '{self.passing}'; expected 'pixel' or 'latent'.")
        if self.pixel_roundtrip is not None and self.pixel_roundtrip == self._auto_pixel_roundtrip:
            self.pixel_roundtrip = None  # carried over from a previous derivation, not set by the user
        if self.soft_temp is not None and self.soft_temp == self._auto_soft_temp:
            self.soft_temp = None
        if self.pixel_roundtrip is None:
            self.pixel_roundtrip = self.passing == "pixel"
        else:
            rt = bool(self.pixel_roundtrip)
            if self.passing == "pixel" and not rt:
                self.passing = "latent"
            elif self.passing == "latent" and rt:
                raise ValueError(
                    "Conflicting PABConfig: passing='latent' cannot be combined with pixel_roundtrip=True."
                )
            self.pixel_roundtrip = rt
        self._auto_pixel_roundtrip = self.pixel_roundtrip
        if self.detector not in ("lab", "latent"):
            raise ValueError(f"Unsupported detector '{self.detector}'; expected 'lab' or 'latent'.")
        if not 0.0 <= self.lambda_anchor <= 1.0:
            raise ValueError(f"lambda_anchor must be in [0, 1], got {self.lambda_anchor}.")
        if not 0.0 <= self.beta_flow <= 1.0:
            raise ValueError(f"beta_flow must be in [0, 1], got {self.beta_flow}.")
        if self.soft_temp is None:
            self.soft_temp = 1.5 if self.detector == "lab" else 0.08
            self._auto_soft_temp = self.soft_temp
        else:
            self._auto_soft_temp = None
        if self.soft_temp <= 0.0:
            raise ValueError(f"soft_temp must be positive, got {self.soft_temp}.")
        if not (0.0 <= self.lambda_min <= self.lambda_max <= 1.0):
            raise ValueError(
                f"Expected 0 <= lambda_min <= lambda_max <= 1, got ({self.lambda_min}, {self.lambda_max})."
            )
        if self.dilate_px < 0 or self.feather_px < 0:
            raise ValueError(f"dilate_px and feather_px must be >= 0, got ({self.dilate_px}, {self.feather_px}).")
        if self.commit_dilate_px is not None and self.commit_dilate_px < 0:
            raise ValueError(f"commit_dilate_px must be >= 0, got {self.commit_dilate_px}.")
        if self.commit_feather_px is not None and self.commit_feather_px < 0:
            raise ValueError(f"commit_feather_px must be >= 0, got {self.commit_feather_px}.")

    @classmethod
    def paper(cls, **overrides) -> "PABConfig":
        """Exact paper-reproduction preset (`dilate_px=24, feather_px=21, beta_flow=0.50`)."""
        return cls(**overrides)

    @classmethod
    def tight(cls, **overrides) -> "PABConfig":
        """v1.1 recommended preset: matched tight mask (`dilate=10, feather=9`) + exact geodesic landing (`beta_flow=1.0`).

        Reduces long-horizon mask widening while preserving small/thin natural edits and No-Op stability.
        """
        params = dict(dilate_px=10, feather_px=9, beta_flow=1.0, dual_ref_mask=True)
        params.update(overrides)
        return cls(**params)

    @classmethod
    def fast(cls, **overrides) -> "PABConfig":
        """Zero-extra-VAE-decode latent detector preset (~1.02x vanilla latency) with exact geodesic landing."""
        params = dict(detector="latent", beta_flow=1.0, dual_ref_mask=True)
        params.update(overrides)
        return cls(**params)


@dataclass
class DSFConfig:
    """Default hyperparameters for Debiased Self-Forcing (DSF) LoRA training."""

    lora_rank: int = 16
    warmup_iters: int = 5
    total_iters: int = 380
    student_interval: int = 5
    cfg_scale: float = 2.0
    student_lr: float = 4e-5
    aux_lr: float = 8e-6
    weight_decay: float = 0.01
    grad_clip: float = 10.0
    p_pixel_rt: float = 0.50
    identity_weight: float = 0.25
    adaptive_otsu: bool = True
    affine_debias_strength: float = 0.0  # 0.0 = 1st-order DC debias; >0 adds 2nd-order std matching
    keep_noise_std: float = 0.0  # >0 enables contractive Jacobian-Frobenius keep regularization
    batch_cfg: bool = False  # Optional batched [cond, uncond] teacher pass (useful at microbatch=1)
    rollout_reuse_steps: int = 1  # >1 reuses frozen-student rollouts across consecutive aux steps
    weighted_exit: bool = True
    save_every_student: int = 25
    seed: int = 42
