"""Unit tests for core ForceEdit DSF debiasing, PAB anchoring, and evaluation metrics."""
from __future__ import annotations

import random

import numpy as np
from PIL import Image
import torch

from forceedit import (
    PABConfig,
    ProgressiveAnchorCanvas,
    blend_dual_encoder_rgb,
    compute_dmd_target,
    debias_teacher_prediction,
    detect_latent_edit_mask,
    sample_exit_step,
    update_dual_encoder_anchors,
)
from forceedit.metrics import delta_e_lab, psnr


def test_debias_recovers_exact_uniform_bias_latent():
    torch.manual_seed(0)
    z0 = torch.randn(2, 64, 16)
    bias = torch.randn(2, 1, 16) * 0.5
    x0_teacher = z0 + bias
    x0_teacher[:, :12, :] += 4.0  # localized edit on <50% tokens
    x0_deb, mu = debias_teacher_prediction(x0_teacher, z0, adaptive_otsu=True)
    assert (mu - bias).abs().max().item() < 1e-4
    assert (x0_deb[:, 12:, :] - z0[:, 12:, :]).abs().max().item() < 1e-4


def test_debias_recovers_uniform_rgb_bias_vae_free():
    torch.manual_seed(1)
    z0 = torch.randn(1, 32, 12)  # 4 pixels x 3 RGB channels per patch
    rgb_bias = torch.tensor([[[[0.3, -0.2, 0.5]]]])
    x0_teacher = (z0.view(1, 32, 4, 3) + rgb_bias).view(1, 32, 12)
    x0_teacher[:, :6, :] += 5.0
    x0_deb, mu_rgb = debias_teacher_prediction(x0_teacher, z0, adaptive_otsu=True, rgb_patch_mode=True)
    assert (mu_rgb - rgb_bias).abs().max().item() < 1e-4
    assert (x0_deb[:, 6:, :] - z0[:, 6:, :]).abs().max().item() < 1e-4


def test_dmd_target_and_exit_step():
    rng = random.Random(42)
    steps_4 = {sample_exit_step(4, weighted=True, rng=rng) for _ in range(200)}
    steps_8 = {sample_exit_step(8, weighted=True, rng=rng) for _ in range(200)}
    assert steps_4 == {0, 1, 2, 3}
    assert steps_8 == {4, 5, 6, 7}

    xhat = torch.zeros(1, 16, 8)
    x0_t = torch.ones(1, 16, 8)
    x0_a = torch.zeros(1, 16, 8)
    target, grad_abs = compute_dmd_target(xhat, x0_t, x0_a)
    assert abs(grad_abs - 1.0) < 1e-5
    assert torch.allclose(target, torch.ones_like(xhat), atol=1e-5)


def test_pab_local_commit_and_global_reset():
    im0 = Image.fromarray(np.full((64, 64, 3), 120, dtype=np.uint8))
    arr1 = np.full((64, 64, 3), 120, dtype=np.uint8)
    arr1[10:26, 10:26] = [240, 40, 40]
    im1 = Image.fromarray(arr1)
    im_global = Image.fromarray(np.full((64, 64, 3), 220, dtype=np.uint8))

    canvas = ProgressiveAnchorCanvas(torch.zeros(1, 16, 8), 64, 64, 4, 4, config=PABConfig(detector="lab"))
    z_cur = torch.ones(1, 16, 8)

    # Local edit commits only inside edited region
    reset_local = canvas.commit_turn(1, torch.zeros(1, 16, 8), z_cur, prev_pil=im0, cur_pil=im1)
    assert not reset_local
    assert 0.0 < canvas.z_anchor.mean().item() < 0.9

    # Global edit triggers clean reset
    reset_global = canvas.commit_turn(2, z_cur, z_cur * 2.0, prev_pil=im1, cur_pil=im_global)
    assert reset_global and canvas.reset_turns == [2]
    assert torch.allclose(canvas.z_anchor, z_cur * 2.0)

    # Zero-decode latent detector on unchanged latents yields zero mask
    mask_lat, is_rst, _ = detect_latent_edit_mask(torch.zeros(1, 16, 8), torch.zeros(1, 16, 8), 4, 4)
    assert not is_rst and mask_lat.sum().item() == 0.0


def test_dual_encoder_anchor_and_metrics():
    im0 = Image.fromarray(np.full((64, 64, 3), 100, dtype=np.uint8))
    im_glob = Image.fromarray(np.full((64, 64, 3), 200, dtype=np.uint8))
    anc_rgb = np.full((64, 64, 3), 100.0, dtype=np.float32)
    anc_lat = torch.zeros(1, 4, 1, 8, 8)
    new_rgb, new_lat, reset = update_dual_encoder_anchors(anc_rgb, anc_lat, im0, im_glob, torch.ones_like(anc_lat))
    assert reset and np.allclose(new_rgb, 200.0) and torch.allclose(new_lat, torch.ones_like(anc_lat))

    blended = blend_dual_encoder_rgb(anc_rgb, im_glob, lambda_anchor=0.90)
    assert blended.size == (64, 64)
    assert psnr(np.full((8, 8, 3), 100, dtype=np.uint8), np.full((8, 8, 3), 100, dtype=np.uint8)) == 60.0
    assert delta_e_lab(np.full((8, 8, 3), 100, dtype=np.uint8), np.full((8, 8, 3), 100, dtype=np.uint8)) == 0.0


if __name__ == "__main__":
    test_debias_recovers_exact_uniform_bias_latent()
    test_debias_recovers_uniform_rgb_bias_vae_free()
    test_dmd_target_and_exit_step()
    test_pab_local_commit_and_global_reset()
    test_dual_encoder_anchor_and_metrics()
    print("ALL CORE TESTS PASSED!")
