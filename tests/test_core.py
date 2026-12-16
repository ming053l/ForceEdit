"""Unit tests for core ForceEdit DSF debiasing, PAB anchoring, operator equivalence, and metrics."""
from __future__ import annotations

import random

import numpy as np
from PIL import Image
import torch

from forceedit import (
    PABConfig,
    Progressive3DAnchor,
    ProgressiveAnchor,
    blend_dual_encoder_rgb,
    compose_sparse_3d_anchor,
    compose_sparse_anchor,
    compute_3d_lab_dual_mask,
    compute_dmd_target,
    compute_otsu_background_mask,
    debias_teacher_prediction,
    detect_lab_dual_edit_mask,
    detect_latent_edit_mask,
    detect_latent_edit_mask_tensor,
    integrate_rectified_flow,
    resolve_forceedit_subfolder,
    sample_exit_step,
    update_dual_encoder_anchors,
)
from forceedit.image_ops import quantize_tensor_u8, rgb_tensor_to_lab, rgb_to_lab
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


def test_affine_debias_recovers_shift_and_contrast_scaling():
    torch.manual_seed(7)
    z0 = torch.randn(2, 128, 16)
    bias = torch.randn(2, 1, 16) * 0.4
    gain = 1.35  # 2nd-order contrast/saturation inflation
    x0_teacher = gain * z0 + bias
    x0_teacher[:, :16, :] += 6.0  # local edit
    x0_deb, _ = debias_teacher_prediction(x0_teacher, z0, adaptive_otsu=True, affine_strength=1.0)
    err = (x0_deb[:, 16:, :] - z0[:, 16:, :]).abs().max().item()
    assert err < 1e-3, f"Expected exact affine recovery, got max err {err}"


def test_vectorized_otsu_matches_reference_and_handles_large_edits():
    torch.manual_seed(2)
    # Row 0: localized edit (20% edited); Row 1: large edit (65% edited); Row 2: uniform zero diff
    d = torch.zeros(3, 256)
    d[0, :50] = 10.0 + torch.rand(50)
    d[0, 50:] = 0.01 + 0.005 * torch.rand(206)
    d[1, :166] = 10.0 + torch.rand(166)
    d[1, 166:] = 0.01 + 0.005 * torch.rand(90)
    mask = compute_otsu_background_mask(d)
    assert mask.shape == (3, 256, 1)
    assert mask[0, 50:].mean().item() > 0.90 and mask[0, :50].mean().item() < 0.05
    assert mask[1, 166:].mean().item() > 0.90 and mask[1, :166].mean().item() < 0.05
    assert mask[2].mean().item() == 1.0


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


def test_rgb_tensor_to_lab_matches_opencv():
    rng = np.random.default_rng(123)
    rgb_u8 = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    lab_cv = rgb_to_lab(rgb_u8)
    rgb_t = torch.from_numpy(rgb_u8.astype(np.float32) / 127.5 - 1.0).permute(2, 0, 1).unsqueeze(0)
    lab_t = rgb_tensor_to_lab(rgb_t, value_range="-1_1")[0].permute(1, 2, 0).numpy()
    # cv2 uint8 Lab quantizes L/a/b to ~0.5 units; float32 tensor Lab agrees within ~0.6 mean deltaE
    mean_de = float(np.sqrt(np.sum((lab_cv - lab_t) ** 2, axis=-1)).mean())
    assert mean_de < 0.75, f"Tensor Lab diverged from OpenCV Lab: mean_de={mean_de}"

    # Bit-exact 8-bit quantization roundtrip
    q = quantize_tensor_u8(rgb_t)
    assert (q - rgb_t).abs().max().item() < 1e-6


def test_pab_local_commit_and_global_reset():
    im0 = Image.fromarray(np.full((64, 64, 3), 120, dtype=np.uint8))
    arr1 = np.full((64, 64, 3), 120, dtype=np.uint8)
    arr1[10:26, 10:26] = [240, 40, 40]
    im1 = Image.fromarray(arr1)
    im_global = Image.fromarray(np.full((64, 64, 3), 220, dtype=np.uint8))

    anchor = ProgressiveAnchor(torch.zeros(1, 16, 8), 64, 64, 4, 4, config=PABConfig(detector="lab"))
    z_cur = torch.ones(1, 16, 8)

    # Local edit commits only inside edited region
    reset_local = anchor.commit_turn(1, torch.zeros(1, 16, 8), z_cur, prev_pil=im0, cur_pil=im1)
    assert not reset_local
    assert 0.0 < anchor.z_anchor.mean().item() < 0.9

    # Global edit triggers clean reset
    reset_global = anchor.commit_turn(2, z_cur, z_cur * 2.0, prev_pil=im1, cur_pil=im_global)
    assert reset_global and anchor.reset_turns == [2]
    assert torch.allclose(anchor.z_anchor, z_cur * 2.0)

    # Pure-tensor Lab PAB path matches local commit + global reset
    t0 = torch.full((1, 3, 64, 64), (120.0 / 127.5) - 1.0)
    t1 = t0.clone()
    t1[:, 0, 10:26, 10:26] = (240.0 / 127.5) - 1.0
    t1[:, 1:, 10:26, 10:26] = (40.0 / 127.5) - 1.0
    t_glob = torch.full((1, 3, 64, 64), (220.0 / 127.5) - 1.0)

    anchor_t = ProgressiveAnchor(
        torch.zeros(1, 16, 8), 64, 64, 4, 4, config=PABConfig(detector="lab"), init_tensor=t0
    )
    assert not anchor_t.commit_turn(1, torch.zeros(1, 16, 8), z_cur, cur_tensor=t1)
    assert 0.0 < anchor_t.z_anchor.mean().item() < 0.9
    assert anchor_t.commit_turn(2, z_cur, z_cur * 2.0, cur_tensor=t_glob)
    assert torch.allclose(anchor_t.z_anchor, z_cur * 2.0)


def test_pure_tensor_latent_detector_zero_sync_and_isolated_speck_pruning():
    # Unchanged latents -> zero mask
    mask_zero, is_rst, _ = detect_latent_edit_mask(torch.zeros(1, 64, 8), torch.zeros(1, 64, 8), 8, 8)
    assert not is_rst and mask_zero.sum().item() == 0.0

    # Isolated 1-token speck should be pruned by exact 3x3 min_tokens=2 filter; 2x2 patch preserved
    z0 = torch.zeros(1, 64, 16)
    z1 = z0.clone()
    # Isolated speck at (1, 1) -> idx 9 (use_edge=False for exact single-token isolation check)
    z1[0, 1 * 8 + 1, :] = 3.0
    # 2x2 edited patch at (5..6, 5..6)
    for r in (5, 6):
        for c in (5, 6):
            z1[0, r * 8 + c, :] = 3.0
    alpha, rst_t, _ = detect_latent_edit_mask_tensor(z0, z1, 8, 8, use_edge=False, min_tokens=2)
    assert not bool(rst_t.item())
    a2d = alpha.view(8, 8)
    assert a2d[1, 1].item() == 0.0, "Isolated single-token speck should be pruned"
    assert a2d[5:7, 5:7].mean().item() > 0.85, "2x2 local edit patch should commit"

    # Soft confidence mask stays continuous in (0, 1)
    alpha_soft, rst_soft, _ = detect_latent_edit_mask_tensor(z0, z1, 8, 8, soft_mask=True, soft_temp=0.1)
    assert not bool(rst_soft.item())
    assert 0.0 < alpha_soft.min().item() < alpha_soft.max().item() <= 1.0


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


def test_ab2_solver_and_curvature_early_stopping():
    # Exact curved quadratic trajectory x(s) = a + b*s + c*s^2 -> v(s) = b + 2*c*s
    # Non-uniform rectified-flow sigma schedule
    sigmas = torch.tensor([1.0, 0.72, 0.41, 0.16, 0.0], dtype=torch.float32)
    a = torch.tensor([[1.5, -0.8, 0.4]])
    b = torch.tensor([[-0.6, 1.1, -0.3]])
    c = torch.tensor([[0.9, -0.7, 0.5]])
    x0 = a + b * sigmas[0] + c * (sigmas[0] ** 2)

    def vel_quad(_x, s):
        return b + 2.0 * c * s

    x_euler, n_e = integrate_rectified_flow(vel_quad, x0, sigmas, solver="euler")
    x_ab2, n_a = integrate_rectified_flow(vel_quad, x0, sigmas, solver="ab2")
    err_euler = (x_euler - a).abs().max().item()
    err_ab2 = (x_ab2 - a).abs().max().item()
    # Step 0 is Euler (introduces single-step O(h0^2) error), steps 1..3 are exact quadratic AB2 -> far lower error
    assert n_e == 4 and n_a == 4
    assert err_ab2 < err_euler * 0.45, f"Expected AB2 ({err_ab2:.4f}) << Euler ({err_euler:.4f})"

    # Exact linear rectified-flow trajectory (converged x0_hat at step 0) triggers early stopping at min_steps=2
    x_target = torch.tensor([[2.0, -1.0, 0.5]])
    noise = torch.tensor([[-0.5, 1.2, 0.8]])
    v_const = noise - x_target

    def vel_const(_x, _s):
        return v_const

    x_early, steps_early = integrate_rectified_flow(
        vel_const, noise, sigmas, solver="euler", early_stop_tol=1e-3, min_steps=2
    )
    assert steps_early == 2, f"Expected early stop at step 2, ran {steps_early}"
    assert (x_early - x_target).abs().max().item() < 1e-5


def test_adaptive_lambda_spatially_varying_blending():
    z0 = torch.zeros(1, 64, 8)
    cfg = PABConfig(detector="latent", adaptive_lambda=True, lambda_min=0.70, lambda_max=0.96, age_decay=0.50)
    anchor = ProgressiveAnchor(z0, 128, 128, 8, 8, config=cfg)

    # Local edit on a 2x2 patch at (5..6, 5..6)
    z1 = z0.clone()
    for r in (5, 6):
        for c in (5, 6):
            z1[0, r * 8 + c, :] = 3.0
    assert not anchor.commit_turn(1, z0, z1)

    c2d = anchor.token_confidence.view(8, 8)
    # Untouched corner remains at confidence 1.0 (lambda_max); edited patch drops near 0.0 (lambda_min)
    assert c2d[0, 0].item() > 0.99
    assert c2d[5:7, 5:7].mean().item() < 0.25

    # Verify blend_conditioning applies higher weight on untouched background than freshly edited patch
    z_probe = torch.full((1, 64, 8), 10.0)
    blended = anchor.blend_conditioning(z_probe, turn_idx=1)
    # At (0,0): z_anchor=0, lam=0.96 -> blended = 10*(1-0.96) = 0.40
    assert abs(blended[0, 0, 0].item() - 0.40) < 1e-2

    # Global reset restores uniform confidence = 1.0
    assert anchor.commit_turn(2, z1, torch.full_like(z1, 5.0))
    assert torch.allclose(anchor.token_confidence, torch.ones_like(anchor.token_confidence))


def test_passing_modes_and_revelio_sparse_anchor_composition():
    # Default config uses pixel re-encoding
    cfg_def = PABConfig()
    assert cfg_def.passing == "pixel" and cfg_def.pixel_roundtrip is True

    # First-class latent-only passing syncs legacy alias
    cfg_lat = PABConfig(passing="latent")
    assert cfg_lat.passing == "latent" and cfg_lat.pixel_roundtrip is False

    # Legacy pixel_roundtrip=False still maps cleanly to passing="latent"
    cfg_legacy = PABConfig(pixel_roundtrip=False)
    assert cfg_legacy.passing == "latent" and cfg_legacy.pixel_roundtrip is False

    # Conflicting combination raises ValueError
    raised = False
    try:
        PABConfig(passing="latent", pixel_roundtrip=True)
    except ValueError:
        raised = True
    assert raised, "Conflicting passing='latent' and pixel_roundtrip=True must raise ValueError"

    # Sparse anchor composition copies untouched tokens from clean z_anchor, active from z_raw
    z_anchor = torch.zeros(1, 16, 8, dtype=torch.bfloat16)
    z_raw = torch.full((1, 16, 8), 3.5, dtype=torch.bfloat16)
    k = torch.zeros(16, dtype=torch.uint8)
    k[[2, 5, 11]] = 4
    z_out = compose_sparse_anchor(z_anchor, z_raw, k)
    assert z_out.dtype == torch.bfloat16
    assert torch.allclose(z_out[:, [2, 5, 11]], z_raw[:, [2, 5, 11]])
    untouched = [i for i in range(16) if i not in (2, 5, 11)]
    assert torch.allclose(z_out[:, untouched], z_anchor[:, untouched])

    # Zero-edit mask preserves anchor identically
    z_keep = compose_sparse_anchor(z_anchor, z_raw, torch.zeros(16, dtype=torch.uint8))
    assert torch.allclose(z_keep, z_anchor)

    # Subfolder alias resolves HF Revelio-compat manifests cleanly to canonical DSF LoRA
    assert resolve_forceedit_subfolder("flux2_klein_9b_revelio_compat") == "flux2_klein_9b"
    assert resolve_forceedit_subfolder("flux1_kontext_dev_revelio_compat") == "flux1_kontext_dev"
    assert resolve_forceedit_subfolder("flux2_klein_9b") == "flux2_klein_9b"
    assert resolve_forceedit_subfolder(None) is None


def test_3d_video_pab_mask_and_sparse_anchor():
    # 9 frames x 64x64 video -> latent_grid=(3, 4, 4), N=48
    t_len, h, w = 9, 64, 64
    prev = np.full((t_len, h, w, 3), 120, dtype=np.uint8)
    anc = prev.copy()
    cand = prev.copy()
    # Isolated 1-frame flicker noise should be rejected by 3x3x3 spatiotemporal median
    cand[4, 4:12, 4:12] = [245, 30, 30]
    m_flicker = compute_3d_lab_dual_mask(prev, anc, cand, latent_grid=(3, 4, 4), spatial_stride=2)
    assert m_flicker.shape == (1, 48, 1)
    assert m_flicker.max().item() < 0.05, "Single-frame flicker speckle should be suppressed by 3D median filter"

    # Persistent multi-frame local edit across frames 2..7 should commit cleanly
    cand_edit = prev.copy()
    cand_edit[2:8, 24:56, 24:56] = [240, 40, 40]
    m_edit = compute_3d_lab_dual_mask(prev, anc, cand_edit, latent_grid=(3, 4, 4), spatial_stride=2)
    assert 0.05 < m_edit.mean().item() < 0.75

    # Progressive3DAnchor blends and commits cleanly, and 3D sparse compose protects untouched tokens
    z0 = torch.zeros(48, 8)
    z_raw = torch.full((48, 8), 2.0)
    anc3d = Progressive3DAnchor(z0, latent_grid=(3, 4, 4), config=PABConfig(lambda_anchor=0.90))
    assert anc3d.commit_turn(z_raw, prev, anc, cand_edit)
    assert 0.0 < anc3d.z_anchor.mean().item() < 1.5

    mask_3d = np.zeros((3, 4, 4), dtype=bool)
    mask_3d[1, 2:4, 2:4] = True
    z_comp = compose_sparse_3d_anchor(z0, z_raw, mask_3d)
    assert z_comp.shape == (48, 8)
    assert torch.allclose(z_comp[mask_3d.reshape(-1)], z_raw[mask_3d.reshape(-1)])
    assert torch.allclose(z_comp[~mask_3d.reshape(-1)], z0[~mask_3d.reshape(-1)])

    # load_training_chains resolves relative source_path against the JSON's parent dir
    import json, tempfile
    from pathlib import Path
    from forceedit.training import load_training_chains

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "images").mkdir()
        img_p = root / "images" / "sample.png"
        Image.new("RGB", (16, 16), (120, 130, 140)).save(img_p)
        j_p = root / "train_chains.json"
        j_p.write_text(json.dumps([{"chain_id": "c0", "sid": "s0", "source_path": "images/sample.png", "turns": []}]))
        loaded = load_training_chains(j_p)
        assert Path(loaded[0]["source_path"]).resolve() == img_p.resolve()


def test_cli_chain_json_and_diffusers_compat():
    import argparse
    import importlib.util
    from pathlib import Path
    from forceedit.flux2 import Flux2KleinBackend

    # 1) PABConfig auto-scales soft_temp per detector
    assert PABConfig(detector="lab").soft_temp == 1.5
    assert PABConfig(detector="latent").soft_temp == 0.08
    assert PABConfig(detector="lab", soft_temp=2.0).soft_temp == 2.0

    # 2) scripts/infer.py loads examples/example_chain.json (list of chain dicts) cleanly
    repo_root = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location("forceedit_infer_cli", repo_root / "scripts" / "infer.py")
    infer_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(infer_mod)
    insts = infer_mod.load_instructions(
        argparse.Namespace(prompts=None, chain_json=str(repo_root / "examples" / "example_chain.json"), chain_index=0)
    )
    assert len(insts) == 5 and "fern" in insts[0].lower()

    # 3) Flux2KleinBackend.unpack_latents supports both 2-arg (older diffusers) and 4-arg (newer diffusers)
    class _Pipe2:
        @staticmethod
        def _unpack_latents_with_ids(x, x_ids):
            return x.transpose(1, 2).reshape(1, 4, 2, 2)

    class _Pipe4:
        @staticmethod
        def _unpack_latents_with_ids(x, x_ids, h=None, w=None):
            assert h == 2 and w == 2
            return x.transpose(1, 2).reshape(1, 4, h, w)

    for pcls in (_Pipe2, _Pipe4):
        b = Flux2KleinBackend.__new__(Flux2KleinBackend)
        b.pipe = pcls()
        out_f32 = b.unpack_latents(torch.zeros(1, 4, 4, dtype=torch.float32), torch.zeros(1, 4, 4), 2, 2)
        assert out_f32.shape == (1, 4, 2, 2) and out_f32.dtype == torch.float32
        out_bf16 = b.unpack_latents(
            torch.zeros(1, 4, 4, dtype=torch.float32), torch.zeros(1, 4, 4), 2, 2, dtype=torch.bfloat16
        )
        assert out_bf16.dtype == torch.bfloat16


def test_blended_flow_ode_and_dual_ref_guarded_mask():
    # 1) Eq. (6) Blended-Flow ODE anchoring: pulls unedited tokens onto anchor geodesic & mixes v_anchor,
    #    leaves edited tokens untouched, and disables both on global edits.
    sigmas = torch.tensor([1.0, 0.72, 0.41, 0.16, 0.0], dtype=torch.float32)
    z_anc = torch.zeros(1, 4, 3)
    x0 = torch.tensor([[[1.0, -1.0, 0.5], [0.5, 0.5, -0.5], [-1.0, 0.2, 0.8], [0.3, -0.7, 0.2]]])
    # Drifted constant velocity pointing toward target = +2.0 everywhere
    target_drifted = torch.full((1, 4, 3), 2.0)

    def vel_drifted(_x, _s):
        return x0 - target_drifted

    # Mask: tokens 0..1 edited (alpha=1), tokens 2..3 unedited (alpha=0)
    alpha = torch.tensor([[[1.0], [1.0], [0.0], [0.0]]])

    x_base, _ = integrate_rectified_flow(vel_drifted, x0, sigmas, solver="euler")
    x_bf, _ = integrate_rectified_flow(
        vel_drifted,
        x0,
        sigmas,
        solver="euler",
        z_anchor=z_anc,
        beta_flow=0.50,
        live_mask_fn=lambda _x0h: (alpha, False),
    )
    x_glob, _ = integrate_rectified_flow(
        vel_drifted,
        x0,
        sigmas,
        solver="euler",
        z_anchor=z_anc,
        beta_flow=0.50,
        live_mask_fn=lambda _x0h: (alpha, True),
    )
    # Edited tokens remain identical to base Euler trajectory
    assert torch.allclose(x_bf[:, :2], x_base[:, :2], atol=1e-5)
    # Unedited tokens pulled strongly toward z_anchor=0 (x_geo at k=2 + beta=0.5 v_anchor at k=3 -> exact 0.5 * s3 * (x0 - target))
    assert x_bf[:, 2:].abs().mean().item() < x_base[:, 2:].abs().mean().item() * 0.20
    # Global edit disables Blended-Flow completely -> bit-exact match to base Euler
    assert torch.allclose(x_glob, x_base, atol=1e-6)

    # 2) Eq. (7) Dual-reference guarded mask min(d_prev, d_anchor) rejects reversions/oscillations toward anchor
    arr_anc = np.full((64, 64, 3), 120, dtype=np.uint8)
    arr_prev = arr_anc.copy()
    arr_prev[16:40, 16:40] = [240, 40, 40]  # temporary jitter/perturbation in prev only
    # Candidate jumps back to anchor -> differs strongly from prev, matches anchor -> dual-ref rejects commit!
    im_anc = Image.fromarray(arr_anc)
    im_prev = Image.fromarray(arr_prev)
    m_rev, is_rst, _ = detect_lab_dual_edit_mask(im_prev, im_anc, im_anc, 64, 64, 4, 4)
    assert not is_rst and m_rev.sum().item() == 0.0, "Dual-ref mask must reject reversion toward anchor"

    # Genuine new edit differing from BOTH prev and anchor commits cleanly
    arr_new = arr_anc.copy()
    arr_new[16:40, 16:40] = [40, 220, 40]
    im_new = Image.fromarray(arr_new)
    m_new, is_rst2, _ = detect_lab_dual_edit_mask(im_prev, im_anc, im_new, 64, 64, 4, 4)
    assert not is_rst2 and m_new.mean().item() > 0.10

    # Pure-PyTorch latent dual-ref guard rejects reversion toward z_anchor while committing genuine edits
    z_a = torch.zeros(1, 64, 8)
    z_p = z_a.clone()
    for r in (4, 5):
        for c in (4, 5):
            z_p[0, r * 8 + c, :] = 3.0
    m_lat_rev, rst_lat, _ = detect_latent_edit_mask_tensor(z_p, z_a, 8, 8, use_edge=False, z_anchor=z_a)
    assert not bool(rst_lat.item()) and m_lat_rev.sum().item() == 0.0
    z_new = z_a.clone()
    for r in (4, 5):
        for c in (4, 5):
            z_new[0, r * 8 + c, :] = -3.0
    m_lat_new, _, _ = detect_latent_edit_mask_tensor(z_p, z_new, 8, 8, use_edge=False, z_anchor=z_a)
    assert m_lat_new.mean().item() > 0.05

    # ProgressiveAnchor.estimate_live_mask is strictly read-only
    anc_obj = ProgressiveAnchor(z_a, 64, 64, 8, 8, config=PABConfig(detector="latent", dual_ref_mask=True))
    z_before = anc_obj.z_anchor.clone()
    alpha_live, is_glob_live = anc_obj.estimate_live_mask(z_p, z_new)
    assert not is_glob_live and alpha_live.mean().item() > 0.05
    assert torch.equal(anc_obj.z_anchor, z_before)


def test_pab_v11_presets_tight_commit_and_exact_geodesic_landing():
    # Preset sanity checks
    cfg_p = PABConfig.paper()
    cfg_t = PABConfig.tight()
    cfg_f = PABConfig.fast()
    assert cfg_p.dilate_px == 24 and cfg_p.feather_px == 21 and cfg_p.beta_flow == 0.50
    assert cfg_t.dilate_px == 10 and cfg_t.feather_px == 9 and cfg_t.beta_flow == 1.0
    assert cfg_f.detector == "latent" and cfg_f.beta_flow == 1.0

    # Zero-dilation commit (commit_dilate_px=0, commit_feather_px=0) works safely on both PIL and GPU-tensor paths
    im0 = Image.fromarray(np.full((64, 64, 3), 120, dtype=np.uint8))
    arr1 = np.full((64, 64, 3), 120, dtype=np.uint8)
    arr1[16:32, 16:32] = [240, 40, 40]
    im1 = Image.fromarray(arr1)
    cfg_z = PABConfig.tight(commit_dilate_px=0, commit_feather_px=0)
    anc_np = ProgressiveAnchor(torch.zeros(1, 16, 8), 64, 64, 4, 4, config=cfg_z)
    assert not anc_np.commit_turn(1, torch.zeros(1, 16, 8), torch.ones(1, 16, 8), prev_pil=im0, cur_pil=im1)
    assert 0.0 < anc_np.z_anchor.mean().item() < 0.25

    t0 = torch.full((1, 3, 64, 64), (120.0 / 127.5) - 1.0)
    t1 = t0.clone()
    t1[:, 0, 16:32, 16:32] = (240.0 / 127.5) - 1.0
    t1[:, 1:, 16:32, 16:32] = (40.0 / 127.5) - 1.0
    anc_t = ProgressiveAnchor(torch.zeros(1, 16, 8), 64, 64, 4, 4, config=cfg_z, init_tensor=t0)
    assert not anc_t.commit_turn(1, torch.zeros(1, 16, 8), torch.ones(1, 16, 8), cur_tensor=t1)
    assert 0.0 < anc_t.z_anchor.mean().item() < 0.25

    # Exact geodesic landing at beta_flow=1.0: unedited tokens land exactly on z_anchor (<1e-5)
    sigmas = torch.tensor([1.0, 0.75, 0.50, 0.25, 0.0], dtype=torch.float32)
    torch.manual_seed(9)
    eps0 = torch.randn(1, 16, 8)
    z_anc = torch.randn(1, 16, 8)
    drift = torch.full((1, 16, 8), 0.8)
    mask = torch.zeros(1, 16, 1)
    mask[:, :4, :] = 1.0  # first 4 tokens edited, remaining 12 unedited

    def v_drifted(_x, _s):
        return (eps0 - z_anc) + drift

    x_out, _ = integrate_rectified_flow(
        v_drifted, eps0, sigmas, solver="euler", z_anchor=z_anc, beta_flow=1.0, live_mask_fn=lambda _x0: (mask, False)
    )
    unedited_err = (x_out[:, 4:, :] - z_anc[:, 4:, :]).abs().max().item()
    edited_err = (x_out[:, :4, :] - (z_anc[:, :4, :] - drift[:, :4, :])).abs().max().item()
    assert unedited_err < 1e-5, f"Expected exact geodesic landing on unedited tokens, got {unedited_err}"
    assert edited_err < 1e-5, f"Edited tokens should stay untouched by anchoring, got {edited_err}"


def test_early_stopping_preserves_blended_flow_ode_anchoring():
    # Constant-velocity linear trajectory converges x0_hat at step k=1 (min_steps=2) and k=2 (min_steps=3)
    sigmas = torch.tensor([1.0, 0.75, 0.50, 0.25, 0.0], dtype=torch.float32)
    torch.manual_seed(17)
    eps0 = torch.randn(1, 8, 4)
    z_anc = torch.zeros(1, 8, 4)
    target = torch.full((1, 8, 4), 2.0)  # drifted target everywhere
    mask = torch.zeros(1, 8, 1)
    mask[:, :3, :] = 1.0  # tokens 0..2 edited, tokens 3..7 unedited

    def vel_const(_x, _s):
        return eps0 - target

    # Case A: Early stop fires BEFORE k == num_steps - 2 (at step 2 / k=1)
    calls = {"n": 0}

    def mask_fn_local(_x0h):
        calls["n"] += 1
        return mask, False

    x_b1, steps_b1 = integrate_rectified_flow(
        vel_const, eps0, sigmas, solver="euler", early_stop_tol=1e-2, min_steps=2,
        z_anchor=z_anc, beta_flow=1.0, live_mask_fn=mask_fn_local,
    )
    assert steps_b1 == 2 and calls["n"] == 1
    assert torch.allclose(x_b1[:, :3], target[:, :3], atol=1e-5)
    assert torch.allclose(x_b1[:, 3:], z_anc[:, 3:], atol=1e-5)

    # Partial beta_flow=0.50 lands at exact 0.5 * target + 0.5 * z_anc on unedited tokens
    x_b05, steps_b05 = integrate_rectified_flow(
        vel_const, eps0, sigmas, solver="euler", early_stop_tol=1e-2, min_steps=2,
        z_anchor=z_anc, beta_flow=0.50, live_mask_fn=lambda _x0h: (mask, False),
    )
    assert steps_b05 == 2
    assert torch.allclose(x_b05[:, :3], target[:, :3], atol=1e-5)
    assert torch.allclose(x_b05[:, 3:], 0.5 * target[:, 3:] + 0.5 * z_anc[:, 3:], atol=1e-5)

    # Global edit disables anchoring cleanly on early exit
    x_glob, steps_glob = integrate_rectified_flow(
        vel_const, eps0, sigmas, solver="euler", early_stop_tol=1e-2, min_steps=2,
        z_anchor=z_anc, beta_flow=1.0, live_mask_fn=lambda _x0h: (mask, True),
    )
    assert steps_glob == 2 and torch.allclose(x_glob, target, atol=1e-5)

    # Case B: Early stop fires AT k == num_steps - 2 (step 3 / k=2) -> live_mask_fn called ONCE, anchoring applied
    calls_k2 = {"n": 0}

    def mask_fn_k2(_x0h):
        calls_k2["n"] += 1
        return mask, False

    x_k2, steps_k2 = integrate_rectified_flow(
        vel_const, eps0, sigmas, solver="euler", early_stop_tol=1e-2, min_steps=3,
        z_anchor=z_anc, beta_flow=1.0, live_mask_fn=mask_fn_k2,
    )
    assert steps_k2 == 3 and calls_k2["n"] == 1
    assert torch.allclose(x_k2[:, :3], target[:, :3], atol=1e-5)
    assert torch.allclose(x_k2[:, 3:], z_anc[:, 3:], atol=1e-5)


def test_revelio_beta_flow_parameter_compatibility():
    from forceedit.revelio_compat import ForceEditRevelioKontextSession, ForceEditRevelioSession
    from forceedit.video_pab import ForceEditRevelioVideoSession

    z_anc = torch.zeros(1, 8, 4, dtype=torch.float32)
    z_raw = torch.full((1, 8, 4), 4.0, dtype=torch.float32)
    k_act = torch.tensor([4, 4, 0, 0, 0, 0, 0, 0], dtype=torch.uint8)
    k_zero = torch.zeros(8, dtype=torch.uint8)

    # 2D sparse anchor respects beta_flow = 0.0, 0.5, 1.0 on both active and zero-edit masks
    out_0 = compose_sparse_anchor(z_anc, z_raw, k_act, beta_flow=0.0)
    out_05 = compose_sparse_anchor(z_anc, z_raw, k_act, beta_flow=0.5)
    out_1 = compose_sparse_anchor(z_anc, z_raw, k_act, beta_flow=1.0)
    assert torch.allclose(out_0, z_raw)
    assert torch.allclose(out_05[:, :2], z_raw[:, :2]) and torch.allclose(out_05[:, 2:], torch.full((1, 6, 4), 2.0))
    assert torch.allclose(out_1[:, :2], z_raw[:, :2]) and torch.allclose(out_1[:, 2:], z_anc[:, 2:])
    assert torch.allclose(compose_sparse_anchor(z_anc, z_raw, k_zero, beta_flow=0.25), torch.full((1, 8, 4), 3.0))

    # 3D sparse anchor respects beta_flow on both (N, C) and (1, N, C) layouts
    for z_a3, z_r3 in ((z_anc[0], z_raw[0]), (z_anc, z_raw)):
        m3 = np.array([True, True, False, False, False, False, False, False])
        o3_0 = compose_sparse_3d_anchor(z_a3, z_r3, m3, beta_flow=0.0)
        o3_05 = compose_sparse_3d_anchor(z_a3, z_r3, m3, beta_flow=0.5)
        o3_1 = compose_sparse_3d_anchor(z_a3, z_r3, m3, beta_flow=1.0)
        assert torch.allclose(o3_0, z_r3)
        if z_r3.ndim == 2:
            assert torch.allclose(o3_05[:2], z_r3[:2]) and torch.allclose(o3_05[2:], torch.full((6, 4), 2.0))
            assert torch.allclose(o3_1[2:], z_a3[2:])
        else:
            assert torch.allclose(o3_05[:, :2], z_r3[:, :2]) and torch.allclose(o3_05[:, 2:], torch.full((1, 6, 4), 2.0))
            assert torch.allclose(o3_1[:, 2:], z_a3[:, 2:])

    # Invalid beta_flow raises ValueError
    for fn in (compose_sparse_anchor, compose_sparse_3d_anchor):
        for bad in (-0.1, 1.5):
            try:
                fn(z_anc, z_raw, k_act, beta_flow=bad)
                assert False, f"Expected ValueError for beta_flow={bad}"
            except ValueError:
                pass

    # All three Revelio session classes treat beta_flow > 0 as PAB-enabled even when lambda_anchor == 0
    for cls in (ForceEditRevelioSession, ForceEditRevelioKontextSession, ForceEditRevelioVideoSession):
        inst = cls.__new__(cls)
        inst.cfg = PABConfig(lambda_anchor=0.0, beta_flow=0.50)
        assert inst._pab_enabled() is True
        inst.cfg = PABConfig(lambda_anchor=0.0, beta_flow=0.0)
        assert inst._pab_enabled() is False


def test_optimizations_fused_sobel_dual_encoder_and_batch_text_ids():
    from forceedit.flux2 import Flux2KleinBackend

    # 1) Dual-encoder anchor update honors Eq. (7) dual_ref_mask reversion guard & commit_dilate_px
    anc_rgb = np.full((64, 64, 3), 120.0, dtype=np.float32)
    arr_prev = np.full((64, 64, 3), 120, dtype=np.uint8)
    arr_prev[16:40, 16:40] = [240, 40, 40]
    im_prev = Image.fromarray(arr_prev)
    im_anc = Image.fromarray(anc_rgb.astype(np.uint8))
    anc_lat = torch.zeros(1, 4, 1, 8, 8)
    new_rgb, new_lat, rst = update_dual_encoder_anchors(
        anc_rgb, anc_lat, im_prev, im_anc, torch.ones_like(anc_lat), config=PABConfig.tight(commit_dilate_px=0)
    )
    assert not rst and np.allclose(new_rgb, anc_rgb) and torch.allclose(new_lat, anc_lat)

    # 2) Non-contiguous rgb_patch_mode succeeds and non-multiple-of-3 channels raises ValueError
    z_nc = torch.randn(1, 12, 16).transpose(1, 2)  # (1, 16, 12) non-contiguous
    out_nc, _ = debias_teacher_prediction(z_nc + 0.5, z_nc, rgb_patch_mode=True)
    assert out_nc.shape == (1, 16, 12)
    try:
        debias_teacher_prediction(torch.randn(1, 16, 10), torch.randn(1, 16, 10), rgb_patch_mode=True)
        assert False, "Expected ValueError when channels % 3 != 0"
    except ValueError:
        pass

    # 3) encode_prompts_batch handles shared text_ids with shape[0] == 1 across multi-prompt chunks
    class _SharedIdsPipe:
        text_encoder = None

        @staticmethod
        def encode_prompt(prompt, device):
            b = len(prompt)
            return torch.ones((b, 8, 4), device=device), torch.zeros((1, 8, 3), device=device)

    be = Flux2KleinBackend.__new__(Flux2KleinBackend)
    be.pipe = _SharedIdsPipe()
    be.device = torch.device("cpu")
    be._prompt_cache = {}
    be._te_on_gpu = True
    be.encode_prompts_batch(["p1", "p2", "p3"], batch_size=3)
    for k in ("p1", "p2", "p3"):
        pe, tids = be._prompt_cache[k]
        assert pe.shape == (1, 8, 4) and tids.shape == (1, 8, 3)


def test_end_to_end_mock_forceedit_session_all_modes():
    """End-to-end ForceEditSession across pixel/latent passing, lazy decode, presets, refs, masks, and early stop."""
    import torch.nn as nn
    from forceedit.session import ForceEditSession

    class _MockLatentDist:
        def __init__(self, z):
            self._z = z

        def mode(self):
            return self._z

    class _MockVAE(nn.Module):
        def __init__(self):
            super().__init__()
            self.p = nn.Parameter(torch.zeros(1))
            self.bn = type("BN", (), {"running_mean": torch.zeros(16), "running_var": torch.ones(16)})()
            self.config = type("Cfg", (), {"batch_norm_eps": 1e-5})()

        @property
        def dtype(self):
            return torch.float32

        def encode(self, x):
            # Downsample (B, 3, H, W) -> (B, 4, H/8, W/8) -> patchified (B, 16, H/16, W/16)
            b, _, h, w = x.shape
            ds = torch.nn.functional.avg_pool2d(x, 8)
            z = torch.cat([ds, ds[:, :1]], dim=1)  # (B, 4, H/8, W/8)
            return type("Out", (), {"latent_dist": _MockLatentDist(z)})()

        def decode(self, z, return_dict=False):
            # Upsample (B, 4, H/8, W/8) -> (B, 3, H, W)
            out = torch.nn.functional.interpolate(z[:, :3], scale_factor=8, mode="nearest").clamp(-1.0, 1.0)
            return (out,)

    class _MockTransformer(nn.Module):
        def __init__(self):
            super().__init__()
            self.p = nn.Parameter(torch.zeros(1))

        def forward(self, hidden_states, timestep, guidance, encoder_hidden_states, txt_ids, img_ids, return_dict=False):
            # Constant velocity steering x toward cond + prompt-driven local shift on token 0
            n = hidden_states.shape[1] // 2
            x = hidden_states[:, :n]
            cond = hidden_states[:, n : 2 * n]
            target = cond.clone()
            # Use prompt_embeds mean as deterministic edit amplitude
            shift = encoder_hidden_states.mean()
            if shift.abs().item() > 0.5:
                target[:, :4] = target[:, :4] + shift
            return (x - target,)

    class _MockScheduler:
        def set_timesteps(self, sigmas, mu, device):
            s = list(sigmas) + [0.0]
            self.sigmas = torch.tensor(s, device=device, dtype=torch.float32)

    class _MockPipe:
        def __init__(self):
            self.vae = _MockVAE()
            self.transformer = _MockTransformer()
            self.text_encoder = None
            self.scheduler = _MockScheduler()

        def set_progress_bar_config(self, disable=True):
            pass

        def _patchify_latents(self, z):
            b, c, h, w = z.shape
            return z.view(b, c, h // 2, 2, w // 2, 2).permute(0, 1, 3, 5, 2, 4).reshape(b, c * 4, h // 2, w // 2)

        def _unpatchify_latents(self, z):
            b, c4, h, w = z.shape
            c = c4 // 4
            return z.view(b, c, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c, h * 2, w * 2)

        def _pack_latents(self, z):
            b, c, h, w = z.shape
            return z.flatten(2).transpose(1, 2)

        def _unpack_latents_with_ids(self, x, ids, h, w):
            b, _, c = x.shape
            return x.transpose(1, 2).reshape(b, c, h, w)

        def _prepare_latent_ids(self, z):
            b, _, h, w = z.shape
            return torch.zeros((b, h * w, 4), device=z.device)

        def _prepare_image_ids(self, grids):
            n = sum(g.shape[2] * g.shape[3] for g in grids)
            return torch.zeros((1, n, 4), device=grids[0].device)

        def encode_prompt(self, prompt, device):
            val = 0.0 if "keep" in str(prompt).lower() else 1.5
            return torch.full((1, 4, 8), val, device=device), torch.zeros((1, 4, 3), device=device)

    src = Image.fromarray(np.full((64, 64, 3), 120, dtype=np.uint8))
    ref = Image.fromarray(np.full((48, 48, 3), 200, dtype=np.uint8))

    # 1) Pixel passing + PABConfig.tight() + early stopping + refs + external_edit_mask + return_original_size
    pipe = _MockPipe()
    sess = ForceEditSession(
        pipe, Image.fromarray(np.full((70, 66, 3), 120, dtype=np.uint8)),
        width=64, height=64, pab_config=PABConfig.tight(), return_original_size=True,
    )
    out1 = sess.step("Add red square", refs=[ref], early_stop_tol=0.05, min_steps=2)
    assert out1 is not None and out1.size == (66, 70)
    ext_m = np.zeros((64, 64), dtype=np.float32)
    ext_m[:16, :16] = 1.0
    out2 = sess.step("Keep the image as is", external_edit_mask=ext_m, decode_output=False)
    assert out2 is None and sess.turn_idx == 2

    # 2) Latent passing + PABConfig.fast() + lazy decode (zero intermediate decodes) + decode_current()
    sess_fast = ForceEditSession(pipe, src, width=64, height=64, pab_config=PABConfig.fast(passing="latent"))
    frames = sess_fast.run_chain(["Add blue box", "Keep as is", "Add green box"], decode_intermediate=False)
    assert len(frames) == 2 and frames[-1].size == (64, 64)
    assert sess_fast.decode_current().size == (64, 64)

    # 3) Vanilla mode (lambda=0, beta=0) cleanly bypasses PAB without errors
    sess_van = ForceEditSession(pipe, src, width=64, height=64, pab_config=PABConfig(lambda_anchor=0.0, beta_flow=0.0))
    assert not sess_van._pab_enabled()
    frames_v = sess_van.run_chain(["Edit 1", "Edit 2"])
    assert len(frames_v) == 3


def test_end_to_end_mock_revelio_sessions_2d_and_3d():
    """Verify ForceEditRevelioSession, KontextSession, and VideoSession honor beta_flow end-to-end."""
    from dataclasses import dataclass
    from contextlib import nullcontext
    from forceedit.revelio_compat import ForceEditRevelioKontextSession, ForceEditRevelioSession
    from forceedit.video_pab import ForceEditRevelioVideoSession, Progressive3DAnchor

    @dataclass
    class _Prep:
        key: str
        cond: torch.Tensor
        src_rgb: np.ndarray
        H: int
        W: int
        x_src: torch.Tensor
        ref_ids: torch.Tensor
        x_half: torch.Tensor

        @property
        def h(self):
            return self.H // 16

        @property
        def w(self):
            return self.W // 16

    class _MockSrc:
        def __init__(self, _rpipe, p_in, _xh, _hids):
            self.x_src = p_in.x_src
            self.latent_ids = torch.zeros((1, p_in.x_src.shape[1], 4))

        def set_ref(self, *_a):
            pass

        def noise(self, _seed):
            return torch.zeros_like(self.x_src)

    class _MockRPipe:
        device = torch.device("cpu")
        refresh = 1

        def prepare(self, pil, latents=None):
            arr = np.asarray(pil.convert("RGB"), dtype=np.uint8)
            x = latents.clone() if latents is not None else torch.full((1, 16, 4), float(arr.mean()) / 255.0)
            return _Prep("k", torch.zeros(1), arr, 64, 64, x, torch.zeros((1, 16, 4)), torch.zeros((1, 4, 4)))

        def encode_text(self, prompt):
            return prompt

        def predict(self, _p, prompt, _seed):
            arr = np.zeros(16, dtype=np.uint8)
            if "edit" in prompt:
                arr[:4] = 4
            return arr

        def noise(self, _seed, _h, _w):
            return torch.zeros((1, 16, 4)), torch.zeros((1, 16, 4))

        def _active(self, _name):
            return nullcontext()

        def decode(self, z, *_args):
            # Map latent mean -> RGB uint8 so pixel roundtrip reflects latent values cleanly
            val = int(np.clip(round(float(z.float().mean().item()) * 255.0), 0, 255))
            return np.full((64, 64, 3), val, dtype=np.uint8)

    def _mock_sparse_exec(src, _pr, _eps, k_t):
        out = src.x_src.clone().to(torch.bfloat16)
        out[:, k_t > 0] = 1.0
        return out

    def _build_mock_rev(cls, cfg):
        s = cls.__new__(cls)
        rpipe = _MockRPipe()
        p0 = rpipe.prepare(Image.fromarray(np.full((64, 64, 3), 0, dtype=np.uint8)))
        s._rev = {
            "Prepared": _Prep,
            "Source": _MockSrc,
            "RefKVSource": lambda src: src,
            "RefreshSource": lambda src, _r: src,
            "half_ids": lambda r, h, w: r,
            "mix_ref": lambda xs, ri, xh, kt, h, w: (xs, ri),
            "sparse_execute": _mock_sparse_exec,
        }
        s._init_session_state(None, rpipe, p0, (64, 64), cfg, False)
        return s

    for cls in (ForceEditRevelioSession, ForceEditRevelioKontextSession):
        # Set drifted prev latents = 0.8 while anchor = 0.0, lambda_anchor = 0.0 -> only beta_flow pulls untouched tokens
        s0 = _build_mock_rev(cls, PABConfig(lambda_anchor=0.0, beta_flow=0.0, passing="latent", latent_anchor_commit=False))
        s05 = _build_mock_rev(cls, PABConfig(lambda_anchor=0.0, beta_flow=0.5, passing="latent", latent_anchor_commit=False))
        s1 = _build_mock_rev(cls, PABConfig(lambda_anchor=0.0, beta_flow=1.0, passing="latent", latent_anchor_commit=False))
        for sess in (s0, s05, s1):
            sess.cur_latents = torch.full((1, 16, 4), 0.8)
            sess.turn_idx = 1
        s0.step("edit box")
        s05.step("edit box")
        s1.step("edit box")
        # Untouched tokens (4..15): beta=0 -> 0.8, beta=0.5 -> 0.4, beta=1.0 -> 0.0
        assert abs(s0.cur_latents[:, 4:].mean().item() - 0.8) < 1e-2
        assert abs(s05.cur_latents[:, 4:].mean().item() - 0.4) < 1e-2
        assert abs(s1.cur_latents[:, 4:].mean().item() - 0.0) < 1e-2
        # Active tokens (0..3) untouched by beta_flow (all == 1.0)
        assert abs(s1.cur_latents[:, :4].mean().item() - 1.0) < 1e-2
        # Keep turn (k == 0 everywhere) with beta=0.5 pulls drifted 0.8 -> 0.4 toward clean anchor=0.0
        s05.anchor.z_anchor.zero_()
        s05.cur_latents = torch.full((1, 16, 4), 0.8)
        s05._anc_pil = Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8))
        out_keep = s05.step("keep")
        assert abs(s05.cur_latents.mean().item() - 0.4) < 1e-2
        assert out_keep is not None and np.asarray(out_keep).mean() > 50  # not stale 0-valued _anc_pil!
        assert s05.decode_current().size == (64, 64)

    # Mock 3D Video Revelio session verifies beta_flow in both active and zero-mask turns
    @dataclass
    class _PrepClip:
        path: str
        src: np.ndarray
        zsrc: torch.Tensor
        extra: object

    class _MockVideoRPipe:
        device = torch.device("cpu")
        thr = 0.5

        def prepare(self, frames, fps=None):
            return _PrepClip("v.mp4", frames, torch.full((8, 4), 0.8), None)

        def predict_p(self, _p, prompt, _seed):
            p = torch.zeros(8)
            if "edit" in prompt:
                p[:2] = 1.0
            return p

        def execute_latent(self, p_in, _pr, _seed, mask_arr):
            out = p_in.zsrc.clone()
            out[mask_arr.reshape(-1)] = 1.0
            return out

        def decode(self, _p0, _seed, z):
            v = int(np.clip(round(float(z.float().mean().item()) * 255.0), 0, 255))
            return np.full((4, 32, 32, 3), v, dtype=np.uint8)

    vs = ForceEditRevelioVideoSession.__new__(ForceEditRevelioVideoSession)
    vs._rev = {"PreparedClip": _PrepClip}
    vs.rpipe = _MockVideoRPipe()
    vs.cfg = PABConfig(lambda_anchor=0.0, beta_flow=0.5, passing="latent", latent_anchor_commit=False)
    vs.device = torch.device("cpu")
    vs.grid = (2, 2, 2)
    vs.fps = 16.0
    src_f = np.zeros((4, 32, 32, 3), dtype=np.uint8)
    vs.p0 = _PrepClip("v.mp4", src_f, torch.zeros((8, 4)), None)
    vs.cur_frames = src_f.copy()
    vs.anc_frames = src_f.copy()
    vs.cur_latents = torch.full((8, 4), 0.8)
    vs.anchor = Progressive3DAnchor(torch.zeros((8, 4)), (2, 2, 2), config=vs.cfg)
    vs.turn_idx = 1
    vs.step("edit scene")
    assert abs(vs.cur_latents[:2].mean().item() - 1.0) < 1e-2
    assert abs(vs.cur_latents[2:].mean().item() - 0.4) < 1e-2


def test_cli_presets_baselines_metrics_and_edge_cases():
    import importlib.util
    import sys
    from pathlib import Path
    from forceedit.metrics import delta_e_lab as m_de, psnr as m_psnr

    # 1) CLI scripts/infer.py argument parsing across presets & overrides
    repo_root = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location("forceedit_infer_cli2", repo_root / "scripts" / "infer.py")
    infer_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(infer_mod)
    old_argv = sys.argv
    try:
        sys.argv = ["infer.py", "--image", "a.png", "--prompts", "edit 1", "--pab-preset", "tight", "--passing", "pixel"]
        args = infer_mod.parse_args()
        assert args.pab_preset == "tight" and args.passing == "pixel" and args.beta_flow is None
        sys.argv = ["infer.py", "--image", "a.png", "--prompts", "edit 1", "--pab-preset", "fast", "--dilate-px", "0", "--latent-only"]
        args2 = infer_mod.parse_args()
        assert args2.pab_preset == "fast" and args2.dilate_px == 0 and args2.latent_only is True
        # Ensure `--help` formats cleanly without argparse % formatting errors
        import contextlib, io
        sys.argv = ["infer.py", "--help"]
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                infer_mod.parse_args()
            assert False, "Expected SystemExit(0) for --help"
        except SystemExit as exc:
            assert exc.code == 0 and "--pab-preset" in buf.getvalue()
    finally:
        sys.argv = old_argv

    # 2) Baselines: exact 2D Haar DWT/IDWT roundtrip on odd & even grids + emu_edit_blend
    spec_b = importlib.util.spec_from_file_location("forceedit_baselines", repo_root / "scripts" / "baselines.py")
    b_mod = importlib.util.module_from_spec(spec_b)
    spec_b.loader.exec_module(b_mod)
    for hw in ((16, 16), (15, 17)):
        x = torch.randn(1, 4, hw[0], hw[1])
        ll, det = b_mod._haar_dwt2d(x)
        rec = b_mod._haar_idwt2d(ll, det, hw)
        assert torch.allclose(rec, x, atol=1e-5)
        wf = b_mod.freqedit_wavelet_inject(x, torch.zeros_like(x), base_alpha=0.45, levels=2)
        assert wf.shape == x.shape
    a_im = Image.fromarray(np.full((32, 32, 3), 100, dtype=np.uint8))
    b_arr = np.full((32, 32, 3), 102, dtype=np.uint8)
    b_arr[8:24, 8:24] = [240, 20, 20]
    emu_out = np.asarray(b_mod.emu_edit_blend(a_im, Image.fromarray(b_arr)))
    assert emu_out[0, 0, 0] == 100 and emu_out[16, 16, 0] == 240

    # 3) Metrics handle (H, W) bool mask, (H, W, 1) float mask, and empty mask -> NaN
    u0 = np.full((16, 16, 3), 100, dtype=np.uint8)
    u1 = np.full((16, 16, 3), 120, dtype=np.uint8)
    m_hw = np.ones((16, 16), dtype=bool)
    m_hw1 = np.ones((16, 16, 1), dtype=np.float32)
    m_empty = np.zeros((16, 16), dtype=bool)
    assert abs(m_psnr(u0, u1, m_hw) - m_psnr(u0, u1, m_hw1)) < 1e-5
    assert abs(m_de(u0, u1, m_hw) - m_de(u0, u1, m_hw1)) < 1e-5
    assert np.isnan(m_psnr(u0, u1, m_empty)) and np.isnan(m_de(u0, u1, m_empty))

    # 4) 1-step schedule edge case in integrate_rectified_flow with beta_flow=1.0
    sig1 = torch.tensor([1.0, 0.0], dtype=torch.float32)
    x1, st1 = integrate_rectified_flow(
        lambda x, _s: x - 1.0, torch.zeros(1, 4, 3), sig1, z_anchor=torch.zeros(1, 4, 3), beta_flow=1.0,
        live_mask_fn=lambda _x0: (torch.zeros(1, 4, 1), False),
    )
    assert st1 == 1 and torch.allclose(x1, torch.ones(1, 4, 3), atol=1e-5)


def test_cuda_gpu_parity_when_available():
    """Verify pure-PyTorch Lab/latent/3D/solver kernels on CUDA match CPU within <1e-4."""
    if not torch.cuda.is_available():
        return
    from forceedit import compute_lab_pab_tensor

    dev = torch.device("cuda")
    torch.manual_seed(42)

    # 1) Lab PAB tensor GPU vs CPU parity
    t0_cpu = torch.full((1, 3, 64, 64), -0.1)
    t1_cpu = t0_cpu.clone()
    t1_cpu[:, 0, 16:32, 16:32] = 0.85
    lab0_c, lab1_c = rgb_tensor_to_lab(t0_cpu), rgb_tensor_to_lab(t1_cpu)
    lab0_g, lab1_g = rgb_tensor_to_lab(t0_cpu.to(dev)), rgb_tensor_to_lab(t1_cpu.to(dev))
    assert (lab0_c - lab0_g.cpu()).abs().max().item() < 1e-4
    a_c, r_c = compute_lab_pab_tensor(lab0_c, lab1_c, 4, 4, dilate_px=10, feather_px=9, anc_lab=lab0_c)
    a_g, r_g = compute_lab_pab_tensor(lab0_g, lab1_g, 4, 4, dilate_px=10, feather_px=9, anc_lab=lab0_g)
    assert bool(r_c.item()) == bool(r_g.item())
    assert (a_c - a_g.cpu()).abs().max().item() < 1e-4

    # 2) Latent fused-Sobel detector GPU vs CPU parity
    z0_c = torch.randn(1, 64, 16)
    z1_c = z0_c.clone()
    z1_c[:, 18:22, :] += 3.0
    m_c, rst_c, _ = detect_latent_edit_mask_tensor(z0_c, z1_c, 8, 8, z_anchor=z0_c)
    m_g, rst_g, _ = detect_latent_edit_mask_tensor(z0_c.to(dev), z1_c.to(dev), 8, 8, z_anchor=z0_c.to(dev))
    assert bool(rst_c.item()) == bool(rst_g.item())
    assert (m_c - m_g.cpu()).abs().max().item() < 1e-4

    # 3) 3D video dual mask GPU vs CPU parity
    prev = np.full((9, 64, 64, 3), 120, dtype=np.uint8)
    cand = prev.copy()
    cand[2:8, 24:56, 24:56] = [240, 40, 40]
    m3_c = compute_3d_lab_dual_mask(prev, prev, cand, (3, 4, 4), device="cpu", spatial_stride=2)
    m3_g = compute_3d_lab_dual_mask(prev, prev, cand, (3, 4, 4), device="cuda", spatial_stride=2)
    assert (m3_c - m3_g.cpu()).abs().max().item() < 1e-4

    # 4) ProgressiveAnchor GPU single-sync commit & early-stop solver on CUDA
    anc_g = ProgressiveAnchor(z0_c.to(dev), 64, 64, 8, 8, config=PABConfig.fast())
    assert not anc_g.commit_turn(1, z0_c.to(dev), z1_c.to(dev))
    assert anc_g.z_anchor.device.type == "cuda" and anc_g.last_edit_frac > 0.0


def test_masked_metrics_psnr_and_delta_e():
    """Verify masked PSNR and DeltaE avoid squeeze/broadcast/threshold/sign/channel bugs."""
    import math

    def _expect_value_error(fn):
        try:
            fn()
        except ValueError:
            return
        raise AssertionError("Expected ValueError")

    # 1) Singleton spatial dimensions (H, 1, 3), (1, W, 3), (1, 1, 3) must not be squeezed away
    a_col = np.zeros((4, 1, 3), dtype=np.uint8)
    b_col = np.array([[[0, 0, 0]], [[100, 100, 100]], [[200, 50, 10]], [[40, 80, 120]]], dtype=np.uint8)
    for m_id in (
        np.array([[1], [0], [0], [0]], dtype=bool),
        np.array([[[1.0]], [[0.0]], [[0.0]], [[0.0]]], dtype=np.float32),
        np.array([[[1.0], [0.0], [0.0], [0.0]]], dtype=np.float32),
        np.array([[[[1.0], [0.0], [0.0], [0.0]]]], dtype=np.float32),
        np.array([[[[1.0]], [[0.0]], [[0.0]], [[0.0]]]], dtype=np.float32),
    ):
        assert psnr(a_col, b_col, m_id) == 60.0
        assert delta_e_lab(a_col, b_col, m_id) == 0.0

    m_px1 = np.array([[0], [1], [0], [0]], dtype=bool)
    assert abs(psnr(a_col, b_col, m_px1) - psnr(a_col[1:2], b_col[1:2])) < 1e-6
    assert abs(delta_e_lab(a_col, b_col, m_px1) - delta_e_lab(a_col[1:2], b_col[1:2])) < 1e-6

    a_row = np.transpose(a_col, (1, 0, 2))
    b_row = np.transpose(b_col, (1, 0, 2))
    assert psnr(a_row, b_row, np.array([[1, 0, 0, 0]], dtype=bool)) == 60.0
    assert delta_e_lab(a_row, b_row, np.array([[1, 0, 0, 0]], dtype=bool)) == 0.0
    assert abs(psnr(a_row, b_row, np.array([[[0], [1], [0], [0]]], dtype=np.float32)) - psnr(a_row[:, 1:2], b_row[:, 1:2])) < 1e-6
    assert abs(delta_e_lab(a_row, b_row, np.array([[[0], [1], [0], [0]]], dtype=np.float32)) - delta_e_lab(a_row[:, 1:2], b_row[:, 1:2])) < 1e-6
    # Transposed singleton masks must be rejected rather than silently broadcast
    _expect_value_error(lambda: psnr(a_row, b_row, np.array([[1], [0], [0], [0]], dtype=bool)))
    _expect_value_error(lambda: delta_e_lab(a_row, b_row, np.array([[1], [0], [0], [0]], dtype=bool)))

    a_1x1 = np.array([[[10, 20, 30]]], dtype=np.uint8)
    b_1x1 = np.array([[[40, 50, 60]]], dtype=np.uint8)
    for m_1x1 in (np.ones((1, 1), dtype=bool), np.ones((1, 1, 1), dtype=np.float32), np.ones((1, 1, 1, 1), dtype=np.float32)):
        assert abs(psnr(a_1x1, b_1x1, m_1x1) - psnr(a_1x1, b_1x1)) < 1e-6
        assert abs(delta_e_lab(a_1x1, b_1x1, m_1x1) - delta_e_lab(a_1x1, b_1x1)) < 1e-6

    # 2) Soft fractional masks with total weight < 1.0 (consistent across PSNR and DeltaE, no spurious NaN)
    u0 = np.zeros((4, 4, 3), dtype=np.uint8)
    u1 = np.zeros((4, 4, 3), dtype=np.uint8)
    u1[0, 0] = [10, 10, 10]
    u1[0, 1] = [50, 50, 50]
    for scale in (0.5, 0.2, 1e-4, 255.0, 1e-200, 1e200):
        m_soft = np.zeros((4, 4), dtype=np.float64)
        m_soft[0, 0] = 0.25 * scale
        m_soft[0, 1] = 0.75 * scale
        m_before = m_soft.copy()
        expected_mse = 0.25 * (10.0 ** 2) + 0.75 * (50.0 ** 2)
        expected_psnr = 10.0 * math.log10((255.0 ** 2) / expected_mse)
        expected_de = 0.25 * delta_e_lab(u0[0:1, 0:1], u1[0:1, 0:1]) + 0.75 * delta_e_lab(u0[0:1, 1:2], u1[0:1, 1:2])
        got_psnr = psnr(u0, u1, m_soft)
        got_de = delta_e_lab(u0, u1, m_soft)
        assert abs(got_psnr - expected_psnr) < 1e-6, f"scale={scale}: {got_psnr} vs {expected_psnr}"
        assert abs(got_de - expected_de) < 1e-5, f"scale={scale}: {got_de} vs {expected_de}"
        assert np.array_equal(m_soft, m_before), "mask array must not be mutated in place"

    # uint8 {0, 255} binary and torch.Tensor masks match bool masks exactly
    m_u8_255 = np.zeros((4, 4), dtype=np.uint8)
    m_u8_255[0, :2] = 255
    m_bool = m_u8_255 > 0
    m_torch = torch.from_numpy(m_bool.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    assert abs(psnr(u0, u1, m_u8_255) - psnr(u0, u1, m_bool)) < 1e-6
    assert abs(delta_e_lab(u0, u1, m_u8_255) - delta_e_lab(u0, u1, m_bool)) < 1e-6
    assert abs(psnr(u0, u1, m_torch) - psnr(u0, u1, m_bool)) < 1e-6
    assert abs(delta_e_lab(u0, u1, m_torch) - delta_e_lab(u0, u1, m_bool)) < 1e-6

    # 3) Empty masks return NaN consistently
    for m_zero in (
        np.zeros((4, 4), dtype=bool),
        np.zeros((4, 4, 1), dtype=np.float32),
        np.zeros((4, 4), dtype=np.uint8),
    ):
        assert np.isnan(psnr(u0, u1, m_zero))
        assert np.isnan(delta_e_lab(u0, u1, m_zero))

    # 4) PSNR respects actual channel count on (H, W), (H, W, 1), and (H, W, 4) arrays
    for shape in ((8, 8), (8, 8, 1), (8, 8, 4)):
        g0 = np.full(shape, 100, dtype=np.uint8)
        g1 = np.full(shape, 120, dtype=np.uint8)
        assert abs(psnr(g0, g1, np.ones((8, 8), dtype=bool)) - psnr(g0, g1)) < 1e-6

    # 5) Mismatched mask shapes, invalid mask values, and mismatched image shapes raise ValueError
    u16_a = np.zeros((16, 16, 3), dtype=np.uint8)
    u16_b = np.full((16, 16, 3), 20, dtype=np.uint8)
    for bad_mask in (
        np.ones((16, 1), dtype=bool),
        np.ones((1, 16), dtype=bool),
        np.ones((1, 1), dtype=bool),
        np.ones((16,), dtype=bool),
        np.array(1.0),
        np.ones((8, 8), dtype=bool),
        np.ones((16, 16, 3), dtype=bool),
        np.full((16, 16), -1.0, dtype=np.float32),
        np.where(np.arange(256).reshape(16, 16) == 0, -0.5, 1.0).astype(np.float32),
        np.where(np.arange(256).reshape(16, 16) == 0, np.nan, 1.0).astype(np.float32),
        np.where(np.arange(256).reshape(16, 16) == 0, np.inf, 1.0).astype(np.float32),
    ):
        _expect_value_error(lambda bm=bad_mask: psnr(u16_a, u16_b, bm))
        _expect_value_error(lambda bm=bad_mask: delta_e_lab(u16_a, u16_b, bm))

    _expect_value_error(lambda: psnr(u16_a, u16_b[:, :1, :]))
    _expect_value_error(lambda: delta_e_lab(u16_a, u16_b[:, :1, :]))


if __name__ == "__main__":
    test_debias_recovers_exact_uniform_bias_latent()
    test_debias_recovers_uniform_rgb_bias_vae_free()
    test_affine_debias_recovers_shift_and_contrast_scaling()
    test_vectorized_otsu_matches_reference_and_handles_large_edits()
    test_dmd_target_and_exit_step()
    test_rgb_tensor_to_lab_matches_opencv()
    test_pab_local_commit_and_global_reset()
    test_pure_tensor_latent_detector_zero_sync_and_isolated_speck_pruning()
    test_ab2_solver_and_curvature_early_stopping()
    test_adaptive_lambda_spatially_varying_blending()
    test_passing_modes_and_revelio_sparse_anchor_composition()
    test_3d_video_pab_mask_and_sparse_anchor()
    test_cli_chain_json_and_diffusers_compat()
    test_dual_encoder_anchor_and_metrics()
    test_blended_flow_ode_and_dual_ref_guarded_mask()
    test_pab_v11_presets_tight_commit_and_exact_geodesic_landing()
    test_early_stopping_preserves_blended_flow_ode_anchoring()
    test_revelio_beta_flow_parameter_compatibility()
    test_optimizations_fused_sobel_dual_encoder_and_batch_text_ids()
    test_end_to_end_mock_forceedit_session_all_modes()
    test_end_to_end_mock_revelio_sessions_2d_and_3d()
    test_cli_presets_baselines_metrics_and_edge_cases()
    test_cuda_gpu_parity_when_available()
    test_masked_metrics_psnr_and_delta_e()
    print("ALL CORE TESTS PASSED!")
