"""Tests for 3D Gaussian Splatting rasterizer, optimizer, PLY I/O, and synthetic aperture."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from l16processor.core.types import FocalGroup
from l16processor.depth.mvs_fusion import MetricDepthResult
from l16processor.fusion.cuda_fusion import linear_srgb_to_oklab_cuda, linear_to_srgb_gamma
from l16processor.geometry.rig import CameraRig, CameraView
from l16processor.research.snr_metric import measure_snr
from l16processor.splatting import (
    GaussianOptimizer,
    GaussianSceneConfig,
    L16GaussianModel,
    rasterize_gaussians,
    render_reference_view,
    render_synthetic_aperture,
    resolve_backend,
)
from l16processor.splatting.rasterizer import _HAS_TRITON, _rasterize_torch


def test_rasterizer_gradcheck_torch() -> None:
    """Verify exact differentiability of PyTorch tiled rasterizer via finite-difference gradcheck."""
    torch.manual_seed(0)
    M = 4
    means2d = torch.tensor(
        [[7.5, 7.5], [8.2, 7.9], [6.8, 8.4], [8.0, 8.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    conic = torch.tensor(
        [[0.25, 0.02, 0.30], [0.30, -0.03, 0.25], [0.20, 0.01, 0.22], [0.35, 0.0, 0.35]],
        dtype=torch.float64,
        requires_grad=True,
    )
    opacities = torch.tensor([0.6, 0.5, 0.7, 0.4], dtype=torch.float64, requires_grad=True)
    colors = torch.rand((M, 3), dtype=torch.float64, requires_grad=True)
    depths = torch.tensor([1.0, 1.2, 1.5, 1.8], dtype=torch.float64, requires_grad=True)
    radii = torch.tensor([4.0, 4.0, 4.0, 4.0], dtype=torch.float64)

    def _fn(m2d, con, op, col, dep):
        rgb, depth, alpha = _rasterize_torch(
            m2d, con, op, col, dep, radii, width=16, height=16, bg_color=(0.1, 0.1, 0.1), tile_size=16
        )
        return rgb.sum() + 0.3 * depth.sum() + 0.2 * alpha.sum()

    assert torch.autograd.gradcheck(_fn, (means2d, conic, opacities, colors, depths), eps=1e-6, atol=1e-4)


def test_triton_matches_torch_when_vram_available() -> None:
    """Verify Triton forward & backward match PyTorch reference if CUDA has >=200 MB free."""
    if not (torch.cuda.is_available() and _HAS_TRITON):
        return
    free_b, _ = torch.cuda.mem_get_info()
    if free_b < 250 * 1024 * 1024:
        return

    torch.manual_seed(42)
    N = 12
    means = torch.tensor(
        [[0.0, 0.0, 2.0]] * N, dtype=torch.float32, device="cuda"
    ) + torch.randn((N, 3), device="cuda") * 0.2
    means = means.detach().requires_grad_(True)
    scales = torch.full((N, 3), 0.08, dtype=torch.float32, device="cuda", requires_grad=True)
    quats = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * N, dtype=torch.float32, device="cuda")
    opacities = torch.full((N,), 0.65, dtype=torch.float32, device="cuda", requires_grad=True)
    colors = torch.rand((N, 3), dtype=torch.float32, device="cuda", requires_grad=True)
    K = torch.tensor([[64.0, 0.0, 16.0], [0.0, 64.0, 16.0], [0.0, 0.0, 1.0]], device="cuda")
    R_w2c = torch.eye(3, device="cuda")
    t_w2c = torch.zeros(3, device="cuda")

    out_t = rasterize_gaussians(means, scales, quats, opacities, colors, K, R_w2c, t_w2c, 32, 32, backend="torch")
    loss_t = out_t.rgb.sum() + out_t.depth.sum() + out_t.alpha.sum()
    g_t = torch.autograd.grad(loss_t, (means, scales, opacities, colors))

    out_tr = rasterize_gaussians(means, scales, quats, opacities, colors, K, R_w2c, t_w2c, 32, 32, backend="triton")
    loss_tr = out_tr.rgb.sum() + out_tr.depth.sum() + out_tr.alpha.sum()
    g_tr = torch.autograd.grad(loss_tr, (means, scales, opacities, colors))

    assert torch.allclose(out_t.rgb, out_tr.rgb, atol=5e-4)
    assert torch.allclose(out_t.depth, out_tr.depth, atol=5e-4)
    for gt, gtr in zip(g_t, g_tr):
        assert torch.allclose(gt, gtr, rtol=1e-2, atol=5e-2)


def _make_synthetic_noisy_rig(
    h: int = 48,
    w: int = 64,
    noise_std: float = 0.045,
) -> tuple[CameraRig, MetricDepthResult, np.ndarray]:
    """Create 5-view noisy L16-like scene (4 RGB + 1 monochrome) with depth parallax."""
    rng = np.random.default_rng(101)
    K = np.array([[90.0, 0.0, w / 2.0], [0.0, 90.0, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    # Clean linear RGB scene: neutral flat background + crisp warm foreground square
    clean_lin = np.full((h, w, 3), 0.45, dtype=np.float32)
    # Foreground warm-colored box at closer depth
    clean_lin[14:34, 20:42] = np.array([0.85, 0.25, 0.15], dtype=np.float32)
    depth_mm = np.full((h, w), 1600.0, dtype=np.float32)
    depth_mm[14:34, 20:42] = 750.0

    # 5 camera positions around cam2 (idx 0)
    cam_specs = [
        (2, False, np.zeros(3), 1.0),
        (0, False, np.array([-25.0, 0.0, 0.0]), 1.0),
        (1, True, np.array([20.0, -10.0, 0.0]), 1.15),  # Monochrome cam1 with brightness offset!
        (3, False, np.array([0.0, 25.0, 0.0]), 0.92),
        (4, False, np.array([35.0, 15.0, 0.0]), 1.0),
    ]

    # Render clean views by backprojecting ref pixels to each camera
    u_grid, v_grid = np.meshgrid(np.arange(w), np.arange(h))
    pix = np.stack([u_grid, v_grid, np.ones_like(u_grid)], axis=-1).reshape(-1, 3).T
    P_ref = (np.linalg.inv(K) @ pix) * depth_mm.reshape(1, -1)

    views: list[CameraView] = []
    for cid, is_mono, t_c2w, rb in cam_specs:
        # Project ref points into view
        P_cam = P_ref - t_c2w.reshape(3, 1)
        uv = K @ P_cam
        u_p = np.round(uv[0] / uv[2]).astype(int)
        v_p = np.round(uv[1] / uv[2]).astype(int)

        img_lin = clean_lin.copy()
        if np.any(t_c2w != 0):
            img_lin = np.full((h, w, 3), 0.35, dtype=np.float32)
            # Painter's order far -> near
            order = np.argsort(-P_cam[2])
            for idx_p in order:
                ui, vi = u_p[idx_p], v_p[idx_p]
                if 0 <= ui < w and 0 <= vi < h:
                    ry, rx = divmod(int(idx_p), w)
                    img_lin[vi, ui] = clean_lin[ry, rx]

        # Apply relative brightness offset + convert to sRGB + add sensor noise
        img_lin_scaled = np.clip(img_lin * rb, 0.0, 1.0)
        img_t = torch.from_numpy(img_lin_scaled).permute(2, 0, 1).unsqueeze(0)
        srgb = linear_to_srgb_gamma(img_t).squeeze(0).permute(1, 2, 0).numpy()

        if is_mono:
            # Monochrome luminance stored in 3 channels (simulated clean/low-noise mono)
            oklab_L = (
                linear_srgb_to_oklab_cuda(img_t)[:, 0:1]
                .squeeze(0)
                .permute(1, 2, 0)
                .numpy()
            )
            mono_srgb = np.repeat(np.clip(oklab_L, 0.0, 1.0), 3, axis=-1)
            noisy = np.clip(mono_srgb + rng.normal(0.0, noise_std * 0.5, size=mono_srgb.shape), 0.0, 1.0).astype(
                np.float32
            )
        else:
            noisy = np.clip(srgb + rng.normal(0.0, noise_std, size=srgb.shape), 0.0, 1.0).astype(
                np.float32
            )

        views.append(
            CameraView(
                camera_id=cid,
                focal_group=FocalGroup.WIDE,
                image=noisy,
                is_monochrome=is_mono,
                K=K,
                R_c2w=np.eye(3),
                t_c2w=t_c2w,
                relative_brightness=rb,
            )
        )

    rig = CameraRig(views=views, reference_idx=0)
    depth_res = MetricDepthResult(
        depth_mm=depth_mm,
        confidence=np.ones((h, w), dtype=np.float32),
        mvs_depth_mm=depth_mm,
        mono_aligned_depth_mm=depth_mm,
        disoccluded_points_world=None,
        disoccluded_colors_linear=None,
    )
    clean_srgb = linear_to_srgb_gamma(
        torch.from_numpy(clean_lin).permute(2, 0, 1).unsqueeze(0)
    ).squeeze(0).permute(1, 2, 0).numpy()
    return rig, depth_res, clean_srgb


def test_3dgs_optimization_snr_monochrome_ply_and_refocus(tmp_path: Path) -> None:
    """End-to-end 3DGS test on CPU: noise reduction, mono L-only, PLY round-trip, bokeh."""
    rig, depth_res, clean_srgb = _make_synthetic_noisy_rig(h=48, w=64, noise_std=0.05)
    noisy_ref = rig.reference_view.image

    cfg = GaussianSceneConfig(
        init_stride=1,
        sh_degree=0,
        num_iterations=90,
        densify_until_iter=45,
        densify_interval=25,
        crop_size=64,
        backend="torch",
    )
    model = L16GaussianModel.from_rig_and_depth(rig, depth_res, cfg, device="cpu")
    opt = GaussianOptimizer(model, device="cpu")
    stats = opt.optimize(rig, depth_result=depth_res)

    assert stats.final_loss <= stats.initial_loss + 0.02

    rendered, rendered_depth = render_reference_view(model, rig, scale=1.0, backend="torch")
    assert rendered.shape == noisy_ref.shape
    assert rendered_depth.shape == noisy_ref.shape[:2]

    # Verify SNR improvement over noisy single reference on flat patches
    snr = measure_snr(noisy_ref, rendered, patch_size=12, n_patches=6)
    assert snr.snr_ratio > 1.5
    assert all(v > 1.5 for v in snr.per_channel.values())

    # Verify monochrome camera did not wash out warm foreground color
    fg_mean = rendered[18:30, 24:38].mean(axis=(0, 1))
    assert fg_mean[0] > fg_mean[2] + 0.35

    # Verify 2x super-resolution render shape
    rendered_2x, _ = render_reference_view(model, rig, scale=2.0, backend="torch")
    assert rendered_2x.shape == (96, 128, 3)

    # Verify PLY export & load round-trip
    ply_path = tmp_path / "test_scene.ply"
    model.export_ply(ply_path)
    assert ply_path.exists()
    loaded = L16GaussianModel.load_ply(ply_path, device="cpu")
    assert loaded.num_gaussians == model.num_gaussians
    assert torch.allclose(loaded.means, model.means, atol=1e-4)

    # Verify synthetic aperture refocusing: near focus keeps fg sharp & blurs bg edge,
    # far focus blurs fg edge relative to near focus
    bokeh_near = render_synthetic_aperture(
        model, rig, focus_distance_mm=750.0, f_number=1.4, n_samples=9, backend="torch"
    )
    bokeh_far = render_synthetic_aperture(
        model, rig, focus_distance_mm=1600.0, f_number=1.4, n_samples=9, backend="torch"
    )
    assert bokeh_near.shape == noisy_ref.shape
    assert bokeh_far.shape == noisy_ref.shape
    # Foreground boundary gradient should be sharper when focused at 750mm than at 1600mm
    fg_edge_near = float(np.abs(np.diff(bokeh_near[20:28, 17:24, 0], axis=1)).max())
    fg_edge_far = float(np.abs(np.diff(bokeh_far[20:28, 17:24, 0], axis=1)).max())
    assert fg_edge_near > fg_edge_far


def test_resolve_backend_cpu() -> None:
    assert resolve_backend("auto", torch.device("cpu")) == "torch"
    assert resolve_backend("triton", torch.device("cpu")) == "torch"
