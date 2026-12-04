"""Tiled reference-view, super-resolution, and synthetic-aperture 3DGS rendering."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal

import numpy as np
import torch
from numpy.typing import NDArray

from l16processor.fusion.cuda_fusion import linear_to_srgb_gamma
from l16processor.splatting.rasterizer import rasterize_gaussians, resolve_backend

if TYPE_CHECKING:
    from l16processor.geometry.rig import CameraRig
    from l16processor.splatting.model import L16GaussianModel


@torch.no_grad()
def _render_tiled_linear(
    model: L16GaussianModel,
    K: NDArray[np.float64],
    R_w2c: torch.Tensor,
    t_w2c: torch.Tensor,
    width: int,
    height: int,
    tile_size: int = 1024,
    backend: Literal["auto", "gsplat", "triton", "torch"] = "auto",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Render full-res linear RGB + expected depth (mm) via seamless tiling."""
    device = model.means.device
    chosen = resolve_backend(backend, device)

    view_dirs = None
    if model.sh_rest is not None and model.config.sh_degree >= 1:
        cam_center = -R_w2c.T @ t_w2c
        view_dirs = model.means - cam_center.unsqueeze(0)
    colors = model.get_colors(view_dirs)
    scales = model.scales
    opacities = model.opacities

    out_rgb = torch.empty((height, width, 3), dtype=torch.float32, device="cpu")
    out_depth_mm = torch.empty((height, width), dtype=torch.float32, device="cpu")

    K_base = torch.from_numpy(K.astype(np.float32)).to(device)

    for y0 in range(0, height, tile_size):
        y1 = min(y0 + tile_size, height)
        th = y1 - y0
        for x0 in range(0, width, tile_size):
            x1 = min(x0 + tile_size, width)
            tw = x1 - x0

            K_tile = K_base.clone()
            K_tile[0, 2] -= float(x0)
            K_tile[1, 2] -= float(y0)

            res = rasterize_gaussians(
                means=model.means,
                scales=scales,
                quats=model.quats,
                opacities=opacities,
                colors=colors,
                K=K_tile,
                R_w2c=R_w2c,
                t_w2c=t_w2c,
                width=tw,
                height=th,
                bg_color=(0.0, 0.0, 0.0),
                backend=chosen,
            )
            depth_norm = res.depth / res.alpha.clamp(min=1e-4)
            depth_norm = torch.where(res.alpha > 0.05, depth_norm, torch.zeros_like(depth_norm))
            out_rgb[y0:y1, x0:x1] = res.rgb.detach().cpu()
            out_depth_mm[y0:y1, x0:x1] = (depth_norm * model.scene_scale).detach().cpu()

    return out_rgb, out_depth_mm


@torch.no_grad()
def render_view(
    model: L16GaussianModel,
    rig: CameraRig,
    view_idx: int,
    scale: float = 1.0,
    tile_size: int = 1024,
    apply_view_exposure: bool = False,
    backend: Literal["auto", "gsplat", "triton", "torch"] = "auto",
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Render any camera view in ``rig`` at ``scale`` (1.0=native, 2.0=2x SR).

    Returns ``(srgb_image (H, W, 3), depth_mm (H, W))``.
    """
    device = model.means.device
    view = rig.views[view_idx]
    w_out = max(1, int(round(view.width * scale)))
    h_out = max(1, int(round(view.height * scale)))

    K_scaled = view.K.copy()
    K_scaled[0, :] *= scale
    K_scaled[1, :] *= scale

    R_base = torch.from_numpy(view.R_w2c.astype(np.float32)).to(device)
    t_base = torch.from_numpy((view.t_w2c / model.scene_scale).astype(np.float32)).to(device)
    R_w2c, t_w2c = model.get_view_pose_w2c(view_idx, R_base, t_base)

    rgb_lin, depth_mm = _render_tiled_linear(
        model, K_scaled, R_w2c, t_w2c, w_out, h_out, tile_size=tile_size, backend=backend
    )
    if apply_view_exposure and view_idx != rig.reference_idx:
        gain = model.cam_gain[view_idx].detach().cpu().view(1, 1, 3)
        bias = model.cam_bias[view_idx].detach().cpu().view(1, 1, 3)
        rgb_lin = rgb_lin * gain + bias

    rgb_bchw = torch.clamp(rgb_lin, 0.0, 1.0).permute(2, 0, 1).unsqueeze(0)
    srgb = linear_to_srgb_gamma(rgb_bchw).squeeze(0).permute(1, 2, 0).numpy().astype(np.float32)
    return srgb, depth_mm.numpy().astype(np.float32)


@torch.no_grad()
def render_reference_view(
    model: L16GaussianModel,
    rig: CameraRig,
    scale: float = 1.0,
    tile_size: int = 1024,
    backend: Literal["auto", "gsplat", "triton", "torch"] = "auto",
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Render reference view at 1x or 2x super-resolution."""
    return render_view(
        model,
        rig,
        rig.reference_idx,
        scale=scale,
        tile_size=tile_size,
        apply_view_exposure=False,
        backend=backend,
    )


def _aperture_sample_offsets(
    n_samples: int,
    radius_mm: float,
    shape: Literal["circular", "hexagonal", "octagonal"] = "circular",
) -> list[tuple[float, float]]:
    """Generate quasi-uniform Vogel-disk samples inside the synthetic aperture."""
    if n_samples <= 1 or radius_mm <= 1e-6:
        return [(0.0, 0.0)]

    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    n_sides = {"circular": 0, "hexagonal": 6, "octagonal": 8}.get(shape, 0)

    offsets: list[tuple[float, float]] = [(0.0, 0.0)]
    for i in range(1, n_samples):
        r_frac = math.sqrt(i / float(n_samples))
        theta = i * golden_angle
        if n_sides > 0:
            # Radial polygon boundary scaling for polygonal bokeh shape
            sector = (2.0 * math.pi) / n_sides
            phi = ((theta + 0.5 * sector) % sector) - 0.5 * sector
            poly_scale = math.cos(0.5 * sector) / max(math.cos(phi), 1e-4)
            r = radius_mm * r_frac * poly_scale
        else:
            r = radius_mm * r_frac
        offsets.append((r * math.cos(theta), r * math.sin(theta)))
    return offsets


@torch.no_grad()
def render_synthetic_aperture_linear(
    model: L16GaussianModel,
    rig: CameraRig,
    focus_distance_mm: float | None = None,
    f_number: float = 2.8,
    n_samples: int = 16,
    aperture_shape: Literal["circular", "hexagonal", "octagonal"] = "circular",
    scale: float = 1.0,
    tile_size: int = 1024,
    backend: Literal["auto", "gsplat", "triton", "torch"] = "auto",
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Physically-based synthetic-aperture refocusing via multi-view 3DGS integration.

    Integrates virtual pinholes across a synthetic entrance pupil of physical
    radius ``R_ap = max_baseline_or_eq_pupil / (2 * f_number)`` in the reference
    camera plane, shifting each sample's principal point so the focal plane at
    ``Z = focus_distance_mm`` stays sharp while out-of-focus planes integrate
    along true 3D occlusion-aware parallax rays.

    Returns ``(avg_lin (H, W, 3), depth_mm (H, W))`` in unbounded linear float32
    (no [0, 1] clamp, no gamma). If ``focus_distance_mm`` is ``None`` the focus
    distance is auto-estimated from the median of the central 25% crop of the
    reference depth (valid pixels > 100.0 mm; fallback 2000.0 mm).
    """
    device = model.means.device
    ref = rig.reference_view
    w_out = max(1, int(round(ref.width * scale)))
    h_out = max(1, int(round(ref.height * scale)))

    K_base = ref.K.copy()
    K_base[0, :] *= scale
    K_base[1, :] *= scale
    # Output pixel k centre <-> source coordinate (k + 0.5) / s - 0.5 (index convention)
    K_base[0, 2] += (scale - 1.0) / 2.0
    K_base[1, 2] += (scale - 1.0) / 2.0
    if resolve_backend(backend, device) == "gsplat":
        K_base[0, 2] += 0.5
        K_base[1, 2] += 0.5
    fx = float(K_base[0, 0])
    fy = float(K_base[1, 1])

    # Effective synthetic entrance pupil diameter:
    # 35mm-equivalent focal length / f_number, bounded cleanly by L16 array aperture (~56mm)
    eq_focal_mm = 28.0
    if ref.focal_group.name == "TELEPHOTO":
        eq_focal_mm = 70.0
    elif ref.focal_group.name == "ULTRA_TELEPHOTO":
        eq_focal_mm = 150.0

    # Physical 35mm-equivalent entrance pupil diameter (e.g. 28mm / f2.0 = 14mm -> radius 7mm)
    # Scaled slightly so multi-aperture parallax produces realistic shallow DOF on macro/portrait
    baselines = rig.secondary_baselines_mm()
    max_base = max(baselines) if baselines else 56.0
    pupil_diam_mm = min(max(eq_focal_mm / max(f_number, 0.7), 1.0), max(max_base * 1.2, 60.0))
    radius_mm = 0.5 * pupil_diam_mm

    offsets = _aperture_sample_offsets(n_samples, radius_mm, shape=aperture_shape)

    R_ref = torch.from_numpy(ref.R_w2c.astype(np.float32)).to(device)
    t_ref = torch.from_numpy((ref.t_w2c / model.scene_scale).astype(np.float32)).to(device)

    # Render the reference pinhole sample (0.0, 0.0) first to obtain its depth
    ref_rgb_lin, ref_depth_mm = _render_tiled_linear(
        model, K_base, R_ref, t_ref, w_out, h_out, tile_size=tile_size, backend=backend
    )

    if focus_distance_mm is None:
        # Auto-focus: median of the central 25% crop of the reference depth (valid pixels > 100.0 mm)
        y0, x0 = h_out // 4, w_out // 4
        y1, x1 = 3 * h_out // 4, 3 * w_out // 4
        crop = ref_depth_mm.detach().cpu().numpy()[y0:y1, x0:x1]
        valid = crop[crop > 100.0]
        z_focus = float(np.median(valid)) if valid.size > 0 else 2000.0
    else:
        z_focus = max(float(focus_distance_mm), 100.0)

    accum_lin = ref_rgb_lin
    for dx_mm, dy_mm in offsets[1:]:
        # Virtual camera center at (dx_mm, dy_mm, 0) in reference camera coords:
        # P_sample = P_ref - [dx, dy, 0] -> t_w2c_sample = t_ref - delta / scene_scale
        delta_norm = torch.tensor(
            [dx_mm / model.scene_scale, dy_mm / model.scene_scale, 0.0],
            dtype=torch.float32,
            device=device,
        )
        t_sample = t_ref - delta_norm

        # Principal point shift so 3D plane Z = z_focus projects to exact same (u, v):
        # u' = fx * (X - dx)/Z + cx' = fx * X/Z + cx  => cx' = cx + fx * dx / z_focus
        K_sample = K_base.copy()
        K_sample[0, 2] += fx * dx_mm / z_focus
        K_sample[1, 2] += fy * dy_mm / z_focus

        rgb_lin, _ = _render_tiled_linear(
            model,
            K_sample,
            R_ref,
            t_sample,
            w_out,
            h_out,
            tile_size=tile_size,
            backend=backend,
        )
        accum_lin += rgb_lin

    avg_lin = torch.clamp(accum_lin / float(len(offsets)), min=0.0)
    return avg_lin.numpy().astype(np.float32), ref_depth_mm.numpy().astype(np.float32)


@torch.no_grad()
def render_synthetic_aperture(
    model: L16GaussianModel,
    rig: CameraRig,
    focus_distance_mm: float = 2000.0,
    f_number: float = 2.8,
    n_samples: int = 16,
    aperture_shape: Literal["circular", "hexagonal", "octagonal"] = "circular",
    scale: float = 1.0,
    tile_size: int = 1024,
    backend: Literal["auto", "gsplat", "triton", "torch"] = "auto",
) -> NDArray[np.float32]:
    """Physically-based synthetic-aperture refocusing via multi-view 3DGS integration.

    Samples virtual pinholes across a synthetic entrance pupil of physical
    radius ``R_ap = max_baseline_or_eq_pupil / (2 * f_number)`` in the reference
    camera plane, shifting each sample's principal point so the focal plane at
    ``Z = focus_distance_mm`` stays sharp while out-of-focus planes integrate
    along true 3D occlusion-aware parallax rays.
    """
    avg_lin, _ = render_synthetic_aperture_linear(
        model,
        rig,
        focus_distance_mm=focus_distance_mm,
        f_number=f_number,
        n_samples=n_samples,
        aperture_shape=aperture_shape,
        scale=scale,
        tile_size=tile_size,
        backend=backend,
    )
    rgb_bchw = torch.clamp(torch.from_numpy(avg_lin), 0.0, 1.0).permute(2, 0, 1).unsqueeze(0)
    return linear_to_srgb_gamma(rgb_bchw).squeeze(0).permute(1, 2, 0).numpy().astype(np.float32)
