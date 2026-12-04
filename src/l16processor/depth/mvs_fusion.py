"""Metric multi-view depth fusion combining Plane-Sweep MVS and monocular priors.

Combines geometric metric depth from ``plane_sweep_multiscale`` with
scale-aligned Depth Anything V2 disparity maps via robust affine regression
in inverse-depth space, edge-aware guided filtering, and secondary-view
disocclusion detection for 3D Gaussian Splatting initialization.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
import torch
from numpy.typing import NDArray
from scipy.optimize import least_squares

from l16processor.core.logging import get_logger
from l16processor.depth.plane_sweep import plane_sweep_multiscale
from l16processor.fusion.cuda_fusion import srgb_gamma_to_linear

if TYPE_CHECKING:
    from l16processor.geometry.rig import CameraRig

logger = get_logger(__name__)


@dataclass
class MetricDepthConfig:
    """Configuration for hybrid MVS + monocular metric depth estimation."""

    near_mm: float = 250.0
    far_mm: float = 50000.0
    window_size: int = 7
    max_mvs_width: int = 1040  # Downscale for plane sweep if wider, then guided-upsample
    use_monocular_prior: bool = True
    min_mvs_conf: float = 0.35
    guided_radius: int = 8
    guided_eps: float = 1e-3
    disocclusion_stride: int = 4
    disocclusion_rel_thresh: float = 0.08
    max_disoccluded_points: int = 60000


@dataclass
class MetricDepthResult:
    """Metric depth estimation output for a CameraRig."""

    depth_mm: NDArray[np.float32]                         # (H, W) fused metric depth
    confidence: NDArray[np.float32]                       # (H, W) confidence in [0, 1]
    mvs_depth_mm: NDArray[np.float32]                     # (H, W) raw/upsampled MVS depth
    mono_aligned_depth_mm: NDArray[np.float32] | None     # (H, W) aligned monocular depth
    disoccluded_points_world: NDArray[np.float32] | None  # (M, 3) world mm
    disoccluded_colors_linear: NDArray[np.float32] | None  # (M, 3) linear RGB [0, 1]


def _box_filter(img: NDArray[np.float32], radius: int) -> NDArray[np.float32]:
    """Normalized box filter matching cv2.boxFilter."""
    ksize = 2 * radius + 1
    return cv2.boxFilter(img, cv2.CV_32F, (ksize, ksize), borderType=cv2.BORDER_REFLECT)


def guided_filter_gray(
    guide: NDArray[np.float32],
    src: NDArray[np.float32],
    radius: int = 8,
    eps: float = 1e-3,
) -> NDArray[np.float32]:
    """Edge-preserving guided filter (He et al., 2010) using grayscale guide."""
    g = guide.astype(np.float32, copy=False)
    p = src.astype(np.float32, copy=False)

    mean_g = _box_filter(g, radius)
    mean_p = _box_filter(p, radius)
    corr_gp = _box_filter(g * p, radius)
    corr_gg = _box_filter(g * g, radius)

    cov_gp = corr_gp - mean_g * mean_p
    var_g = corr_gg - mean_g * mean_g

    a = cov_gp / (var_g + float(eps))
    b = mean_p - a * mean_g

    mean_a = _box_filter(a, radius)
    mean_b = _box_filter(b, radius)
    return (mean_a * g + mean_b).astype(np.float32)


def align_monocular_to_mvs(
    mono_disp: NDArray[np.float32],
    mvs_depth_mm: NDArray[np.float32],
    mvs_conf: NDArray[np.float32],
    min_conf: float = 0.35,
    near_mm: float = 250.0,
    far_mm: float = 50000.0,
) -> NDArray[np.float32]:
    """Fit robust affine relation ``1 / Z_mvs ≈ a * mono_disp + b`` on confident pixels.

    Returns metric depth (H, W) float32 in mm aligned to the MVS scale.
    """
    disp = np.asarray(mono_disp, dtype=np.float32)
    if disp.shape != mvs_depth_mm.shape:
        disp = cv2.resize(
            disp, (mvs_depth_mm.shape[1], mvs_depth_mm.shape[0]), interpolation=cv2.INTER_LINEAR
        )

    valid = (
        np.isfinite(mvs_depth_mm)
        & np.isfinite(disp)
        & (mvs_depth_mm > near_mm * 0.5)
        & (mvs_depth_mm < far_mm * 1.1)
        & (mvs_conf >= min_conf)
    )

    if int(np.sum(valid)) < 64:
        # Relax threshold if scene has sparse confident MVS pixels
        valid = np.isfinite(mvs_depth_mm) & (mvs_depth_mm > near_mm * 0.5) & (mvs_conf > 0.1)

    if int(np.sum(valid)) < 16:
        logger.warning("Too few MVS anchor pixels for monocular alignment; using median fallback")
        return np.clip(mvs_depth_mm, near_mm, far_mm).astype(np.float32)

    inv_mvs = 1.0 / np.clip(mvs_depth_mm[valid], near_mm, far_mm).astype(np.float64)
    d_val = disp[valid].astype(np.float64)
    w_val = np.sqrt(np.clip(mvs_conf[valid], 0.05, 1.0)).astype(np.float64)

    # Subsample for fast Huber fit
    if len(inv_mvs) > 20000:
        step = max(1, len(inv_mvs) // 20000)
        inv_mvs = inv_mvs[::step]
        d_val = d_val[::step]
        w_val = w_val[::step]

    d_mean = float(np.mean(d_val))
    d_std = float(np.std(d_val))
    inv_mean = float(np.mean(inv_mvs))
    inv_std = float(np.std(inv_mvs))
    if d_std < 1e-12:
        med_depth = float(1.0 / max(float(np.median(inv_mvs)), 1e-6))
        return np.full(mvs_depth_mm.shape, np.clip(med_depth, near_mm, far_mm), dtype=np.float32)

    d_norm = (d_val - d_mean) / d_std
    inv_scale = max(inv_std, 1e-6)
    inv_norm = (inv_mvs - inv_mean) / inv_scale

    def _res(params: NDArray[np.float64]) -> NDArray[np.float64]:
        a_n, b_n = params
        return w_val * (a_n * d_norm + b_n - inv_norm)

    fit = least_squares(
        _res,
        np.array([1.0, 0.0], dtype=np.float64),
        bounds=([1e-6, -np.inf], [np.inf, np.inf]),
        loss="huber",
        f_scale=0.5,
        max_nfev=100,
    )
    a_n, b_n = float(fit.x[0]), float(fit.x[1])
    a_opt = a_n * inv_scale / d_std
    b_opt = inv_mean + b_n * inv_scale - a_opt * d_mean
    inv_pred = a_opt * disp.astype(np.float64) + b_opt
    inv_min = 1.0 / float(far_mm)
    inv_max = 1.0 / float(near_mm)
    inv_pred = np.clip(inv_pred, inv_min, inv_max)
    return (1.0 / inv_pred).astype(np.float32)


def fuse_mvs_and_monocular(
    mvs_depth_mm: NDArray[np.float32],
    mvs_conf: NDArray[np.float32],
    mono_aligned_depth_mm: NDArray[np.float32] | None,
    guide_rgb: NDArray[np.float32],
    config: MetricDepthConfig | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Fuse metric MVS depth and scale-aligned monocular depth in disparity space."""
    cfg = config or MetricDepthConfig()
    near_mm = float(cfg.near_mm)
    far_mm = float(cfg.far_mm)

    inv_mvs = 1.0 / np.clip(mvs_depth_mm, near_mm, far_mm).astype(np.float32)

    if mono_aligned_depth_mm is not None:
        inv_mono = 1.0 / np.clip(mono_aligned_depth_mm, near_mm, far_mm).astype(np.float32)
        # Smoothstep confidence blending: trust MVS where ZNCC is strong, monocular in flat regions
        t = np.clip((mvs_conf - 0.15) / max(cfg.min_mvs_conf + 0.25 - 0.15, 1e-3), 0.0, 1.0)
        w_mvs = t * t * (3.0 - 2.0 * t)
        inv_fused = w_mvs * inv_mvs + (1.0 - w_mvs) * inv_mono
        out_conf = np.maximum(mvs_conf, 0.25).astype(np.float32)
    else:
        inv_fused = inv_mvs
        out_conf = mvs_conf.astype(np.float32)

    guide_gray = (
        0.299 * guide_rgb[..., 0] + 0.587 * guide_rgb[..., 1] + 0.114 * guide_rgb[..., 2]
    ).astype(np.float32)
    inv_refined = guided_filter_gray(
        guide_gray, inv_fused, radius=cfg.guided_radius, eps=cfg.guided_eps
    )
    inv_refined = np.clip(inv_refined, 1.0 / far_mm, 1.0 / near_mm)
    depth_mm = (1.0 / inv_refined).astype(np.float32)
    return depth_mm, np.clip(out_conf, 0.0, 1.0).astype(np.float32)


def _estimate_monocular_disparity(
    image_rgb: NDArray[np.float32],
    device: str,
) -> NDArray[np.float32] | None:
    """Run Depth Anything V2 ViT-B if checkpoint is locally cached; else return None."""
    ckpt = Path.home() / ".cache" / "l16processor" / "models" / "depth_anything_v2_vitb.pth"
    if not ckpt.exists():
        logger.info("Depth Anything V2 checkpoint not cached locally; skipping monocular prior")
        return None

    try:
        from depth_anything_v2.dpt import DepthAnythingV2
    except ImportError:
        logger.info("depth_anything_v2 not importable; skipping monocular prior")
        return None

    run_dev = device
    if run_dev == "cuda":
        if not torch.cuda.is_available():
            run_dev = "cpu"
        else:
            free_b, _ = torch.cuda.mem_get_info()
            if free_b < 800 * 1024 * 1024:
                logger.warning("Low free VRAM (<800 MB); running Depth Anything V2 on CPU")
                run_dev = "cpu"

    img_u8 = (np.clip(image_rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
    img_bgr = cv2.cvtColor(img_u8, cv2.COLOR_RGB2BGR)

    model = DepthAnythingV2(encoder="vitb", features=128, out_channels=[96, 192, 384, 768])
    model.load_state_dict(torch.load(str(ckpt), map_location="cpu", weights_only=True))
    model = model.to(run_dev).eval()
    h_in, w_in = img_bgr.shape[:2]
    with torch.no_grad():
        # Bypass DepthAnythingV2.infer_image's hardcoded CUDA tensor placement
        tensor_in, (orig_h, orig_w) = model.image2tensor(img_bgr, input_size=518)
        tensor_in = tensor_in.to(run_dev)
        depth_out = model.forward(tensor_in)
        disp_t = torch.nn.functional.interpolate(
            depth_out[:, None],
            (orig_h or h_in, orig_w or w_in),
            mode="bilinear",
            align_corners=True,
        )[0, 0]
        disp = disp_t.cpu().numpy()
    del model
    if run_dev == "cuda":
        torch.cuda.empty_cache()

    disp_np = np.asarray(disp, dtype=np.float32)
    d_min, d_max = float(disp_np.min()), float(disp_np.max())
    if d_max > d_min + 1e-8:
        disp_np = (disp_np - d_min) / (d_max - d_min)
    return disp_np


def detect_disoccluded_secondary_points(
    rig: CameraRig,
    ref_depth_mm: NDArray[np.float32],
    config: MetricDepthConfig | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Identify secondary-view pixels occluded in the reference view and lift to 3D.

    Forward-splats reference surface points into each color secondary camera;
    pixels in the secondary camera that remain uncovered (disoccluded behind
    foreground objects or outside the reference frustum) are assigned local
    interpolated depth from nearest projected neighbors and back-projected into
    world coordinates.
    """
    cfg = config or MetricDepthConfig()
    ref = rig.reference_view
    h, w = ref.height, ref.width
    stride = max(1, int(cfg.disocclusion_stride))

    # Subsample reference pixels -> 3D world points
    ys = np.arange(0, h, stride, dtype=np.int32)
    xs = np.arange(0, w, stride, dtype=np.int32)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    z_sub = ref_depth_mm[yy, xx].reshape(-1).astype(np.float64)
    pix = np.stack([xx.reshape(-1), yy.reshape(-1), np.ones(xx.size)], axis=0).astype(np.float64)

    K_ref_inv = np.linalg.inv(ref.K)
    P_ref = (K_ref_inv @ pix) * z_sub[None, :]  # (3, N)

    pts_world_all: list[NDArray[np.float32]] = []
    cols_lin_all: list[NDArray[np.float32]] = []

    for idx, view in enumerate(rig.views):
        if idx == rig.reference_idx or view.is_monochrome:
            continue

        R_rel, t_rel = rig.relative_pose(rig.reference_idx, idx)
        P_sec = R_rel @ P_ref + t_rel.reshape(3, 1)
        z_sec = P_sec[2]
        valid_z = z_sec > cfg.near_mm * 0.5
        proj = view.K @ P_sec
        u_s = proj[0] / np.maximum(z_sec, 1e-4)
        v_s = proj[1] / np.maximum(z_sec, 1e-4)

        vh, vw = view.height, view.width
        in_view = valid_z & (u_s >= 0) & (u_s < vw) & (v_s >= 0) & (v_s < vh)

        # Build coarse coverage + nearest projected depth grid at stride resolution
        sh = max(1, vh // stride)
        sw = max(1, vw // stride)
        cov_grid = np.zeros((sh, sw), dtype=np.uint8)
        depth_sum = np.zeros((sh, sw), dtype=np.float32)
        depth_cnt = np.zeros((sh, sw), dtype=np.float32)

        gx = np.clip((u_s[in_view] / stride).astype(np.int32), 0, sw - 1)
        gy = np.clip((v_s[in_view] / stride).astype(np.int32), 0, sh - 1)
        np.add.at(cov_grid, (gy, gx), 1)
        np.add.at(depth_sum, (gy, gx), z_sec[in_view].astype(np.float32))
        np.add.at(depth_cnt, (gy, gx), 1.0)

        # Dilate coverage by 1 cell to avoid noisy edge fringes, then pick uncovered pixels
        covered = cov_grid > 0
        # Background-fill depth grid from covered cells via morphological dilation
        known = depth_cnt > 0
        filled_depth = np.where(known, depth_sum / np.maximum(depth_cnt, 1.0), 0.0).astype(
            np.float32
        )
        # Fill missing cells iteratively with local background (max neighbor depth -> behind occluder)
        work_d = filled_depth.copy()
        work_k = known.copy()
        kernel = np.ones((3, 3), dtype=np.uint8)
        for _ in range(12):
            if np.all(work_k):
                break
            dil_d = cv2.dilate(work_d, kernel)
            dil_k = cv2.dilate(work_k.astype(np.uint8), kernel) > 0
            fill_now = (~work_k) & dil_k
            work_d[fill_now] = dil_d[fill_now]
            work_k = work_k | fill_now

        disocc = (~covered) & work_k & (work_d > cfg.near_mm) & (work_d < cfg.far_mm)
        if not np.any(disocc):
            continue

        # Also ignore black borders from undistortion
        sy_px = np.clip((np.arange(sh) * stride), 0, vh - 1)
        sx_px = np.clip((np.arange(sw) * stride), 0, vw - 1)
        img_sub = view.image[np.ix_(sy_px, sx_px)]
        non_black = img_sub.mean(axis=2) > 0.02
        disocc = disocc & non_black
        if not np.any(disocc):
            continue

        dy_idx, dx_idx = np.where(disocc)
        u_px = (dx_idx * stride).astype(np.float64)
        v_px = (dy_idx * stride).astype(np.float64)
        z_pt = work_d[dy_idx, dx_idx].astype(np.float64)

        pix_sec = np.stack([u_px, v_px, np.ones_like(u_px)], axis=0)
        P_cam_sec = (np.linalg.inv(view.K) @ pix_sec) * z_pt[None, :]
        P_world_sec = (view.R_c2w @ P_cam_sec) + view.t_c2w.reshape(3, 1)  # (3, M_i)

        col_srgb = torch.from_numpy(img_sub[dy_idx, dx_idx].T).unsqueeze(0).unsqueeze(-1)
        col_lin = srgb_gamma_to_linear(col_srgb).squeeze(-1).squeeze(0).T.numpy()

        pts_world_all.append(P_world_sec.T.astype(np.float32))
        cols_lin_all.append(col_lin.astype(np.float32))

    if not pts_world_all:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.float32)

    pts = np.concatenate(pts_world_all, axis=0)
    cols = np.concatenate(cols_lin_all, axis=0)
    if len(pts) > cfg.max_disoccluded_points:
        sel = np.linspace(0, len(pts) - 1, cfg.max_disoccluded_points, dtype=int)
        pts = pts[sel]
        cols = cols[sel]
    return pts, cols


def estimate_fused_metric_depth(
    rig: CameraRig,
    config: MetricDepthConfig | None = None,
    device: str = "cuda",
) -> MetricDepthResult:
    """Estimate dense metric depth in the reference view of ``rig``.

    Runs multi-view plane-sweep stereo using the rig's calibrated poses,
    optionally aligns and fuses Depth Anything V2 monocular depth, refines
    edges with a guided filter, and lifts disoccluded secondary-view points.
    """
    cfg = config or MetricDepthConfig()
    ref = rig.reference_view
    h, w = ref.height, ref.width

    run_device = device
    if run_device == "cuda":
        if not torch.cuda.is_available():
            run_device = "cpu"
        else:
            free_b, _ = torch.cuda.mem_get_info()
            if free_b < 512 * 1024 * 1024:
                logger.warning("Low free VRAM (<512 MB); running plane sweep on CPU")
                run_device = "cpu"

    # Scale down for plane sweep if image is very large
    mvs_scale = min(1.0, float(cfg.max_mvs_width) / float(max(w, 1)))
    mvs_w = max(64, int(round(w * mvs_scale)))
    mvs_h = max(64, int(round(h * mvs_scale)))
    sx = mvs_w / float(w)
    sy = mvs_h / float(h)

    def _to_bchw(img_np: NDArray[np.float32]) -> torch.Tensor:
        if mvs_scale < 0.999:
            img_s = cv2.resize(img_np, (mvs_w, mvs_h), interpolation=cv2.INTER_AREA)
        else:
            img_s = img_np
        return torch.from_numpy(img_s.astype(np.float32)).permute(2, 0, 1).unsqueeze(0).to(run_device)

    def _scale_K(K: NDArray[np.float64]) -> torch.Tensor:
        K_s = K.copy()
        K_s[0, :] *= sx
        K_s[1, :] *= sy
        return torch.from_numpy(K_s.astype(np.float32)).to(run_device)

    ref_t = _to_bchw(ref.image)
    K_ref_t = _scale_K(ref.K)

    sec_ts: list[torch.Tensor] = []
    K_secs: list[torch.Tensor] = []
    R_rels: list[torch.Tensor] = []
    t_rels: list[torch.Tensor] = []

    for idx, view in enumerate(rig.views):
        if idx == rig.reference_idx:
            continue
        sec_ts.append(_to_bchw(view.image))
        K_secs.append(_scale_K(view.K))
        R_rel, t_rel = rig.relative_pose(rig.reference_idx, idx)
        R_rels.append(torch.from_numpy(R_rel.astype(np.float32)).to(run_device))
        t_rels.append(torch.from_numpy(t_rel.astype(np.float32)).to(run_device))

    if sec_ts:
        depth_mvs_t, conf_mvs_t = plane_sweep_multiscale(
            ref_t,
            sec_ts,
            K_ref_t,
            K_secs,
            R_rels,
            t_rels,
            near_mm=cfg.near_mm,
            far_mm=cfg.far_mm,
            window_size=cfg.window_size,
            device=run_device,
        )
        mvs_depth_small = depth_mvs_t.detach().cpu().numpy().astype(np.float32)
        mvs_conf_small = conf_mvs_t.detach().cpu().numpy().astype(np.float32)
    else:
        mvs_depth_small = np.full((mvs_h, mvs_w), 2000.0, dtype=np.float32)
        mvs_conf_small = np.zeros((mvs_h, mvs_w), dtype=np.float32)

    if run_device == "cuda":
        del ref_t, sec_ts
        torch.cuda.empty_cache()

    if mvs_depth_small.shape != (h, w):
        mvs_depth = cv2.resize(mvs_depth_small, (w, h), interpolation=cv2.INTER_LINEAR)
        mvs_conf = cv2.resize(mvs_conf_small, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        mvs_depth = mvs_depth_small
        mvs_conf = mvs_conf_small

    mono_aligned: NDArray[np.float32] | None = None
    if cfg.use_monocular_prior:
        mono_disp = _estimate_monocular_disparity(ref.image, device=device)
        if mono_disp is not None:
            mono_aligned = align_monocular_to_mvs(
                mono_disp,
                mvs_depth,
                mvs_conf,
                min_conf=cfg.min_mvs_conf,
                near_mm=cfg.near_mm,
                far_mm=cfg.far_mm,
            )

    fused_depth, fused_conf = fuse_mvs_and_monocular(
        mvs_depth, mvs_conf, mono_aligned, ref.image, cfg
    )

    disocc_pts, disocc_cols = detect_disoccluded_secondary_points(rig, fused_depth, cfg)

    return MetricDepthResult(
        depth_mm=fused_depth,
        confidence=fused_conf,
        mvs_depth_mm=mvs_depth,
        mono_aligned_depth_mm=mono_aligned,
        disoccluded_points_world=disocc_pts,
        disoccluded_colors_linear=disocc_cols,
    )
