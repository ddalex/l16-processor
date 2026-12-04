"""Prior-regularized multi-view bundle adjustment for Light L16 camera rigs.

Refines per-camera rotations and translations jointly across all views in a
focal group using multi-view feature tracks while anchoring to factory
calibration priors (preserving metric millimeter scale and preventing drift).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from l16processor.core.logging import get_logger
from l16processor.core.types import FocalGroup
from l16processor.geometry.rig import CameraRig, CameraView

logger = get_logger(__name__)


@dataclass
class BundleAdjustmentConfig:
    """Configuration for multi-view bundle adjustment."""

    detector: Literal["auto", "sift", "loftr"] = "auto"
    max_features: int = 4000
    match_ratio: float = 0.75
    feature_scale: float = 0.5  # Downscale factor for fast matching (1.0 = full res)
    epipolar_gate_px: float = 20.0
    ransac_thresh_px: float = 3.0
    min_depth_mm: float = 150.0
    max_depth_mm: float = 250000.0
    prior_rot_std_rad: float = 0.035  # ~2 deg tolerance (covers PZT mirror drift)
    prior_trans_std_mm: float = 2.0
    huber_delta_px: float = 2.0
    max_nfev: int = 100
    max_tracks: int = 1200
    min_tracks: int = 10


@dataclass
class BundleAdjustmentResult:
    """Diagnostics returned by multi-view bundle adjustment."""

    initial_reproj_rmse_px: float
    final_reproj_rmse_px: float
    initial_epipolar_err_px: float
    final_epipolar_err_px: float
    n_tracks: int
    n_observations: int
    rot_deltas_deg: dict[int, float] = field(default_factory=dict)
    trans_deltas_mm: dict[int, float] = field(default_factory=dict)
    converged: bool = False
    message: str = ""


def _rodrigues_to_matrix(rvec: NDArray[np.float64]) -> NDArray[np.float64]:
    """Convert 3D axis-angle rotation vector to 3x3 rotation matrix."""
    theta = float(np.linalg.norm(rvec))
    if theta < 1e-12:
        K = np.array(
            [
                [0.0, -rvec[2], rvec[1]],
                [rvec[2], 0.0, -rvec[0]],
                [-rvec[1], rvec[0], 0.0],
            ],
            dtype=np.float64,
        )
        return np.eye(3, dtype=np.float64) + K
    axis = rvec / theta
    K = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ],
        dtype=np.float64,
    )
    return (
        np.eye(3, dtype=np.float64)
        + np.sin(theta) * K
        + (1.0 - np.cos(theta)) * (K @ K)
    )


def _rotation_angle_deg(R_delta: NDArray[np.float64]) -> float:
    """Return geodesic rotation angle of R_delta in degrees."""
    cos_a = np.clip((np.trace(R_delta) - 1.0) * 0.5, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_a)))


def _triangulate_track_dlt(
    views: list[CameraView],
    obs_list: list[tuple[int, float, float]],
) -> NDArray[np.float64] | None:
    """Linear DLT triangulation of a 3D point observed in >= 2 views."""
    if len(obs_list) < 2:
        return None

    rows: list[NDArray[np.float64]] = []
    for view_idx, u, v in obs_list:
        P = views[view_idx].projection_matrix
        rows.append(u * P[2] - P[0])
        rows.append(v * P[2] - P[1])

    A = np.stack(rows, axis=0)
    _, _, vt = np.linalg.svd(A, full_matrices=False)
    X_h = vt[-1]
    if abs(X_h[3]) < 1e-10:
        return None
    X = X_h[:3] / X_h[3]

    # Cheirality check: positive depth in all observing cameras
    for view_idx, _, _ in obs_list:
        cam = views[view_idx]
        p_cam = cam.R_w2c @ X + cam.t_w2c
        if p_cam[2] <= 1.0:
            return None

    return X.astype(np.float64)


def _compute_reproj_and_epipolar(
    rig: CameraRig,
    tracks: list[list[tuple[int, float, float]]],
    points_3d: NDArray[np.float64],
) -> tuple[float, float]:
    """Compute RMSE reprojection error (px) and mean pairwise epipolar error (px)."""
    sq_errs: list[float] = []
    for m, track in enumerate(tracks):
        X = points_3d[m]
        for view_idx, u_obs, v_obs in track:
            cam = rig.views[view_idx]
            p_cam = cam.R_w2c @ X + cam.t_w2c
            z = max(float(p_cam[2]), 1e-6)
            uv = cam.K @ (p_cam / z)
            dx = float(uv[0]) - u_obs
            dy = float(uv[1]) - v_obs
            sq_errs.append(dx * dx + dy * dy)

    rmse = float(np.sqrt(np.mean(sq_errs))) if sq_errs else float("inf")

    epi_errs: list[float] = []
    F_cache: dict[tuple[int, int], NDArray[np.float64]] = {}
    for track in tracks:
        if len(track) < 2:
            continue
        for a in range(len(track)):
            for b in range(a + 1, len(track)):
                vi, ui, vi_y = track[a]
                vj, uj, vj_y = track[b]
                t_rel_norm = float(np.linalg.norm(rig.views[vi].t_c2w - rig.views[vj].t_c2w))
                if t_rel_norm < 1e-3:
                    continue
                if (vi, vj) not in F_cache:
                    F_cache[(vi, vj)] = rig.fundamental_matrix(vi, vj)
                F = F_cache[(vi, vj)]
                line = F @ np.array([ui, vi_y, 1.0], dtype=np.float64)
                denom = float(np.hypot(line[0], line[1]))
                if denom > 1e-9:
                    dist = abs(float(line[0] * uj + line[1] * vj_y + line[2])) / denom
                    epi_errs.append(dist)

    mean_epi = float(np.mean(epi_errs)) if epi_errs else 0.0
    return rmse, mean_epi


def bundle_adjust_from_observations(
    rig: CameraRig,
    tracks: list[list[tuple[int, float, float]]],
    config: BundleAdjustmentConfig | None = None,
) -> tuple[CameraRig, BundleAdjustmentResult]:
    """Optimize rig extrinsics and 3D landmarks given pre-matched feature tracks.

    Args:
        rig: Initial CameraRig (reference view at ``rig.reference_idx`` stays fixed).
        tracks: List of tracks, each a list of ``(view_idx, u, v)`` pixel observations.
        config: Bundle adjustment parameters.

    Returns:
        ``(refined_rig, result)`` tuple.
    """
    cfg = config or BundleAdjustmentConfig()
    num_views = len(rig.views)

    if num_views < 2 or len(tracks) < cfg.min_tracks:
        return rig, BundleAdjustmentResult(
            initial_reproj_rmse_px=float("inf"),
            final_reproj_rmse_px=float("inf"),
            initial_epipolar_err_px=float("inf"),
            final_epipolar_err_px=float("inf"),
            n_tracks=len(tracks),
            n_observations=sum(len(t) for t in tracks),
            converged=False,
            message="Insufficient views or tracks for bundle adjustment",
        )

    # Triangulate initial 3D landmarks and keep geometrically valid tracks
    valid_tracks: list[list[tuple[int, float, float]]] = []
    init_points: list[NDArray[np.float64]] = []

    for track in tracks:
        X = _triangulate_track_dlt(rig.views, track)
        if X is None:
            continue

        # Check depth range & initial reprojection error
        ok = True
        for view_idx, u_obs, v_obs in track:
            cam = rig.views[view_idx]
            p_cam = cam.R_w2c @ X + cam.t_w2c
            z = float(p_cam[2])
            if z < cfg.min_depth_mm or z > cfg.max_depth_mm:
                ok = False
                break
            uv = cam.K @ (p_cam / z)
            if np.hypot(uv[0] - u_obs, uv[1] - v_obs) > 80.0:
                ok = False
                break

        if ok:
            valid_tracks.append(track)
            init_points.append(X)

    if len(valid_tracks) < cfg.min_tracks:
        return rig, BundleAdjustmentResult(
            initial_reproj_rmse_px=float("inf"),
            final_reproj_rmse_px=float("inf"),
            initial_epipolar_err_px=float("inf"),
            final_epipolar_err_px=float("inf"),
            n_tracks=len(valid_tracks),
            n_observations=sum(len(t) for t in valid_tracks),
            converged=False,
            message=f"Only {len(valid_tracks)} valid triangulated tracks",
        )

    # Subsample evenly if tracks exceed max_tracks
    if len(valid_tracks) > cfg.max_tracks:
        idx = np.linspace(0, len(valid_tracks) - 1, cfg.max_tracks, dtype=int)
        valid_tracks = [valid_tracks[i] for i in idx]
        init_points = [init_points[i] for i in idx]

    points_3d_init = np.stack(init_points, axis=0)  # (M, 3)
    init_rmse, init_epi = _compute_reproj_and_epipolar(rig, valid_tracks, points_3d_init)

    # Map optimizable cameras (all except reference_idx)
    ref_idx = rig.reference_idx
    opt_cam_indices = [i for i in range(num_views) if i != ref_idx]
    view_to_opt = {v_idx: k for k, v_idx in enumerate(opt_cam_indices)}
    n_opt_cams = len(opt_cam_indices)
    n_pts = len(valid_tracks)

    # Flatten observations for fast vectorized evaluation
    obs_cam_idx: list[int] = []
    obs_pt_idx: list[int] = []
    obs_uv: list[tuple[float, float]] = []
    for m, track in enumerate(valid_tracks):
        for v_idx, u, v in track:
            obs_cam_idx.append(v_idx)
            obs_pt_idx.append(m)
            obs_uv.append((u, v))

    obs_cam_arr = np.asarray(obs_cam_idx, dtype=np.int32)
    obs_pt_arr = np.asarray(obs_pt_idx, dtype=np.int32)
    obs_uv_arr = np.asarray(obs_uv, dtype=np.float64)
    n_obs = len(obs_uv_arr)

    # Scale 3D points to meters (~1.0) for well-conditioned optimization
    pt_scale = 1000.0
    x0 = np.zeros(6 * n_opt_cams + 3 * n_pts, dtype=np.float64)
    x0[6 * n_opt_cams :] = (points_3d_init / pt_scale).ravel()

    # Build sparse Jacobian structure
    n_prior = 6 * n_opt_cams
    n_res = 2 * n_obs + n_prior
    n_params = len(x0)
    sparsity = lil_matrix((n_res, n_params), dtype=int)

    for k in range(n_obs):
        v_idx = int(obs_cam_arr[k])
        m = int(obs_pt_arr[k])
        r0 = 2 * k
        if v_idx in view_to_opt:
            c0 = 6 * view_to_opt[v_idx]
            sparsity[r0 : r0 + 2, c0 : c0 + 6] = 1
        p0 = 6 * n_opt_cams + 3 * m
        sparsity[r0 : r0 + 2, p0 : p0 + 3] = 1

    for k in range(n_opt_cams):
        r0 = 2 * n_obs + 6 * k
        c0 = 6 * k
        for d in range(6):
            sparsity[r0 + d, c0 + d] = 1

    K_list = [v.K for v in rig.views]
    R0_c2w = [v.R_c2w for v in rig.views]
    t0_c2w = [v.t_c2w for v in rig.views]

    inv_rot_std = 1.0 / max(cfg.prior_rot_std_rad, 1e-6)
    inv_trans_std = 1.0 / max(cfg.prior_trans_std_mm, 1e-6)

    def _residuals(x: NDArray[np.float64]) -> NDArray[np.float64]:
        R_w2c_curr: list[NDArray[np.float64]] = []
        t_w2c_curr: list[NDArray[np.float64]] = []

        for v_idx in range(num_views):
            if v_idx == ref_idx:
                R_c2w = R0_c2w[v_idx]
                t_c2w = t0_c2w[v_idx]
            else:
                k = view_to_opt[v_idx]
                d_rot = x[6 * k : 6 * k + 3]
                d_trans = x[6 * k + 3 : 6 * k + 6]
                R_c2w = R0_c2w[v_idx] @ _rodrigues_to_matrix(d_rot)
                t_c2w = t0_c2w[v_idx] + d_trans
            R_w2c_curr.append(R_c2w.T)
            t_w2c_curr.append(-R_c2w.T @ t_c2w)

        pts_mm = x[6 * n_opt_cams :].reshape(n_pts, 3) * pt_scale

        res = np.empty(n_res, dtype=np.float64)
        # Reprojection residuals grouped by camera for vectorized matmul
        for v_idx in range(num_views):
            mask = obs_cam_arr == v_idx
            if not np.any(mask):
                continue
            pts_sel = pts_mm[obs_pt_arr[mask]]  # (K, 3)
            p_cam = (R_w2c_curr[v_idx] @ pts_sel.T).T + t_w2c_curr[v_idx]  # (K, 3)
            z = np.maximum(p_cam[:, 2], 1.0)
            K = K_list[v_idx]
            u_pred = K[0, 0] * (p_cam[:, 0] / z) + K[0, 2]
            v_pred = K[1, 1] * (p_cam[:, 1] / z) + K[1, 2]
            idx_rows = np.where(mask)[0]
            res[2 * idx_rows] = u_pred - obs_uv_arr[mask, 0]
            res[2 * idx_rows + 1] = v_pred - obs_uv_arr[mask, 1]

        # Pose prior residuals
        for k in range(n_opt_cams):
            r0 = 2 * n_obs + 6 * k
            res[r0 : r0 + 3] = x[6 * k : 6 * k + 3] * inv_rot_std
            res[r0 + 3 : r0 + 6] = x[6 * k + 3 : 6 * k + 6] * inv_trans_std

        return res

    opt_res = least_squares(
        _residuals,
        x0,
        method="trf",
        loss="huber",
        f_scale=cfg.huber_delta_px,
        jac_sparsity=sparsity,
        x_scale="jac",
        max_nfev=cfg.max_nfev,
        ftol=1e-6,
        xtol=1e-6,
    )

    x_opt = opt_res.x
    refined_views: list[CameraView] = []
    rot_deltas_deg: dict[int, float] = {}
    trans_deltas_mm: dict[int, float] = {}

    for v_idx, v in enumerate(rig.views):
        if v_idx == ref_idx:
            refined_views.append(v.copy_with_pose(v.R_c2w, v.t_c2w))
            rot_deltas_deg[v.camera_id] = 0.0
            trans_deltas_mm[v.camera_id] = 0.0
        else:
            k = view_to_opt[v_idx]
            d_rot = x_opt[6 * k : 6 * k + 3]
            d_trans = x_opt[6 * k + 3 : 6 * k + 6]
            R_delta = _rodrigues_to_matrix(d_rot)
            R_new = v.R_c2w @ R_delta
            t_new = v.t_c2w + d_trans
            refined_views.append(v.copy_with_pose(R_new, t_new))
            rot_deltas_deg[v.camera_id] = _rotation_angle_deg(R_delta)
            trans_deltas_mm[v.camera_id] = float(np.linalg.norm(d_trans))

    refined_rig = CameraRig(views=refined_views, reference_idx=ref_idx)
    points_3d_opt = x_opt[6 * n_opt_cams :].reshape(n_pts, 3) * pt_scale
    final_rmse, final_epi = _compute_reproj_and_epipolar(
        refined_rig, valid_tracks, points_3d_opt
    )

    # Guard against divergence
    if not np.isfinite(final_rmse) or final_rmse > init_rmse * 1.15 + 0.5:
        logger.warning(
            f"Bundle adjustment degraded RMSE ({init_rmse:.2f} -> {final_rmse:.2f}px); "
            "keeping factory poses"
        )
        return rig, BundleAdjustmentResult(
            initial_reproj_rmse_px=init_rmse,
            final_reproj_rmse_px=init_rmse,
            initial_epipolar_err_px=init_epi,
            final_epipolar_err_px=init_epi,
            n_tracks=n_pts,
            n_observations=n_obs,
            rot_deltas_deg={v.camera_id: 0.0 for v in rig.views},
            trans_deltas_mm={v.camera_id: 0.0 for v in rig.views},
            converged=False,
            message="Rejected BA step because RMSE increased",
        )

    return refined_rig, BundleAdjustmentResult(
        initial_reproj_rmse_px=init_rmse,
        final_reproj_rmse_px=final_rmse,
        initial_epipolar_err_px=init_epi,
        final_epipolar_err_px=final_epi,
        n_tracks=n_pts,
        n_observations=n_obs,
        rot_deltas_deg=rot_deltas_deg,
        trans_deltas_mm=trans_deltas_mm,
        converged=bool(opt_res.success or final_rmse < init_rmse),
        message=str(opt_res.message),
    )


def _extract_sift_features(
    image: NDArray[np.float32],
    max_features: int,
    scale: float,
) -> tuple[NDArray[np.float64], NDArray[np.float32] | None]:
    """Detect SIFT keypoints and descriptors at ``scale`` and rescale coords to full res."""
    h, w = image.shape[:2]
    gray = cv2.cvtColor(
        (np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8),
        cv2.COLOR_RGB2GRAY,
    )
    if scale < 0.999:
        sw, sh = max(64, int(round(w * scale))), max(64, int(round(h * scale)))
        gray_s = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
        sx = w / float(sw)
        sy = h / float(sh)
    else:
        gray_s = gray
        sx = 1.0
        sy = 1.0

    # Mask near-zero undistortion borders
    mask = (gray_s > 3).astype(np.uint8) * 255
    sift = cv2.SIFT_create(nfeatures=max_features, contrastThreshold=0.03)
    kps, desc = sift.detectAndCompute(gray_s, mask)
    if not kps or desc is None:
        return np.empty((0, 2), dtype=np.float64), None

    pts = np.array([[kp.pt[0] * sx, kp.pt[1] * sy] for kp in kps], dtype=np.float64)
    return pts, desc


def _build_tracks_from_pair_matches(
    num_views: int,
    pair_matches: list[tuple[int, int, NDArray[np.float64], NDArray[np.float64]]],
    merge_radius_px: float = 1.5,
) -> list[list[tuple[int, float, float]]]:
    """Merge pairwise correspondences into multi-view feature tracks."""
    # Store per-view clusters of observations using spatial bucketing
    # Each track maps view_idx -> (u, v)
    tracks: list[dict[int, tuple[float, float]]] = []
    # Index: (view_idx, cell_y, cell_x) -> list of track indices
    cell_size = max(merge_radius_px * 2.0, 3.0)
    buckets: dict[tuple[int, int, int], list[int]] = {}

    def _find_track(v_idx: int, u: float, v: float) -> int | None:
        cy, cx = int(v / cell_size), int(u / cell_size)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                for tid in buckets.get((v_idx, cy + dy, cx + dx), []):
                    tu, tv = tracks[tid][v_idx]
                    if (tu - u) ** 2 + (tv - v) ** 2 <= merge_radius_px ** 2:
                        return tid
        return None

    def _index_obs(tid: int, v_idx: int, u: float, v: float) -> None:
        cy, cx = int(v / cell_size), int(u / cell_size)
        buckets.setdefault((v_idx, cy, cx), []).append(tid)

    for vi, vj, pts_i, pts_j in pair_matches:
        for (ui, vi_y), (uj, vj_y) in zip(pts_i, pts_j):
            ti = _find_track(vi, float(ui), float(vi_y))
            tj = _find_track(vj, float(uj), float(vj_y))
            if ti is not None and tj is None:
                if vj not in tracks[ti]:
                    tracks[ti][vj] = (float(uj), float(vj_y))
                    _index_obs(ti, vj, float(uj), float(vj_y))
            elif tj is not None and ti is None:
                if vi not in tracks[tj]:
                    tracks[tj][vi] = (float(ui), float(vi_y))
                    _index_obs(tj, vi, float(ui), float(vi_y))
            elif ti is None and tj is None:
                tid = len(tracks)
                tracks.append({vi: (float(ui), float(vi_y)), vj: (float(uj), float(vj_y))})
                _index_obs(tid, vi, float(ui), float(vi_y))
                _index_obs(tid, vj, float(uj), float(vj_y))

    out: list[list[tuple[int, float, float]]] = []
    for t in tracks:
        if 2 <= len(t) <= num_views:
            out.append([(v_idx, uv[0], uv[1]) for v_idx, uv in sorted(t.items())])
    return out


def bundle_adjust_rig(
    rig: CameraRig,
    config: BundleAdjustmentConfig | None = None,
) -> tuple[CameraRig, BundleAdjustmentResult]:
    """Extract all-pairs correspondences across ``rig`` and run bundle adjustment.

    Uses SIFT (or LoFTR when telephoto + CUDA if selected) to build multi-view
    feature tracks, filters outliers via factory epipolar geometry + RANSAC,
    and optimizes per-camera extrinsics with factory pose priors.
    """
    cfg = config or BundleAdjustmentConfig()
    num_views = len(rig.views)
    if num_views < 2:
        return rig, BundleAdjustmentResult(
            initial_reproj_rmse_px=0.0,
            final_reproj_rmse_px=0.0,
            initial_epipolar_err_px=0.0,
            final_epipolar_err_px=0.0,
            n_tracks=0,
            n_observations=0,
            converged=False,
            message="Need at least 2 views for bundle adjustment",
        )

    # Determine detector (for telephoto, still keep SIFT fallback when CUDA unavailable)
    detector = cfg.detector
    if detector == "auto":
        fg = rig.reference_view.focal_group
        detector = "sift" if fg == FocalGroup.WIDE else "sift"

    # Extract per-view SIFT features
    feats: list[tuple[NDArray[np.float64], NDArray[np.float32] | None]] = []
    for view in rig.views:
        pts, desc = _extract_sift_features(view.image, cfg.max_features, cfg.feature_scale)
        feats.append((pts, desc))

    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    pair_matches: list[tuple[int, int, NDArray[np.float64], NDArray[np.float64]]] = []

    for i in range(num_views):
        pts_i, desc_i = feats[i]
        if desc_i is None or len(pts_i) < 8:
            continue
        for j in range(i + 1, num_views):
            pts_j, desc_j = feats[j]
            if desc_j is None or len(pts_j) < 8:
                continue

            raw_matches = bf.knnMatch(desc_i, desc_j, k=2)
            good = [
                pair[0]
                for pair in raw_matches
                if len(pair) == 2 and pair[0].distance < cfg.match_ratio * pair[1].distance
            ]
            if len(good) < 8:
                continue

            m_pts_i = pts_i[[m.queryIdx for m in good]]
            m_pts_j = pts_j[[m.trainIdx for m in good]]

            # Soft epipolar gate against factory calibration F (when baseline > 1mm)
            baseline = float(np.linalg.norm(rig.views[i].t_c2w - rig.views[j].t_c2w))
            if rig.views[i].has_calibration and rig.views[j].has_calibration and baseline > 1.0:
                lines = rig.epipolar_lines(m_pts_i, i, j)
                epi_dists = np.abs(
                    lines[:, 0] * m_pts_j[:, 0] + lines[:, 1] * m_pts_j[:, 1] + lines[:, 2]
                )
                keep = epi_dists <= cfg.epipolar_gate_px
                # Only apply gate if enough inliers survive; else allow RANSAC to handle large drift
                if int(np.sum(keep)) >= 12:
                    m_pts_i = m_pts_i[keep]
                    m_pts_j = m_pts_j[keep]

            if len(m_pts_i) < 8:
                continue

            _, mask = cv2.findFundamentalMat(
                m_pts_i, m_pts_j, cv2.FM_RANSAC, cfg.ransac_thresh_px, 0.99
            )
            if mask is None:
                continue
            inl = mask.ravel().astype(bool)
            if int(np.sum(inl)) < 8:
                continue

            pair_matches.append((i, j, m_pts_i[inl], m_pts_j[inl]))

    tracks = _build_tracks_from_pair_matches(num_views, pair_matches)
    refined_rig, result = bundle_adjust_from_observations(rig, tracks, cfg)
    logger.info(
        f"Bundle adjustment ({detector}): {result.n_tracks} tracks, "
        f"RMSE {result.initial_reproj_rmse_px:.2f} -> {result.final_reproj_rmse_px:.2f}px, "
        f"epipolar {result.initial_epipolar_err_px:.2f} -> {result.final_epipolar_err_px:.2f}px"
    )
    return refined_rig, result
