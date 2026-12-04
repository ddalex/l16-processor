"""Epipolar geometry utilities for calibrated dense optical flow and depth."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from l16processor.geometry.rig import skew_symmetric


def _fundamental_matrix(
    K_ref: NDArray[np.float64],
    K_sec: NDArray[np.float64],
    R_rel: NDArray[np.float64],
    t_rel: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Fundamental matrix F mapping ref pixels -> epipolar lines in sec.

    Convention: ``P_sec = R_rel @ P_ref + t_rel``.
    """
    E = skew_symmetric(t_rel.astype(np.float64)) @ R_rel.astype(np.float64)
    return np.linalg.inv(K_sec.astype(np.float64)).T @ E @ np.linalg.inv(K_ref.astype(np.float64))


def epipolar_filter_flow(
    flow: NDArray[np.float32],
    K_ref: NDArray[np.float64],
    K_sec: NDArray[np.float64],
    R_rel: NDArray[np.float64],
    t_rel: NDArray[np.float64],
    max_epipolar_err_px: float = 2.5,
    project_onto_epiline: bool = True,
) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
    """Filter and optionally project dense optical flow onto calibrated epipolar lines.

    Args:
        flow: Dense displacement field ``(H, W, 2)`` where ``(u_sec, v_sec) = (u_ref + dx, v_ref + dy)``.
        K_ref: 3x3 reference camera intrinsics.
        K_sec: 3x3 secondary camera intrinsics.
        R_rel: 3x3 relative rotation ``P_sec = R_rel @ P_ref + t_rel``.
        t_rel: (3,) relative translation in mm.
        max_epipolar_err_px: Maximum allowed perpendicular distance from epipolar line.
        project_onto_epiline: If True, orthogonally project valid endpoints onto epipolar lines.

    Returns:
        ``(filtered_flow, valid_mask)`` where off-epipolar pixels are zeroed in ``filtered_flow``.
    """
    h, w = flow.shape[:2]
    baseline = float(np.linalg.norm(t_rel))
    if baseline < 1e-6:
        valid = np.ones((h, w), dtype=bool)
        return flow.astype(np.float32, copy=True), valid

    F = _fundamental_matrix(K_ref, K_sec, R_rel, t_rel)

    xs = np.arange(w, dtype=np.float64)
    ys = np.arange(h, dtype=np.float64)
    grid_x, grid_y = np.meshgrid(xs, ys)

    # Epipolar line coefficients l = F @ [x, y, 1]^T
    a = F[0, 0] * grid_x + F[0, 1] * grid_y + F[0, 2]
    b = F[1, 0] * grid_x + F[1, 1] * grid_y + F[1, 2]
    c = F[2, 0] * grid_x + F[2, 1] * grid_y + F[2, 2]

    norm = np.hypot(a, b)
    safe_norm = np.where(norm > 1e-12, norm, 1.0)
    a_n = a / safe_norm
    b_n = b / safe_norm
    c_n = c / safe_norm

    u_sec = grid_x + flow[..., 0].astype(np.float64)
    v_sec = grid_y + flow[..., 1].astype(np.float64)

    signed_dist = a_n * u_sec + b_n * v_sec + c_n
    epi_err = np.abs(signed_dist)

    valid = (norm > 1e-12) & (epi_err <= float(max_epipolar_err_px))

    out_flow = flow.astype(np.float32, copy=True)
    if project_onto_epiline:
        u_proj = u_sec - signed_dist * a_n
        v_proj = v_sec - signed_dist * b_n
        out_flow[..., 0] = (u_proj - grid_x).astype(np.float32)
        out_flow[..., 1] = (v_proj - grid_y).astype(np.float32)

    out_flow[~valid] = 0.0
    return out_flow, valid


def epipolar_flow_to_depth(
    flow: NDArray[np.float32],
    K_ref: NDArray[np.float64],
    K_sec: NDArray[np.float64],
    R_rel: NDArray[np.float64],
    t_rel: NDArray[np.float64],
    min_parallax_px: float = 0.5,
    max_epipolar_err_px: float = 3.0,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Triangulate per-pixel metric depth (mm) from calibrated dense optical flow.

    Uses linear two-view ray triangulation in camera coordinates:
      ``Z * (K_sec^{-1} u_sec) ~ Z_ref * R_rel (K_ref^{-1} u_ref) + t_rel``
    solving in closed form via cross-product with ``r_sec``:
      ``Z_ref = - (r_sec x t_rel) . (r_sec x (R_rel r_ref)) / ||r_sec x (R_rel r_ref)||^2``.
    """
    h, w = flow.shape[:2]
    filtered_flow, epi_valid = epipolar_filter_flow(
        flow, K_ref, K_sec, R_rel, t_rel, max_epipolar_err_px=max_epipolar_err_px, project_onto_epiline=True
    )

    K_ref_inv = np.linalg.inv(K_ref.astype(np.float64))
    K_sec_inv = np.linalg.inv(K_sec.astype(np.float64))

    xs = np.arange(w, dtype=np.float64)
    ys = np.arange(h, dtype=np.float64)
    grid_x, grid_y = np.meshgrid(xs, ys)

    u_sec = grid_x + filtered_flow[..., 0].astype(np.float64)
    v_sec = grid_y + filtered_flow[..., 1].astype(np.float64)

    # Rays in ref and sec frames
    ones = np.ones_like(grid_x)
    p_ref = np.stack([grid_x, grid_y, ones], axis=-1)  # (H, W, 3)
    p_sec = np.stack([u_sec, v_sec, ones], axis=-1)

    r_ref_rot = np.einsum("ij,hwj->hwi", R_rel @ K_ref_inv, p_ref)
    r_sec = np.einsum("ij,hwj->hwi", K_sec_inv, p_sec)

    # Residual parallax relative to infinite-depth homography
    H_inf = K_sec @ R_rel @ K_ref_inv
    p_inf_h = np.einsum("ij,hwj->hwi", H_inf, p_ref)
    u_inf = p_inf_h[..., 0] / np.maximum(p_inf_h[..., 2], 1e-9)
    v_inf = p_inf_h[..., 1] / np.maximum(p_inf_h[..., 2], 1e-9)
    parallax = np.hypot(u_sec - u_inf, v_sec - v_inf)

    # Cross products for optimal linear depth along baseline
    c1 = np.cross(r_sec, r_ref_rot)
    c2 = np.cross(r_sec, np.broadcast_to(t_rel.reshape(1, 1, 3), c1.shape))
    denom = np.sum(c1 * c1, axis=-1)
    numer = -np.sum(c1 * c2, axis=-1)

    depth_mm = np.zeros((h, w), dtype=np.float32)
    valid = epi_valid & (parallax >= min_parallax_px) & (denom > 1e-12)
    z_est = np.zeros((h, w), dtype=np.float64)
    z_est[valid] = numer[valid] / denom[valid]

    positive = valid & (z_est > 50.0) & (z_est < 500000.0)
    depth_mm[positive] = z_est[positive].astype(np.float32)

    conf = np.zeros((h, w), dtype=np.float32)
    conf[positive] = np.clip(parallax[positive] / 5.0, 0.0, 1.0).astype(np.float32)
    return depth_mm, conf
