"""Per-camera depth scale correction via projection from reference camera.

The calibration (calibrate_geometry.py) optimizes scale_i using cam2's DA depth
to warp secondary images. But the pipeline applies scale_i to each camera's OWN
DA depth, which has a different relative scale (DA is scale-invariant per
inference). This module corrects each camera's scale so all cameras agree on
metric 3D positions.

Approach: project cam2's 3D points (metric via base_scale) into each secondary
camera's frame, compare the projected metric Z with the secondary's DA depth,
and derive the correct per-camera scale factor.

Convention (from calibrate_geometry.py):
    P_sec = R_rel @ P_ref + t_rel      (ref -> sec)
    P_ref = R_rel^T @ (P_sec - t_rel)  (sec -> ref/world)
"""

from __future__ import annotations

import logging
from typing import Any

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


def correct_depth_scales(
    cam_transforms: dict[int, dict],
    K_ref: torch.Tensor,        # (3, 3) reference intrinsics
    base_scale: float,          # metric scale for cam2's DA depth
    sensor_params: dict | None = None,
) -> dict[int, dict[str, Any]]:
    """Correct per-camera depth scales using cam2 as metric reference.

    For each secondary camera i:
        1. Back-project cam2's depth to 3D: P_ref = da_ref * base_scale * K_ref_inv @ pixels
        2. Forward-project to cam_i: P_sec = R_rel @ P_ref + t_rel
        3. z_metric_i = P_sec[2] — metric depth as seen from cam_i
        4. Sample cam_i's DA depth at projected pixel coords
        5. corrected_scale_i = robust_median(z_metric / da_depth)

    Cam2 keeps scale = base_scale unchanged (it defines the reference frame).

    Modifies cam_transforms in-place (updates 'scale' for each camera).

    Args:
        cam_transforms: cam_id -> {K_inv, R_rel, t_rel, scale, is_ref, depth, ...}
        K_ref: (3, 3) reference camera intrinsics
        base_scale: metric scale factor for reference camera's DA depth
        sensor_params: calibrated geometry sensor params dict (unused, kept for API compat)

    Returns:
        scale_info: cam_id -> {old_scale, new_scale, ratio_median, ratio_std, n_valid}
    """
    device = K_ref.device
    K_ref_inv = torch.linalg.inv(K_ref)

    # Find reference camera and its depth
    ref_cam_id = None
    ref_depth = None
    for cam_id, ct in cam_transforms.items():
        if ct['is_ref']:
            ref_cam_id = cam_id
            ref_depth = ct['depth']
            break
    assert ref_cam_id is not None, "No reference camera found in cam_transforms"

    H_ref, W_ref = ref_depth.shape
    logger.info(
        f"Scale correction: {len(cam_transforms)} cameras, "
        f"ref=cam{ref_cam_id}, base_scale={base_scale:.4f}"
    )

    # Set reference camera scale
    cam_transforms[ref_cam_id]['scale'] = base_scale

    # Build subsampled pixel grid for reference camera (4x subsample for speed)
    subsample = 4
    u = torch.arange(0, W_ref, subsample, device=device, dtype=torch.float32)
    v = torch.arange(0, H_ref, subsample, device=device, dtype=torch.float32)
    vv, uu = torch.meshgrid(v, u, indexing='ij')
    ones = torch.ones_like(uu)
    pixels = torch.stack([uu, vv, ones], dim=0).reshape(3, -1)  # (3, N)

    # Sample reference depth at subsampled locations
    u_idx = torch.arange(0, W_ref, subsample, device=device)
    v_idx = torch.arange(0, H_ref, subsample, device=device)
    Z_da_ref = ref_depth[v_idx.unsqueeze(1), u_idx.unsqueeze(0)].reshape(-1)  # (N,)

    # Back-project to 3D in reference frame (metric)
    Z_metric_ref = Z_da_ref * base_scale  # (N,)
    valid_ref = Z_metric_ref > 0.1
    P_ref = Z_metric_ref.unsqueeze(0) * (K_ref_inv @ pixels)  # (3, N)

    scale_info = {}

    for cam_id, ct in cam_transforms.items():
        if ct['is_ref']:
            scale_info[cam_id] = {
                'old_scale': base_scale,
                'new_scale': base_scale,
                'ratio_median': 1.0,
                'ratio_std': 0.0,
                'n_valid': 0,
            }
            continue

        old_scale = ct['scale']

        # Forward-project reference 3D points to secondary camera frame
        R_rel = ct['R_rel']  # (3, 3)
        t_rel = ct['t_rel']  # (3,)
        P_sec = R_rel @ P_ref + t_rel.unsqueeze(1)  # (3, N)

        # Metric depth in secondary camera's Z axis
        z_metric_sec = P_sec[2]  # (N,)

        # Project to secondary camera image plane
        K_sec = torch.linalg.inv(ct['K_inv'])  # (3, 3)
        proj = K_sec @ P_sec  # (3, N)
        z_proj = proj[2]

        # Pixel coordinates in secondary image
        valid_z = z_proj > 0.1
        u_sec = proj[0] / z_proj.clamp(min=1e-4)
        v_sec = proj[1] / z_proj.clamp(min=1e-4)

        # Bounds check
        H_sec, W_sec = ct['depth'].shape
        in_bounds = (
            valid_ref & valid_z &
            (u_sec >= 0) & (u_sec < W_sec - 1) &
            (v_sec >= 0) & (v_sec < H_sec - 1)
        )

        if in_bounds.sum() < 100:
            logger.warning(
                f"  Cam {cam_id}: only {in_bounds.sum().item()} valid projections, "
                f"keeping old scale={old_scale:.4f}"
            )
            scale_info[cam_id] = {
                'old_scale': old_scale,
                'new_scale': old_scale,
                'ratio_median': float('nan'),
                'ratio_std': float('nan'),
                'n_valid': in_bounds.sum().item(),
            }
            continue

        # Sample secondary camera's DA depth at projected coordinates using grid_sample
        # grid_sample expects input (1, 1, H, W), grid (1, 1, N_valid, 2) in [-1, 1]
        u_valid = u_sec[in_bounds]
        v_valid = v_sec[in_bounds]
        z_metric_valid = z_metric_sec[in_bounds]

        # Normalize to [-1, 1] for grid_sample
        u_norm = 2.0 * u_valid / (W_sec - 1) - 1.0
        v_norm = 2.0 * v_valid / (H_sec - 1) - 1.0
        grid = torch.stack([u_norm, v_norm], dim=-1).reshape(1, 1, -1, 2)  # (1, 1, M, 2)

        da_depth_sec = ct['depth'].unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
        sampled_da = F.grid_sample(
            da_depth_sec, grid, mode='bilinear', padding_mode='border', align_corners=True,
        ).reshape(-1)  # (M,)

        # Compute ratio: scale = z_metric / da_depth (where both > 0)
        valid_both = (z_metric_valid > 0.1) & (sampled_da > 0.01)
        if valid_both.sum() < 100:
            logger.warning(
                f"  Cam {cam_id}: only {valid_both.sum().item()} valid ratio samples, "
                f"keeping old scale={old_scale:.4f}"
            )
            scale_info[cam_id] = {
                'old_scale': old_scale,
                'new_scale': old_scale,
                'ratio_median': float('nan'),
                'ratio_std': float('nan'),
                'n_valid': valid_both.sum().item(),
            }
            continue

        ratios = z_metric_valid[valid_both] / sampled_da[valid_both]

        # Robust median (trim outliers first)
        q1 = ratios.quantile(0.1)
        q9 = ratios.quantile(0.9)
        trimmed = ratios[(ratios >= q1) & (ratios <= q9)]
        if trimmed.numel() < 50:
            trimmed = ratios  # fallback to full set

        corrected_scale = trimmed.median().item()
        ratio_std = trimmed.std().item()
        n_valid = valid_both.sum().item()

        # Update the scale in cam_transforms
        ct['scale'] = corrected_scale

        scale_info[cam_id] = {
            'old_scale': old_scale,
            'new_scale': corrected_scale,
            'ratio_median': corrected_scale,
            'ratio_std': ratio_std,
            'n_valid': n_valid,
        }

        change_pct = (corrected_scale - old_scale) / old_scale * 100
        logger.info(
            f"  Cam {cam_id}: scale {old_scale:.4f} -> {corrected_scale:.4f} "
            f"({change_pct:+.1f}%), std={ratio_std:.4f}, n={n_valid}"
        )

    return scale_info
