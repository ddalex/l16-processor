"""Parallax-based stereo depth estimation from L16 camera modules.

Computes metric depth maps from parallax between camera pairs using the
L16's factory calibration. Two-stage approach:

1. Block-matching initialization: NCC-based displacement map at 1/4 res
2. Differentiable per-pixel depth optimization via gradient descent

Geometry primitives (build_pixel_grid, differentiable_depth_warp,
photometric_loss, compute_validity_mask) are included here for
self-containment — same algorithms as calibrate_geometry.py.
"""

from __future__ import annotations

import logging
from typing import NamedTuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


# ── Geometry Primitives ───────────────────────────────────────────────
# Same as calibrate_geometry.py — duplicated here so the module is
# importable without sys.path hacks on the scripts directory.


def build_pixel_grid(h: int, w: int, device: str = "cuda") -> torch.Tensor:
    """Build homogeneous pixel coordinate grid.

    Returns:
        (3, H*W) tensor: [[u0, u1, ...], [v0, v1, ...], [1, 1, ...]]
    """
    u = torch.arange(w, device=device, dtype=torch.float32)
    v = torch.arange(h, device=device, dtype=torch.float32)
    vv, uu = torch.meshgrid(v, u, indexing="ij")
    ones = torch.ones_like(uu)
    return torch.stack([uu, vv, ones], dim=0).reshape(3, -1)


def differentiable_depth_warp(
    secondary: torch.Tensor,   # (1, C, H, W)
    depth: torch.Tensor,       # (H, W)
    depth_scale: torch.Tensor, # scalar
    K_ref_inv: torch.Tensor,   # (3, 3)
    K_sec: torch.Tensor,       # (3, 3)
    R_rel: torch.Tensor,       # (3, 3)
    t_rel: torch.Tensor,       # (3,)
    pixel_grid: torch.Tensor,  # (3, H*W)
) -> torch.Tensor:
    """Differentiable per-pixel warp via depth + geometry.

    For each reference pixel (u, v):
        1. P_3d = Z(u,v) * K_ref^{-1} @ [u, v, 1]^T
        2. P_sec = R_rel @ P_3d + t_rel
        3. (u', v') = K_sec @ P_sec / P_sec_z
        4. warped[u,v] = grid_sample(secondary, u', v')
    """
    _, _, h, w = secondary.shape
    Z = (depth_scale * depth).reshape(1, -1)

    P_3d = Z * (K_ref_inv @ pixel_grid)
    P_sec = R_rel @ P_3d + t_rel.unsqueeze(1)

    proj = K_sec @ P_sec
    z_sec = proj[2:3].clamp(min=1e-4)
    u_proj = proj[0:1] / z_sec
    v_proj = proj[1:2] / z_sec

    u_norm = 2.0 * u_proj / (w - 1) - 1.0
    v_norm = 2.0 * v_proj / (h - 1) - 1.0

    grid = torch.stack([u_norm, v_norm], dim=-1).reshape(1, h, w, 2)
    return F.grid_sample(
        secondary, grid, mode="bilinear", padding_mode="zeros",
        align_corners=True,
    )


def compute_validity_mask(
    reference: torch.Tensor,
    warped: torch.Tensor,
    threshold_low: float = 0.02,
    threshold_high: float = 0.98,
) -> torch.Tensor:
    """Mask excluding black borders, saturated pixels, and OOB warps."""
    ref_gray = reference.mean(dim=1, keepdim=True)
    warp_gray = warped.mean(dim=1, keepdim=True)
    ref_valid = (ref_gray > threshold_low) & (ref_gray < threshold_high)
    warp_valid = warp_gray > threshold_low
    return (ref_valid & warp_valid).float()


def photometric_loss(
    warped: torch.Tensor, reference: torch.Tensor, mask: torch.Tensor,
) -> torch.Tensor:
    """Combined NCC + gradient loss, invariant to brightness differences."""
    w_gray = warped.mean(dim=1, keepdim=True)
    r_gray = reference.mean(dim=1, keepdim=True)

    w_m = w_gray * mask
    r_m = r_gray * mask
    n = mask.sum() + 1e-6
    w_mean = w_m.sum() / n
    r_mean = r_m.sum() / n
    w_centered = w_m - w_mean * mask
    r_centered = r_m - r_mean * mask
    ncc_num = (w_centered * r_centered * mask).sum()
    ncc_den = (
        w_centered.pow(2).mul(mask).sum().sqrt()
        * r_centered.pow(2).mul(mask).sum().sqrt()
        + 1e-6
    )
    loss_ncc = 1.0 - ncc_num / ncc_den

    dx_w = w_gray[:, :, :, 1:] - w_gray[:, :, :, :-1]
    dx_r = r_gray[:, :, :, 1:] - r_gray[:, :, :, :-1]
    dy_w = w_gray[:, :, 1:, :] - w_gray[:, :, :-1, :]
    dy_r = r_gray[:, :, 1:, :] - r_gray[:, :, :-1, :]
    mask_dx = mask[:, :, :, 1:] * mask[:, :, :, :-1]
    mask_dy = mask[:, :, 1:, :] * mask[:, :, :-1, :]
    loss_grad = (
        ((dx_w - dx_r).abs() * mask_dx).sum() / (mask_dx.sum() + 1e-6)
        + ((dy_w - dy_r).abs() * mask_dy).sum() / (mask_dy.sum() + 1e-6)
    )

    return loss_ncc * 0.5 + loss_grad * 0.5


# ── Block Matching ────────────────────────────────────────────────────


class DisplacementResult(NamedTuple):
    """Result of block matching displacement estimation."""

    dx: np.ndarray  # (H, W) horizontal displacement in pixels
    dy: np.ndarray  # (H, W) vertical displacement in pixels
    confidence: np.ndarray  # (H, W) NCC peak value [0, 1]


def block_match_displacement(
    reference: np.ndarray,
    secondary: np.ndarray,
    cell_size: int = 32,
    search_range: int = 64,
    epipolar_band: int = 8,
    baseline_direction: np.ndarray | None = None,
    min_confidence: float = 0.3,
    subpixel: bool = True,
) -> DisplacementResult:
    """Compute displacement map via NCC block matching at 1/4 resolution.

    For each cell_size x cell_size block in the reference image, searches
    a ±search_range window (constrained to epipolar band) in the secondary
    for the NCC peak.

    Args:
        reference: Grayscale image (H, W), float32 [0, 1]
        secondary: Grayscale image (H, W), float32 [0, 1]
        cell_size: Block size in pixels (at working resolution)
        search_range: Search radius along baseline in pixels
        epipolar_band: Search radius perpendicular to baseline in pixels
        baseline_direction: Unit vector (2,) [dx, dy] of baseline in image.
            If None, does full 2D search (no epipolar constraint).
        min_confidence: Minimum NCC to accept a match
        subpixel: Enable parabolic sub-pixel refinement

    Returns:
        DisplacementResult with full-resolution (dx, dy, confidence) maps.
    """
    h, w = reference.shape[:2]

    # Work at 1/4 resolution for speed
    scale = 4
    h4, w4 = h // scale, w // scale
    ref_small = cv2.resize(reference, (w4, h4), interpolation=cv2.INTER_AREA)
    sec_small = cv2.resize(secondary, (w4, h4), interpolation=cv2.INTER_AREA)

    # Cell grid dimensions
    n_rows = h4 // cell_size
    n_cols = w4 // cell_size

    dx_grid = np.zeros((n_rows, n_cols), dtype=np.float32)
    dy_grid = np.zeros((n_rows, n_cols), dtype=np.float32)
    conf_grid = np.zeros((n_rows, n_cols), dtype=np.float32)

    half = cell_size // 2

    # Compute search window shape from baseline direction
    if baseline_direction is not None:
        bx, by = float(baseline_direction[0]), float(baseline_direction[1])
        # Search range along baseline, narrow band perpendicular
        sx_range = int(abs(bx) * search_range + abs(by) * epipolar_band) + half
        sy_range = int(abs(by) * search_range + abs(bx) * epipolar_band) + half
    else:
        sx_range = search_range + half
        sy_range = search_range + half

    n_matched = 0
    n_rejected = 0

    for row in range(n_rows):
        cy = row * cell_size + half
        for col in range(n_cols):
            cx = col * cell_size + half

            # Extract reference patch
            ry0 = cy - half
            ry1 = cy + half
            rx0 = cx - half
            rx1 = cx + half
            ref_patch = ref_small[ry0:ry1, rx0:rx1]

            # Skip featureless patches
            if ref_patch.std() < 1e-4:
                continue

            # Search window bounds (clamped to image)
            sy0 = max(0, cy - sy_range)
            sy1 = min(h4, cy + sy_range)
            sx0 = max(0, cx - sx_range)
            sx1 = min(w4, cx + sx_range)

            search_region = sec_small[sy0:sy1, sx0:sx1]

            # Need search region larger than template
            if (search_region.shape[0] < ref_patch.shape[0] or
                    search_region.shape[1] < ref_patch.shape[1]):
                continue

            # Template matching with true NCC (mean-subtracted)
            result = cv2.matchTemplate(
                search_region, ref_patch, cv2.TM_CCOEFF_NORMED
            )
            _, max_val, _, max_loc = cv2.minMaxLoc(result)

            # Reject low-confidence matches
            if max_val < min_confidence:
                n_rejected += 1
                continue

            # Convert to displacement relative to reference position
            match_x = sx0 + max_loc[0] + half
            match_y = sy0 + max_loc[1] + half

            raw_dx = float(match_x - cx)
            raw_dy = float(match_y - cy)

            # Sub-pixel refinement via parabolic fitting
            if subpixel and result.shape[0] > 2 and result.shape[1] > 2:
                py, px = max_loc[1], max_loc[0]
                if 0 < py < result.shape[0] - 1 and 0 < px < result.shape[1] - 1:
                    vc = result[py, px]
                    # Parabolic fit in x
                    vl = result[py, px - 1]
                    vr = result[py, px + 1]
                    denom_x = vl - 2 * vc + vr
                    if abs(denom_x) > 1e-6:
                        raw_dx += -0.5 * (vr - vl) / denom_x

                    # Parabolic fit in y
                    vt = result[py - 1, px]
                    vb = result[py + 1, px]
                    denom_y = vt - 2 * vc + vb
                    if abs(denom_y) > 1e-6:
                        raw_dy += -0.5 * (vb - vt) / denom_y

            dx_grid[row, col] = raw_dx
            dy_grid[row, col] = raw_dy
            conf_grid[row, col] = max_val
            n_matched += 1

    logger.info(
        f"Block matching: {n_matched} matched, {n_rejected} rejected "
        f"(min_conf={min_confidence})"
    )

    # Median filter the grids to remove outlier matches
    if n_matched > 10:
        from scipy.ndimage import median_filter
        valid = conf_grid > 0
        # Replace zeros with neighborhood median before filtering
        if valid.sum() > 0:
            dx_median = float(np.median(dx_grid[valid]))
            dy_median = float(np.median(dy_grid[valid]))
            dx_grid[~valid] = dx_median
            dy_grid[~valid] = dy_median
        dx_grid = median_filter(dx_grid, size=3)
        dy_grid = median_filter(dy_grid, size=3)

    # Upscale to full resolution via bicubic interpolation
    # Scale displacements back to full-res pixel units
    dx_full = cv2.resize(dx_grid, (w, h), interpolation=cv2.INTER_CUBIC) * scale
    dy_full = cv2.resize(dy_grid, (w, h), interpolation=cv2.INTER_CUBIC) * scale
    conf_full = cv2.resize(conf_grid, (w, h), interpolation=cv2.INTER_CUBIC)

    return DisplacementResult(dx=dx_full, dy=dy_full, confidence=conf_full)


def displacement_to_depth(
    dx: np.ndarray,
    dy: np.ndarray,
    baseline_mm: float,
    focal_px: float,
    baseline_direction: np.ndarray | None = None,
) -> np.ndarray:
    """Convert displacement map to depth via stereo triangulation.

    depth = (baseline_mm * focal_px) / |displacement_along_baseline|

    Args:
        dx: Horizontal displacement (H, W)
        dy: Vertical displacement (H, W)
        baseline_mm: Distance between cameras in mm
        focal_px: Focal length in pixels
        baseline_direction: Unit vector (2,) of baseline in image plane.
            If None, uses the full displacement magnitude.

    Returns:
        Depth map (H, W) in mm. Clipped to [100, 100000] mm.
    """
    if baseline_direction is not None:
        # Project displacement onto baseline direction
        bx, by = baseline_direction[0], baseline_direction[1]
        disp = np.abs(dx * bx + dy * by)
    else:
        disp = np.sqrt(dx ** 2 + dy ** 2)

    # Avoid division by zero
    disp = np.maximum(disp, 0.5)

    depth = (baseline_mm * focal_px) / disp

    # Clamp to reasonable range
    depth = np.clip(depth, 100.0, 100000.0)

    return depth.astype(np.float32)


# ── Differentiable Depth Optimization ─────────────────────────────────


def optimize_depth_coarse_to_fine(
    reference: torch.Tensor,
    secondary: torch.Tensor,
    initial_depth: torch.Tensor,
    K_ref: torch.Tensor,
    K_sec: torch.Tensor,
    R_rel: torch.Tensor,
    t_rel: torch.Tensor,
    levels: list[dict] | None = None,
    tv_weight: float = 0.5,
    device: str = "cuda",
) -> torch.Tensor:
    """Coarse-to-fine differentiable depth optimization.

    Optimizes a global log-scale plus per-pixel log-depth residuals to
    minimize photometric error. Heavy TV regularization keeps the depth
    smooth (no texture bleed-through).

    Phase 1 (coarse levels): optimize global scale only — find the right
    absolute depth. Phase 2 (fine levels): optimize per-pixel depth with
    strong TV smoothness.

    Args:
        reference: (1, C, H, W) reference image tensor
        secondary: (1, C, H, W) secondary image tensor
        initial_depth: (H, W) initial depth map from block matching (mm)
        K_ref: (3, 3) reference intrinsic matrix
        K_sec: (3, 3) secondary intrinsic matrix
        R_rel: (3, 3) relative rotation (ref→sec)
        t_rel: (3,) relative translation (ref→sec)
        levels: List of dicts with keys: scale (1/N), n_iters, lr.
            Defaults to 4-level pyramid.
        tv_weight: Total variation weight on log-depth (default 0.5)
        device: CUDA device

    Returns:
        Optimized depth map (H, W) in mm on device.
    """
    if levels is None:
        levels = [
            {"scale": 8, "n_iters": 300, "lr": 0.1},
            {"scale": 4, "n_iters": 200, "lr": 0.05},
            {"scale": 2, "n_iters": 100, "lr": 0.02},
            {"scale": 1, "n_iters": 50, "lr": 0.01},
        ]

    _, _, H, W = reference.shape

    # Start with initial depth
    current_log_depth = torch.log(initial_depth.clamp(min=10.0))

    # ── Phase 1: Global scale search ─────────────────────────────
    # The block matching depth may be off by a large factor.
    # Search for the best global scale first using coarsest level.
    logger.info("Phase 1: Global scale search...")
    coarse_scale = levels[0]["scale"]
    h_c, w_c = H // coarse_scale, W // coarse_scale

    ref_c = F.interpolate(
        reference, size=(h_c, w_c), mode="bilinear", align_corners=False,
    )
    sec_c = F.interpolate(
        secondary, size=(h_c, w_c), mode="bilinear", align_corners=False,
    )
    log_depth_c = F.interpolate(
        current_log_depth.unsqueeze(0).unsqueeze(0),
        size=(h_c, w_c), mode="bilinear", align_corners=False,
    ).squeeze(0).squeeze(0)

    sx = w_c / W
    sy = h_c / H
    K_ref_c = K_ref.clone()
    K_ref_c[0] *= sx
    K_ref_c[1] *= sy
    K_sec_c = K_sec.clone()
    K_sec_c[0] *= sx
    K_sec_c[1] *= sy
    K_ref_inv_c = torch.linalg.inv(K_ref_c)
    pixel_grid_c = build_pixel_grid(h_c, w_c, device)

    # Optimize just a single scalar log_scale
    log_scale = torch.nn.Parameter(torch.tensor(0.0, device=device))
    opt_scale = torch.optim.Adam([log_scale], lr=0.3)

    best_scale_loss = float("inf")
    best_log_scale = 0.0

    for step in range(150):
        opt_scale.zero_grad()
        scale_val = torch.exp(log_scale)
        depth_c = torch.exp(log_depth_c) * scale_val

        warped = differentiable_depth_warp(
            sec_c, depth_c, torch.tensor(1.0, device=device),
            K_ref_inv_c, K_sec_c, R_rel, t_rel, pixel_grid_c,
        )
        mask = compute_validity_mask(ref_c, warped)
        loss = photometric_loss(warped, ref_c, mask)
        loss.backward()
        opt_scale.step()

        if loss.item() < best_scale_loss:
            best_scale_loss = loss.item()
            best_log_scale = log_scale.item()

        if step % 50 == 0 or step == 149:
            logger.info(
                f"  Scale step {step:3d}: loss={loss.item():.6f} "
                f"scale={torch.exp(log_scale).item():.3f}"
            )

    best_scale = float(np.exp(best_log_scale))
    logger.info(f"  Best scale: {best_scale:.3f} (loss={best_scale_loss:.6f})")

    # Apply scale to initial depth
    current_log_depth = current_log_depth + best_log_scale

    del log_scale, opt_scale
    torch.cuda.empty_cache()

    # ── Phase 2: Per-pixel depth with strong TV ──────────────────
    logger.info("Phase 2: Per-pixel depth optimization...")

    for level_idx, level in enumerate(levels):
        scale = level["scale"]
        n_iters = level["n_iters"]
        lr = level["lr"]

        h_level = H // scale
        w_level = W // scale

        logger.info(
            f"Level {level_idx}: {w_level}x{h_level} "
            f"({n_iters} iters, lr={lr})"
        )

        # Resize images to this level
        ref_level = F.interpolate(
            reference, size=(h_level, w_level),
            mode="bilinear", align_corners=False,
        )
        sec_level = F.interpolate(
            secondary, size=(h_level, w_level),
            mode="bilinear", align_corners=False,
        )

        # Resize depth to this level
        log_depth_level = F.interpolate(
            current_log_depth.unsqueeze(0).unsqueeze(0),
            size=(h_level, w_level),
            mode="bilinear", align_corners=False,
        ).squeeze(0).squeeze(0)

        # Scale K matrices for this level
        sx_l = w_level / W
        sy_l = h_level / H
        K_ref_level = K_ref.clone()
        K_ref_level[0] *= sx_l
        K_ref_level[1] *= sy_l
        K_sec_level = K_sec.clone()
        K_sec_level[0] *= sx_l
        K_sec_level[1] *= sy_l

        K_ref_inv_level = torch.linalg.inv(K_ref_level)
        pixel_grid_level = build_pixel_grid(h_level, w_level, device)

        # Learnable log-depth
        log_depth_param = torch.nn.Parameter(log_depth_level.clone())
        optimizer = torch.optim.Adam([log_depth_param], lr=lr)

        best_loss = float("inf")
        best_log_depth = log_depth_param.data.clone()

        # Adaptive TV: stronger at coarse levels, lighter at fine
        level_tv_weight = tv_weight * (scale ** 0.5)

        for step in range(n_iters):
            optimizer.zero_grad()

            depth_level = torch.exp(log_depth_param)
            depth_scale_one = torch.tensor(1.0, device=device)

            warped = differentiable_depth_warp(
                sec_level, depth_level, depth_scale_one,
                K_ref_inv_level, K_sec_level, R_rel, t_rel,
                pixel_grid_level,
            )

            mask = compute_validity_mask(ref_level, warped)
            loss_photo = photometric_loss(warped, ref_level, mask)

            # Total Variation on log-depth (smoothness)
            log_d = log_depth_param
            tv_x = (log_d[:, 1:] - log_d[:, :-1]).abs().mean()
            tv_y = (log_d[1:, :] - log_d[:-1, :]).abs().mean()
            loss_tv = level_tv_weight * (tv_x + tv_y)

            loss = loss_photo + loss_tv
            loss.backward()
            optimizer.step()

            loss_val = loss_photo.item()
            if loss_val < best_loss:
                best_loss = loss_val
                best_log_depth = log_depth_param.data.clone()

            if step % 50 == 0 or step == n_iters - 1:
                coverage = mask.mean().item()
                logger.info(
                    f"  Step {step:4d}: photo={loss_val:.6f} "
                    f"tv={loss_tv.item():.6f} "
                    f"coverage={coverage*100:.0f}%"
                )

        # Upscale best depth to next level (or full res)
        current_log_depth = F.interpolate(
            best_log_depth.unsqueeze(0).unsqueeze(0),
            size=(H, W),
            mode="bilinear", align_corners=False,
        ).squeeze(0).squeeze(0)

        del log_depth_param, optimizer
        torch.cuda.empty_cache()

    return torch.exp(current_log_depth)
