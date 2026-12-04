"""Multi-View Stereo depth via Plane-Sweep Stereo.

Estimates metric depth from multi-camera correspondence instead of
monocular estimation. For each candidate depth d, warps all secondary
cameras to the reference viewpoint assuming every pixel is at depth d,
then measures photo-consistency (windowed ZNCC). The depth where all
cameras agree best is the true depth.

Three-level coarse-to-fine:
  1/4 res: 32 planes over full range (200mm–50m), inverse-depth spacing
  1/2 res: 32 planes refined around coarse estimate
  Full res: 16 planes refined further, streaming (running-best) to save memory

Usage:
    from l16processor.depth.plane_sweep import plane_sweep_multiscale

    depth_mm, confidence = plane_sweep_multiscale(
        cam2_rgb, [cam0, cam1, cam3, cam4],
        K_ref, [K0, K1, K3, K4],
        [R0, R1, R3, R4], [t0, t1, t3, t4],
    )
"""

from __future__ import annotations

import logging

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


# ── ZNCC Cost ────────────────────────────────────────────────────────────


def compute_zncc_cost(
    reference: torch.Tensor,  # (1, 1, H, W)
    warped: torch.Tensor,     # (1, 1, H, W)
    window_size: int = 7,
) -> torch.Tensor:
    """Windowed zero-mean normalized cross-correlation.

    Uses F.conv2d with box kernel for efficient windowed statistics.
    Returns (1, 1, H, W) in [-1, 1] where 1 = perfect match.
    Invariant to per-window brightness and contrast differences.
    """
    pad = window_size // 2
    N = window_size * window_size

    # Box kernel for windowed sums
    box = torch.ones(1, 1, window_size, window_size, device=reference.device) / N

    # Windowed means
    ref_mean = F.conv2d(reference, box, padding=pad)
    warp_mean = F.conv2d(warped, box, padding=pad)

    # Zero-mean
    ref_zm = reference - ref_mean
    warp_zm = warped - warp_mean

    # Windowed cross-correlation and auto-correlations
    numer = F.conv2d(ref_zm * warp_zm, box, padding=pad)
    ref_var = F.conv2d(ref_zm * ref_zm, box, padding=pad)
    warp_var = F.conv2d(warp_zm * warp_zm, box, padding=pad)

    denom = (ref_var * warp_var).clamp(min=1e-8).sqrt()
    zncc = numer / denom

    return zncc.clamp(-1.0, 1.0)


# ── Plane-Induced Homography Warp ────────────────────────────────────────


def warp_image_at_depth(
    secondary: torch.Tensor,   # (1, 1, H, W)
    depth_mm: float,           # scalar depth hypothesis in mm
    K_ref_inv: torch.Tensor,   # (3, 3)
    K_sec: torch.Tensor,       # (3, 3)
    R_rel: torch.Tensor,       # (3, 3) P_sec = R_rel @ P_ref + t_rel
    t_rel: torch.Tensor,       # (3,)
    pixel_grid: torch.Tensor,  # (3, H*W)
    H: int,
    W: int,
) -> torch.Tensor:
    """Warp secondary image to reference viewpoint at a single depth plane.

    Plane-induced homography: H = K_sec @ (R_rel + t_rel @ n^T / d) @ K_ref^-1
    where n=[0,0,1] (fronto-parallel plane), d=depth_mm.
    Implemented via explicit 3D unproject + reproject for clarity.

    Returns (1, 1, H, W) warped image. OOB pixels are zero.
    """
    # Back-project reference pixels to 3D at depth d
    # P_3d = d * K_ref_inv @ [u, v, 1]^T
    P_3d = depth_mm * (K_ref_inv @ pixel_grid)  # (3, H*W)

    # Transform to secondary camera frame
    # P_sec = R_rel @ P_3d + t_rel
    P_sec = R_rel @ P_3d + t_rel.unsqueeze(1)  # (3, H*W)

    # Project to secondary image
    proj = K_sec @ P_sec  # (3, H*W)
    z_sec = proj[2:3].clamp(min=1e-4)
    u_proj = proj[0:1] / z_sec
    v_proj = proj[1:2] / z_sec

    # Normalize to [-1, 1] for grid_sample
    u_norm = 2.0 * u_proj / (W - 1) - 1.0
    v_norm = 2.0 * v_proj / (H - 1) - 1.0

    grid = torch.stack([u_norm, v_norm], dim=-1).reshape(1, H, W, 2)
    return F.grid_sample(
        secondary, grid, mode="bilinear", padding_mode="zeros",
        align_corners=True,
    )


# ── Cost Volume ──────────────────────────────────────────────────────────


def build_cost_volume(
    reference: torch.Tensor,    # (1, 1, H, W) grayscale
    secondaries: list[torch.Tensor],  # list of (1, 1, H, W)
    K_ref_inv: torch.Tensor,    # (3, 3)
    K_secs: list[torch.Tensor], # list of (3, 3)
    R_rels: list[torch.Tensor], # list of (3, 3)
    t_rels: list[torch.Tensor], # list of (3,)
    depth_values: torch.Tensor, # (N,) depth hypotheses in mm
    pixel_grid: torch.Tensor,   # (3, H*W)
    window_size: int,
    H: int,
    W: int,
) -> torch.Tensor:
    """Build cost volume: mean ZNCC across cameras at each depth hypothesis.

    Returns (N, H, W) cost volume where higher = better match.
    """
    N_depths = depth_values.shape[0]
    N_cams = len(secondaries)
    device = reference.device

    cost_volume = torch.zeros(N_depths, H, W, device=device)

    for di in range(N_depths):
        d = depth_values[di].item()

        # Accumulate ZNCC across cameras with validity masking
        zncc_sum = torch.zeros(1, 1, H, W, device=device)
        valid_count = torch.zeros(1, 1, H, W, device=device)

        for ci in range(N_cams):
            warped = warp_image_at_depth(
                secondaries[ci], d, K_ref_inv, K_secs[ci],
                R_rels[ci], t_rels[ci], pixel_grid, H, W,
            )

            # Validity: warped pixel is nonzero (not OOB)
            valid = (warped.abs() > 1e-6).float()

            zncc = compute_zncc_cost(reference, warped, window_size)

            # Only count valid pixels
            zncc_sum += zncc * valid
            valid_count += valid

        # Mean ZNCC where at least 1 camera contributed
        mean_zncc = zncc_sum / valid_count.clamp(min=1.0)

        # Boost confidence where multiple cameras agree
        multi_cam_bonus = (valid_count.clamp(max=N_cams) / N_cams).sqrt()
        cost_volume[di] = (mean_zncc * multi_cam_bonus).squeeze(0).squeeze(0)

    return cost_volume


def build_cost_volume_streaming(
    reference: torch.Tensor,
    secondaries: list[torch.Tensor],
    K_ref_inv: torch.Tensor,
    K_secs: list[torch.Tensor],
    R_rels: list[torch.Tensor],
    t_rels: list[torch.Tensor],
    depth_values: torch.Tensor,
    pixel_grid: torch.Tensor,
    window_size: int,
    H: int,
    W: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Streaming cost volume: only keeps running best depth and score.

    Returns (best_depth (H, W), best_score (H, W)) instead of full volume.
    Uses O(H*W) memory instead of O(N*H*W).
    """
    N_depths = depth_values.shape[0]
    N_cams = len(secondaries)
    device = reference.device

    best_score = torch.full((H, W), -1.0, device=device)
    best_depth = torch.zeros(H, W, device=device)

    for di in range(N_depths):
        d = depth_values[di].item()

        zncc_sum = torch.zeros(1, 1, H, W, device=device)
        valid_count = torch.zeros(1, 1, H, W, device=device)

        for ci in range(N_cams):
            warped = warp_image_at_depth(
                secondaries[ci], d, K_ref_inv, K_secs[ci],
                R_rels[ci], t_rels[ci], pixel_grid, H, W,
            )
            valid = (warped.abs() > 1e-6).float()
            zncc = compute_zncc_cost(reference, warped, window_size)
            zncc_sum += zncc * valid
            valid_count += valid

        mean_zncc = zncc_sum / valid_count.clamp(min=1.0)
        multi_cam_bonus = (valid_count.clamp(max=N_cams) / N_cams).sqrt()
        score = (mean_zncc * multi_cam_bonus).squeeze(0).squeeze(0)

        # Update running best
        better = score > best_score
        best_score = torch.where(better, score, best_score)
        best_depth = torch.where(better, d, best_depth)

    return best_depth, best_score


# ── Depth Extraction ─────────────────────────────────────────────────────


def extract_depth_from_cost_volume(
    cost_volume: torch.Tensor,  # (N, H, W)
    depth_values: torch.Tensor, # (N,)
    mode: str = "soft_argmax",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract depth and confidence from cost volume.

    Args:
        mode: "soft_argmax" for softmax-weighted sub-plane interpolation,
              "wta" for winner-take-all with parabolic refinement.

    Returns:
        depth: (H, W) in mm
        confidence: (H, W) peak ZNCC value
    """
    N, H, W = cost_volume.shape
    device = cost_volume.device

    if mode == "soft_argmax":
        # Temperature-scaled softmax over depth dimension
        temperature = 10.0
        weights = F.softmax(cost_volume * temperature, dim=0)  # (N, H, W)
        depth_grid = depth_values.reshape(N, 1, 1).expand(N, H, W)
        depth = (weights * depth_grid).sum(dim=0)  # (H, W)
        confidence = cost_volume.max(dim=0).values  # (H, W)

    elif mode == "wta":
        # Winner-take-all with parabolic refinement
        best_idx = cost_volume.argmax(dim=0)  # (H, W)
        confidence = cost_volume.max(dim=0).values

        # Base depth from argmax
        depth = depth_values[best_idx]  # (H, W)

        # Parabolic sub-plane refinement where possible
        refine_mask = (best_idx > 0) & (best_idx < N - 1)
        if refine_mask.any():
            idx = best_idx[refine_mask]
            flat_coords = torch.arange(H * W, device=device).reshape(H, W)[refine_mask]

            c_prev = cost_volume.reshape(N, -1)[idx - 1, flat_coords]
            c_curr = cost_volume.reshape(N, -1)[idx, flat_coords]
            c_next = cost_volume.reshape(N, -1)[idx + 1, flat_coords]

            denom = c_prev - 2 * c_curr + c_next
            valid_denom = denom.abs() > 1e-6
            offset = torch.zeros_like(denom)
            offset[valid_denom] = -0.5 * (c_next[valid_denom] - c_prev[valid_denom]) / denom[valid_denom]
            offset = offset.clamp(-0.5, 0.5)

            # Interpolate depth
            d_prev = depth_values[idx - 1]
            d_next = depth_values[idx + 1]
            d_step = (d_next - d_prev) / 2.0
            refined = depth_values[idx] + offset * d_step

            depth_flat = depth.reshape(-1)
            depth_flat[flat_coords[valid_denom]] = refined[valid_denom]
            depth = depth_flat.reshape(H, W)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    return depth, confidence


# ── Post-Processing ──────────────────────────────────────────────────────


def postprocess_depth(
    depth: torch.Tensor,       # (H, W)
    confidence: torch.Tensor,  # (H, W)
    min_confidence: float = 0.3,
    median_kernel: int = 5,
) -> torch.Tensor:
    """Post-process MVS depth: mask low confidence, median filter, hole fill.

    Returns (H, W) depth in mm with holes filled.
    """
    device = depth.device

    # Mask low confidence
    valid = confidence > min_confidence
    depth = depth * valid.float()

    # Median filter to remove speckle noise
    # F.conv2d-based median approximation: use repeated box filters
    # (actual median requires sorting; we use a small morphological approach)
    depth_4d = depth.unsqueeze(0).unsqueeze(0)

    # Use max-pool + min-pool as approximate median (removes salt and pepper)
    k = median_kernel
    pad = k // 2
    depth_padded = F.pad(depth_4d, [pad, pad, pad, pad], mode="reflect")

    # Unfold to patches and take median
    patches = depth_padded.unfold(2, k, 1).unfold(3, k, 1)  # (1, 1, H, W, k, k)
    patches = patches.reshape(1, 1, depth.shape[0], depth.shape[1], k * k)
    depth_median = patches.median(dim=-1).values.squeeze(0).squeeze(0)

    # Only apply median where we have valid depth
    depth = torch.where(valid, depth_median, depth)

    # Hole fill: iterative dilation from valid pixels
    filled = depth.clone()
    fill_mask = valid.clone()

    for _ in range(20):  # up to 20 iterations of 3x3 dilation
        if fill_mask.all():
            break

        # Dilate: average of valid neighbors
        filled_4d = filled.unsqueeze(0).unsqueeze(0)
        mask_4d = fill_mask.float().unsqueeze(0).unsqueeze(0)

        box = torch.ones(1, 1, 3, 3, device=device) / 9.0
        neighbor_sum = F.conv2d(F.pad(filled_4d, [1, 1, 1, 1], mode="constant"), box)
        neighbor_count = F.conv2d(F.pad(mask_4d, [1, 1, 1, 1], mode="constant"), box)

        neighbor_avg = neighbor_sum / neighbor_count.clamp(min=1e-6)
        neighbor_avg = neighbor_avg.squeeze(0).squeeze(0)

        # Fill holes that have at least 3 valid neighbors
        can_fill = (~fill_mask) & (neighbor_count.squeeze(0).squeeze(0) > 3.0 / 9.0)
        filled = torch.where(can_fill, neighbor_avg, filled)
        fill_mask = fill_mask | can_fill

    return filled


# ── Multiscale Entry Point ───────────────────────────────────────────────


def _make_depth_hypotheses(
    near_mm: float, far_mm: float, n_planes: int, device: str,
) -> torch.Tensor:
    """Generate depth hypotheses uniformly spaced in inverse depth (disparity).

    Gives fine resolution near the camera, coarse far away.
    """
    inv_near = 1.0 / near_mm
    inv_far = 1.0 / far_mm
    inv_depths = torch.linspace(inv_near, inv_far, n_planes, device=device)
    return 1.0 / inv_depths


def _to_grayscale(image: torch.Tensor) -> torch.Tensor:
    """Convert (1, C, H, W) to (1, 1, H, W) grayscale.

    Handles both RGB (C=3) and monochrome (C=1) inputs.
    """
    if image.shape[1] == 1:
        return image
    # BT.601 luminance weights
    weights = torch.tensor([0.299, 0.587, 0.114], device=image.device).reshape(1, 3, 1, 1)
    return (image * weights).sum(dim=1, keepdim=True)


def _scale_intrinsics(K: torch.Tensor, sx: float, sy: float) -> torch.Tensor:
    """Scale intrinsic matrix for a different resolution."""
    K_scaled = K.clone()
    K_scaled[0] *= sx
    K_scaled[1] *= sy
    return K_scaled


def plane_sweep_multiscale(
    reference_rgb: torch.Tensor,              # (1, C, H, W) reference image
    secondaries_rgb: list[torch.Tensor],      # list of (1, C, H, W)
    K_ref: torch.Tensor,                      # (3, 3) reference intrinsics
    K_secs: list[torch.Tensor],               # list of (3, 3) secondary intrinsics
    R_rels: list[torch.Tensor],               # list of (3, 3) P_sec = R @ P_ref + t
    t_rels: list[torch.Tensor],               # list of (3,)
    near_mm: float = 200.0,
    far_mm: float = 50000.0,
    window_size: int = 7,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Multi-view stereo depth via coarse-to-fine plane sweep.

    Converts all images to grayscale, then runs three pyramid levels:
      Level 1 (1/4 res): 32 planes over full range, soft_argmax extraction
      Level 2 (1/2 res): 32 planes refined ±3 planes around coarse
      Level 3 (full res): 16 planes refined ±2 planes, streaming mode

    Args:
        reference_rgb: Reference camera image (cam2)
        secondaries_rgb: List of secondary camera images
        K_ref: Reference intrinsics (full resolution)
        K_secs: Secondary intrinsics (full resolution)
        R_rels: Relative rotations (ref→sec)
        t_rels: Relative translations (ref→sec)
        near_mm: Near depth limit in mm (default 200mm = 0.2m)
        far_mm: Far depth limit in mm (default 50000mm = 50m)
        window_size: ZNCC window size (default 7)
        device: Compute device

    Returns:
        depth_mm: (H, W) metric depth in mm at full resolution
        confidence: (H, W) confidence map [0, 1]
    """
    _, _, H, W = reference_rgb.shape
    N_cams = len(secondaries_rgb)

    logger.info(
        f"Plane-sweep MVS: {W}x{H}, {N_cams} secondary cameras, "
        f"range [{near_mm:.0f}, {far_mm:.0f}] mm"
    )

    # Convert all to grayscale
    ref_gray = _to_grayscale(reference_rgb)
    sec_grays = [_to_grayscale(s) for s in secondaries_rgb]

    # ── Level 1: 1/4 resolution, 32 planes, full range ──────────────
    scale1 = 4
    H1, W1 = H // scale1, W // scale1
    sx1, sy1 = W1 / W, H1 / H
    n_planes1 = 32

    logger.info(f"Level 1: {W1}x{H1}, {n_planes1} planes, full range")

    ref1 = F.interpolate(ref_gray, size=(H1, W1), mode="bilinear", align_corners=False)
    sec1 = [F.interpolate(s, size=(H1, W1), mode="bilinear", align_corners=False) for s in sec_grays]

    K_ref1 = _scale_intrinsics(K_ref, sx1, sy1)
    K_ref_inv1 = torch.linalg.inv(K_ref1)
    K_secs1 = [_scale_intrinsics(K, sx1, sy1) for K in K_secs]

    # Pixel grid for level 1
    u1 = torch.arange(W1, device=device, dtype=torch.float32)
    v1 = torch.arange(H1, device=device, dtype=torch.float32)
    vv1, uu1 = torch.meshgrid(v1, u1, indexing="ij")
    ones1 = torch.ones_like(uu1)
    pixel_grid1 = torch.stack([uu1, vv1, ones1], dim=0).reshape(3, -1)

    depth_hyps1 = _make_depth_hypotheses(near_mm, far_mm, n_planes1, device)

    cost_vol1 = build_cost_volume(
        ref1, sec1, K_ref_inv1, K_secs1, R_rels, t_rels,
        depth_hyps1, pixel_grid1, window_size, H1, W1,
    )
    depth1, conf1 = extract_depth_from_cost_volume(cost_vol1, depth_hyps1, mode="soft_argmax")

    logger.info(
        f"  Level 1 depth: [{depth1[conf1 > 0.1].min():.0f}, "
        f"{depth1[conf1 > 0.1].max():.0f}] mm, "
        f"mean confidence: {conf1.mean():.3f}"
    )
    del cost_vol1
    torch.cuda.empty_cache()

    # ── Level 2: 1/2 resolution, 32 planes, refined range ───────────
    scale2 = 2
    H2, W2 = H // scale2, W // scale2
    sx2, sy2 = W2 / W, H2 / H
    n_planes2 = 32
    refine_range2 = 3  # ±3 planes worth of range around coarse

    logger.info(f"Level 2: {W2}x{H2}, {n_planes2} planes, refined range")

    # Upsample coarse depth to level 2
    depth1_up = F.interpolate(
        depth1.unsqueeze(0).unsqueeze(0), size=(H2, W2),
        mode="bilinear", align_corners=False,
    ).squeeze(0).squeeze(0)

    # Compute refined depth range per-pixel (use global stats for simplicity)
    valid_depth1 = depth1[conf1 > 0.2]
    if valid_depth1.numel() > 0:
        # Use inverse-depth spacing: find the coarse plane spacing
        inv_step = (1.0 / near_mm - 1.0 / far_mm) / n_planes1
        # Refine range: ±refine_range2 steps in inverse depth
        center_inv = 1.0 / depth1_up.clamp(min=near_mm)
        near2_inv = (center_inv + refine_range2 * inv_step).clamp(min=1e-8)
        far2_inv = (center_inv - refine_range2 * inv_step).clamp(min=1e-8)
        near2_global = (1.0 / near2_inv).clamp(min=near_mm).quantile(0.02).item()
        far2_global = (1.0 / far2_inv).clamp(max=far_mm).quantile(0.98).item()
    else:
        near2_global = near_mm
        far2_global = far_mm

    ref2 = F.interpolate(ref_gray, size=(H2, W2), mode="bilinear", align_corners=False)
    sec2 = [F.interpolate(s, size=(H2, W2), mode="bilinear", align_corners=False) for s in sec_grays]

    K_ref2 = _scale_intrinsics(K_ref, sx2, sy2)
    K_ref_inv2 = torch.linalg.inv(K_ref2)
    K_secs2 = [_scale_intrinsics(K, sx2, sy2) for K in K_secs]

    u2 = torch.arange(W2, device=device, dtype=torch.float32)
    v2 = torch.arange(H2, device=device, dtype=torch.float32)
    vv2, uu2 = torch.meshgrid(v2, u2, indexing="ij")
    ones2 = torch.ones_like(uu2)
    pixel_grid2 = torch.stack([uu2, vv2, ones2], dim=0).reshape(3, -1)

    depth_hyps2 = _make_depth_hypotheses(near2_global, far2_global, n_planes2, device)

    cost_vol2 = build_cost_volume(
        ref2, sec2, K_ref_inv2, K_secs2, R_rels, t_rels,
        depth_hyps2, pixel_grid2, window_size, H2, W2,
    )
    depth2, conf2 = extract_depth_from_cost_volume(cost_vol2, depth_hyps2, mode="soft_argmax")

    logger.info(
        f"  Level 2 depth: [{depth2[conf2 > 0.1].min():.0f}, "
        f"{depth2[conf2 > 0.1].max():.0f}] mm, "
        f"mean confidence: {conf2.mean():.3f}"
    )
    del cost_vol2
    torch.cuda.empty_cache()

    # ── Level 3: Full resolution, 16 planes, streaming ──────────────
    n_planes3 = 16
    refine_range3 = 2

    logger.info(f"Level 3: {W}x{H}, {n_planes3} planes, streaming mode")

    # Upsample medium depth to full res
    depth2_up = F.interpolate(
        depth2.unsqueeze(0).unsqueeze(0), size=(H, W),
        mode="bilinear", align_corners=False,
    ).squeeze(0).squeeze(0)

    # Refined range from level 2
    valid_depth2 = depth2[conf2 > 0.2]
    if valid_depth2.numel() > 0:
        inv_step2 = (1.0 / near2_global - 1.0 / far2_global) / n_planes2
        center_inv = 1.0 / depth2_up.clamp(min=near_mm)
        near3_inv = (center_inv + refine_range3 * inv_step2).clamp(min=1e-8)
        far3_inv = (center_inv - refine_range3 * inv_step2).clamp(min=1e-8)
        near3_global = (1.0 / near3_inv).clamp(min=near_mm).quantile(0.02).item()
        far3_global = (1.0 / far3_inv).clamp(max=far_mm).quantile(0.98).item()
    else:
        near3_global = near2_global
        far3_global = far2_global

    K_ref_inv = torch.linalg.inv(K_ref)

    u_full = torch.arange(W, device=device, dtype=torch.float32)
    v_full = torch.arange(H, device=device, dtype=torch.float32)
    vv_full, uu_full = torch.meshgrid(v_full, u_full, indexing="ij")
    ones_full = torch.ones_like(uu_full)
    pixel_grid_full = torch.stack([uu_full, vv_full, ones_full], dim=0).reshape(3, -1)

    depth_hyps3 = _make_depth_hypotheses(near3_global, far3_global, n_planes3, device)

    # Streaming: only keep running best to save memory at full res
    depth3, conf3 = build_cost_volume_streaming(
        ref_gray, sec_grays, K_ref_inv, K_secs, R_rels, t_rels,
        depth_hyps3, pixel_grid_full, window_size, H, W,
    )

    logger.info(
        f"  Level 3 depth: [{depth3[conf3 > 0.1].min():.0f}, "
        f"{depth3[conf3 > 0.1].max():.0f}] mm, "
        f"mean confidence: {conf3.mean():.3f}"
    )

    # ── Post-process ─────────────────────────────────────────────────
    depth_final = postprocess_depth(depth3, conf3, min_confidence=0.3, median_kernel=5)

    # Clamp to valid range
    depth_final = depth_final.clamp(near_mm, far_mm)

    logger.info(
        f"Final MVS depth: [{depth_final[depth_final > 0].min():.0f}, "
        f"{depth_final[depth_final > 0].max():.0f}] mm"
    )

    return depth_final, conf3
