"""Lumen-faithful SparseLNR + WarpField fusion.

Reimplements the decompiled Lumen camera fusion algorithm:
- Harris corner detection with tile grid + 2x2 NMS
- Coarse-to-fine NCC pyramid matching with ratio test
- Fundamental matrix RANSAC filtering
- DLT homography + Catmull-Rom displacement grid warp field
- Soft-clip LUT blending

All constants match the reverse-engineered values from cp.dll.
Reference: reverse/SPARSE_LNR_WARPFIELD.md, reverse/DECOMPILED_ALGORITHMS.md
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from l16processor.core.logging import get_logger

logger = get_logger(__name__)


# ── Configuration ─────────────────────────────────────────────────────────


@dataclass
class LumenConfig:
    """Lumen algorithm parameters — all from reverse-engineered cp.dll."""

    # Harris corner detection (Section 3.1)
    harris_k: float = 0.05
    harris_block_size: int = 3
    harris_quality_level: float = 0.005
    harris_min_distance: int = 4
    max_features: int = 5000

    # Feature grid (Section 3.1-3.2)
    tile_grid_size: int = 16          # 16x16 tile grid
    nms_block_size: int = 2           # 2x2 NMS over tile grid
    nms_keep_per_block: int = 32      # keep top N per 2x2 block

    # Pyramid NCC matching (Section 1.1)
    min_features: int = 20
    initial_search_radius: int = 8    # px at finest level
    search_radius_growth: float = 1.5
    ncc_patch_radius: int = 6         # 12x12 patch → radius 6
    ratio_test_primary: float = 0.8
    ratio_test_secondary: float = 0.95
    max_match_distance: float = 10.0
    texture_stdev_min: float = 4.0    # 12x12 patch minimum stdev

    # F-matrix RANSAC (Section 2)
    ransac_iterations: int = 500
    epipolar_threshold: float = 2.0   # px
    min_ransac_points: int = 8        # 8-point algorithm

    # DLT homography (Section 5.1a)
    min_homography_points: int = 5

    # Displacement grid (Section 5.1b)
    grid_cell_size: int = 32          # px spacing
    displacement_median_threshold: float = 1.0  # px — build grid if residual > this

    # Blending (Section 2 of DECOMPILED_ALGORITHMS.md)
    blending_weight: int = 30         # < 128

    # Pyramid
    num_pyramid_levels: int = 8       # for ~4160px images (Lumen uses 8)
    max_search_radius: int = 24       # cap search at any level for GPU efficiency

    # Device
    device: str = "cuda"


# ── Data Structures ───────────────────────────────────────────────────────


@dataclass
class FeaturePoint:
    """Harris corner feature (matches Lumen's 36-byte struct, Section 1.2)."""

    x: float          # integer pixel coordinate
    y: float
    sub_x: float      # subpixel-refined
    sub_y: float
    score: float       # Harris response
    disabled: bool = False


@dataclass
class MatchedPoint:
    """Feature correspondence (matches Lumen's 44-byte struct, Section 1.3)."""

    ref_x: float       # reference subpixel position
    ref_y: float
    src_x: float       # source subpixel position
    src_y: float
    match_cost: float   # NCC score (higher = better)
    cost_ratio: float   # ratio test: best/second_best
    quality: int = 4    # 0=bad texture, 3=no depth, 4=unidirectional, 5=bidirectional
    pyramid_level: int = 0


@dataclass
class WarpField:
    """Dense warp field from sparse matches (matches Lumen's 96-byte struct, Section 5.1).

    type: 1=depth-validated, 2=non-depth
    mode: 0=identity, 1=refined homography computed
    """

    warp_type: int = 2
    mode: int = 0          # 0=identity, 1=refined
    homography: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=np.float32))
    disp_grid_x: np.ndarray | None = None  # (grid_h, grid_w) displacement
    disp_grid_y: np.ndarray | None = None
    grid_cell_size: int = 32
    image_shape: tuple[int, int] = (0, 0)  # (H, W)
    dense_grid: torch.Tensor | None = None  # (1, H, W, 2) pre-composed grid

    def evaluate_grid(self, H: int, W: int, device: str = "cuda") -> torch.Tensor:
        """Build dense (1, H, W, 2) sampling grid for F.grid_sample.

        If a dense_grid was pre-computed (from DIS flow composition), returns it
        directly. Otherwise combines homography warp + Catmull-Rom displacement grid.
        Returns coordinates normalized to [-1, 1] for grid_sample.
        """
        if self.dense_grid is not None:
            return self.dense_grid.to(device)

        # Build pixel coordinate grid
        yy, xx = torch.meshgrid(
            torch.arange(H, dtype=torch.float32, device=device),
            torch.arange(W, dtype=torch.float32, device=device),
            indexing="ij",
        )

        # Apply homography: H maps src→ref, so we need inverse for sampling
        # grid_sample needs: for each output pixel, where to sample from input
        Ht = torch.tensor(self.homography, dtype=torch.float32, device=device)
        # Forward: (sx, sy) = H @ (x, y, 1)
        denom = Ht[2, 0] * xx + Ht[2, 1] * yy + Ht[2, 2]
        sx = (Ht[0, 0] * xx + Ht[0, 1] * yy + Ht[0, 2]) / denom
        sy = (Ht[1, 0] * xx + Ht[1, 1] * yy + Ht[1, 2]) / denom

        # Add displacement grid if present
        if self.disp_grid_x is not None and self.disp_grid_y is not None:
            dx = _catmull_rom_grid_sample(self.disp_grid_x, xx, yy, self.grid_cell_size, device)
            dy = _catmull_rom_grid_sample(self.disp_grid_y, xx, yy, self.grid_cell_size, device)
            sx = sx + dx
            sy = sy + dy

        # Normalize to [-1, 1] for grid_sample
        sx_norm = 2.0 * sx / (W - 1) - 1.0
        sy_norm = 2.0 * sy / (H - 1) - 1.0

        grid = torch.stack([sx_norm, sy_norm], dim=-1).unsqueeze(0)  # (1, H, W, 2)
        return grid


# ── Harris Corner Detection ──────────────────────────────────────────────


def harris_detect(image: np.ndarray, config: LumenConfig) -> list[FeaturePoint]:
    """Detect Harris corners with tile grid + 2x2 NMS (Sections 3.1-3.2).

    Args:
        image: grayscale float32 [0, 1] or uint8
        config: LumenConfig

    Returns:
        List of FeaturePoint with subpixel refinement
    """
    if image.dtype != np.uint8:
        gray = (np.clip(image, 0, 1) * 255).astype(np.uint8)
    else:
        gray = image

    # Detect with cv2.goodFeaturesToTrack (Harris mode)
    corners = cv2.goodFeaturesToTrack(
        gray,
        maxCorners=config.max_features,
        qualityLevel=config.harris_quality_level,
        minDistance=config.harris_min_distance,
        useHarrisDetector=True,
        k=config.harris_k,
        blockSize=config.harris_block_size,
    )

    if corners is None or len(corners) < config.min_features:
        logger.warning(f"Harris: only {0 if corners is None else len(corners)} features (need {config.min_features})")
        return []

    # Subpixel refinement
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    corners = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), criteria)

    # Compute Harris response for scoring
    harris_response = cv2.cornerHarris(
        gray.astype(np.float32), config.harris_block_size, 3, config.harris_k,
    )

    # Build feature list
    features = []
    for c in corners:
        x, y = c[0]
        ix, iy = int(round(x)), int(round(y))
        if 0 <= iy < harris_response.shape[0] and 0 <= ix < harris_response.shape[1]:
            score = harris_response[iy, ix]
        else:
            score = 0.0
        features.append(FeaturePoint(
            x=float(int(x)), y=float(int(y)),
            sub_x=float(x), sub_y=float(y),
            score=float(score),
        ))

    # Tile grid + 2x2 NMS (Section 3.2)
    features = _tile_nms(features, image.shape[:2], config)

    logger.info(f"Harris: {len(features)} features after NMS")
    return features


def _tile_nms(
    features: list[FeaturePoint],
    image_shape: tuple[int, int],
    config: LumenConfig,
) -> list[FeaturePoint]:
    """Tile-based 2x2 NMS — keep top N features per 2x2 cell group (Section 3.2)."""
    H, W = image_shape
    tile_h = H / config.tile_grid_size
    tile_w = W / config.tile_grid_size

    # Bin features into tiles
    grid: dict[tuple[int, int], list[FeaturePoint]] = {}
    for f in features:
        ti = min(int(f.sub_y / tile_h), config.tile_grid_size - 1)
        tj = min(int(f.sub_x / tile_w), config.tile_grid_size - 1)
        grid.setdefault((ti, tj), []).append(f)

    # 2x2 NMS: for each 2x2 block, keep top N features
    kept = []
    keep_n = config.nms_keep_per_block
    for bi in range(0, config.tile_grid_size, config.nms_block_size):
        for bj in range(0, config.tile_grid_size, config.nms_block_size):
            candidates = []
            for di in range(config.nms_block_size):
                for dj in range(config.nms_block_size):
                    candidates.extend(grid.get((bi + di, bj + dj), []))
            if candidates:
                candidates.sort(key=lambda f: f.score, reverse=True)
                kept.extend(candidates[:keep_n])

    return kept


# ── Image Pyramid ─────────────────────────────────────────────────────────


def build_image_pyramid(image: np.ndarray, num_levels: int) -> list[np.ndarray]:
    """Build Gaussian image pyramid. Level 0 = full resolution."""
    pyramid = [image]
    current = image
    for _ in range(1, num_levels):
        current = cv2.pyrDown(current)
        pyramid.append(current)
    return pyramid


# ── NCC Matching ──────────────────────────────────────────────────────────


def ncc_match_batch_gpu(
    ref_img: torch.Tensor,
    src_img: torch.Tensor,
    ref_points: torch.Tensor,
    predicted_points: torch.Tensor,
    search_radius: int,
    patch_radius: int = 6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """GPU-accelerated NCC matching using F.unfold for batch correlation.

    For each feature, extracts a search window from the source image centered
    at the predicted position, unfolds it into candidate patches, and computes
    NCC against the reference patch — all in a single batched GPU operation.

    Args:
        ref_img: (H, W) float32 reference grayscale on GPU
        src_img: (H, W) float32 source grayscale on GPU
        ref_points: (N, 2) float32 reference feature positions (x, y)
        predicted_points: (N, 2) float32 predicted source positions (x, y)
        search_radius: search window radius in pixels
        patch_radius: half-size of NCC patch

    Returns:
        matched_pts: (N, 2) best match positions in source image
        ncc_scores: (N,) best NCC score per feature
        ratio_scores: (N,) ratio test: best / second_best NCC
    """
    device = ref_img.device
    N = ref_points.shape[0]
    P = patch_radius
    S = search_radius
    ps = 2 * P + 1  # patch size
    ws = 2 * (S + P) + 1  # search window size (includes patch margin)
    ss = 2 * S + 1  # search grid size

    # Extract reference patches: (N, ps, ps)
    ref_patches = _extract_patches(ref_img, ref_points, P)

    # Extract search windows from source: (N, ws, ws)
    search_windows = _extract_patches(src_img, predicted_points, S + P)

    # Unfold search windows into candidate patches: (N, ps*ps, ss*ss)
    search_4d = search_windows.unsqueeze(1)  # (N, 1, ws, ws)
    candidates = F.unfold(search_4d, kernel_size=ps)  # (N, ps*ps, ss*ss)
    n_cands = candidates.shape[2]

    # Flatten reference patches: (N, ps*ps)
    ref_flat = ref_patches.reshape(N, -1)
    npx = ref_flat.shape[1]  # ps*ps

    # NCC: normalize both ref and candidate patches
    ref_mean = ref_flat.mean(dim=1, keepdim=True)  # (N, 1)
    ref_centered = ref_flat - ref_mean
    ref_norm = ref_centered.norm(dim=1, keepdim=True).clamp(min=1e-6)  # (N, 1)

    cand_mean = candidates.mean(dim=1, keepdim=True)  # (N, 1, n_cands)
    cand_centered = candidates - cand_mean
    cand_norm = cand_centered.norm(dim=1, keepdim=True).clamp(min=1e-6)  # (N, 1, n_cands)

    # Batched dot product: (N, 1, ps*ps) @ (N, ps*ps, n_cands) → (N, 1, n_cands)
    ncc = torch.bmm(ref_centered.unsqueeze(1), cand_centered)  # (N, 1, n_cands)
    ncc = ncc.squeeze(1) / (ref_norm * cand_norm.squeeze(1))  # (N, n_cands)

    # Find top 2 for ratio test
    if n_cands >= 2:
        top2_vals, top2_idx = ncc.topk(2, dim=1)
        best_ncc = top2_vals[:, 0]
        second_ncc = top2_vals[:, 1]
        best_flat_idx = top2_idx[:, 0]
    else:
        best_ncc = ncc[:, 0]
        second_ncc = torch.full_like(best_ncc, -1.0)
        best_flat_idx = torch.zeros(N, dtype=torch.long, device=device)

    # Convert flat index to (dy, dx) offset
    best_dy = (best_flat_idx // ss - S).float()
    best_dx = (best_flat_idx % ss - S).float()

    matched_pts = predicted_points + torch.stack([best_dx, best_dy], dim=1)

    # Ratio test: (1 - best) / (1 - second_best)
    ratio = torch.where(
        best_ncc > 0,
        (1.0 - best_ncc) / (1.0 - second_ncc + 1e-10),
        torch.ones(N, device=device),
    )

    return matched_pts, best_ncc, ratio


def _extract_patches(
    img: torch.Tensor, points: torch.Tensor, radius: int,
) -> torch.Tensor:
    """Extract (N, 2R+1, 2R+1) patches from img at given points.

    Uses F.grid_sample with a flattened grid to avoid expanding the full image
    to batch size N (which would cause OOM on large images).
    """
    device = img.device
    N = points.shape[0]
    P = radius
    H, W = img.shape
    ps = 2 * P + 1

    # Build local patch grids centered at each point
    offsets = torch.arange(-P, P + 1, dtype=torch.float32, device=device)
    gy, gx = torch.meshgrid(offsets, offsets, indexing="ij")  # (ps, ps)

    # Expand to (N, ps, ps)
    cx = points[:, 0].view(N, 1, 1) + gx.unsqueeze(0)
    cy = points[:, 1].view(N, 1, 1) + gy.unsqueeze(0)

    # Normalize to [-1, 1]
    cx_norm = 2.0 * cx / (W - 1) - 1.0
    cy_norm = 2.0 * cy / (H - 1) - 1.0

    # Flatten N patches into a single grid_sample call on the single image
    # grid: (N, ps, ps, 2) → (1, N*ps, ps, 2)
    grid = torch.stack([cx_norm, cy_norm], dim=-1)
    grid_flat = grid.reshape(1, N * ps, ps, 2)

    img_4d = img.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
    patches_flat = F.grid_sample(img_4d, grid_flat, mode="bilinear", padding_mode="zeros", align_corners=True)
    return patches_flat[0, 0].reshape(N, ps, ps)


# ── Pyramid Matching ──────────────────────────────────────────────────────


def _ncc_match_coarse_cv2(
    ref_img: np.ndarray,
    src_img: np.ndarray,
    ref_points: np.ndarray,
    search_radius: int,
    patch_radius: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Coarse NCC matching using OpenCV matchTemplate (DFT-based).

    Efficient for large search windows where GPU unfold would OOM.
    Runs on CPU but uses DFT internally — fast even for 200px search.

    Args:
        ref_img: (H, W) float32 reference grayscale
        src_img: (H, W) float32 source grayscale (pre-warped)
        ref_points: (N, 2) feature positions in reference
        search_radius: search radius in pixels
        patch_radius: half-size of template

    Returns:
        matched_pts: (N, 2) matched positions in source
        ncc_scores: (N,) best NCC score per feature
    """
    N = ref_points.shape[0]
    H, W = ref_img.shape
    ps = 2 * patch_radius + 1

    matched = ref_points.copy()  # default: no displacement
    scores = np.full(N, -1.0, dtype=np.float32)

    for i in range(N):
        rx, ry = int(round(ref_points[i, 0])), int(round(ref_points[i, 1]))

        # Extract template from reference
        ty0, ty1 = ry - patch_radius, ry + patch_radius + 1
        tx0, tx1 = rx - patch_radius, rx + patch_radius + 1
        if ty0 < 0 or ty1 > H or tx0 < 0 or tx1 > W:
            continue
        template = ref_img[ty0:ty1, tx0:tx1]
        if template.std() < 1e-6:
            continue

        # Search region in source (padded for template size)
        sy0 = max(0, ry - search_radius)
        sy1 = min(H, ry + search_radius + 1)
        sx0 = max(0, rx - search_radius)
        sx1 = min(W, rx + search_radius + 1)
        search = src_img[sy0:sy1, sx0:sx1]

        if search.shape[0] < ps or search.shape[1] < ps:
            continue

        result = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(result)

        # max_loc is top-left of match in the result map
        matched[i, 0] = sx0 + max_loc[0] + patch_radius
        matched[i, 1] = sy0 + max_loc[1] + patch_radius
        scores[i] = max_val

    return matched, scores


def ncc_match_pyramid(
    ref_image: np.ndarray,
    src_image: np.ndarray,
    features: list[FeaturePoint],
    config: LumenConfig,
    initial_H: np.ndarray,
) -> list[MatchedPoint]:
    """6-level coarse-to-fine NCC pyramid matching (Lumen Section 1.1).

    Pre-warps secondary with calibration H to remove inter-camera rotation,
    then matches through a Gaussian pyramid from coarsest (1/32) to finest (1/1).
    Each level refines the position from the previous coarser level.

    At the coarsest level (~130x98 for 4160-wide images), 13x13 patches cover
    416x416px at full resolution — highly discriminative even on repetitive texture.
    Finer levels refine with small search windows around the propagated position.

    Args:
        ref_image: grayscale float32 [0,1] reference
        src_image: grayscale float32 [0,1] source
        features: Harris features on reference
        config: LumenConfig
        initial_H: calibration homography (ref→src)

    Returns:
        List of MatchedPoint with quality >= 4
    """
    device = config.device
    N = len(features)
    if N < config.min_features:
        logger.warning(f"Only {N} features, need {config.min_features}")
        return []

    H_full, W_full = ref_image.shape[:2]

    # Ensure grayscale float32
    ref_gray = ref_image if ref_image.ndim == 2 else cv2.cvtColor(
        (ref_image * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    src_gray = src_image if src_image.ndim == 2 else cv2.cvtColor(
        (src_image * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

    # ── Pre-warp secondary using calibration H (removes rotation) ────────
    H_inv = np.linalg.inv(initial_H).astype(np.float32)  # ref→src inverted = src→ref
    warped_src = cv2.warpPerspective(
        src_gray, H_inv, (W_full, H_full),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )

    # ── Build Gaussian pyramids ──────────────────────────────────────────
    num_levels = config.num_pyramid_levels  # 6: level 0=full, level 5=1/32
    ref_pyr = build_image_pyramid(ref_gray, num_levels)
    src_pyr = build_image_pyramid(warped_src, num_levels)

    for lvl in range(num_levels):
        h, w = ref_pyr[lvl].shape[:2]
        logger.debug(f"  Pyramid level {lvl}: {w}x{h} (1/{2**lvl})")

    # ── Feature positions at full resolution ─────────────────────────────
    ref_pts = np.array([[f.sub_x, f.sub_y] for f in features], dtype=np.float32)

    # ── Texture check (at 1/4 scale) ────────────────────────────────────
    valid_texture = np.ones(N, dtype=bool)
    tex_scale = 4
    ref_tex = cv2.resize(ref_gray, (W_full // tex_scale, H_full // tex_scale))
    h_tex, w_tex = ref_tex.shape
    for i in range(N):
        rx = int(round(ref_pts[i, 0] / tex_scale))
        ry = int(round(ref_pts[i, 1] / tex_scale))
        y0, y1 = max(0, ry - 6), min(h_tex, ry + 6)
        x0, x1 = max(0, rx - 6), min(w_tex, rx + 6)
        if y1 - y0 < 4 or x1 - x0 < 4:
            valid_texture[i] = False
            continue
        if ref_tex[y0:y1, x0:x1].std() < config.texture_stdev_min / 255.0:
            valid_texture[i] = False

    n_textured = valid_texture.sum()
    logger.info(f"Texture check: {n_textured}/{N} features have sufficient texture")

    # ── Match state tracking ─────────────────────────────────────────────
    # predicted_src: match position in pre-warped source space (full-res coords)
    # Initially = ref position (pre-warp removes rotation → identity baseline)
    predicted_src = ref_pts.copy()
    match_ncc = np.full(N, -1.0, dtype=np.float32)
    match_ratio = np.ones(N, dtype=np.float32)
    match_level = np.full(N, -1, dtype=np.int32)

    # Search parameters
    # Target ±640px parallax coverage at the coarsest usable level
    PARALLAX_RANGE = 640     # max parallax in pixels at full resolution
    REFINE_SEARCH = 4        # at finer levels: ±4px refinement
    COARSE_NCC_THRESH = 0.25 # lenient NCC at coarsest (blurry patches)
    FINE_NCC_THRESH = 0.40   # stricter at finer levels
    MIN_LEVEL_SIZE = 40      # skip levels smaller than this (level 6 at 65x49 is usable)
    RATIO_THRESH = config.ratio_test_primary  # 0.8 from Lumen

    # ── Coarse-to-fine matching ──────────────────────────────────────────
    for level in range(num_levels - 1, -1, -1):
        scale = 2 ** level
        ref_lev = ref_pyr[level]
        src_lev = src_pyr[level]
        h_lev, w_lev = ref_lev.shape[:2]

        # Skip levels too small for meaningful NCC matching
        if min(h_lev, w_lev) < MIN_LEVEL_SIZE:
            logger.debug(f"  Level {level} (1/{scale}, {w_lev}x{h_lev}): skipped (too small)")
            continue

        # Scale positions to this level
        ref_lev_pts = ref_pts / scale
        pred_lev_pts = predicted_src / scale
        patch_r = config.ncc_patch_radius

        # Split features: already-matched get refinement search,
        # not-yet-matched get wide search to cover full parallax range
        already_matched = match_level >= 0
        wide_search_r = min(max(PARALLAX_RANGE // scale, 10), config.max_search_radius)
        refine_search_r = REFINE_SEARCH

        ref_gpu = torch.from_numpy(ref_lev).float().to(device)
        src_gpu = torch.from_numpy(src_lev).float().to(device)
        level_matched = 0
        level_ratio_rejected = 0

        # Process in two passes: wide search for unmatched, refinement for matched
        for pass_name, search_r, feat_mask in [
            ("wide", wide_search_r, valid_texture & ~already_matched),
            ("refine", refine_search_r, valid_texture & already_matched),
        ]:
            margin = patch_r + search_r + 1
            valid = (
                feat_mask
                & (ref_lev_pts[:, 0] >= margin) & (ref_lev_pts[:, 0] < w_lev - margin)
                & (ref_lev_pts[:, 1] >= margin) & (ref_lev_pts[:, 1] < h_lev - margin)
                & (pred_lev_pts[:, 0] >= margin) & (pred_lev_pts[:, 0] < w_lev - margin)
                & (pred_lev_pts[:, 1] >= margin) & (pred_lev_pts[:, 1] < h_lev - margin)
            )
            valid_idx = np.where(valid)[0]
            if len(valid_idx) == 0:
                continue

            is_wide = pass_name == "wide"
            ncc_thresh = COARSE_NCC_THRESH if is_wide else FINE_NCC_THRESH
            batch_size = 500 if is_wide else 2000

            for b_start in range(0, len(valid_idx), batch_size):
                b_idx = valid_idx[b_start:b_start + batch_size]

                ref_b = torch.from_numpy(ref_lev_pts[b_idx]).float().to(device)
                pred_b = torch.from_numpy(pred_lev_pts[b_idx]).float().to(device)

                matched_pts, ncc_scores, ratio_scores = ncc_match_batch_gpu(
                    ref_gpu, src_gpu,
                    ref_b, pred_b,
                    search_radius=search_r,
                    patch_radius=patch_r,
                )

                m_np = matched_pts.cpu().numpy()
                ncc_np = ncc_scores.cpu().numpy()
                ratio_np = ratio_scores.cpu().numpy()

                for j, idx in enumerate(b_idx):
                    if ncc_np[j] <= ncc_thresh:
                        continue
                    # Ratio test: reject ambiguous matches (Lumen Section 1.1)
                    if ratio_np[j] > RATIO_THRESH:
                        level_ratio_rejected += 1
                        continue
                    # Convert matched position back to full-res coordinates
                    predicted_src[idx] = m_np[j] * scale
                    match_ncc[idx] = ncc_np[j]
                    match_ratio[idx] = ratio_np[j]
                    match_level[idx] = level
                    level_matched += 1

        del ref_gpu, src_gpu
        n_total = (match_level >= 0).sum()
        logger.info(f"  Level {level} (1/{scale}, {w_lev}x{h_lev}): "
                    f"wide_sr={wide_search_r}, refine_sr={refine_search_r}, "
                    f"new={level_matched}, ratio_reject={level_ratio_rejected}, "
                    f"total={n_total}")

    # ── Bidirectional verification at full resolution ────────────────────
    found_mask = match_ncc > FINE_NCC_THRESH
    found_idx = np.where(found_mask)[0]
    quality = np.where(found_mask, 4, 0).astype(np.int32)  # 4=unidirectional

    if len(found_idx) > 0:
        ref_gpu = torch.from_numpy(ref_gray).float().to(device)
        src_gpu = torch.from_numpy(warped_src).float().to(device)

        fwd_pos = predicted_src[found_idx]

        # Batch bidirectional verification
        bidir_batch = 2000
        for b_start in range(0, len(found_idx), bidir_batch):
            b_end = min(b_start + bidir_batch, len(found_idx))
            b_slice = slice(b_start, b_end)
            b_idx = found_idx[b_slice]

            rev_matched, _, _ = ncc_match_batch_gpu(
                src_gpu, ref_gpu,
                torch.from_numpy(fwd_pos[b_slice]).float().to(device),
                torch.from_numpy(ref_pts[b_idx]).float().to(device),
                search_radius=REFINE_SEARCH,
                patch_radius=config.ncc_patch_radius,
            )

            rev_np = rev_matched.cpu().numpy()
            for j, idx in enumerate(b_idx):
                dist = np.linalg.norm(rev_np[j] - ref_pts[idx])
                if dist < 2.0:
                    quality[idx] = 5  # bidirectional verified

        del ref_gpu, src_gpu

    # ── Convert to MatchedPoint list ─────────────────────────────────────
    matches = []
    good_mask = quality >= 4
    for i in range(N):
        if not good_mask[i]:
            continue
        # Convert pre-warped match position → source coordinates
        warped_pos = predicted_src[i]
        pt_hom = np.array([warped_pos[0], warped_pos[1], 1.0])
        src_pt = initial_H @ pt_hom
        src_pt = src_pt[:2] / src_pt[2]

        matches.append(MatchedPoint(
            ref_x=float(ref_pts[i, 0]),
            ref_y=float(ref_pts[i, 1]),
            src_x=float(src_pt[0]),
            src_y=float(src_pt[1]),
            match_cost=float(match_ncc[i]),
            cost_ratio=float(match_ratio[i]),
            quality=int(quality[i]),
            pyramid_level=int(match_level[i]),
        ))

    # ── Summary statistics ───────────────────────────────────────────────
    if matches:
        disps = np.array([np.linalg.norm([m.src_x - m.ref_x, m.src_y - m.ref_y])
                         for m in matches])
        q5 = sum(1 for m in matches if m.quality == 5)
        q4 = sum(1 for m in matches if m.quality == 4)
        levels = [m.pyramid_level for m in matches]
        logger.info(
            f"Pyramid match: {len(matches)}/{N} "
            f"(q5={q5}, q4={q4}, "
            f"mean_disp={disps.mean():.1f}px, med_disp={np.median(disps):.1f}px, "
            f"levels={min(levels)}-{max(levels)})"
        )
    else:
        logger.warning(f"Pyramid match: 0/{N} — no matches found")

    return matches


# ── Fundamental Matrix RANSAC ─────────────────────────────────────────────


def filter_matches_fundamental(
    matches: list[MatchedPoint], config: LumenConfig,
) -> list[MatchedPoint]:
    """F-matrix RANSAC outlier rejection (Section 2).

    Uses cv2.findFundamentalMat with 8-point algorithm, 500 iterations,
    2.0px epipolar threshold.
    """
    if len(matches) < config.min_ransac_points:
        logger.warning(f"Only {len(matches)} matches, need {config.min_ransac_points} for RANSAC")
        return matches

    pts_ref = np.array([[m.ref_x, m.ref_y] for m in matches], dtype=np.float64)
    pts_src = np.array([[m.src_x, m.src_y] for m in matches], dtype=np.float64)

    F_mat, inlier_mask = cv2.findFundamentalMat(
        pts_ref, pts_src,
        cv2.FM_RANSAC,
        config.epipolar_threshold,
        0.99,
    )

    if F_mat is None or inlier_mask is None:
        logger.warning("F-matrix RANSAC failed")
        return []

    inlier_mask = inlier_mask.ravel().astype(bool)

    # Compute epipolar distances for all matches
    ones = np.ones((len(matches), 1), dtype=np.float64)
    pts_ref_h = np.hstack([pts_ref, ones])
    pts_src_h = np.hstack([pts_src, ones])
    # Epipolar line in src for each ref point: l = F @ x_ref
    epilines_src = (F_mat @ pts_ref_h.T).T  # (N, 3)
    # Distance from src point to epipolar line: |l^T x'| / sqrt(l1^2 + l2^2)
    dists = np.abs(np.sum(epilines_src * pts_src_h, axis=1)) / np.sqrt(
        epilines_src[:, 0]**2 + epilines_src[:, 1]**2 + 1e-10
    )

    inliers = [m for m, ok in zip(matches, inlier_mask) if ok]
    outlier_dists = dists[~inlier_mask]
    inlier_dists = dists[inlier_mask]

    logger.info(
        f"F-matrix RANSAC: {len(inliers)}/{len(matches)} inliers | "
        f"inlier dist: med={np.median(inlier_dists):.1f}px | "
        f"outlier dist: med={np.median(outlier_dists):.1f}px, "
        f"p25={np.percentile(outlier_dists, 25):.1f}px, "
        f"p75={np.percentile(outlier_dists, 75):.1f}px"
    )
    return inliers


# ── DLT Homography ────────────────────────────────────────────────────────


def compute_homography_dlt(matches: list[MatchedPoint]) -> np.ndarray | None:
    """Plain DLT homography from filtered matches (Section 5.1a).

    No RANSAC — matches are already F-matrix filtered.
    Returns 3x3 homography mapping ref→src, or None if insufficient points.
    """
    if len(matches) < 5:
        logger.warning(f"Only {len(matches)} matches, need 5 for DLT")
        return None

    pts_ref = np.array([[m.ref_x, m.ref_y] for m in matches], dtype=np.float64)
    pts_src = np.array([[m.src_x, m.src_y] for m in matches], dtype=np.float64)

    H, _ = cv2.findHomography(pts_ref, pts_src, method=0)  # method=0 = plain DLT

    if H is None:
        logger.warning("DLT homography computation failed")
        return None

    H = H / H[2, 2]
    return H.astype(np.float32)


# ── WarpField Construction ────────────────────────────────────────────────


def build_warpfield(
    matches: list[MatchedPoint],
    initial_H: np.ndarray,
    image_shape: tuple[int, int],
    config: LumenConfig,
) -> WarpField:
    """Build WarpField using calibration H as base + displacement grid for parallax.

    Uses the known-good calibration homography (rotation model) as the base,
    rather than computing a DLT homography from sparse matches. The displacement
    grid captures the depth-dependent parallax residuals that a homography can't model.
    """
    H_img, W_img = image_shape

    if len(matches) < config.min_homography_points:
        logger.info(f"WarpField: identity (only {len(matches)} matches)")
        return WarpField(mode=0, image_shape=image_shape, grid_cell_size=config.grid_cell_size)

    # Use calibration H as the base — it accurately models inter-camera rotation
    H_final = initial_H.copy().astype(np.float32)
    H_final = H_final / H_final[2, 2]

    # Compute residuals relative to calibration H (= parallax offsets)
    residuals = []
    for m in matches:
        ref_pt = np.array([m.ref_x, m.ref_y, 1.0])
        pred = H_final @ ref_pt
        pred = pred[:2] / pred[2]
        actual = np.array([m.src_x, m.src_y])
        residuals.append(actual - pred)

    residuals = np.array(residuals)
    median_residual = np.median(np.linalg.norm(residuals, axis=1))
    logger.info(f"WarpField: {len(matches)} matches, median parallax = {median_residual:.2f}px")

    wf = WarpField(
        mode=1,
        homography=H_final,
        image_shape=image_shape,
        grid_cell_size=config.grid_cell_size,
    )

    # Build displacement grid to capture parallax
    if median_residual > config.displacement_median_threshold and len(matches) >= 10:
        _build_displacement_grid(wf, matches, H_final, config)

    return wf


def _build_displacement_grid(
    wf: WarpField,
    matches: list[MatchedPoint],
    H_final: np.ndarray,
    config: LumenConfig,
) -> None:
    """Fill displacement grid with weighted average of match residuals."""
    H_img, W_img = wf.image_shape
    cell = config.grid_cell_size
    grid_h = (H_img + cell - 1) // cell + 1
    grid_w = (W_img + cell - 1) // cell + 1

    disp_x = np.zeros((grid_h, grid_w), dtype=np.float32)
    disp_y = np.zeros((grid_h, grid_w), dtype=np.float32)
    weights = np.zeros((grid_h, grid_w), dtype=np.float32)

    for m in matches:
        # Compute residual for this match
        ref_pt = np.array([m.ref_x, m.ref_y, 1.0])
        pred = H_final @ ref_pt
        pred = pred[:2] / pred[2]
        dx = m.src_x - pred[0]
        dy = m.src_y - pred[1]

        # Grid cell coordinates
        gx = m.ref_x / cell
        gy = m.ref_y / cell

        # Distribute to nearby grid cells (bilinear splatting)
        gi0, gj0 = int(gy), int(gx)
        for di in range(2):
            for dj in range(2):
                gi, gj = gi0 + di, gj0 + dj
                if 0 <= gi < grid_h and 0 <= gj < grid_w:
                    wy = 1.0 - abs(gy - gi)
                    wx = 1.0 - abs(gx - gj)
                    w = max(wx * wy, 0.0)
                    disp_x[gi, gj] += dx * w
                    disp_y[gi, gj] += dy * w
                    weights[gi, gj] += w

    # Normalize
    valid = weights > 0
    disp_x[valid] /= weights[valid]
    disp_y[valid] /= weights[valid]

    # Fill empty cells by diffusion from neighbors
    for _ in range(5):
        empty = ~valid
        if not empty.any():
            break
        for gi in range(grid_h):
            for gj in range(grid_w):
                if not empty[gi, gj]:
                    continue
                neighbors_x, neighbors_y, count = 0.0, 0.0, 0
                for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    ni, nj = gi + di, gj + dj
                    if 0 <= ni < grid_h and 0 <= nj < grid_w and valid[ni, nj]:
                        neighbors_x += disp_x[ni, nj]
                        neighbors_y += disp_y[ni, nj]
                        count += 1
                if count > 0:
                    disp_x[gi, gj] = neighbors_x / count
                    disp_y[gi, gj] = neighbors_y / count
                    valid[gi, gj] = True

    wf.disp_grid_x = disp_x
    wf.disp_grid_y = disp_y
    logger.info(f"WarpField: displacement grid {grid_w}x{grid_h}, "
                f"mean |disp|={np.sqrt(disp_x**2 + disp_y**2).mean():.2f}px")


# ── Catmull-Rom Interpolation ─────────────────────────────────────────────


def catmull_rom_basis(t: float) -> tuple[float, float, float, float]:
    """Catmull-Rom cubic basis weights at fractional position t (Section 5.1d).

    Keys kernel with alpha=-0.5:
        K(d<1) = 1.5|d|^3 - 2.5|d|^2 + 1
        K(1<=d<2) = -0.5|d|^3 + 2.5|d|^2 - 4|d| + 2
    """
    def K(d: float) -> float:
        d = abs(d)
        if d < 1.0:
            return 1.5 * d**3 - 2.5 * d**2 + 1.0
        elif d < 2.0:
            return -0.5 * d**3 + 2.5 * d**2 - 4.0 * d + 2.0
        return 0.0

    return K(t + 1.0), K(t), K(1.0 - t), K(2.0 - t)


def _catmull_rom_grid_sample(
    grid: np.ndarray,
    xx: torch.Tensor,
    yy: torch.Tensor,
    cell_size: int,
    device: str,
) -> torch.Tensor:
    """Sample displacement grid using Catmull-Rom interpolation.

    Uses bicubic grid_sample (approximate; grid_sample's bicubic uses Keys kernel).
    """
    grid_h, grid_w = grid.shape
    H, W = xx.shape

    # Convert grid to tensor
    grid_t = torch.from_numpy(grid).float().to(device)  # (gh, gw)

    # Continuous grid coordinates
    gx = xx / cell_size
    gy = yy / cell_size

    # Normalize to [-1, 1] for grid_sample
    gx_norm = 2.0 * gx / (grid_w - 1) - 1.0
    gy_norm = 2.0 * gy / (grid_h - 1) - 1.0

    sample_grid = torch.stack([gx_norm, gy_norm], dim=-1).unsqueeze(0)  # (1, H, W, 2)
    grid_4d = grid_t.unsqueeze(0).unsqueeze(0)  # (1, 1, gh, gw)

    sampled = F.grid_sample(
        grid_4d, sample_grid, mode="bicubic", padding_mode="border", align_corners=True,
    )
    return sampled[0, 0]  # (H, W)


# ── Blending LUT ──────────────────────────────────────────────────────────


def build_blending_weight_lut(weight: int) -> np.ndarray:
    """Build soft-clip blending LUT (Section 2 of DECOMPILED_ALGORITHMS.md).

    Args:
        weight: blend width parameter, must be < 128

    Returns:
        256-entry float32 LUT: 0 below weight, linear ramp, 0 above 255-weight
    """
    assert weight < 128, f"blending weight must be < 128, got {weight}"

    lut = np.zeros(256, dtype=np.float32)
    complement = 255 - weight

    if complement < weight:
        return lut

    scale = 1.0 / (255.0 - weight * 2)

    for i in range(weight + 1, complement + 1):
        lut[i] = float(i - weight) * scale

    return lut


# ── Alignment Quality ────────────────────────────────────────────────────


def compute_alignment_weight(
    reference: torch.Tensor,
    warped: torch.Tensor,
    block_size: int = 32,
) -> torch.Tensor:
    """Compute per-pixel alignment confidence between reference and warped secondary.

    Uses local NCC in non-overlapping blocks at reduced resolution, then
    upsamples to full resolution with smooth interpolation.

    Args:
        reference: (1, 3, H, W) reference image
        warped: (1, 3, H, W) warped secondary image

    Returns:
        (1, 1, H, W) confidence weight in [0, 1]
    """
    device = reference.device
    _, _, H, W = reference.shape

    # Convert to grayscale luminance
    ref_gray = reference.mean(dim=1, keepdim=True)  # (1, 1, H, W)
    warp_gray = warped.mean(dim=1, keepdim=True)

    # Compute at 1/4 scale for speed
    scale = 4
    ref_s = F.avg_pool2d(ref_gray, scale)  # (1, 1, H/4, W/4)
    warp_s = F.avg_pool2d(warp_gray, scale)

    # Local NCC using unfold (block_size/scale x block_size/scale blocks)
    bs = block_size // scale  # 8
    _, _, h_s, w_s = ref_s.shape

    # Pad to exact multiple of block size
    pad_h = (bs - h_s % bs) % bs
    pad_w = (bs - w_s % bs) % bs
    ref_p = F.pad(ref_s, (0, pad_w, 0, pad_h), mode="reflect")
    warp_p = F.pad(warp_s, (0, pad_w, 0, pad_h), mode="reflect")

    # Unfold into blocks
    h_p, w_p = ref_p.shape[2], ref_p.shape[3]
    n_h, n_w = h_p // bs, w_p // bs

    ref_blocks = ref_p.reshape(1, 1, n_h, bs, n_w, bs).permute(0, 2, 4, 1, 3, 5)
    ref_blocks = ref_blocks.reshape(n_h * n_w, bs * bs)  # (N, bs^2)
    warp_blocks = warp_p.reshape(1, 1, n_h, bs, n_w, bs).permute(0, 2, 4, 1, 3, 5)
    warp_blocks = warp_blocks.reshape(n_h * n_w, bs * bs)

    # NCC per block
    ref_mean = ref_blocks.mean(dim=1, keepdim=True)
    warp_mean = warp_blocks.mean(dim=1, keepdim=True)
    ref_c = ref_blocks - ref_mean
    warp_c = warp_blocks - warp_mean
    ref_std = ref_c.norm(dim=1).clamp(min=1e-6)
    warp_std = warp_c.norm(dim=1).clamp(min=1e-6)
    ncc = (ref_c * warp_c).sum(dim=1) / (ref_std * warp_std)  # (N,)

    # Reshape to block grid
    ncc_grid = ncc.reshape(1, 1, n_h, n_w)  # (1, 1, n_h, n_w)

    # Map NCC to weight: NCC < 0.5 → 0, NCC > 0.9 → 1, linear between
    # Tight thresholds ensure only well-aligned pixels contribute
    weight_grid = ((ncc_grid - 0.5) / 0.4).clamp(0, 1)

    # Also zero out blocks where warped image is mostly black (no data)
    warp_lum_blocks = warp_blocks.mean(dim=1).reshape(1, 1, n_h, n_w)
    black_mask = (warp_lum_blocks < 0.02).float()
    weight_grid = weight_grid * (1.0 - black_mask)

    # Upsample to full resolution with bilinear interpolation (smooth)
    weight_full = F.interpolate(weight_grid, size=(H, W), mode="bilinear", align_corners=False)

    return weight_full  # (1, 1, H, W)


# ── Fusion ────────────────────────────────────────────────────────────────


def fuse_cameras_lumen(
    reference: torch.Tensor,
    warped_secondaries: list[torch.Tensor],
    config: LumenConfig,
    brightness_factors: list[float] | None = None,
    alignment_weights: list[torch.Tensor] | None = None,
) -> torch.Tensor:
    """Lumen per-pixel soft-clip LUT fusion with alignment-quality weighting.

    Args:
        reference: (1, 3, H, W) reference image [0, 1]
        warped_secondaries: list of (1, 3, H, W) warped secondary images
        config: LumenConfig with blending_weight
        brightness_factors: optional per-secondary brightness correction
        alignment_weights: optional list of (1, 1, H, W) per-pixel confidence
            maps from compute_alignment_weight(). If provided, multiplied with
            the LUT weight to suppress misaligned regions.

    Returns:
        (1, 3, H, W) fused output
    """
    device = reference.device
    all_images = [reference] + warped_secondaries
    n_cams = len(all_images)

    # Build LUT
    lut_np = build_blending_weight_lut(config.blending_weight)
    lut = torch.from_numpy(lut_np).to(device)  # (256,)

    # Apply brightness normalization
    if brightness_factors is not None:
        for i, bf in enumerate(brightness_factors):
            if bf > 0 and bf != 1.0:
                all_images[i + 1] = all_images[i + 1] / bf

    # Compute per-pixel luminance → LUT weight
    weighted_sum = torch.zeros_like(reference)
    weight_sum = torch.zeros(1, 1, reference.shape[2], reference.shape[3], device=device)

    for i, img in enumerate(all_images):
        if i == 0:
            # Reference always contributes with constant weight — never clipped.
            # The soft-clip LUT is designed to suppress clipped highlights/shadows
            # in secondaries, but the reference defines the target output.
            w = torch.ones(1, 1, reference.shape[2], reference.shape[3], device=device)
        else:
            # Secondary: LUT suppresses clipped highlights/shadows
            lum = img.mean(dim=1, keepdim=True)  # (1, 1, H, W)
            lum_idx = (lum.clamp(0, 1) * 255).long().clamp(0, 255)
            w = lut[lum_idx.view(-1)].view_as(lum_idx).float()

            # Apply alignment confidence
            if alignment_weights is not None:
                aw = alignment_weights[i - 1].to(device)
                w = w * aw

        weighted_sum += img * w
        weight_sum += w

    # Avoid division by zero
    weight_sum = weight_sum.clamp(min=1e-6)
    output = weighted_sum / weight_sum

    return output.clamp(0, 1)


# ── Top-Level Pipeline Function ──────────────────────────────────────────


def compute_flow_warpfield(
    ref_gray: np.ndarray,
    src_gray: np.ndarray,
    initial_H: np.ndarray,
    config: LumenConfig,
) -> WarpField:
    """Build WarpField from dense optical flow on pre-warped images.

    Pre-warps secondary with calibration H, computes DIS optical flow to find
    the parallax field, then builds a displacement grid in the source frame.
    Much more robust than sparse NCC matching for scenes with repetitive texture.

    Args:
        ref_gray: grayscale float32 [0,1] reference
        src_gray: grayscale float32 [0,1] secondary
        initial_H: calibration homography (ref→src)
        config: LumenConfig

    Returns:
        WarpField with calibration H + parallax displacement grid
    """
    H, W = ref_gray.shape[:2]

    # Pre-warp secondary using calibration H
    H_inv = np.linalg.inv(initial_H).astype(np.float32)  # sec→ref
    warped_src = cv2.warpPerspective(
        src_gray, H_inv, (W, H),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )

    # Compute dense optical flow at 1/4 scale (fast + sufficient resolution)
    scale = 4
    ref_s = cv2.resize(ref_gray, (W // scale, H // scale))
    src_s = cv2.resize(warped_src, (W // scale, H // scale))

    # Convert to uint8 for DIS
    ref_u8 = (np.clip(ref_s, 0, 1) * 255).astype(np.uint8)
    src_u8 = (np.clip(src_s, 0, 1) * 255).astype(np.uint8)

    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setVariationalRefinementIterations(5)
    flow = dis.calc(ref_u8, src_u8, None)  # (h_s, w_s, 2) = flow from ref to warped_src

    # Mask out areas where the pre-warp created black borders
    border_mask = warped_src > 0.01
    border_small = cv2.resize(border_mask.astype(np.float32), (W // scale, H // scale)) > 0.5

    # Build displacement grid
    cell = config.grid_cell_size
    grid_h = (H + cell - 1) // cell + 1
    grid_w = (W + cell - 1) // cell + 1

    disp_x = np.zeros((grid_h, grid_w), dtype=np.float32)
    disp_y = np.zeros((grid_h, grid_w), dtype=np.float32)

    H_mat = initial_H.astype(np.float64)

    for gi in range(grid_h):
        for gj in range(grid_w):
            # Reference pixel at grid cell center
            x_ref = float(gj * cell)
            y_ref = float(gi * cell)

            # Sample flow at this position (at 1/4 scale)
            fx = min(int(x_ref / scale), flow.shape[1] - 1)
            fy = min(int(y_ref / scale), flow.shape[0] - 1)

            # Average a 5x5 neighborhood for robustness
            fy0, fy1 = max(0, fy - 2), min(flow.shape[0], fy + 3)
            fx0, fx1 = max(0, fx - 2), min(flow.shape[1], fx + 3)

            patch = flow[fy0:fy1, fx0:fx1]
            mask = border_small[fy0:fy1, fx0:fx1]

            if mask.sum() < 2:
                continue  # no valid flow data here

            flow_dx = patch[mask, 0].mean() * scale  # scale to full res
            flow_dy = patch[mask, 1].mean() * scale

            # Convert flow from pre-warped frame to source frame displacement:
            # Base: H(ref_pixel) gives the source pixel without parallax
            # Flow: the matched position in pre-warped frame is (x_ref + flow_dx, y_ref + flow_dy)
            # Inverse-project through H to get actual source position
            pt_base = H_mat @ np.array([x_ref, y_ref, 1.0])
            pt_base = pt_base[:2] / pt_base[2]

            pt_flow = H_mat @ np.array([x_ref + flow_dx, y_ref + flow_dy, 1.0])
            pt_flow = pt_flow[:2] / pt_flow[2]

            disp_x[gi, gj] = pt_flow[0] - pt_base[0]
            disp_y[gi, gj] = pt_flow[1] - pt_base[1]

    H_final = initial_H.copy().astype(np.float32)
    H_final = H_final / H_final[2, 2]

    median_disp = np.sqrt(disp_x**2 + disp_y**2)
    logger.info(f"Flow WarpField: grid {grid_w}x{grid_h}, "
                f"mean |disp|={median_disp.mean():.1f}px, "
                f"med |disp|={np.median(median_disp):.1f}px")

    wf = WarpField(
        mode=1,
        homography=H_final,
        disp_grid_x=disp_x,
        disp_grid_y=disp_y,
        grid_cell_size=cell,
        image_shape=(H, W),
    )
    return wf


def refine_warpfield_with_flow(
    wf: WarpField,
    ref_gray: np.ndarray,
    src_gray: np.ndarray,
    config: LumenConfig,
    scales: list[int] | None = None,
) -> WarpField:
    """Multi-pass coarse-to-fine DIS optical flow refinement.

    Each pass:
    1. Evaluate current WarpField → dense sampling grid
    2. Apply to get roughly-aligned secondary via F.grid_sample
    3. Run DIS optical flow to measure residual
    4. Compose DIS flow with sampling grid (exact, no approximation)

    Multiple passes at progressively finer scales catch residuals that
    coarser passes missed. Default: [4, 2] = 1/4 then 1/2 resolution.

    The composed grid is stored as wf.dense_grid and returned directly by
    evaluate_grid(), bypassing the homography + displacement grid path.
    """
    if scales is None:
        scales = [4, 2]  # coarse → fine

    H_img, W_img = ref_gray.shape[:2]
    device = config.device

    for pass_idx, scale in enumerate(scales):
        # 1. Evaluate current WarpField → dense sampling grid
        current_grid = wf.evaluate_grid(H_img, W_img, device)  # (1, H, W, 2)

        # 2. Apply to get roughly-aligned secondary
        src_t = torch.from_numpy(src_gray).float().unsqueeze(0).unsqueeze(0).to(device)
        rough = F.grid_sample(src_t, current_grid, mode="bilinear",
                              padding_mode="zeros", align_corners=True)
        rough_np = rough[0, 0].cpu().numpy()
        del src_t, rough

        # 3. Compute DIS flow at current scale
        h_s, w_s = H_img // scale, W_img // scale
        ref_s = cv2.resize(ref_gray, (w_s, h_s))
        rough_s = cv2.resize(rough_np, (w_s, h_s))
        ref_u8 = (np.clip(ref_s, 0, 1) * 255).astype(np.uint8)
        rough_u8 = (np.clip(rough_s, 0, 1) * 255).astype(np.uint8)

        # MEDIUM preset for coarse pass, FAST for fine (smaller residual)
        if scale >= 4:
            preset = cv2.DISOPTICAL_FLOW_PRESET_MEDIUM
            var_iters = 5
        else:
            preset = cv2.DISOPTICAL_FLOW_PRESET_FAST
            var_iters = 3
        dis = cv2.DISOpticalFlow_create(preset)
        dis.setVariationalRefinementIterations(var_iters)
        flow_small = dis.calc(ref_u8, rough_u8, None)  # (h_s, w_s, 2)

        # Border mask — exclude regions where pre-warp has no data
        border_mask = (rough_np > 0.01).astype(np.uint8)
        # Erode borders for refinement passes to avoid edge artifacts
        if pass_idx > 0:
            erode_k = max(16 // scale, 4)
            border_mask = cv2.erode(border_mask, np.ones((erode_k, erode_k), np.uint8))
        border_small = cv2.resize(border_mask.astype(np.float32), (w_s, h_s)) > 0.5

        flow_mag = np.sqrt(flow_small[..., 0]**2 + flow_small[..., 1]**2) * scale
        # Tighter limit for refinement passes — they should only fix small residuals
        max_flow = 100.0 if pass_idx == 0 else 40.0
        valid_flow = border_small & (flow_mag < max_flow)
        if valid_flow.any():
            med = np.median(flow_mag[valid_flow])
            mean = flow_mag[valid_flow].mean()
            p90 = np.percentile(flow_mag[valid_flow], 90)
            logger.info(f"DIS pass {pass_idx + 1} (1/{scale}, {w_s}x{h_s}): "
                        f"flow med={med:.1f}px, mean={mean:.1f}px, p90={p90:.1f}px (full res)")
        else:
            logger.warning(f"DIS pass {pass_idx + 1} (1/{scale}): no valid flow")
            continue

        # Zero out flow in invalid regions
        invalid = ~valid_flow
        flow_small[invalid, 0] = 0.0
        flow_small[invalid, 1] = 0.0

        # 4. Upsample flow to full resolution and compose with current grid
        flow_full = cv2.resize(flow_small, (W_img, H_img),
                               interpolation=cv2.INTER_LINEAR) * scale

        # Build lookup: new_grid[y,x] = current_grid[y + fy, x + fx]
        yy = torch.arange(H_img, dtype=torch.float32, device=device)
        xx = torch.arange(W_img, dtype=torch.float32, device=device)
        yy, xx = torch.meshgrid(yy, xx, indexing="ij")

        flow_x = torch.from_numpy(flow_full[..., 0]).float().to(device)
        flow_y = torch.from_numpy(flow_full[..., 1]).float().to(device)

        lookup_x = (xx + flow_x) / (W_img - 1) * 2.0 - 1.0
        lookup_y = (yy + flow_y) / (H_img - 1) * 2.0 - 1.0
        lookup_grid = torch.stack([lookup_x, lookup_y], dim=-1).unsqueeze(0)

        # Remap current_grid channels through the lookup
        cur_x = current_grid[..., 0:1].permute(0, 3, 1, 2)  # (1, 1, H, W)
        cur_y = current_grid[..., 1:2].permute(0, 3, 1, 2)
        new_x = F.grid_sample(cur_x, lookup_grid, mode="bilinear",
                              padding_mode="border", align_corners=True)
        new_y = F.grid_sample(cur_y, lookup_grid, mode="bilinear",
                              padding_mode="border", align_corners=True)
        new_grid = torch.cat([new_x, new_y], dim=1).permute(0, 2, 3, 1)

        wf.dense_grid = new_grid.cpu()

        del current_grid, lookup_grid, new_x, new_y, cur_x, cur_y, flow_x, flow_y

    logger.info(f"Multi-pass DIS: {len(scales)} passes complete, grid {W_img}x{H_img}")
    return wf


def process_camera_pair(
    ref_gray: np.ndarray,
    src_gray: np.ndarray,
    features: list[FeaturePoint],
    initial_H: np.ndarray,
    config: LumenConfig,
) -> WarpField:
    """Build warp field for one camera pair: sparse NCC + dense flow refinement.

    Pipeline:
    1. 6-level pyramid NCC matching → F-matrix RANSAC → sparse WarpField
    2. Apply WarpField to roughly align secondary
    3. DIS optical flow measures the residual
    4. Refine displacement grid with flow residual

    Args:
        ref_gray: grayscale float32 [0,1] reference
        src_gray: grayscale float32 [0,1] secondary
        features: Harris features on reference
        initial_H: calibration homography (ref→src)
        config: LumenConfig

    Returns:
        WarpField for warping secondary to reference frame
    """
    H_img, W_img = ref_gray.shape[:2]

    # Step 1: 6-level pyramid NCC matching
    matches = ncc_match_pyramid(ref_gray, src_gray, features, config, initial_H)

    if len(matches) < config.min_ransac_points:
        logger.warning(f"Only {len(matches)} matches, using calibration-only warp")
        H_final = initial_H.copy().astype(np.float32)
        wf = WarpField(
            mode=1,
            homography=H_final / H_final[2, 2],
            image_shape=(H_img, W_img),
            grid_cell_size=config.grid_cell_size,
        )
    else:
        # Step 2: F-matrix RANSAC filtering
        filtered = filter_matches_fundamental(matches, config)

        # Step 3: Build initial WarpField (calibration H + sparse displacement)
        wf = build_warpfield(filtered, initial_H, (H_img, W_img), config)

    # Step 4: Refine with dense optical flow
    wf = refine_warpfield_with_flow(wf, ref_gray, src_gray, config)

    return wf
