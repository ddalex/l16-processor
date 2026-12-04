"""CUDA-accelerated multi-sensor fusion with robust alignment.

This module provides high-quality image fusion for L16 sensor groups using:
- Feature-based homography alignment (handles perspective/parallax)
- CUDA-accelerated processing via PyTorch
- Laplacian pyramid blending for seamless fusion
- Weighted averaging based on local sharpness

Key improvements:
1. Homography alignment handles perspective distortion from parallax
2. Feature matching is more robust than optical flow for large displacements
3. Laplacian pyramid preserves local contrast
4. CUDA parallelization for speed
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Literal

import cv2
import kornia
import numpy as np
import torch
import torch.nn.functional as F

from l16processor.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class FusionConfig:
    """Configuration for CUDA fusion."""

    # Alignment
    alignment_method: Literal["homography", "affine", "translation"] = "homography"
    feature_detector: Literal["orb", "sift", "akaze", "loftr"] = "loftr"
    max_features: int = 5000
    match_ratio: float = 0.8  # Lowe's ratio test threshold
    ransac_threshold: float = 5.0

    # Fusion
    use_laplacian_pyramid: bool = True
    pyramid_levels: int = 5
    use_sharpness_weights: bool = True
    # [ (cx, cy) ] for each sensor, reference is first. Used for RANSAC priors.
    sensor_principal_points: list[tuple[float, float]] | None = None
    # Fuse luminance only and use reference's chrominance (avoids color averaging)
    luminance_only_fusion: bool = False  # Disabled - use color-matched RGB fusion instead

    # Flow refinement (corrects residual parallax after homography)
    use_flow_refinement: bool = True
    flow_refinement_scale: float = 0.25  # Downscale factor for Farneback (0.25 = 1/4 res)

    # Resolution
    fusion_scale: float = 1.0  # Scale factor for output (2.0 = 2x resolution)

    # Processing
    device: str = "cuda"
    num_workers: int = 4  # Parallel feature extraction

    # --- AutoResearcher experiment axes ---
    # alpha=1.0: pure sharpness weights; alpha=0.0: pure noise-model weights
    alpha: float = 1.0
    # Divide each warped image by its calibration relative_brightness before fusion
    brightness_norm: bool = False
    # Noise model for inverse-variance weights: "flat"=gain-only, "poisson"=gain/signal
    noise_model: str = "flat"
    # Total sensor gain (analog*digital) per camera, same order as images passed to fusion
    camera_gains: list[float] | None = None
    # relative_brightness per camera from factory calibration (applied when brightness_norm=True)
    camera_brightness: list[float] | None = None

    # --- Ghosting suppression axes ---
    # Photometric consistency sigma: suppress cameras with diff > sigma vs reference.
    # None = disabled; 0.05 is a good starting point (~5% brightness disagreement).
    consistency_sigma: float | None = None
    # Dilate reference-image edges by this many pixels and zero secondary camera weights there.
    # 0 = disabled; 8 is a good starting point.
    edge_mask_radius: int = 0
    # Sobel gradient threshold for edge detection (sRGB units [0, 1])
    edge_mask_threshold: float = 0.05

    # --- Geometry / flow refinement axes ---
    # Dense optical flow refinement applied after homography warp to correct
    # residual per-pixel parallax. Options:
    #   "none"    — no flow refinement (current default, rotation-H only)
    #   "dis"     — OpenCV DIS optical flow (fast, no model, corrects ~0-80px residuals)
    #   "ufm"     — UFM semantic flow (robust, handles repetitive textures)
    #   "ufm+dis" — UFM coarse + DIS sub-pixel (Lumen's own architecture)
    flow_refinement: str = "none"
    # Max flow magnitude (pixels) to accept from DIS; larger vectors are clamped.
    # 300px allows DIS pyramid to converge for near-field keyboard parallax (cam3/cam4: 264-302px)
    dis_max_flow: float = 300.0

    # Depth-adaptive parallax masking using Depth Anything V2 on the reference camera.
    # Suppresses secondary camera contributions at pixels where predicted parallax exceeds
    # this threshold (meaning DIS cannot reliably correct the remaining misalignment).
    # None = disabled. Typical value: dis_max_flow + 20% safety margin (e.g. 360px).
    depth_mask_max_parallax: float | None = None
    # Per-camera baseline from reference camera in mm (one entry per secondary camera).
    # Computed from calibration translation vectors. None = depth masking will be skipped.
    camera_baselines_mm: list[float] | None = None
    # Reference camera focal length in pixels (for depth mask parallax computation).
    focal_px: float = 3376.0
    # Optional epipolar filtering of DIS flow using calibrated rig geometry
    epipolar_flow_filter: bool = False
    epipolar_max_err_px: float = 2.5
    # Optional per-camera (K_ref_canvas, K_sec_canvas, R_rel, t_rel) for secondary cameras
    epipolar_geometries: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] | None = None


class ModelCache:
    """Singleton cache for heavy GPU models."""
    _loftr: kornia.feature.LoFTR | None = None
    _raft = None
    _ufm = None

    @classmethod
    def get_loftr(cls, device: str) -> kornia.feature.LoFTR:
        if cls._loftr is None:
            logger.info("Loading LoFTR model to GPU...")
            cls._loftr = kornia.feature.LoFTR(pretrained="outdoor").to(device)
        return cls._loftr

    @classmethod
    def get_raft(cls, device: str):
        if cls._raft is None:
            from torchvision.models.optical_flow import raft_large, Raft_Large_Weights
            logger.info("Loading RAFT optical flow model to GPU...")
            weights = Raft_Large_Weights.DEFAULT
            cls._raft = raft_large(weights=weights, progress=False).to(device).eval()
        return cls._raft

    @classmethod
    def get_ufm(cls, device: str):
        if cls._ufm is None:
            from uniflowmatch.models.ufm import UniFlowMatchClassificationRefinement
            logger.info("Loading UFM-Refine model to GPU...")
            cls._ufm = UniFlowMatchClassificationRefinement.from_pretrained(
                "infinity1096/UFM-Refine"
            ).to(device).eval()
        return cls._ufm

    @classmethod
    def clear_ufm(cls):
        """Unload UFM model from GPU to free memory."""
        if cls._ufm is not None:
            del cls._ufm
            cls._ufm = None


def _to_tensor(img: np.ndarray, device: str = "cuda") -> torch.Tensor:
    """Convert numpy image to GPU tensor (B, C, H, W)."""
    if len(img.shape) == 2:
        img = img[:, :, np.newaxis]
    # (H, W, C) -> (1, C, H, W)
    t = torch.from_numpy(img.astype(np.float32)).permute(2, 0, 1).unsqueeze(0)
    return t.to(device)


def _to_numpy(t: torch.Tensor) -> np.ndarray:
    """Convert GPU tensor to numpy image (H, W, C)."""
    # (1, C, H, W) -> (H, W, C)
    img = t.squeeze(0).permute(1, 2, 0).cpu().numpy()
    if img.shape[2] == 1:
        img = img[:, :, 0]
    return img


def warp_perspective_cuda(
    tensor: torch.Tensor,
    H: torch.Tensor,
    dsize: tuple[int, int],
    flags: str = 'bilinear',
    border_mode: str = 'zeros',
    align_corners: bool = True
) -> torch.Tensor:
    """Warp a tensor using a homography matrix on the GPU via Kornia.

    Args:
        tensor: Input tensor (B, C, H, W)
        H: Homography matrix (B, 3, 3)
        dsize: Output size (height, width)
        flags: Interpolation mode ('bilinear', 'nearest')
        border_mode: Padding mode ('zeros', 'border', 'reflection')
        align_corners: Interpolation alignment flag

    Returns:
        Warped tensor (B, C, dsize[0], dsize[1])
    """
    return kornia.geometry.transform.warp_perspective(
        tensor, H, dsize, mode=flags, padding_mode=border_mode, align_corners=align_corners
    )


def rgb_to_ycbcr_cuda(rgb_tensor: torch.Tensor) -> torch.Tensor:
    """Convert RGB tensor to YCbCr on GPU.
    
    Args:
        rgb_tensor: (B, 3, H, W) tensor in [0, 1]
        
    Returns:
        (B, 3, H, W) tensor (Y, Cb, Cr)
    """
    # Weights for BT.601
    weight = torch.tensor([
        [0.299, 0.587, 0.114],
        [-0.168736, -0.331264, 0.5],
        [0.5, -0.418688, -0.081312]
    ], device=rgb_tensor.device, dtype=rgb_tensor.dtype).view(3, 3, 1, 1)
    
    # 2D Conv applies the matrix multiplication across all pixels instantly
    ycbcr = F.conv2d(rgb_tensor, weight)
    return ycbcr


def ycbcr_to_rgb_cuda(ycbcr_tensor: torch.Tensor) -> torch.Tensor:
    """Convert YCbCr tensor to RGB on GPU.
    
    Args:
        ycbcr_tensor: (B, 3, H, W) tensor (Y, Cb, Cr)
        
    Returns:
        (B, 3, H, W) RGB tensor in [0, 1]
    """
    # Inverse of BT.601 matrix
    weight = torch.tensor([
        [1.0, 0.0, 1.402],
        [1.0, -0.344136, -0.714136],
        [1.0, 1.772, 0.0]
    ], device=ycbcr_tensor.device, dtype=ycbcr_tensor.dtype).view(3, 3, 1, 1)
    
    rgb = F.conv2d(ycbcr_tensor, weight)
    return torch.clamp(rgb, 0.0, 1.0)


def color_match_cuda(source: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """Match the color distribution of source to reference using mean/std on GPU.

    Args:
        source: Source image tensor (B, C, H, W)
        reference: Reference image tensor (B, C, H, W)

    Returns:
        Color-matched source tensor
    """
    matched = torch.empty_like(source)
    for c in range(source.shape[1]):
        # Calculate stats per channel (assuming B=1 for simplicity, or iterate batch)
        # For multi-batch, we'd need to keep dim 0.
        # Assuming B=1 here as per our pipeline usage.
        src_ch = source[:, c, :, :]
        ref_ch = reference[:, c, :, :]
        
        src_mean = src_ch.mean()
        src_std = src_ch.std() + 1e-6
        ref_mean = ref_ch.mean()
        ref_std = ref_ch.std() + 1e-6
        
        matched[:, c, :, :] = (src_ch - src_mean) * (ref_std / src_std) + ref_mean
        
    return torch.clamp(matched, 0.0, 1.0)


def srgb_gamma_to_linear(rgb: torch.Tensor) -> torch.Tensor:
    """Convert sRGB gamma-encoded values to linear sRGB.

    Args:
        rgb: (B, C, H, W) tensor in [0, 1] sRGB gamma space

    Returns:
        (B, C, H, W) tensor in linear sRGB space
    """
    # Piecewise sRGB transfer function inverse
    linear = torch.where(
        rgb <= 0.04045,
        rgb / 12.92,
        torch.pow((rgb + 0.055) / 1.055, 2.4),
    )
    return linear


def linear_to_srgb_gamma(linear: torch.Tensor) -> torch.Tensor:
    """Convert linear sRGB to sRGB gamma-encoded values.

    Args:
        linear: (B, C, H, W) tensor in linear sRGB space

    Returns:
        (B, C, H, W) tensor in [0, 1] sRGB gamma space
    """
    linear = torch.clamp(linear, 0.0, 1.0)
    gamma = torch.where(
        linear <= 0.0031308,
        linear * 12.92,
        1.055 * torch.pow(linear, 1.0 / 2.4) - 0.055,
    )
    return gamma


def linear_srgb_to_oklab_cuda(rgb: torch.Tensor) -> torch.Tensor:
    """Convert linear sRGB to Oklab color space on GPU.

    Args:
        rgb: (B, 3, H, W) tensor in linear sRGB [0, 1]

    Returns:
        (B, 3, H, W) tensor in Oklab (L, a, b)
    """
    device = rgb.device
    # M1: linear sRGB -> LMS (approximate cone responses)
    M1 = torch.tensor([
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ], device=device, dtype=rgb.dtype).view(3, 3, 1, 1)

    # M2: cube-root LMS -> Oklab
    M2 = torch.tensor([
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ], device=device, dtype=rgb.dtype).view(3, 3, 1, 1)

    lms = F.conv2d(rgb, M1)
    # Cube root (handle negatives gracefully)
    lms_g = torch.sign(lms) * torch.pow(torch.abs(lms) + 1e-10, 1.0 / 3.0)
    lab = F.conv2d(lms_g, M2)
    return lab


def oklab_to_linear_srgb_cuda(lab: torch.Tensor) -> torch.Tensor:
    """Convert Oklab color space to linear sRGB on GPU.

    Args:
        lab: (B, 3, H, W) tensor in Oklab (L, a, b)

    Returns:
        (B, 3, H, W) tensor in linear sRGB [0, 1]
    """
    device = lab.device
    # Inverse M2: Oklab -> cube-root LMS
    M2_inv = torch.tensor([
        [1.0, 0.3963377774, 0.2158037573],
        [1.0, -0.1055613458, -0.0638541728],
        [1.0, -0.0894841775, -1.2914855480],
    ], device=device, dtype=lab.dtype).view(3, 3, 1, 1)

    # Inverse M1: LMS -> linear sRGB
    M1_inv = torch.tensor([
        [4.0767416621, -3.3077115913, 0.2309699292],
        [-1.2684380046, 2.6097574011, -0.3413193965],
        [-0.0041960863, -0.7034186147, 1.7076147010],
    ], device=device, dtype=lab.dtype).view(3, 3, 1, 1)

    lms_g = F.conv2d(lab, M2_inv)
    lms = lms_g ** 3
    rgb = F.conv2d(lms, M1_inv)
    return rgb


# ── UFM-based alignment (Lumen architecture) ─────────────────────────────


def homography_from_calibration(calib_entry: dict, K_ref: np.ndarray) -> np.ndarray:
    """Compute homography from calibrated geometry (R, K per camera pair).

    Follows Lumen's calibration bootstrap: H = K_ref @ R @ K_sec_inv.
    Translation is omitted (handled by UFM dense flow refinement).

    Args:
        calib_entry: dict with 'R_matrix', 'K_sec', 'is_rotated_180'
        K_ref: 3x3 reference camera intrinsics

    Returns:
        H: 3x3 homography mapping secondary -> reference pixels
    """
    R = np.array(calib_entry['R_matrix'], dtype=np.float64)
    K_sec = np.array(calib_entry['K_sec'], dtype=np.float64)
    K_ref_64 = K_ref.astype(np.float64)

    H = K_ref_64 @ R @ np.linalg.inv(K_sec)
    return (H / H[2, 2]).astype(np.float32)


def compute_dense_flow_ufm(
    source: torch.Tensor,
    reference: torch.Tensor,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute dense flow from source to reference using UFM.

    Args:
        source: (1, 3, H, W) coarse-warped secondary image, float [0, 1]
        reference: (1, 3, H, W) reference image, float [0, 1]
        device: CUDA device

    Returns:
        flow: (1, 2, H, W) dense flow field in pixels (displacement)
        covisibility: (1, 1, H, W) mask of visible regions [0, 1]
    """
    model = ModelCache.get_ufm(device)

    # UFM's predict_correspondences_batched accepts (H, W, 3) uint8 or float32
    # Convert from (1, 3, H, W) BCHW float -> (H, W, 3) HWC uint8
    src_hwc = (source[0].permute(1, 2, 0).clamp(0, 1) * 255).to(torch.uint8)
    ref_hwc = (reference[0].permute(1, 2, 0).clamp(0, 1) * 255).to(torch.uint8)

    with torch.no_grad():
        result = model.predict_correspondences_batched(
            source_image=src_hwc,
            target_image=ref_hwc,
        )

    # result.flow.flow_output: (B, 2, H, W) pixel displacement
    flow = result.flow.flow_output  # (1, 2, H, W)

    # result.covisibility.mask: (B, H, W) probability [0, 1]
    covis = result.covisibility.mask.unsqueeze(1)  # (1, 1, H, W)

    return flow.to(device), covis.to(device)


def align_with_calibration_and_ufm(
    secondary: torch.Tensor,
    reference: torch.Tensor,
    H_calib: np.ndarray,
    canvas_size: tuple[int, int],
    device: str = "cuda",
    use_ufm: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Full alignment: calibration warp -> UFM dense flow -> final warped image.

    Follows Lumen's architecture:
      1. Calibration homography (coarse global alignment)
      2. UFM dense flow (sub-pixel residual correction + covisibility)

    Args:
        secondary: (1, 3, H, W) undistorted secondary image
        reference: (1, 3, H, W) undistorted reference image
        H_calib: 3x3 calibration homography (secondary -> reference)
        canvas_size: (H, W) output size
        device: CUDA device
        use_ufm: if False, skip UFM refinement (calibration H only)

    Returns:
        warped: (1, 3, H, W) aligned secondary image
        covisibility: (1, 1, H, W) visibility mask [0, 1]
    """
    H_out, W_out = canvas_size

    # Step 1: Warp secondary to reference frame using calibration H
    H_tensor = torch.tensor(H_calib, dtype=torch.float32, device=device).unsqueeze(0)
    coarse_warped = kornia.geometry.transform.warp_perspective(
        secondary, H_tensor, (H_out, W_out),
        mode='bilinear', padding_mode='zeros', align_corners=True,
    )

    if not use_ufm:
        # No UFM: covisibility = non-zero pixels
        covis = (coarse_warped.mean(dim=1, keepdim=True) > 0.01).float()
        return coarse_warped, covis

    # Step 2: UFM dense flow from coarse-warped -> reference
    flow, covis = compute_dense_flow_ufm(coarse_warped, reference, device)

    # Step 3: Apply flow via grid_sample
    grid_y, grid_x = torch.meshgrid(
        torch.arange(H_out, device=device, dtype=torch.float32),
        torch.arange(W_out, device=device, dtype=torch.float32),
        indexing='ij',
    )
    # UFM flow points source → target (coarse_warped → reference).
    # grid_sample needs target → source: subtract flow to invert.
    warp_x = grid_x - flow[0, 0]  # (H, W)
    warp_y = grid_y - flow[0, 1]  # (H, W)

    # Normalize to [-1, 1] for grid_sample
    warp_x = 2.0 * warp_x / (W_out - 1) - 1.0
    warp_y = 2.0 * warp_y / (H_out - 1) - 1.0
    grid = torch.stack([warp_x, warp_y], dim=-1).unsqueeze(0)  # (1, H, W, 2)

    warped = F.grid_sample(
        coarse_warped, grid,
        mode='bicubic', padding_mode='zeros', align_corners=True,
    )

    # Zero out covisibility where the coarse warp had no data
    coarse_valid = (coarse_warped.mean(dim=1, keepdim=True) > 0.01).float()
    covis = covis * coarse_valid

    return warped, covis


def align_ufm_then_dis(
    secondary: torch.Tensor,
    reference: torch.Tensor,
    H_calib: np.ndarray,
    canvas_size: tuple[int, int],
    device: str = "cuda",
    dis_scales: list[int] | None = None,
    dis_max_flow: float = 30.0,
    return_grid: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Three-stage alignment: calibration H -> UFM dense flow -> DIS refinement.

    Combines UFM's semantic robustness (DINOv2-based, handles repetitive textures)
    with DIS's full-resolution sub-pixel precision. UFM provides a coarse semantic
    flow (internally at ~560x420), then DIS refines small residuals at full resolution.
    Since DIS only needs to find 0-3px residuals after UFM, it works reliably even
    on repetitive textures that defeat standalone DIS.

    All transformations are composed into a single sampling grid to avoid
    cumulative interpolation blur (only one bicubic resample from the original
    secondary image).

    Args:
        secondary: (1, 3, H, W) undistorted secondary image
        reference: (1, 3, H, W) undistorted reference image
        H_calib: 3x3 calibration homography (secondary -> reference)
        canvas_size: (H, W) output size
        device: CUDA device
        dis_scales: DIS resolution scales (default [2] = half resolution)
        dis_max_flow: max DIS flow magnitude in full-res pixels (default 10)
        return_grid: if True, also return the composed sampling grid

    Returns:
        warped: (1, 3, H, W) aligned secondary image
        covisibility: (1, 1, H, W) visibility mask [0, 1]
        grid (optional): (1, H, W, 2) sampling grid in normalized [-1,1] coords
            mapping output pixels to secondary source pixels (only if return_grid=True)
    """
    if dis_scales is None:
        dis_scales = [4, 2]

    H_out, W_out = canvas_size
    H_sec, W_sec = secondary.shape[2], secondary.shape[3]

    # --- Stage 1: Build calibration homography grid ---
    # H_calib maps secondary -> reference. Invert to get ref -> secondary mapping.
    H_inv = np.linalg.inv(H_calib).astype(np.float32)
    H_inv_t = torch.tensor(H_inv, device=device, dtype=torch.float32)

    grid_y, grid_x = torch.meshgrid(
        torch.arange(H_out, device=device, dtype=torch.float32),
        torch.arange(W_out, device=device, dtype=torch.float32),
        indexing='ij',
    )

    # Apply H_inv: for each output (ref) pixel, find the secondary source pixel
    sw = H_inv_t[2, 0] * grid_x + H_inv_t[2, 1] * grid_y + H_inv_t[2, 2]
    sx = (H_inv_t[0, 0] * grid_x + H_inv_t[0, 1] * grid_y + H_inv_t[0, 2]) / sw
    sy = (H_inv_t[1, 0] * grid_x + H_inv_t[1, 1] * grid_y + H_inv_t[1, 2]) / sw

    # Normalize to [-1, 1] for grid_sample on secondary image
    sx_norm = 2.0 * sx / (W_sec - 1) - 1.0
    sy_norm = 2.0 * sy / (H_sec - 1) - 1.0
    h_grid = torch.stack([sx_norm, sy_norm], dim=-1).unsqueeze(0)  # (1, H, W, 2)

    # Coarse H-warped result (used only as UFM input, bilinear is fine)
    coarse_warped = F.grid_sample(
        secondary, h_grid, mode='bilinear', padding_mode='zeros', align_corners=True,
    )

    # --- Stage 2: UFM dense flow ---
    flow, covis = compute_dense_flow_ufm(coarse_warped, reference, device)

    # UFM flow: source (coarse_warped) -> target (reference) displacement.
    # For grid_sample: output (ref) pixel (x,y) samples coarse_warped at (x - fx, y - fy).
    # Compose with H grid: look up h_grid at UFM-corrected positions.
    lookup_px_x = grid_x - flow[0, 0]  # pixel coords in coarse_warped frame
    lookup_px_y = grid_y - flow[0, 1]

    # Normalize for looking up h_grid (which covers the output canvas)
    lookup_norm_x = 2.0 * lookup_px_x / (W_out - 1) - 1.0
    lookup_norm_y = 2.0 * lookup_px_y / (H_out - 1) - 1.0
    ufm_lookup = torch.stack([lookup_norm_x, lookup_norm_y], dim=-1).unsqueeze(0)

    # Compose: sample the H grid at UFM-corrected positions -> direct output-to-secondary mapping
    hg_x = h_grid[..., 0:1].permute(0, 3, 1, 2)  # (1, 1, H, W)
    hg_y = h_grid[..., 1:2].permute(0, 3, 1, 2)
    composed_x = F.grid_sample(hg_x, ufm_lookup, mode='bilinear', padding_mode='border', align_corners=True)
    composed_y = F.grid_sample(hg_y, ufm_lookup, mode='bilinear', padding_mode='border', align_corners=True)
    current_grid = torch.cat([composed_x, composed_y], dim=1).permute(0, 2, 3, 1)  # (1, H, W, 2)

    # UFM-warped result (single interpolation from original secondary)
    ufm_warped = F.grid_sample(
        secondary, current_grid, mode='bicubic', padding_mode='zeros', align_corners=True,
    )

    # --- Stage 3: DIS refinement ---
    # Convert to grayscale for DIS
    ref_gray_np = reference.mean(dim=1)[0].cpu().numpy()
    cur_gray_np = ufm_warped.mean(dim=1)[0].cpu().numpy()

    for pass_idx, scale in enumerate(dis_scales):
        h_s, w_s = H_out // scale, W_out // scale
        ref_s = cv2.resize(ref_gray_np, (w_s, h_s))
        cur_s = cv2.resize(cur_gray_np, (w_s, h_s))
        ref_u8 = (np.clip(ref_s, 0, 1) * 255).astype(np.uint8)
        cur_u8 = (np.clip(cur_s, 0, 1) * 255).astype(np.uint8)

        # DIS optical flow: ref -> currently-warped
        # Coarse passes (scale>=4): MEDIUM preset, 5 variational iterations
        # Mid passes (scale=2): FAST preset, 3 variational iterations
        # Fine passes (scale=1): MEDIUM preset, 7 variational iterations
        #   Fine pass needs accuracy since it corrects sub-pixel residuals
        if scale >= 4:
            preset = cv2.DISOPTICAL_FLOW_PRESET_MEDIUM
            var_iters = 5
        elif scale == 1:
            preset = cv2.DISOPTICAL_FLOW_PRESET_MEDIUM
            var_iters = 7
        else:
            preset = cv2.DISOPTICAL_FLOW_PRESET_FAST
            var_iters = 3
        dis = cv2.DISOpticalFlow_create(preset)
        dis.setVariationalRefinementIterations(var_iters)
        flow_small = dis.calc(ref_u8, cur_u8, None)  # (h_s, w_s, 2)

        # Flow magnitude in full-res pixels
        flow_mag = np.sqrt(flow_small[..., 0]**2 + flow_small[..., 1]**2) * scale

        # Validity: within max_flow (tighter for fine passes to avoid wrong matches)
        # and where warp has data
        pass_max_flow = min(dis_max_flow, 8.0) if scale == 1 else dis_max_flow
        border_valid = cur_s > 0.01
        valid_flow = border_valid & (flow_mag < pass_max_flow)

        if valid_flow.any():
            med = np.median(flow_mag[valid_flow])
            mean = flow_mag[valid_flow].mean()
            p90 = np.percentile(flow_mag[valid_flow], 90)
            logger.info(
                f"DIS pass {pass_idx + 1} (1/{scale}, {w_s}x{h_s}): "
                f"flow med={med:.1f}px, mean={mean:.1f}px, p90={p90:.1f}px (full res)"
            )
        else:
            logger.warning(f"DIS pass {pass_idx + 1} (1/{scale}): no valid flow")
            continue

        # Zero out flow in invalid regions
        flow_small[~valid_flow, :] = 0.0

        # Smooth flow at fine scales to prevent high-frequency wobble
        # (DIS can produce per-pixel flow noise that distorts straight lines)
        if scale == 1:
            flow_small[..., 0] = cv2.GaussianBlur(flow_small[..., 0], (0, 0), sigmaX=3.0)
            flow_small[..., 1] = cv2.GaussianBlur(flow_small[..., 1], (0, 0), sigmaX=3.0)

        # Upsample to full resolution and compose with current_grid
        flow_full = cv2.resize(flow_small, (W_out, H_out), interpolation=cv2.INTER_LINEAR) * scale

        flow_fx = torch.from_numpy(flow_full[..., 0]).float().to(device)
        flow_fy = torch.from_numpy(flow_full[..., 1]).float().to(device)

        # DIS flow: for ref pixel (x,y), the warped pixel is at (x+fx, y+fy).
        # Compose: new_grid[y,x] = current_grid[y+fy, x+fx]
        dis_lookup_x = (grid_x + flow_fx) / (W_out - 1) * 2.0 - 1.0
        dis_lookup_y = (grid_y + flow_fy) / (H_out - 1) * 2.0 - 1.0
        dis_lookup = torch.stack([dis_lookup_x, dis_lookup_y], dim=-1).unsqueeze(0)

        cur_gx = current_grid[..., 0:1].permute(0, 3, 1, 2)  # (1, 1, H, W)
        cur_gy = current_grid[..., 1:2].permute(0, 3, 1, 2)
        new_gx = F.grid_sample(cur_gx, dis_lookup, mode='bilinear', padding_mode='border', align_corners=True)
        new_gy = F.grid_sample(cur_gy, dis_lookup, mode='bilinear', padding_mode='border', align_corners=True)
        current_grid = torch.cat([new_gx, new_gy], dim=1).permute(0, 2, 3, 1)

        # Re-warp for next pass (single interpolation from original secondary)
        cur_warped = F.grid_sample(
            secondary, current_grid, mode='bicubic', padding_mode='zeros', align_corners=True,
        )
        cur_gray_np = cur_warped.mean(dim=1)[0].cpu().numpy()

    # Final warped image from the composed grid
    warped = F.grid_sample(
        secondary, current_grid, mode='bicubic', padding_mode='zeros', align_corners=True,
    )

    # Mask covisibility where H warp had no data
    coarse_valid = (coarse_warped.mean(dim=1, keepdim=True) > 0.01).float()
    covis = covis * coarse_valid

    if return_grid:
        return warped, covis, current_grid
    return warped, covis


def compute_fusion_weights_with_covisibility(
    warped_images: list[torch.Tensor],
    covisibility_masks: list[torch.Tensor],
    reference_idx: int = 0,
) -> list[torch.Tensor]:
    """Compute per-pixel fusion weights: sharpness x covisibility x spatial bias.

    Args:
        warped_images: list of (1, 3, H, W) aligned images
        covisibility_masks: list of (1, 1, H, W) masks from UFM [0, 1]
        reference_idx: index of the reference image

    Returns:
        list of (1, 1, H, W) weight tensors, normalized to sum to 1.0
    """
    # Compute sharpness weights (existing function)
    sharpness = compute_sharpness_weights_cuda(warped_images)

    # Multiply by covisibility (reference gets mask=1.0 everywhere)
    for i in range(len(sharpness)):
        if i != reference_idx:
            sharpness[i] = sharpness[i] * covisibility_masks[i]

    # Re-normalize to sum to 1.0
    total = sum(sharpness)
    total = torch.clamp(total, min=1e-8)
    return [w / total for w in sharpness]


def refine_homography_with_features(
    source: np.ndarray,
    reference: np.ndarray,
    initial_H: np.ndarray,
    config: FusionConfig,
) -> tuple[np.ndarray, int]:
    """Refine a calibration-based homography using feature matching.

    Algorithm:
    1. Pre-warp source using initial_H
    2. Detect features between pre-warped source and reference (residual motion)
    3. Compute residual homography from those matches
    4. Return final_H = residual_H @ initial_H

    Args:
        source: Source image (H, W, 3) float32 [0, 1]
        reference: Reference image (H, W, 3) float32 [0, 1]
        initial_H: Initial homography estimate (3x3)
        config: Fusion configuration

    Returns:
        Tuple of (refined_H, inlier_count). If refinement fails,
        returns (initial_H, 0).
    """
    h, w = reference.shape[:2]
    device = config.device if torch.cuda.is_available() else "cpu"

    # Pre-warp source using initial_H
    source_t = _to_tensor(source, device)
    H_t = torch.from_numpy(initial_H.astype(np.float32)).to(device).unsqueeze(0)
    prewarped_t = warp_perspective_cuda(source_t, H_t, (h, w))
    prewarped = _to_numpy(prewarped_t)
    del source_t, prewarped_t

    # Find residual correspondences between pre-warped and reference
    src_pts, ref_pts = _detect_and_match_features(prewarped, reference, config)

    if src_pts is None or len(src_pts) < 4:
        logger.debug("Homography refinement: no features matched, using calibration H as-is")
        return initial_H, 0

    # Compute residual homography
    residual_H, mask = cv2.findHomography(src_pts, ref_pts, cv2.RANSAC, config.ransac_threshold)

    if residual_H is None:
        logger.debug("Homography refinement: RANSAC failed, using calibration H as-is")
        return initial_H, 0

    inliers = int(mask.sum())

    # Compose: final_H = residual_H @ initial_H
    final_H = (residual_H @ initial_H.astype(np.float64))
    final_H = (final_H / final_H[2, 2]).astype(np.float32)

    logger.debug(f"Homography refined with {inliers} inliers")
    return final_H, inliers


def refine_alignment_with_optical_flow(
    warped_tensor: torch.Tensor,
    reference_tensor: torch.Tensor,
    scale_factor: float = 0.25,
    max_flow_px: float = 60.0,
) -> torch.Tensor:
    """Refine a homography-warped image using RAFT dense optical flow.

    After the global homography gets a secondary image roughly aligned,
    this computes per-pixel dense flow via torchvision RAFT to correct
    residual parallax (depth-dependent displacement the homography cannot model).

    Runs entirely on GPU — no CPU roundtrip.

    Args:
        warped_tensor: Homography-warped image (1, C, H, W) on GPU
        reference_tensor: Reference image (1, C, H, W) on GPU
        scale_factor: Downscale for RAFT computation (0.25 = 1/4 res)
        max_flow_px: Maximum allowed flow magnitude in full-res pixels.
            Flow vectors exceeding this are clamped to prevent runaway warps.

    Returns:
        Flow-refined image tensor (1, C, H, W) on GPU
    """
    from torchvision.models.optical_flow import Raft_Large_Weights

    device = warped_tensor.device
    _, C, H, W = warped_tensor.shape

    model = ModelCache.get_raft(device)

    # Downscale for RAFT (full-res would be slow and OOM-risky)
    small_h = int(H * scale_factor)
    small_w = int(W * scale_factor)
    # RAFT requires dimensions divisible by 8 and >= 128px (16x8 correlation pyramid)
    small_h = max(128, (small_h // 8) * 8)
    small_w = max(128, (small_w // 8) * 8)

    # Ensure 3-channel RGB input for RAFT
    if C == 1:
        warped_rgb = warped_tensor.expand(-1, 3, -1, -1)
        ref_rgb = reference_tensor.expand(-1, 3, -1, -1)
    else:
        warped_rgb = warped_tensor
        ref_rgb = reference_tensor

    warped_small = F.interpolate(warped_rgb, size=(small_h, small_w), mode="bilinear", align_corners=False)
    ref_small = F.interpolate(ref_rgb, size=(small_h, small_w), mode="bilinear", align_corners=False)

    # Build validity mask on GPU: exclude zero-padded borders from homography warp
    validity = (warped_small.mean(dim=1, keepdim=True) > 0.01) & (ref_small.mean(dim=1, keepdim=True) > 0.01)
    # Erode validity mask to avoid border artifacts (3px kernel at small scale)
    validity_float = validity.float()
    erode_kernel = torch.ones(1, 1, 5, 5, device=device)
    validity_eroded = F.conv2d(validity_float, erode_kernel, padding=2)
    validity = validity_eroded >= erode_kernel.numel()  # Only keep pixels where entire 5x5 neighborhood is valid

    # RAFT expects uint8 [0,255] tensors; its transforms handle normalization
    warped_uint8 = (warped_small * 255).clamp(0, 255).to(torch.uint8)
    ref_uint8 = (ref_small * 255).clamp(0, 255).to(torch.uint8)

    transforms = Raft_Large_Weights.DEFAULT.transforms()
    warped_t, ref_t = transforms(warped_uint8, ref_uint8)

    with torch.no_grad():
        # RAFT returns list of flow predictions (one per iteration); last is most refined
        flow_predictions = model(warped_t, ref_t)
        flow_small = flow_predictions[-1]  # (1, 2, small_h, small_w)

    # Zero out flow in invalid regions (borders from homography warp)
    flow_small = flow_small * validity.float()

    # Upscale flow to full resolution and scale magnitudes
    inv_scale_h = H / small_h
    inv_scale_w = W / small_w
    flow_full = F.interpolate(flow_small, size=(H, W), mode="bilinear", align_corners=False)
    flow_full[:, 0] *= inv_scale_w
    flow_full[:, 1] *= inv_scale_h

    # Clamp flow magnitude to prevent runaway warps
    flow_mag = torch.sqrt(flow_full[:, 0:1] ** 2 + flow_full[:, 1:2] ** 2)
    clamp_mask = (flow_mag > max_flow_px).float()
    scale_down = torch.where(flow_mag > max_flow_px, max_flow_px / flow_mag.clamp(min=1e-6), torch.ones_like(flow_mag))
    flow_full = flow_full * scale_down

    # Build grid_sample grid: identity + normalized flow offsets
    y_coords = torch.linspace(-1.0, 1.0, H, device=device)
    x_coords = torch.linspace(-1.0, 1.0, W, device=device)
    grid_y, grid_x = torch.meshgrid(y_coords, x_coords, indexing="ij")
    identity_grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)  # (1, H, W, 2)

    # Convert pixel-space flow to normalized [-1,1] space
    flow_x = flow_full[:, 0, :, :] * 2.0 / max(W - 1, 1)
    flow_y = flow_full[:, 1, :, :] * 2.0 / max(H - 1, 1)
    flow_norm = torch.stack([flow_x, flow_y], dim=-1)  # (1, H, W, 2)

    grid = identity_grid + flow_norm

    # Apply flow refinement warp
    refined = F.grid_sample(
        warped_tensor, grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )

    # Log stats
    flow_mag_full = torch.sqrt(flow_full[:, 0] ** 2 + flow_full[:, 1] ** 2)
    valid_flow = flow_mag_full[flow_mag_full > 0.5]
    clamped_pct = clamp_mask.sum() / max(validity.float().sum(), 1) * 100
    if valid_flow.numel() > 0:
        logger.debug(
            f"RAFT flow refinement: mean={valid_flow.mean():.1f}px, "
            f"median={valid_flow.median():.1f}px, max={valid_flow.max():.1f}px, "
            f"clamped={clamped_pct:.1f}% (at {small_w}x{small_h}, max_flow={max_flow_px}px)"
        )
    else:
        logger.debug(
            f"RAFT flow refinement: 0 pixels > 0.5px, "
            f"clamped={clamped_pct:.1f}% (at {small_w}x{small_h}, max_flow={max_flow_px}px)"
        )

    return refined


def compute_global_canvas(
    images: list[np.ndarray],
    homographies: list[np.ndarray],
    scale: float = 1.0,
) -> tuple[tuple[int, int], list[np.ndarray]]:
    """Compute the size of a global canvas that can contain all warped images.

    Args:
        images: List of original images
        homographies: List of 3x3 homographies aligning each image to reference
        scale: Resolution scale factor (2.0 = 2x output resolution)

    Returns:
        Tuple of ((canvas_width, canvas_height), adjusted_homographies)
    """
    all_corners = []
    for img, H in zip(images, homographies):
        h, w = img.shape[:2]
        corners = np.array([
            [0, 0, 1],
            [w, 0, 1],
            [w, h, 1],
            [0, h, 1]
        ], dtype=np.float32).T

        warped_corners = H @ corners
        warped_corners /= warped_corners[2, :]
        all_corners.append(warped_corners[:2, :].T)

    all_corners_np = np.vstack(all_corners)
    min_x, min_y = np.min(all_corners_np, axis=0)
    max_x, max_y = np.max(all_corners_np, axis=0)

    # Calculate global dimensions with scale
    canvas_w = int(np.ceil((max_x - min_x) * scale))
    canvas_h = int(np.ceil((max_y - min_y) * scale))

    # Sanity check: cap canvas size at 12k*scale (approx 144MP at 1x) to prevent OOM
    MAX_CANVAS = int(12000 * scale)
    if canvas_w > MAX_CANVAS or canvas_h > MAX_CANVAS:
        logger.warning(f"Unstable canvas size detected ({canvas_w}x{canvas_h}). Clamping to {MAX_CANVAS}x{MAX_CANVAS}")
        canvas_w = min(canvas_w, MAX_CANVAS)
        canvas_h = min(canvas_h, MAX_CANVAS)
        min_x = np.clip(min_x, -MAX_CANVAS, MAX_CANVAS)
        min_y = np.clip(min_y, -MAX_CANVAS, MAX_CANVAS)

    # Build adjusted homographies: scale @ translation @ H
    translation = np.array([
        [1, 0, -min_x],
        [0, 1, -min_y],
        [0, 0, 1]
    ], dtype=np.float32)

    if scale != 1.0:
        S = np.array([
            [scale, 0, 0],
            [0, scale, 0],
            [0, 0, 1]
        ], dtype=np.float32)
        adjusted_homographies = [S @ translation @ H for H in homographies]
    else:
        adjusted_homographies = [translation @ H for H in homographies]

    logger.info(f"Computed global canvas: {canvas_w}x{canvas_h} (scale={scale:.1f}), offset: ({-min_x:.1f}, {-min_y:.1f})")
    return (canvas_w, canvas_h), adjusted_homographies


def compute_feathered_mask(h: int, w: int, feather_px: int = 100) -> np.ndarray:
    """Create a weight mask that feathers off near the image boundaries."""
    mask = np.ones((h, w), dtype=np.float32)
    # Create distance transform from edges
    # We can approximate this by creating gradients at the edges
    dist_h = np.minimum(np.arange(h), np.arange(h)[::-1])
    dist_w = np.minimum(np.arange(w), np.arange(w)[::-1])
    
    mask_h = np.clip(dist_h / feather_px, 0, 1).astype(np.float32)
    mask_w = np.clip(dist_w / feather_px, 0, 1).astype(np.float32)
    
    return mask_h[:, np.newaxis] * mask_w[np.newaxis, :]


def fuse_images_union_cuda(
    images: list[np.ndarray],
    config: FusionConfig | None = None,
) -> np.ndarray:
    """Fuse multiple images into a larger unified canvas using a full GPU pipeline.

    Args:
        images: List of RGB images (H, W, 3) as float32 [0, 1]
        config: Fusion configuration

    Returns:
        Large fused image (Canvas_H, Canvas_W, 3)
    """
    if config is None:
        config = FusionConfig()

    if len(images) <= 1:
        return images[0].copy() if images else np.zeros((1, 1, 3), dtype=np.float32)

    device = config.device if torch.cuda.is_available() else "cpu"
    
    # Pre-load images to GPU tensors to avoid multiple transfers
    logger.info(f"Transferring {len(images)} images to {device}...")
    image_tensors = [_to_tensor(img, device) for img in images]

    # 1. Estimate homographies relative to images[0] (CPU-GPU Hybrid)
    logger.info(f"Stitching {len(images)} images into union canvas...")
    homographies = [np.eye(3, dtype=np.float32)]
    
    for i in range(1, len(images)):
        H, _, _ = compute_homography_alignment(images[i], images[0], config, target_idx=i)
        if H is None:
            logger.warning(f"Alignment failed for image {i}, using identity")
            H = np.eye(3, dtype=np.float32)
        homographies.append(H.astype(np.float32))

    # 2. Compute global canvas (CPU)
    (canvas_w, canvas_h), adjusted_Hs = compute_global_canvas(images, homographies, scale=config.fusion_scale)

    # 3. Create global tensors for Laplacian blending
    warped_tensors = []
    
    logger.info("Warping images to global canvas for Laplacian blending...")

    # 4. Warp each image to the global canvas (GPU)
    for i, (img_tensor, H) in enumerate(zip(image_tensors, adjusted_Hs)):
        # Move homography to GPU
        H_tensor = torch.from_numpy(H).to(device).unsqueeze(0) # (1, 3, 3)
        
        # Warp image using Kornia
        warped_img_tensor = warp_perspective_cuda(
            img_tensor, H_tensor, (canvas_h, canvas_w), 
            flags='bilinear', border_mode='zeros'
        )
        
        warped_tensors.append(warped_img_tensor)

    # 4b. Optical flow refinement to correct residual parallax
    if config.use_flow_refinement and len(warped_tensors) > 1:
        logger.info("Refining alignment with dense optical flow...")
        ref_warped = warped_tensors[0]
        for i in range(1, len(warped_tensors)):
            warped_tensors[i] = refine_alignment_with_optical_flow(
                warped_tensors[i], ref_warped, config.flow_refinement_scale
            )

    # 5. Run the standard fusion pipeline on these global tensors
    # This uses the new spatial weighting logic
    logger.info("Computing spatial sharpness weights on global canvas")
    weights = compute_sharpness_weights_cuda(warped_tensors)
    
    if config.use_laplacian_pyramid:
        logger.info(f"Building Laplacian pyramids ({config.pyramid_levels} levels)")
        pyramids = [build_laplacian_pyramid_cuda(t, config.pyramid_levels) for t in warped_tensors]

        logger.info("Fusing pyramids")
        fused_pyramid = fuse_laplacian_pyramids_cuda(pyramids, weights)
        fused = collapse_laplacian_pyramid_cuda(fused_pyramid)
    else:
        # Simple weighted average
        fused = sum(t * w for t, w in zip(warped_tensors, weights))

    # Clamp and convert back
    fused = torch.clamp(fused, 0.0, 1.0)
    result = _to_numpy(fused)
    
    # Clear VRAM
    del image_tensors, warped_tensors, weights, fused
    if config.use_laplacian_pyramid:
        del pyramids, fused_pyramid
    torch.cuda.empty_cache()

    logger.info(f"Union fusion complete: {canvas_w}x{canvas_h}")
    return result


def compute_affine_alignment(
    source: np.ndarray,
    reference: np.ndarray,
    config: FusionConfig,
    target_idx: int | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None, int]:
    """Compute rigid affine transform (rotation, translation, uniform scale)."""
    h, w = reference.shape[:2]

    src_pts, ref_pts = _detect_and_match_features(source, reference, config, target_idx)
    
    if src_pts is None or len(src_pts) < 4:
        return None, None, 0

    affine_2x3, inliers_mask = cv2.estimateAffinePartial2D(
        src_pts, ref_pts, method=cv2.RANSAC, ransacReprojThreshold=config.ransac_threshold
    )

    if affine_2x3 is None:
        return None, None, 0

    inliers = int(inliers_mask.sum())
    H = np.eye(3, dtype=np.float32)
    H[:2, :] = affine_2x3.astype(np.float32)

    # GPU Warping for verification
    device = config.device if torch.cuda.is_available() else "cpu"
    source_t = _to_tensor(source, device)
    H_t = torch.from_numpy(H).to(device).unsqueeze(0)
    warped_t = warp_perspective_cuda(source_t, H_t, (h, w))
    warped = _to_numpy(warped_t)
    
    return H, warped, inliers


def compute_homography_alignment(
    source: np.ndarray,
    reference: np.ndarray,
    config: FusionConfig,
    target_idx: int | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None, int]:
    """Compute alignment between source and reference.

    Dispatches to specific method based on config.
    """
    if config.alignment_method == "affine":
        return compute_affine_alignment(source, reference, config, target_idx)
    
    # Fallback to standard homography (8-DoF)
    h, w = reference.shape[:2]

    src_pts, ref_pts = _detect_and_match_features(source, reference, config, target_idx)
    
    if src_pts is None or len(src_pts) < 4:
        # Try phase correlation as last resort
        src_u8 = (np.clip(source, 0, 1) * 255).astype(np.uint8)
        ref_u8 = (np.clip(reference, 0, 1) * 255).astype(np.uint8)
        src_gray = cv2.cvtColor(src_u8, cv2.COLOR_RGB2GRAY)
        ref_gray = cv2.cvtColor(ref_u8, cv2.COLOR_RGB2GRAY)
        H_phase = _try_phase_correlation(src_gray, ref_gray)
        if H_phase is not None:
            # GPU Warping
            device = config.device if torch.cuda.is_available() else "cpu"
            source_t = _to_tensor(source, device)
            H_t = torch.from_numpy(H_phase).to(device).unsqueeze(0)
            warped_t = warp_perspective_cuda(source_t, H_t, (h, w))
            warped = _to_numpy(warped_t)
            
            return H_phase, warped, -1
        return None, None, 0

    H, mask = cv2.findHomography(src_pts, ref_pts, cv2.RANSAC, config.ransac_threshold)

    if H is None:
        return None, None, 0

    inliers = int(mask.sum())

    # GPU Warping
    device = config.device if torch.cuda.is_available() else "cpu"
    source_t = _to_tensor(source, device)
    H_t = torch.from_numpy(H.astype(np.float32)).to(device).unsqueeze(0)
    warped_t = warp_perspective_cuda(source_t, H_t, (h, w))
    warped = _to_numpy(warped_t)
    
    return H, warped, inliers


def compute_gaussian_weight_mask(h: int, w: int, sigma_scale: float = 0.5) -> np.ndarray:
    """Create a center-biased Gaussian weight mask."""
    y = np.linspace(-1, 1, h)
    x = np.linspace(-1, 1, w)
    xv, yv = np.meshgrid(x, y)
    
    # Gaussian function: exp(-(x^2 + y^2) / (2*sigma^2))
    # sigma_scale controls the falloff. 0.5 means it falls to ~13% at edges.
    d2 = xv**2 + yv**2
    sigma2 = 2 * (sigma_scale**2)
    weights = np.exp(-d2 / sigma2)
    
    return weights.astype(np.float32)

def _detect_and_match_loftr(
    src_rgb: np.ndarray,
    ref_rgb: np.ndarray,
    config: FusionConfig,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Match features using LoFTR on GPU."""
    device = config.device if torch.cuda.is_available() else "cpu"
    
    # Load LoFTR model (Kornia handles weights)
    matcher = ModelCache.get_loftr(device)
    
    # Preprocess: convert to grayscale [0,1]
    # Input may be float [0,1] or uint8 [0,255] — normalize to [0,1]
    src_gray = cv2.cvtColor(src_rgb, cv2.COLOR_RGB2GRAY)
    ref_gray = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2GRAY)
    if src_gray.dtype == np.uint8:
        src_gray = src_gray / 255.0
    if ref_gray.dtype == np.uint8:
        ref_gray = ref_gray / 255.0
    src_t = _to_tensor(src_gray, device)
    ref_t = _to_tensor(ref_gray, device)
    
    # LoFTR works best on images that are multiples of 8 or 16
    # For speed, we might want to resize if images are huge
    scale_factor = 1.0
    if max(src_t.shape[2:]) > 1200:
        scale_factor = 1200 / max(src_t.shape[2:])
        src_t = F.interpolate(src_t, scale_factor=scale_factor, mode='bilinear', align_corners=False)
        ref_t = F.interpolate(ref_t, scale_factor=scale_factor, mode='bilinear', align_corners=False)

    input_dict = {"image0": src_t, "image1": ref_t}
    
    with torch.no_grad():
        correspondences = matcher(input_dict)
    
    mkpts0 = correspondences["keypoints0"].cpu().numpy()
    mkpts1 = correspondences["keypoints1"].cpu().numpy()
    
    if len(mkpts0) < 4:
        return None, None
        
    # Scale back up
    mkpts0 /= scale_factor
    mkpts1 /= scale_factor
    
    return mkpts0, mkpts1


def _detect_and_match_features(
    src_rgb: np.ndarray,
    ref_rgb: np.ndarray,
    config: FusionConfig,
    target_idx: int | None = None
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Detect and match features, returning aligned point arrays."""
    
    if config.feature_detector == "loftr":
        return _detect_and_match_loftr(src_rgb, ref_rgb, config)

    # For legacy OpenCV detectors, we still need grayscale u8
    src_u8 = (np.clip(src_rgb, 0, 1) * 255).astype(np.uint8)
    ref_u8 = (np.clip(ref_rgb, 0, 1) * 255).astype(np.uint8)
    src_gray = cv2.cvtColor(src_u8, cv2.COLOR_RGB2GRAY)
    ref_gray = cv2.cvtColor(ref_u8, cv2.COLOR_RGB2GRAY)
    
    # --- Downscale for Speed ---
    scale_factor = 0.25 # Process at 25% size
    src_small = cv2.resize(src_gray, (0,0), fx=scale_factor, fy=scale_factor)
    ref_small = cv2.resize(ref_gray, (0,0), fx=scale_factor, fy=scale_factor)
    
    detector = cv2.SIFT_create(nfeatures=config.max_features)
    if config.feature_detector == "orb":
        detector = cv2.ORB_create(nfeatures=config.max_features)
    elif config.feature_detector == "akaze":
        detector = cv2.AKAZE_create()
        
    kp1, desc1 = detector.detectAndCompute(src_small, None)
    kp2, desc2 = detector.detectAndCompute(ref_small, None)
    
    if desc1 is None or desc2 is None or len(kp1) < 4 or len(kp2) < 4:
        return None, None
        
    # Matching
    norm_type = cv2.NORM_L2 if config.feature_detector == "sift" else cv2.NORM_HAMMING
    matcher = cv2.BFMatcher(norm_type, crossCheck=False)
    matches = matcher.knnMatch(desc1, desc2, k=2)
    
    good_matches = []
    for m, n in matches:
        if m.distance < config.match_ratio * n.distance:
            good_matches.append(m)
            
    if len(good_matches) < 4:
        return None, None
        
    # Scale the resulting points BACK UP to full resolution
    src_pts_all = np.float32([kp1[m.queryIdx].pt for m in good_matches]) / scale_factor
    ref_pts_all = np.float32([kp2[m.trainIdx].pt for m in good_matches]) / scale_factor
    
    # --- Spatial Center-Bias Masking ---
    # Keep features within 80% of image radius. With flow refinement handling
    # residual parallax, the homography only needs a good global approximation —
    # wider coverage distributes alignment error more evenly.
    h, w = ref_gray.shape
    center_x, center_y = w / 2, h / 2
    max_dist_sq = (min(w, h) * 0.80) ** 2
    
    dx = ref_pts_all[:, 0] - center_x
    dy = ref_pts_all[:, 1] - center_y
    dist_sq_from_center = dx**2 + dy**2
    
    spatial_mask = dist_sq_from_center < max_dist_sq
    
    if spatial_mask.sum() >= 10:
        src_pts_all = src_pts_all[spatial_mask]
        ref_pts_all = ref_pts_all[spatial_mask]
        logger.debug(f"Spatial mask kept {spatial_mask.sum()} center features")
    else:
        logger.debug("Not enough center features, using all")
    # -----------------------------------

    # Translation Prior
    if config.sensor_principal_points and target_idx is not None and target_idx < len(config.sensor_principal_points):
        ref_pp = config.sensor_principal_points[0]
        target_pp = config.sensor_principal_points[target_idx]
        exp_dx = target_pp[0] - ref_pp[0]
        exp_dy = target_pp[1] - ref_pp[1]
        
        dx = ref_pts_all[:, 0] - src_pts_all[:, 0]
        dy = ref_pts_all[:, 1] - src_pts_all[:, 1]
        
        dist_sq = (dx - exp_dx)**2 + (dy - exp_dy)**2
        mask_prior = dist_sq < 200**2
        
        if mask_prior.sum() >= 4:
            return src_pts_all[mask_prior], ref_pts_all[mask_prior]
            
    return src_pts_all, ref_pts_all


def _try_feature_matching(
    src_gray: np.ndarray,
    ref_gray: np.ndarray,
    config: FusionConfig,
    target_idx: int | None = None,
) -> tuple[np.ndarray | None, int]:
    """Try feature-based homography estimation."""

    # Try multiple detectors in order of preference
    detectors_to_try = []

    if config.feature_detector == "orb":
        detectors_to_try = [
            ("orb", cv2.ORB_create(nfeatures=config.max_features), cv2.NORM_HAMMING),
            ("akaze", cv2.AKAZE_create(), cv2.NORM_HAMMING),
        ]
    elif config.feature_detector == "akaze":
        detectors_to_try = [
            ("akaze", cv2.AKAZE_create(), cv2.NORM_HAMMING),
            ("orb", cv2.ORB_create(nfeatures=config.max_features), cv2.NORM_HAMMING),
        ]
    else:
        detectors_to_try = [
            ("sift", cv2.SIFT_create(nfeatures=config.max_features), cv2.NORM_L2),
        ]

    best_H = None
    best_inliers = 0

    for name, detector, norm_type in detectors_to_try:
        kp1, desc1 = detector.detectAndCompute(src_gray, None)
        kp2, desc2 = detector.detectAndCompute(ref_gray, None)

        if desc1 is None or desc2 is None or len(kp1) < 10 or len(kp2) < 10:
            logger.debug(
                f"{name}: insufficient keypoints ({len(kp1) if kp1 else 0}/{len(kp2) if kp2 else 0})"
            )
            continue

        # Match features using kNN
        matcher = cv2.BFMatcher(norm_type, crossCheck=False)
        matches = matcher.knnMatch(desc1, desc2, k=2)

        # Apply Lowe's ratio test
        good_matches = []
        for m_n in matches:
            if len(m_n) == 2:
                m, n = m_n
                if m.distance < config.match_ratio * n.distance:
                    good_matches.append(m)

        if len(good_matches) < 10:
            logger.debug(f"{name}: insufficient matches ({len(good_matches)})")
            continue

        # Extract matched point coordinates
        src_pts_all = np.float32([kp1[m.queryIdx].pt for m in good_matches])
        ref_pts_all = np.float32([kp2[m.trainIdx].pt for m in good_matches])

        # Apply translation prior if principal points are known
        if config.sensor_principal_points and target_idx is not None and target_idx < len(config.sensor_principal_points):
            ref_pp = config.sensor_principal_points[0] # reference is first
            target_pp = config.sensor_principal_points[target_idx]
            
            # Expected translation (dx, dy)
            exp_dx = target_pp[0] - ref_pp[0]
            exp_dy = target_pp[1] - ref_pp[1]
            
            # Actual displacement: ref_pt - src_pt
            dx = ref_pts_all[:, 0] - src_pts_all[:, 0]
            dy = ref_pts_all[:, 1] - src_pts_all[:, 1]
            
            # Distance from expected
            dist_sq = (dx - exp_dx)**2 + (dy - exp_dy)**2
            
            # Keep matches within 200px of expected
            mask_prior = dist_sq < 200**2
            
            if mask_prior.sum() >= 10:
                src_pts = src_pts_all[mask_prior].reshape(-1, 1, 2)
                ref_pts = ref_pts_all[mask_prior].reshape(-1, 1, 2)
                logger.debug(f"{name}: prior filter kept {mask_prior.sum()} of {len(good_matches)} matches")
            else:
                src_pts = src_pts_all.reshape(-1, 1, 2)
                ref_pts = ref_pts_all.reshape(-1, 1, 2)
        else:
            src_pts = src_pts_all.reshape(-1, 1, 2)
            ref_pts = ref_pts_all.reshape(-1, 1, 2)

        # Compute homography
        if src_pts.shape[0] < 4:
            continue
            
        H, mask = cv2.findHomography(src_pts, ref_pts, cv2.RANSAC, config.ransac_threshold)

        if H is not None and mask is not None:
            inliers = int(mask.sum())
            if inliers > best_inliers:
                best_H = H
                best_inliers = inliers
                logger.debug(f"{name}: {inliers} inliers from {len(src_pts)} matches")

    return best_H, best_inliers


def _try_phase_correlation(
    src_gray: np.ndarray,
    ref_gray: np.ndarray,
) -> np.ndarray | None:
    """Try phase correlation for translation-only alignment.

    Fast and robust for low-texture images when only translation is needed.
    """
    try:
        # Use phase correlation
        shift, response = cv2.phaseCorrelate(
            ref_gray.astype(np.float32), src_gray.astype(np.float32)
        )

        # Response indicates quality - if too low, reject
        if response < 0.1:
            logger.debug(f"Phase correlation response too low: {response:.3f}")
            return None

        tx, ty = shift

        # Create translation matrix as homography
        H = np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]], dtype=np.float32)

        logger.debug(f"Phase correlation: ({tx:.1f}, {ty:.1f})px, response={response:.3f}")
        return H

    except Exception as e:
        logger.debug(f"Phase correlation failed: {e}")
        return None


def align_images_parallel(
    images: list[np.ndarray],
    config: FusionConfig,
) -> list[np.ndarray]:
    """Align all images to the first (reference) using parallel processing.

    Args:
        images: List of images (H, W, 3) float32 [0, 1]
        config: Fusion configuration

    Returns:
        List of aligned images (reference unchanged, others warped)
    """
    if len(images) <= 1:
        return images

    reference = images[0]
    aligned = [reference]

    def align_one(args_tuple):
        src, idx = args_tuple
        H, warped, inliers = compute_homography_alignment(src, reference, config, target_idx=idx)
        if warped is not None:
            return warped, inliers
        else:
            return src, 0  # Return original if alignment fails

    # Process in parallel
    with ThreadPoolExecutor(max_workers=config.num_workers) as executor:
        # Pass (image, index) pairs. index starts at 1 because ref is 0.
        futures = [executor.submit(align_one, (img, i)) for i, img in enumerate(images[1:], 1)]

        for i, future in enumerate(futures, 1):
            warped, inliers = future.result()
            aligned.append(warped)
            logger.debug(f"Image {i}: aligned with {inliers} inliers")

    return aligned


def compute_sharpness_weights_cuda(images: list[torch.Tensor]) -> list[torch.Tensor]:
    """Compute local sharpness weights for each image on GPU.

    Uses Laplacian magnitude as sharpness measure.

    Args:
        images: List of image tensors (1, C, H, W)

    Returns:
        List of weight tensors (1, 1, H, W) normalized to sum to 1
    """
    device = images[0].device

    # Laplacian kernel
    laplacian = torch.tensor(
        [[[0, 1, 0], [1, -4, 1], [0, 1, 0]]], device=device, dtype=torch.float32
    ).unsqueeze(0)

    sharpness_maps = []

    for img in images:
        # Use Oklab L for perceptually uniform sharpness measurement
        if img.shape[1] == 3:
            # Convert sRGB gamma -> linear -> Oklab L
            linear = srgb_gamma_to_linear(img)
            oklab = linear_srgb_to_oklab_cuda(linear)
            gray = oklab[:, 0:1]  # L channel
        else:
            gray = img[:, 0:1]

        # Compute Laplacian
        lap = F.conv2d(gray, laplacian, padding=1)

        # Absolute value as sharpness
        sharp = torch.abs(lap)

        # Smooth the sharpness map with larger kernel
        sharp = F.avg_pool2d(F.pad(sharp, (16, 16, 16, 16), mode="replicate"), 33, stride=1)

        sharpness_maps.append(sharp)

    # --- Spatial Gaussian Weighting ---
    # Create a 2D Gaussian mask centered on the image
    y = torch.linspace(-1, 1, images[0].shape[2], device=device)
    x = torch.linspace(-1, 1, images[0].shape[3], device=device)
    yv, xv = torch.meshgrid(y, x, indexing='ij')
    
    # Falloff control (lower is steeper falloff)
    sigma2 = 2 * (0.6 ** 2) 
    gaussian_mask = torch.exp(-(xv**2 + yv**2) / sigma2)
    gaussian_mask = gaussian_mask.unsqueeze(0).unsqueeze(0) # (1, 1, H, W)

    spatially_weighted_maps = []
    for i, sharp_map in enumerate(sharpness_maps):
        if i == 0:
            # The Reference Image (Index 0) gets strongly boosted in the center
            weighted_map = sharp_map * gaussian_mask * 10.0 
        else:
            # Secondary images get penalized in the center, prioritized at edges
            inverse_mask = 1.0 - (gaussian_mask * 0.9) 
            weighted_map = sharp_map * inverse_mask
            
        spatially_weighted_maps.append(weighted_map)

    # Stack and softmax normalize
    stacked = torch.cat(spatially_weighted_maps, dim=0)  # (N, 1, H, W)

    # Higher temperature (e.g., 10 instead of 5) forces harder seams, reducing ghosting
    weights = F.softmax(stacked * 10.0, dim=0)

    return [weights[i : i + 1] for i in range(len(images))]


def compute_noise_weights_cuda(
    images: list[torch.Tensor],
    noise_model: str,
    camera_gains: list[float],
) -> list[torch.Tensor]:
    """Per-pixel inverse-variance weights derived from a sensor noise model.

    Two models:
    - "flat": weight ∝ total_gain (higher gain sensor = more photons = lower
              relative noise). Spatially uniform, best for uniform illumination.
    - "poisson": weight ∝ gain/signal. Shot noise σ²∝signal/gain, so optimal
                 inverse-variance weight is gain/signal. Adapts per-pixel.

    Args:
        images: Warped image tensors (1, C, H, W) in sRGB gamma [0, 1]
        noise_model: "flat" or "poisson"
        camera_gains: total_gain = analog_gain × digital_gain per camera

    Returns:
        List of (1, 1, H, W) weight tensors normalized to sum to 1 across cameras
    """
    device = images[0].device
    raw_weights: list[torch.Tensor] = []

    for img, gain in zip(images, camera_gains):
        if noise_model == "poisson":
            # Convert to linear to estimate photon counts
            linear = srgb_gamma_to_linear(img)
            lum = (
                linear[:, 0:1] * 0.299
                + linear[:, 1:2] * 0.587
                + linear[:, 2:3] * 0.114
            )
            # Shot noise variance ∝ signal/gain → optimal weight = gain/signal
            signal = torch.clamp(lum, min=0.01)
            w = torch.tensor(gain, dtype=torch.float32, device=device) / signal
        else:
            # Flat: uniform spatial weight, proportional to total gain
            w = torch.full(
                (1, 1, img.shape[2], img.shape[3]),
                float(gain),
                dtype=torch.float32,
                device=device,
            )
        raw_weights.append(w)

    total = sum(raw_weights)
    total = torch.clamp(total, min=1e-8)
    return [w / total for w in raw_weights]


def compute_dis_refinement_cuda(
    warped: torch.Tensor,
    reference: torch.Tensor,
    max_flow: float = 80.0,
    preset: int | None = None,
    return_raw_flow: bool = False,
    epipolar_geometry: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
    epipolar_max_err_px: float = 2.5,
) -> "torch.Tensor | tuple[torch.Tensor, np.ndarray]":
    """Refine a homography-warped secondary image using OpenCV DIS optical flow.

    Computes per-pixel residual flow between the warped secondary and the
    reference, then applies a sub-pixel correction. Designed to correct the
    residual parallax error that a global homography cannot model (depth-
    varying near-field displacement, ~10-80px after feature refinement).

    Flow direction convention:
      dis.calc(reference, warped) → flow[y,x] = (dx, dy) such that
      reference[y,x] ↔ warped[y+dy, x+dx]
    To produce corrected[y,x] = warped[y+dy, x+dx], we apply positive flow
    as the grid sample offset.

    Args:
        warped: (1, 3, H, W) homography-warped secondary on CUDA
        reference: (1, 3, H, W) reference image (cam2) on CUDA
        max_flow: pixel magnitude above which flow vectors are zeroed out
        preset: cv2.DISOPTICAL_FLOW_PRESET_* constant (default MEDIUM=1)
        return_raw_flow: if True, also return the pre-clamp flow as (H,W,2) float32 ndarray

    Returns:
        refined (1, 3, H, W) tensor; if return_raw_flow=True, also returns raw flow ndarray
    """
    if preset is None:
        preset = cv2.DISOPTICAL_FLOW_PRESET_MEDIUM

    device = warped.device
    _, _, H, W = warped.shape

    # Convert to grayscale uint8 on CPU for DIS
    w_gray = (warped[0].mean(0) * 255.0).clamp(0, 255).byte().cpu().numpy()
    r_gray = (reference[0].mean(0) * 255.0).clamp(0, 255).byte().cpu().numpy()

    # Validity masks: skip canvas-border regions
    w_valid = (w_gray > 3) & (r_gray > 3)

    # Compute flow: reference → warped  (so corrected = warped sampled at +flow)
    dis = cv2.DISOpticalFlow_create(preset)
    raw_flow = dis.calc(r_gray, w_gray, None)  # (H, W, 2) float32 dx,dy
    raw_flow[~w_valid] = 0.0

    # Clamp large flows: likely invalid (canvas boundary / DIS divergence)
    flow_np = raw_flow.copy()
    flow_mag = np.sqrt(flow_np[..., 0] ** 2 + flow_np[..., 1] ** 2)
    flow_np[flow_mag > max_flow] = 0.0

    if epipolar_geometry is not None:
        from l16processor.geometry.epipolar import epipolar_filter_flow

        K_ref_c, K_sec_c, R_rel_c, t_rel_c = epipolar_geometry
        flow_np, _ = epipolar_filter_flow(
            flow_np,
            K_ref_c,
            K_sec_c,
            R_rel_c,
            t_rel_c,
            max_epipolar_err_px=epipolar_max_err_px,
            project_onto_epiline=True,
        )

    flow_t = torch.from_numpy(flow_np).to(device)  # (H, W, 2)

    # Build sampling grid: for each output pixel (y, x), sample warped at
    # (x + flow_x, y + flow_y) then normalize to [-1, 1]
    gy, gx = torch.meshgrid(
        torch.arange(H, device=device, dtype=torch.float32),
        torch.arange(W, device=device, dtype=torch.float32),
        indexing="ij",
    )
    sample_x = (gx + flow_t[..., 0]) / (W - 1) * 2.0 - 1.0
    sample_y = (gy + flow_t[..., 1]) / (H - 1) * 2.0 - 1.0
    grid = torch.stack([sample_x, sample_y], dim=-1).unsqueeze(0)  # (1, H, W, 2)

    refined = F.grid_sample(warped, grid, mode="bicubic", padding_mode="zeros", align_corners=True)
    refined = refined.clamp(0.0, 1.0)

    if return_raw_flow:
        return refined, raw_flow
    return refined


def compute_depth_parallax_masks(
    depth_disp: "np.ndarray",
    dis_flows: "list[np.ndarray]",
    focal_px: float,
    baselines_mm: "list[float]",
    max_parallax: float,
    device: str = "cpu",
) -> "list[torch.Tensor]":
    """Generate per-secondary validity masks suppressing extreme near-field parallax.

    Uses DIS flow fields to calibrate the Depth Anything disparity scale (no scene
    assumptions needed), then predicts per-pixel parallax for each secondary camera.
    Pixels where predicted parallax > max_parallax get weight 0 in fusion.

    Scale calibration: at mid-field DIS-valid pixels (5 < |flow| < max_parallax*0.8):
        depth_mm = focal_px * baseline_mm / |flow|
        scale_sample = depth_mm * disp_at_pixel
    Median scale across all cameras and valid pixels gives robust estimate.

    Args:
        depth_disp: DA disparity (H, W) float32 in [0,1], higher=closer, on cam2 frame
        dis_flows: list of (H, W, 2) raw DIS flow arrays, one per secondary camera
        focal_px: reference camera focal length in pixels
        baselines_mm: baseline from reference in mm, one per secondary camera
        max_parallax: threshold in pixels; predict parallax above this → suppress
        device: torch device for output tensors

    Returns:
        list of (1, 1, H, W) float32 tensors in [0,1]: 1=keep, 0=suppress
    """
    H, W = depth_disp.shape
    scale_samples = []

    for flow_np, b_mm in zip(dis_flows, baselines_mm):
        flow_mag = np.sqrt(flow_np[..., 0] ** 2 + flow_np[..., 1] ** 2)
        # Mid-field: DIS measured a valid, non-trivial flow — use these to calibrate scale
        mid_field = (flow_mag > 5.0) & (flow_mag < max_parallax * 0.8)
        disp_at_flow = depth_disp[mid_field]
        flow_at_mid = flow_mag[mid_field]
        if len(flow_at_mid) > 50:
            depth_at_mid = focal_px * abs(b_mm) / flow_at_mid  # mm
            samples = depth_at_mid * disp_at_flow
            scale_samples.append(samples)

    if not scale_samples:
        # No valid scale samples — skip masking (return all-ones masks)
        return [
            torch.ones(1, 1, H, W, dtype=torch.float32, device=device)
            for _ in dis_flows
        ]

    scale = float(np.median(np.concatenate(scale_samples)))
    if scale < 1.0:
        scale = 1.0  # Safety floor

    masks = []
    for b_mm in baselines_mm:
        with np.errstate(divide="ignore", invalid="ignore"):
            predicted_parallax = focal_px * abs(b_mm) * depth_disp / scale
        valid = (predicted_parallax <= max_parallax) | (depth_disp < 0.01)
        mask = torch.from_numpy(valid.astype(np.float32)).to(device)
        masks.append(mask.unsqueeze(0).unsqueeze(0))  # (1, 1, H, W)
    return masks


def compute_coarse_fine_dis_cuda(
    warped: torch.Tensor,
    reference: torch.Tensor,
    coarse_scale: int = 4,
    fine_max_flow: float = 20.0,
) -> torch.Tensor:
    """Coarse-to-fine DIS optical flow for large-displacement parallax correction.

    DIS at full resolution can correct up to ~80px parallax. Large-baseline cameras
    (cam3/cam4, 49-57mm baseline) produce 100-330px parallax at near-field objects.
    This function runs DIS at 1/coarse_scale resolution where the effective search
    range is coarse_scale × 80px at full-resolution coordinates.

    Algorithm:
      1. Downsample to 1/coarse_scale → run DIS → upsample flow × coarse_scale
      2. Apply coarse flow to pre-align secondary image
      3. Run full-resolution DIS (fine_max_flow) for sub-pixel residual cleanup

    Args:
        warped: (1, 3, H, W) homography-warped secondary on CUDA
        reference: (1, 3, H, W) reference cam2 image on CUDA
        coarse_scale: Downscale factor (default 4 → 320px effective range at full res)
        fine_max_flow: Fine-pass DIS limit in pixels (full resolution)

    Returns:
        (1, 3, H, W) corrected warped image, same device as input
    """
    device = warped.device
    _, _, H, W = warped.shape

    w_gray = (warped[0].mean(0) * 255.0).clamp(0, 255).byte().cpu().numpy()
    r_gray = (reference[0].mean(0) * 255.0).clamp(0, 255).byte().cpu().numpy()
    w_valid = (w_gray > 3) & (r_gray > 3)

    # --- Coarse pass: DIS at 1/coarse_scale resolution ---
    Hc, Wc = H // coarse_scale, W // coarse_scale
    w_c = cv2.resize(w_gray, (Wc, Hc), interpolation=cv2.INTER_AREA)
    r_c = cv2.resize(r_gray, (Wc, Hc), interpolation=cv2.INTER_AREA)

    dis_c = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow_c = dis_c.calc(r_c, w_c, None)  # (Hc, Wc, 2)

    # Upsample flow and scale by coarse_scale to get full-resolution displacements
    flow_up = cv2.resize(flow_c, (W, H), interpolation=cv2.INTER_LINEAR) * coarse_scale
    flow_up[~w_valid] = 0.0

    # --- Apply coarse flow ---
    gy, gx = torch.meshgrid(
        torch.arange(H, device=device, dtype=torch.float32),
        torch.arange(W, device=device, dtype=torch.float32),
        indexing="ij",
    )
    flow_t = torch.from_numpy(flow_up).to(device)
    sx = (gx + flow_t[..., 0]) / (W - 1) * 2.0 - 1.0
    sy = (gy + flow_t[..., 1]) / (H - 1) * 2.0 - 1.0
    grid0 = torch.stack([sx, sy], dim=-1).unsqueeze(0)
    pre_refined = F.grid_sample(warped, grid0, mode="bicubic", padding_mode="zeros", align_corners=True)
    pre_refined = pre_refined.clamp(0.0, 1.0)

    # --- Fine pass: full-resolution DIS for sub-pixel residual ---
    pr_gray = (pre_refined[0].mean(0) * 255.0).clamp(0, 255).byte().cpu().numpy()
    dis_f = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow_f = dis_f.calc(r_gray, pr_gray, None)
    flow_f_mag = np.sqrt(flow_f[..., 0] ** 2 + flow_f[..., 1] ** 2)
    flow_f[(flow_f_mag > fine_max_flow) | ~w_valid] = 0.0

    fine_t = torch.from_numpy(flow_f).to(device)
    sx2 = (gx + fine_t[..., 0]) / (W - 1) * 2.0 - 1.0
    sy2 = (gy + fine_t[..., 1]) / (H - 1) * 2.0 - 1.0
    grid2 = torch.stack([sx2, sy2], dim=-1).unsqueeze(0)
    refined = F.grid_sample(pre_refined, grid2, mode="bicubic", padding_mode="zeros", align_corners=True)
    return refined.clamp(0.0, 1.0)


def compute_depth_conditioned_refinement_cuda(
    warped: torch.Tensor,
    reference: torch.Tensor,
    depth_disp: "np.ndarray",
    coarse_max_flow: float = 80.0,
    fine_max_flow: float = 15.0,
) -> torch.Tensor:
    """Depth-conditioned parallax refinement using a monocular disparity map.

    The homography H_i aligns far-field (depth → ∞) correctly but leaves
    near-field parallax: Δu ≈ C_x * d_disp, Δv ≈ C_y * d_disp, where d_disp
    is the disparity (∝ 1/depth, closer objects have higher values).

    Algorithm:
      1. DIS flow (coarse_max_flow) → measured flow at pixels DIS can reach
      2. Fit linear model: flow_x = C_x * d_disp using WLS on valid pixels
      3. Predict full flow field from depth map (handles near-field > coarse_max_flow)
      4. Apply predicted flow to warped image
      5. Fine DIS (fine_max_flow) for residual sub-pixel cleanup

    Args:
        warped: (1, 3, H, W) homography-warped secondary on CUDA
        reference: (1, 3, H, W) reference cam2 image on CUDA
        depth_disp: (H, W) float32 disparity map aligned to cam2 frame.
                    Closer objects have higher values. Should be normalized [0, 1].
        coarse_max_flow: DIS coarse-pass limit (px) for parallax model fitting
        fine_max_flow: DIS fine-pass limit (px) for residual cleanup

    Returns:
        (1, 3, H, W) depth-corrected warped image, same device as input
    """
    device = warped.device
    _, _, H, W = warped.shape

    w_gray = (warped[0].mean(0) * 255.0).clamp(0, 255).byte().cpu().numpy()
    r_gray = (reference[0].mean(0) * 255.0).clamp(0, 255).byte().cpu().numpy()
    w_valid = (w_gray > 3) & (r_gray > 3)

    # --- Step 1: Coarse DIS to measure flow at pixels within max range ---
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow_np = dis.calc(r_gray, w_gray, None)  # (H, W, 2)
    flow_mag = np.sqrt(flow_np[..., 0] ** 2 + flow_np[..., 1] ** 2)

    # DIS-valid: image valid AND flow within convergence range (not saturated)
    dis_valid = w_valid & (flow_mag < coarse_max_flow * 0.95)
    # Near-field = DIS saturated (>95% of max) AND high disparity → need depth prediction
    near_field = w_valid & (flow_mag >= coarse_max_flow * 0.80) & (depth_disp >= 0.25)

    # Reliable for regression: DIS valid, meaningful disparity, meaningful flow
    reliable = dis_valid & (depth_disp > 0.05) & (flow_mag > 0.5)

    # --- Step 2: Fit parallax model flow = C * d_disp + b (with intercept) ---
    # b captures any constant translational residual not corrected by H_i
    d_flat = depth_disp.ravel().astype(np.float64)
    fx_flat = flow_np[..., 0].ravel().astype(np.float64)
    fy_flat = flow_np[..., 1].ravel().astype(np.float64)
    rel_flat = reliable.ravel()

    d_rel = d_flat[rel_flat]
    fx_rel = fx_flat[rel_flat]
    fy_rel = fy_flat[rel_flat]

    C_x, b_x, C_y, b_y = 0.0, 0.0, 0.0, 0.0
    if len(d_rel) >= 100:
        A = np.column_stack([d_rel, np.ones(len(d_rel))])
        sol_x = np.linalg.lstsq(A, fx_rel, rcond=None)[0]
        sol_y = np.linalg.lstsq(A, fy_rel, rcond=None)[0]
        C_x, b_x = float(sol_x[0]), float(sol_x[1])
        C_y, b_y = float(sol_y[0]), float(sol_y[1])

    # --- Step 3: Build composite flow ---
    # For DIS-valid pixels: use measured DIS flow (most reliable)
    # For near-field (DIS saturated + high depth): use depth model prediction
    # Everywhere else: use DIS flow (may be 0 at canvas borders etc.)
    pred_x = (C_x * depth_disp + b_x).astype(np.float32)
    pred_y = (C_y * depth_disp + b_y).astype(np.float32)

    flow_final = np.stack([flow_np[..., 0].copy(), flow_np[..., 1].copy()], axis=-1)
    flow_final[near_field, 0] = pred_x[near_field]
    flow_final[near_field, 1] = pred_y[near_field]
    flow_final[~w_valid] = 0.0

    # --- Step 4: Apply composite flow ---
    gy, gx = torch.meshgrid(
        torch.arange(H, device=device, dtype=torch.float32),
        torch.arange(W, device=device, dtype=torch.float32),
        indexing="ij",
    )
    flow_t = torch.from_numpy(flow_final).to(device)
    sample_x = (gx + flow_t[..., 0]) / (W - 1) * 2.0 - 1.0
    sample_y = (gy + flow_t[..., 1]) / (H - 1) * 2.0 - 1.0
    grid0 = torch.stack([sample_x, sample_y], dim=-1).unsqueeze(0)
    pre_refined = F.grid_sample(warped, grid0, mode="bicubic", padding_mode="zeros", align_corners=True)
    pre_refined = pre_refined.clamp(0.0, 1.0)

    # --- Step 5: Fine DIS cleanup (residual sub-pixel errors) ---
    pr_gray = (pre_refined[0].mean(0) * 255.0).clamp(0, 255).byte().cpu().numpy()
    dis2 = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    fine_flow = dis2.calc(r_gray, pr_gray, None)
    fine_mag = np.sqrt(fine_flow[..., 0] ** 2 + fine_flow[..., 1] ** 2)
    fine_flow[(fine_mag > fine_max_flow) | ~w_valid] = 0.0

    fine_t = torch.from_numpy(fine_flow).to(device)
    sample_x2 = (gx + fine_t[..., 0]) / (W - 1) * 2.0 - 1.0
    sample_y2 = (gy + fine_t[..., 1]) / (H - 1) * 2.0 - 1.0
    grid2 = torch.stack([sample_x2, sample_y2], dim=-1).unsqueeze(0)
    refined = F.grid_sample(pre_refined, grid2, mode="bicubic", padding_mode="zeros", align_corners=True)
    return refined.clamp(0.0, 1.0)


def compute_consistency_weights_cuda(
    warped_tensors: list[torch.Tensor],
    sigma: float = 0.05,
) -> list[torch.Tensor]:
    """Per-pixel photometric consistency weights relative to reference camera.

    Measures how much each secondary camera disagrees with the reference after
    warping. Large disagreement (parallax at depth boundaries) suppresses that
    camera's weight, preventing ghosting from averaged misaligned pixels.

    Reference camera (index 0) always returns weight 1.

    Args:
        warped_tensors: Warped (1, C, H, W) tensors; index 0 is reference
        sigma: Sensitivity — diff > sigma gets exponentially suppressed

    Returns:
        List of (1, 1, H, W) consistency weights in [0, 1]; multiply into
        base weights before normalizing.
    """
    device = warped_tensors[0].device
    ref = warped_tensors[0]
    ref_lum = ref.mean(dim=1, keepdim=True)
    ref_valid = (ref_lum > 0.01).float()

    # Sobel kernels for gradient-based consistency.
    # Gradient diff is insensitive to global brightness offsets (sensor calibration,
    # brightness_norm residuals, and spatially-uniform alignment shifts) so it stays
    # near zero in flat regions regardless of inter-camera photometric differences.
    # At depth boundaries, cameras see different content → gradient patterns diverge.
    sobel_x = torch.tensor(
        [[[[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]]], dtype=torch.float32, device=device
    )
    sobel_y = torch.tensor(
        [[[[-1, -2, -1], [0, 0, 0], [1, 2, 1]]]], dtype=torch.float32, device=device
    )

    def _gray_gradients(img: torch.Tensor) -> torch.Tensor:
        gray = img.mean(dim=1, keepdim=True)
        gx = F.conv2d(gray, sobel_x, padding=1)
        gy = F.conv2d(gray, sobel_y, padding=1)
        return gx, gy

    ref_gx, ref_gy = _gray_gradients(ref)

    weights = []
    for i, wt in enumerate(warped_tensors):
        if i == 0:
            weights.append(torch.ones(1, 1, ref.shape[2], ref.shape[3], device=device))
        else:
            wt_lum = wt.mean(dim=1, keepdim=True)
            wt_valid = (wt_lum > 0.01).float()
            both_valid = ref_valid * wt_valid

            wt_gx, wt_gy = _gray_gradients(wt)

            # Signed gradient difference, masked to valid overlap region.
            # Key: average SIGNED diff first, then take abs.
            # Per-pixel sensor noise is zero-mean → cancels in the average.
            # Spatially-coherent gradient pattern differences (from seeing different
            # content at depth boundaries) are systematic → survive the average.
            dx_diff = (wt_gx - ref_gx) * both_valid
            dy_diff = (wt_gy - ref_gy) * both_valid
            valid_pad = both_valid  # for normalization

            dx_sm = F.avg_pool2d(F.pad(dx_diff, (16, 16, 16, 16), mode="replicate"), 33, stride=1)
            dy_sm = F.avg_pool2d(F.pad(dy_diff, (16, 16, 16, 16), mode="replicate"), 33, stride=1)
            valid_sm = F.avg_pool2d(F.pad(valid_pad, (16, 16, 16, 16), mode="replicate"), 33, stride=1)

            # Normalize by fraction of valid pixels in the pooling kernel
            dx_sm = dx_sm / (valid_sm + 1e-6)
            dy_sm = dy_sm / (valid_sm + 1e-6)

            # Magnitude of the mean signed gradient diff
            diff_sm = (dx_sm.abs() + dy_sm.abs()) * 0.5

            c = torch.exp(-diff_sm / max(sigma, 1e-6))
            weights.append(c)
    return weights


def compute_edge_mask_cuda(
    reference: torch.Tensor,
    radius: int = 8,
    threshold: float = 0.05,
) -> torch.Tensor:
    """Mask: 0.0 near reference scene-edges, 1.0 in safe flat/canvas-extension regions.

    Near depth discontinuities, secondary cameras are parallax-misaligned and
    contribute ghosting. Setting their weights to 0 near detected scene edges
    forces the reference camera to dominate there.

    Canvas-border aware: where the reference camera has no coverage (warped to
    zero by border_mode='zeros'), the mask stays 1.0 so secondary cameras can
    fill those regions normally. Gradient detection is suppressed in zero-padded
    areas to avoid treating the canvas border as a scene edge.

    Args:
        reference: Reference warped tensor (1, C, H, W)
        radius: Dilation radius — how many pixels around a scene edge to suppress
        threshold: Gradient magnitude threshold (in [0,1] sRGB units)

    Returns:
        (1, 1, H, W) float mask: 0.0 = edge zone inside ref coverage, 1.0 = safe
    """
    device = reference.device
    gray = reference.mean(dim=1, keepdim=True)  # (1, 1, H, W)

    # Reference validity: 1 where the reference camera has actual pixel data
    ref_valid = (gray > 0.01).float()
    # Smooth the validity mask so suppression fades out gracefully near coverage boundaries
    ref_valid_sm = F.avg_pool2d(F.pad(ref_valid, (8, 8, 8, 8), mode="replicate"), 17, stride=1)

    sobel_x = torch.tensor(
        [[[[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]]], dtype=torch.float32, device=device
    )
    sobel_y = torch.tensor(
        [[[[-1, -2, -1], [0, 0, 0], [1, 2, 1]]]], dtype=torch.float32, device=device
    )
    gx = F.conv2d(gray, sobel_x, padding=1)
    gy = F.conv2d(gray, sobel_y, padding=1)
    grad_mag = (gx ** 2 + gy ** 2).sqrt()

    # Zero out gradient in invalid (zero-padded) areas to avoid canvas-border false edges
    grad_mag = grad_mag * ref_valid

    # Binary edge map
    edge = (grad_mag > threshold).float()

    # Dilate edge map by radius pixels using max pooling
    if radius > 0:
        k = 2 * radius + 1
        edge = F.max_pool2d(edge, kernel_size=k, stride=1, padding=radius)

    # Suppression only applies inside ref coverage area.
    # Outside ref coverage (ref_valid_sm ≈ 0): mask → 1 (secondary cameras fill freely).
    # Inside ref coverage near edges: mask = 1 - edge (suppress secondaries).
    return 1.0 - edge * ref_valid_sm


def compute_fusion_weights_cuda(
    images: list[torch.Tensor],
    alpha: float = 1.0,
    noise_model: str = "flat",
    camera_gains: list[float] | None = None,
    consistency_sigma: float | None = None,
    edge_mask_radius: int = 0,
    edge_mask_threshold: float = 0.05,
) -> list[torch.Tensor]:
    """Hybrid fusion weights: sharpness^alpha × noise^(1-alpha).

    Optionally applies ghosting suppression via:
    - consistency_sigma: photometric consistency weighting (exp(-diff/sigma))
    - edge_mask_radius: reference-edge-guided suppression of secondary cameras

    alpha=1.0 → pure sharpness (existing behaviour, preserves edges).
    alpha=0.0 → pure inverse-variance noise weights (maximises SNR).
    alpha=0.5 → geometric mean, balances sharpness and SNR.

    Args:
        images: Warped tensors (1, C, H, W)
        alpha: Sharpness exponent in [0, 1]
        noise_model: "flat" or "poisson"
        camera_gains: total_gain per camera (required if alpha < 1)
        consistency_sigma: If set, suppresses cameras disagreeing with reference
        edge_mask_radius: If >0, suppresses secondary cameras near detected edges
        edge_mask_threshold: Sobel gradient threshold for edge detection

    Returns:
        List of (1, 1, H, W) weight tensors summing to 1 per pixel
    """
    sharpness_weights = compute_sharpness_weights_cuda(images)

    if alpha >= 1.0 or camera_gains is None:
        weights = sharpness_weights
    else:
        noise_weights = compute_noise_weights_cuda(images, noise_model, camera_gains)
        blended: list[torch.Tensor] = []
        for sw, nw in zip(sharpness_weights, noise_weights):
            w = (sw.clamp(min=1e-10) ** alpha) * (nw.clamp(min=1e-10) ** (1.0 - alpha))
            blended.append(w)
        total = sum(blended)
        total = torch.clamp(total, min=1e-8)
        weights = [w / total for w in blended]

    needs_renorm = False

    # Photometric consistency: suppress cameras that disagree with reference
    if consistency_sigma is not None and len(images) > 1:
        consistency = compute_consistency_weights_cuda(images, sigma=consistency_sigma)
        weights = [w * c for w, c in zip(weights, consistency)]
        needs_renorm = True

    # Edge masking: force reference dominance within `radius` px of detected edges
    if edge_mask_radius > 0 and len(images) > 1:
        edge_mask = compute_edge_mask_cuda(
            images[0], radius=edge_mask_radius, threshold=edge_mask_threshold
        )
        weights = [
            w if i == 0 else w * edge_mask
            for i, w in enumerate(weights)
        ]
        needs_renorm = True

    if needs_renorm:
        total = sum(weights)
        total = torch.clamp(total, min=1e-8)
        weights = [w / total for w in weights]

    return weights


def build_laplacian_pyramid_cuda(
    image: torch.Tensor,
    levels: int = 5,
) -> list[torch.Tensor]:
    """Build Laplacian pyramid on GPU.

    Args:
        image: Image tensor (1, C, H, W)
        levels: Number of pyramid levels

    Returns:
        List of Laplacian levels (finest to coarsest)
    """
    gaussian = [image]

    # Build Gaussian pyramid
    for _ in range(levels - 1):
        blurred = F.avg_pool2d(gaussian[-1], 2)
        gaussian.append(blurred)

    # Build Laplacian pyramid
    laplacian = []
    for i in range(levels - 1):
        # Upsample coarser level
        upsampled = F.interpolate(
            gaussian[i + 1], size=gaussian[i].shape[2:], mode="bilinear", align_corners=False
        )
        # Laplacian is difference
        lap = gaussian[i] - upsampled
        laplacian.append(lap)

    # Coarsest level is just the Gaussian
    laplacian.append(gaussian[-1])

    return laplacian


def collapse_laplacian_pyramid_cuda(pyramid: list[torch.Tensor]) -> torch.Tensor:
    """Collapse Laplacian pyramid back to image on GPU.

    Args:
        pyramid: List of Laplacian levels (finest to coarsest)

    Returns:
        Reconstructed image (1, C, H, W)
    """
    result = pyramid[-1]

    for i in range(len(pyramid) - 2, -1, -1):
        # Upsample
        result = F.interpolate(
            result, size=pyramid[i].shape[2:], mode="bilinear", align_corners=False
        )
        # Add Laplacian
        result = result + pyramid[i]

    return result


def build_gaussian_pyramid_cuda(
    weight: torch.Tensor,
    levels: int = 5,
) -> list[torch.Tensor]:
    """Build Gaussian pyramid for a weight mask (progressive blur+downsample).

    Standard Burt & Adelson blending requires weights at each pyramid level to
    be smoothed versions of the full-resolution weights, not just resized.

    Args:
        weight: Weight tensor (1, 1, H, W)
        levels: Number of pyramid levels (must match image pyramid)

    Returns:
        List of weight tensors at each pyramid level (finest to coarsest)
    """
    pyramid = [weight]
    for _ in range(levels - 1):
        blurred = F.avg_pool2d(pyramid[-1], 2)
        pyramid.append(blurred)
    return pyramid


def fuse_laplacian_pyramids_cuda(
    pyramids: list[list[torch.Tensor]],
    weights: list[torch.Tensor],
) -> list[torch.Tensor]:
    """Fuse multiple Laplacian pyramids using weight maps.

    Uses Gaussian pyramid decomposition of weights (Burt & Adelson) instead
    of naive bilinear resize, which would preserve sharp weight edges and
    cause halo artifacts at blend seams in low-frequency bands.

    Args:
        pyramids: List of Laplacian pyramids
        weights: List of weight tensors (1, 1, H, W) at full resolution

    Returns:
        Fused Laplacian pyramid
    """
    num_levels = len(pyramids[0])

    # Build Gaussian pyramids for all weight masks
    weight_pyramids = [build_gaussian_pyramid_cuda(w, num_levels) for w in weights]

    fused = []

    for level in range(num_levels):
        level_size = pyramids[0][level].shape[2:]

        # Get weight at this pyramid level, fixing size mismatches from odd dimensions
        level_weights = []
        for wp in weight_pyramids:
            w_level = wp[level]
            if w_level.shape[2:] != level_size:
                w_level = F.interpolate(w_level, size=level_size, mode="bilinear", align_corners=False)
            level_weights.append(w_level)

        # Re-normalize weights to sum to 1.0 at each pixel
        weight_sum = sum(level_weights)
        weight_sum = torch.clamp(weight_sum, min=1e-8)
        level_weights = [w / weight_sum for w in level_weights]

        # Weighted sum
        weighted_sum = sum(p[level] * w for p, w in zip(pyramids, level_weights))

        fused.append(weighted_sum)

    return fused


def fuse_images_cuda(
    images: list[np.ndarray],
    config: FusionConfig | None = None,
) -> np.ndarray:
    """Fuse multiple images using CUDA-accelerated processing.

    Pipeline:
    1. Align all images to reference using feature-based homography
    2. Compute sharpness weights on GPU
    3. Build Laplacian pyramids on GPU
    4. Blend pyramids using weights
    5. Collapse to final image

    Args:
        images: List of RGB images (H, W, 3) as float32 [0, 1]
        config: Fusion configuration

    Returns:
        Fused image (H, W, 3) as float32 [0, 1]
    """
    if config is None:
        config = FusionConfig()

    if len(images) == 0:
        raise ValueError("No images to fuse")

    if len(images) == 1:
        return images[0].copy()

    device = config.device if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        logger.info(f"Using CUDA fusion on {torch.cuda.get_device_name()}")
    else:
        logger.warning("CUDA not available, falling back to CPU")

    # Step 1: Align images using feature-based homography (CPU, parallelized)
    logger.info(
        f"Aligning {len(images)} images using {config.alignment_method} with {config.feature_detector}"
    )
    aligned_images = align_images_parallel(images, config)

    # Step 1b: Color-match all images to reference
    # Pick reference that has good saturation but also reasonable color balance
    if not config.luminance_only_fusion and len(aligned_images) > 1:
        logger.info("Selecting color reference with balanced saturation/neutrality")

        def compute_sat(img):
            return np.mean(np.max(img, axis=2) - np.min(img, axis=2))

        def compute_color_cast(img):
            """Compute color cast penalty - deviation of channel means from each other."""
            r, g, b = np.mean(img[:, :, 0]), np.mean(img[:, :, 1]), np.mean(img[:, :, 2])
            mean_all = (r + g + b) / 3
            # RMS deviation from mean
            cast = np.sqrt(((r - mean_all) ** 2 + (g - mean_all) ** 2 + (b - mean_all) ** 2) / 3)
            return cast

        # Score = saturation - penalty * color_cast
        # Higher is better
        scores = []
        for img in aligned_images:
            sat = compute_sat(img)
            cast = compute_color_cast(img)
            # Normalize: sat typically 0-0.3, cast typically 0-0.2
            # Strong penalty for color cast to avoid magenta/green sensors
            score = sat - 2.0 * cast
            scores.append(score)

        best_idx = int(np.argmax(scores))
        ref_img_np = aligned_images[best_idx]
        ref_tensor = _to_tensor(ref_img_np, device)
        
        color_matched_tensors = []
        for i, img in enumerate(aligned_images):
            if i == best_idx:
                color_matched_tensors.append(ref_tensor)
                continue
            
            src_tensor = _to_tensor(img, device)
            matched = color_match_cuda(src_tensor, ref_tensor)
            color_matched_tensors.append(matched)

        # Update tensors list for fusion
        if config.luminance_only_fusion:
            # Re-convert to luminance after color matching
            tensors = [rgb_to_ycbcr_cuda(t)[:, 0:1, :, :] for t in color_matched_tensors]
            # Median chrominance across all color-matched images
            stacked_ycbcr = torch.cat([rgb_to_ycbcr_cuda(t) for t in color_matched_tensors], dim=0)
            ref_cb = torch.median(stacked_ycbcr[:, 1:2, :, :], dim=0, keepdim=True)[0]
            ref_cr = torch.median(stacked_ycbcr[:, 2:3, :, :], dim=0, keepdim=True)[0]
        else:
            tensors = color_matched_tensors

    # Step 2: Compute sharpness weights on GPU
    if config.use_sharpness_weights:
        logger.info("Computing sharpness weights")
        weights = compute_sharpness_weights_cuda(tensors)
    else:
        # Equal weights
        n = len(tensors)
        h, w = tensors[0].shape[2:]
        weights = [torch.ones(1, 1, h, w, device=device) / n for _ in range(n)]

    # Step 3: Laplacian pyramid fusion on GPU
    if config.use_laplacian_pyramid:
        logger.info(f"Building Laplacian pyramids ({config.pyramid_levels} levels)")
        pyramids = [build_laplacian_pyramid_cuda(t, config.pyramid_levels) for t in tensors]

        logger.info("Fusing pyramids")
        fused_pyramid = fuse_laplacian_pyramids_cuda(pyramids, weights)
        fused = collapse_laplacian_pyramid_cuda(fused_pyramid)
    else:
        # Simple weighted average
        fused = sum(t * w for t, w in zip(tensors, weights))

    # Clamp and convert back
    fused = torch.clamp(fused, 0.0, 1.0)

    # Recombine with reference chrominance if luminance-only fusion
    if config.luminance_only_fusion:
        # fused is (1, 1, H, W)
        fused_ycbcr = torch.cat([fused, ref_cb, ref_cr], dim=1)
        fused = ycbcr_to_rgb_cuda(fused_ycbcr)
        logger.info("Recombined fused luminance with reference chrominance")

    result = _to_numpy(fused)

    # Clear GPU memory
    del tensors, weights
    if config.use_laplacian_pyramid:
        del pyramids, fused_pyramid
    torch.cuda.empty_cache()

    logger.info(f"Fusion complete: {len(images)} images -> 1")

    return result


def align_and_fuse_sensor_group_cuda(
    images: list[np.ndarray],
    lens_undistort_fn: callable | None = None,
    lens_models: list | None = None,
    config: FusionConfig | None = None,
) -> np.ndarray:
    """High-level function to align and fuse a sensor group.

    Args:
        images: List of sensor images (H, W, 3) as float32 [0, 1]
        lens_undistort_fn: Optional function to undistort all images uniformly
        lens_models: Optional per-sensor LensDistortionModel list for calibrated undistortion
        config: Fusion configuration

    Returns:
        Fused image (H, W, 3) as float32 [0, 1]
    """
    from l16processor.fusion.lens_correction import undistort_image

    if config is None:
        config = FusionConfig()

    # Apply per-sensor calibrated undistortion (preferred)
    if lens_models is not None:
        logger.info("Applying per-sensor calibrated undistortion")
        images = [
            undistort_image(img, model) if model is not None else img
            for img, model in zip(images, lens_models)
        ]
    elif lens_undistort_fn is not None:
        logger.info("Applying uniform lens undistortion")
        images = [lens_undistort_fn(img) for img in images]

    # Use the union pipeline for better field of view preservation
    return fuse_images_union_cuda(images, config)
