"""CUDA-accelerated dense optical flow for stereo matching.

This module provides GPU-accelerated dense correspondence estimation
using correlation-based matching with PyTorch.

Supports pure algorithmic stereo and neural network guided stereo.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from PIL import Image

from l16processor.core.logging import get_logger
from l16processor.core.types import DepthMap, FocalGroup

logger = get_logger(__name__)


@dataclass
class CUDAFlowConfig:
    """Configuration for CUDA optical flow.
    
    Attributes:
        max_displacement: Maximum displacement to search (pixels at base resolution)
        patch_size: Size of correlation patch
        stride: Stride for cost volume computation
        num_scales: Number of pyramid scales
        temperature: Softmax temperature for soft argmin
        device: CUDA device
        max_resolution: Maximum resolution for processing (will downscale larger images)
    """
    max_displacement: int = 128
    patch_size: int = 9
    stride: int = 1
    num_scales: int = 4
    temperature: float = 0.1
    device: str = "cuda"
    max_resolution: int = 1024  # Max dimension for memory efficiency


def rgb_to_gray_tensor(image: NDArray[np.float32], device: str = "cuda") -> torch.Tensor:
    """Convert RGB image to grayscale tensor on GPU.
    
    Args:
        image: RGB image (H, W, 3) float32 [0, 1]
        device: Target device
        
    Returns:
        Grayscale tensor (1, 1, H, W)
    """
    # Standard luminance weights
    weights = torch.tensor([0.299, 0.587, 0.114], device=device, dtype=torch.float32)
    
    # Convert to tensor (H, W, 3) -> (1, 3, H, W)
    tensor = torch.from_numpy(image).to(device).permute(2, 0, 1).unsqueeze(0)
    
    # Weighted sum for grayscale
    gray = torch.sum(tensor * weights.view(1, 3, 1, 1), dim=1, keepdim=True)
    
    return gray


def compute_cost_volume_cuda(
    left: torch.Tensor,
    right: torch.Tensor,
    max_disp: int,
    patch_size: int = 9,
) -> torch.Tensor:
    """Compute stereo cost volume using normalized cross-correlation on GPU.
    
    Uses a sliding window approach to compute correlation at each disparity.
    
    Args:
        left: Left image (1, 1, H, W)
        right: Right image (1, 1, H, W)
        max_disp: Maximum disparity to search
        patch_size: Size of matching window
        
    Returns:
        Cost volume (1, max_disp, H, W) with correlation scores
    """
    _, _, h, w = left.shape
    pad = patch_size // 2
    
    # Pad images for border handling
    left_padded = F.pad(left, (pad, pad, pad, pad), mode='reflect')
    right_padded = F.pad(right, (pad + max_disp, pad, pad, pad), mode='reflect')
    
    # Normalize patches for NCC
    def normalize_patches(img, kernel_size):
        """Local mean subtraction and normalization."""
        # Compute local mean
        kernel = torch.ones(1, 1, kernel_size, kernel_size, device=img.device) / (kernel_size ** 2)
        local_mean = F.conv2d(img, kernel, padding=kernel_size // 2)
        
        # Subtract mean
        centered = img - local_mean
        
        # Compute local std
        local_var = F.conv2d(centered ** 2, kernel, padding=kernel_size // 2)
        local_std = torch.sqrt(local_var + 1e-8)
        
        # Normalize
        normalized = centered / local_std
        return normalized
    
    left_norm = normalize_patches(left_padded, patch_size)
    right_norm = normalize_patches(right_padded, patch_size)
    
    # Compute correlation at each disparity level
    cost_volume = torch.zeros(1, max_disp, h, w, device=left.device, dtype=torch.float32)
    
    # Correlation kernel
    kernel = torch.ones(1, 1, patch_size, patch_size, device=left.device) / (patch_size ** 2)
    
    for d in range(max_disp):
        # Shift right image by disparity d
        right_shifted = right_norm[:, :, pad:pad+h, pad+max_disp-d:pad+max_disp-d+w]
        left_crop = left_norm[:, :, pad:pad+h, pad:pad+w]
        
        # Compute NCC (normalized cross-correlation)
        product = left_crop * right_shifted
        correlation = F.conv2d(
            F.pad(product, (pad, pad, pad, pad), mode='reflect'),
            kernel,
            padding=0
        )
        
        cost_volume[:, d, :, :] = correlation[:, 0, :h, :w]
    
    return cost_volume


def compute_cost_volume_fast(
    left: torch.Tensor,
    right: torch.Tensor,
    max_disp: int,
    use_census: bool = True,
) -> torch.Tensor:
    """Fast cost volume using Census transform + SAD.
    
    Census transform is robust to lighting differences and provides
    better matching than raw pixel differences.
    
    Args:
        left: Left image (1, 1, H, W)
        right: Right image (1, 1, H, W)  
        max_disp: Maximum disparity
        use_census: Use Census transform (more robust)
        
    Returns:
        Cost volume (1, max_disp, H, W) - lower is better match
    """
    _, _, h, w = left.shape
    device = left.device
    
    if use_census:
        # Census transform: compare center pixel to neighbors
        # Creates a binary pattern robust to illumination changes
        def census_transform(img, radius=3):
            """Compute census transform using unfold."""
            _, _, ih, iw = img.shape
            kernel_size = 2 * radius + 1
            
            # Pad image
            padded = F.pad(img, (radius, radius, radius, radius), mode='reflect')
            
            # Unfold into patches
            patches = F.unfold(padded, kernel_size)  # (1, k*k, H*W)
            patches = patches.view(kernel_size * kernel_size, ih, iw)
            
            # Center pixel is at index (k*k)//2
            center_idx = (kernel_size * kernel_size) // 2
            center = patches[center_idx:center_idx+1]  # (1, H, W)
            
            # Compare each position to center
            census = (patches > center).float()  # (k*k, H, W)
            
            # Remove center comparison (always 0)
            census = torch.cat([census[:center_idx], census[center_idx+1:]], dim=0)
            
            return census.permute(1, 2, 0)  # (H, W, k*k-1)
        
        left_census = census_transform(left)
        right_census = census_transform(right)
        
        cost_volume = torch.zeros(1, max_disp, h, w, device=device, dtype=torch.float32)
        
        for d in range(max_disp):
            if d == 0:
                # Hamming distance between census codes
                diff = torch.abs(left_census - right_census).sum(dim=-1)
            else:
                right_shifted = torch.zeros_like(right_census)
                right_shifted[:, d:, :] = right_census[:, :-d, :]
                diff = torch.abs(left_census - right_shifted).sum(dim=-1)
            
            cost_volume[0, d, :, :] = diff
    else:
        # Simple SAD
        cost_volume = torch.zeros(1, max_disp, h, w, device=device, dtype=torch.float32)
        
        for d in range(max_disp):
            if d == 0:
                diff = torch.abs(left - right)
            else:
                right_shifted = F.pad(right[:, :, :, d:], (0, d, 0, 0), mode='constant', value=0)
                diff = torch.abs(left - right_shifted)
            
            cost_volume[:, d, :, :] = diff[:, 0, :, :]
    
    # Apply box filter for cost aggregation
    kernel_size = 5
    kernel = torch.ones(1, 1, kernel_size, kernel_size, device=device) / (kernel_size ** 2)
    
    for d in range(max_disp):
        cost_volume[:, d:d+1, :, :] = F.conv2d(
            F.pad(cost_volume[:, d:d+1, :, :], (kernel_size//2,)*4, mode='reflect'),
            kernel
        )[:, :, :h, :w]
    
    # Invert so higher = better match (for consistency with NCC)
    cost_volume = 1.0 - cost_volume / cost_volume.max()
    
    return cost_volume


def soft_argmin(cost_volume: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    """Extract disparity using differentiable soft argmin.
    
    Args:
        cost_volume: Cost volume (1, D, H, W) where higher = better match
        temperature: Softmax temperature (lower = sharper)
        
    Returns:
        Disparity map (H, W)
    """
    _, num_disp, h, w = cost_volume.shape
    
    # Create disparity indices
    disp_indices = torch.arange(num_disp, device=cost_volume.device, dtype=torch.float32)
    disp_indices = disp_indices.view(1, num_disp, 1, 1)
    
    # Softmax over disparity dimension
    weights = F.softmax(cost_volume / temperature, dim=1)
    
    # Weighted sum of disparities
    disparity = torch.sum(weights * disp_indices, dim=1)
    
    return disparity.squeeze(0)


def winner_take_all(cost_volume: torch.Tensor) -> torch.Tensor:
    """Extract disparity using winner-take-all (argmax).
    
    Args:
        cost_volume: Cost volume (1, D, H, W)
        
    Returns:
        Disparity map (H, W)
    """
    disparity = torch.argmax(cost_volume, dim=1).float()
    return disparity.squeeze(0)


def refine_disparity_bilateral(
    disparity: torch.Tensor,
    guide: torch.Tensor,
    sigma_spatial: float = 10.0,
    sigma_color: float = 0.1,
    kernel_size: int = 9,
) -> torch.Tensor:
    """Refine disparity using edge-aware bilateral filtering.
    
    Args:
        disparity: Raw disparity (H, W)
        guide: Guide image for edge preservation (1, 1, H, W)
        sigma_spatial: Spatial sigma
        sigma_color: Color/intensity sigma
        kernel_size: Filter kernel size
        
    Returns:
        Refined disparity (H, W)
    """
    h, w = disparity.shape
    device = disparity.device
    
    # Create spatial kernel
    pad = kernel_size // 2
    y_coords = torch.arange(-pad, pad + 1, device=device, dtype=torch.float32)
    x_coords = torch.arange(-pad, pad + 1, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(y_coords, x_coords, indexing='ij')
    spatial_kernel = torch.exp(-(xx**2 + yy**2) / (2 * sigma_spatial**2))
    
    # Pad inputs
    disp_padded = F.pad(disparity.unsqueeze(0).unsqueeze(0), (pad,)*4, mode='reflect')
    guide_padded = F.pad(guide, (pad,)*4, mode='reflect')
    
    # Unfold into patches
    disp_patches = F.unfold(disp_padded, kernel_size)  # (1, k*k, H*W)
    guide_patches = F.unfold(guide_padded, kernel_size)  # (1, k*k, H*W)
    guide_center = guide[:, :, :, :].reshape(1, 1, -1)  # (1, 1, H*W)
    
    # Compute color weights
    color_diff = (guide_patches - guide_center) ** 2
    color_weights = torch.exp(-color_diff / (2 * sigma_color**2))
    
    # Combined weights
    spatial_flat = spatial_kernel.reshape(1, -1, 1)
    weights = spatial_flat * color_weights
    weights = weights / (weights.sum(dim=1, keepdim=True) + 1e-8)
    
    # Weighted average
    refined = (disp_patches * weights).sum(dim=1)
    refined = refined.reshape(h, w)
    
    return refined


def compute_dense_flow_cuda(
    source: NDArray[np.float32],
    target: NDArray[np.float32],
    config: CUDAFlowConfig | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Compute dense optical flow from source to target using CUDA.
    
    Uses multi-scale correlation-based matching.
    
    Args:
        source: Source image (H, W, 3) float32 [0, 1]
        target: Target image (H, W, 3) float32 [0, 1]
        config: Flow configuration
        
    Returns:
        Tuple of (flow_x, flow_y) displacement maps in pixels
    """
    cfg = config or CUDAFlowConfig()
    device = cfg.device
    
    if not torch.cuda.is_available() and device == "cuda":
        logger.warning("CUDA not available, falling back to CPU")
        device = "cpu"
    
    # Convert to grayscale tensors
    src_gray = rgb_to_gray_tensor(source, device)
    tgt_gray = rgb_to_gray_tensor(target, device)
    
    h, w = source.shape[:2]
    
    # Multi-scale pyramid
    flow_x = torch.zeros(h, w, device=device)
    flow_y = torch.zeros(h, w, device=device)
    
    for scale in range(cfg.num_scales - 1, -1, -1):
        scale_factor = 2 ** scale
        sh, sw = h // scale_factor, w // scale_factor
        
        # Downsample
        src_scaled = F.interpolate(src_gray, size=(sh, sw), mode='bilinear', align_corners=False)
        tgt_scaled = F.interpolate(tgt_gray, size=(sh, sw), mode='bilinear', align_corners=False)
        
        # Scale flow from previous level
        if scale < cfg.num_scales - 1:
            flow_x_scaled = F.interpolate(
                flow_x.unsqueeze(0).unsqueeze(0), size=(sh, sw), mode='bilinear', align_corners=False
            ).squeeze() * 2
            flow_y_scaled = F.interpolate(
                flow_y.unsqueeze(0).unsqueeze(0), size=(sh, sw), mode='bilinear', align_corners=False  
            ).squeeze() * 2
        else:
            flow_x_scaled = torch.zeros(sh, sw, device=device)
            flow_y_scaled = torch.zeros(sh, sw, device=device)
        
        # Warp target by current flow estimate
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(-1, 1, sh, device=device),
            torch.linspace(-1, 1, sw, device=device),
            indexing='ij'
        )
        
        # Add flow (convert pixels to normalized coords)
        grid_x_warped = grid_x + flow_x_scaled * 2 / sw
        grid_y_warped = grid_y + flow_y_scaled * 2 / sh
        grid = torch.stack([grid_x_warped, grid_y_warped], dim=-1).unsqueeze(0)
        
        tgt_warped = F.grid_sample(tgt_scaled, grid, mode='bilinear', padding_mode='border', align_corners=False)
        
        # Compute residual flow using cost volume
        max_disp_scale = max(16, cfg.max_displacement // scale_factor)
        
        # Search in both directions for general flow
        cost_pos = compute_cost_volume_fast(src_scaled, tgt_warped, max_disp_scale)
        
        # For negative disparities, swap images
        cost_neg = compute_cost_volume_fast(tgt_warped, src_scaled, max_disp_scale)
        cost_neg = torch.flip(cost_neg, dims=[1])  # Flip disparity direction
        
        # Combine (simple: use positive direction for now)
        disp_x = soft_argmin(cost_pos, cfg.temperature)
        
        # Also compute vertical flow
        src_t = src_scaled.permute(0, 1, 3, 2)  # Transpose
        tgt_t = tgt_warped.permute(0, 1, 3, 2)
        cost_v = compute_cost_volume_fast(src_t, tgt_t, max_disp_scale // 2)
        disp_y = soft_argmin(cost_v, cfg.temperature).t()  # Transpose back
        
        # Accumulate flow
        flow_x_scaled = flow_x_scaled + disp_x
        flow_y_scaled = flow_y_scaled + disp_y
        
        # Upsample for next scale
        if scale > 0:
            flow_x = F.interpolate(
                flow_x_scaled.unsqueeze(0).unsqueeze(0), size=(h, w), mode='bilinear', align_corners=False
            ).squeeze()
            flow_y = F.interpolate(
                flow_y_scaled.unsqueeze(0).unsqueeze(0), size=(h, w), mode='bilinear', align_corners=False
            ).squeeze()
        else:
            flow_x = flow_x_scaled
            flow_y = flow_y_scaled
    
    # Refine with bilateral filter
    guide = rgb_to_gray_tensor(source, device)
    guide_resized = F.interpolate(guide, size=(h, w), mode='bilinear', align_corners=False)
    
    flow_x = refine_disparity_bilateral(flow_x, guide_resized)
    flow_y = refine_disparity_bilateral(flow_y, guide_resized)
    
    return flow_x.cpu().numpy(), flow_y.cpu().numpy()


def compute_stereo_disparity_cuda(
    left: NDArray[np.float32],
    right: NDArray[np.float32],
    config: CUDAFlowConfig | None = None,
) -> NDArray[np.float32]:
    """Compute stereo disparity using CUDA-accelerated correlation.
    
    Optimized for horizontal stereo (epipolar lines are horizontal).
    
    Args:
        left: Left image (H, W, 3) float32 [0, 1]
        right: Right image (H, W, 3) float32 [0, 1]
        config: Flow configuration
        
    Returns:
        Disparity map (H, W) in pixels
    """
    cfg = config or CUDAFlowConfig()
    device = cfg.device
    
    if not torch.cuda.is_available() and device == "cuda":
        logger.warning("CUDA not available, falling back to CPU")
        device = "cpu"
    
    logger.info(f"Computing stereo disparity on {device.upper()}")
    
    # Convert to grayscale tensors
    left_gray = rgb_to_gray_tensor(left, device)
    right_gray = rgb_to_gray_tensor(right, device)
    
    h, w = left.shape[:2]
    
    # Multi-scale for robustness
    disparity = None
    
    for scale in range(cfg.num_scales - 1, -1, -1):
        scale_factor = 2 ** scale
        sh, sw = h // scale_factor, w // scale_factor
        max_disp_scale = cfg.max_displacement // scale_factor
        
        # Downsample
        left_scaled = F.interpolate(left_gray, size=(sh, sw), mode='bilinear', align_corners=False)
        right_scaled = F.interpolate(right_gray, size=(sh, sw), mode='bilinear', align_corners=False)
        
        # Initialize or upsample from coarser scale
        if disparity is not None:
            disparity = F.interpolate(
                disparity.unsqueeze(0).unsqueeze(0), 
                size=(sh, sw), 
                mode='bilinear', 
                align_corners=False
            ).squeeze() * 2  # Scale disparity values
            
            # Warp right image by current disparity estimate
            grid_y, grid_x = torch.meshgrid(
                torch.linspace(-1, 1, sh, device=device),
                torch.linspace(-1, 1, sw, device=device),
                indexing='ij'
            )
            grid_x_warped = grid_x + disparity * 2 / sw
            grid = torch.stack([grid_x_warped, grid_y], dim=-1).unsqueeze(0)
            right_warped = F.grid_sample(
                right_scaled, grid, mode='bilinear', padding_mode='border', align_corners=False
            )
            
            # Compute residual disparity
            cost_volume = compute_cost_volume_fast(left_scaled, right_warped, max_disp_scale // 2)
            residual = soft_argmin(cost_volume, cfg.temperature)
            disparity = disparity + residual
        else:
            # First scale: full search
            cost_volume = compute_cost_volume_fast(left_scaled, right_scaled, max_disp_scale)
            disparity = soft_argmin(cost_volume, cfg.temperature)
    
    # Final refinement with bilateral filter
    guide = rgb_to_gray_tensor(left, device)
    disparity_full = F.interpolate(
        disparity.unsqueeze(0).unsqueeze(0), size=(h, w), mode='bilinear', align_corners=False
    ).squeeze()
    
    disparity_refined = refine_disparity_bilateral(disparity_full, guide)
    
    logger.info(
        f"Disparity range: {disparity_refined.min().item():.1f} to {disparity_refined.max().item():.1f} pixels"
    )
    
    return disparity_refined.cpu().numpy()


def stereo_depth_cuda(
    left: NDArray[np.float32],
    right: NDArray[np.float32],
    baseline_mm: float,
    focal_length_px: float,
    config: CUDAFlowConfig | None = None,
) -> DepthMap:
    """Compute depth from stereo pair using CUDA-accelerated matching.
    
    Args:
        left: Left image (H, W, 3) float32 [0, 1]
        right: Right image (H, W, 3) float32 [0, 1]
        baseline_mm: Stereo baseline in mm
        focal_length_px: Focal length in pixels
        config: Flow configuration
        
    Returns:
        DepthMap with depth in mm
    """
    # Compute disparity
    disparity = compute_stereo_disparity_cuda(left, right, config)
    
    # Convert to depth: depth = baseline * focal_length / disparity
    min_disp = 1.0  # Avoid division by zero
    disparity_safe = np.maximum(disparity, min_disp)
    
    depth_mm = (baseline_mm * focal_length_px) / disparity_safe
    
    # Mark invalid regions
    depth_mm[disparity < min_disp] = np.inf
    
    # Compute valid range
    valid = np.isfinite(depth_mm) & (depth_mm > 0)
    min_depth = float(depth_mm[valid].min()) if valid.any() else 0.0
    max_depth = float(depth_mm[valid].max()) if valid.any() else 100000.0
    
    logger.info(f"Depth range: {min_depth:.0f}mm to {max_depth:.0f}mm")
    
    return DepthMap(
        data=depth_mm.astype(np.float32),
        unit="mm",
        min_depth=min_depth,
        max_depth=max_depth,
    )


def warp_image_with_flow(
    image: NDArray[np.float32],
    flow_x: NDArray[np.float32],
    flow_y: NDArray[np.float32],
    device: str = "cuda",
) -> NDArray[np.float32]:
    """Warp image using dense flow field on GPU.
    
    Args:
        image: Image to warp (H, W, 3) float32
        flow_x: Horizontal flow (H, W) in pixels
        flow_y: Vertical flow (H, W) in pixels
        device: CUDA device
        
    Returns:
        Warped image (H, W, 3)
    """
    if not torch.cuda.is_available() and device == "cuda":
        device = "cpu"
    
    h, w = image.shape[:2]
    
    # Convert to tensor
    img_tensor = torch.from_numpy(image).to(device).permute(2, 0, 1).unsqueeze(0)
    flow_x_t = torch.from_numpy(flow_x).to(device)
    flow_y_t = torch.from_numpy(flow_y).to(device)
    
    # Create sampling grid
    grid_y, grid_x = torch.meshgrid(
        torch.linspace(-1, 1, h, device=device),
        torch.linspace(-1, 1, w, device=device),
        indexing='ij'
    )
    
    # Add flow (convert pixels to normalized coords)
    grid_x_warped = grid_x + flow_x_t * 2 / w
    grid_y_warped = grid_y + flow_y_t * 2 / h
    grid = torch.stack([grid_x_warped, grid_y_warped], dim=-1).unsqueeze(0)
    
    # Sample
    warped = F.grid_sample(img_tensor, grid, mode='bilinear', padding_mode='border', align_corners=False)
    
    return warped.squeeze(0).permute(1, 2, 0).cpu().numpy()


def find_best_stereo_pair(
    sensors: list,
    device: str = "cuda",
    scale: int = 4,
    max_vertical_shift: float = 100.0,
) -> tuple[int, int, float]:
    """Find the best stereo pair among sensors.
    
    Selects the pair with maximum horizontal baseline and minimal vertical shift.
    Uses phase correlation for fast global shift estimation.
    
    Args:
        sensors: List of ExtractedSensor objects with rgb_data
        device: CUDA device
        scale: Downscale factor for shift estimation
        max_vertical_shift: Maximum allowed vertical shift in pixels
        
    Returns:
        Tuple of (left_index, right_index, baseline_pixels)
    """
    from skimage.registration import phase_cross_correlation
    
    n = len(sensors)
    if n < 2:
        raise ValueError("Need at least 2 sensors for stereo")
    
    h, w = sensors[0].rgb_data.shape[:2]
    sh, sw = h // scale, w // scale
    
    # Cache downsampled grayscale images
    grays = []
    for s in sensors:
        gray = rgb_to_gray_tensor(s.rgb_data, device)
        gray_small = F.interpolate(gray, size=(sh, sw), mode='bilinear', align_corners=False)
        grays.append(gray_small.squeeze().cpu().numpy())
    
    # Find best pair
    best_pair = (0, 1)
    best_baseline = 0.0
    
    for i in range(n):
        for j in range(i + 1, n):
            shift, _, _ = phase_cross_correlation(grays[i], grays[j], upsample_factor=10)
            dy, dx = shift[0] * scale, shift[1] * scale
            
            if abs(dy) < max_vertical_shift and abs(dx) > best_baseline:
                best_baseline = abs(dx)
                best_pair = (i, j) if dx > 0 else (j, i)
    
    logger.info(
        f"Best stereo pair: sensors {best_pair[0]} & {best_pair[1]}, "
        f"baseline={best_baseline:.0f}px"
    )
    
    return best_pair[0], best_pair[1], best_baseline


def compute_depth_from_sensors(
    sensors: list,
    config: CUDAFlowConfig | None = None,
    focal_length_px: float = 2000.0,
    baseline_mm: float = 12.0,
    scale: int = 4,
) -> DepthMap:
    """Compute depth map from L16 sensor array using CUDA stereo matching.
    
    Automatically finds the best stereo pair and computes disparity.
    
    Args:
        sensors: List of ExtractedSensor objects (should be same focal group)
        config: CUDA flow configuration
        focal_length_px: Focal length in pixels (default: 2.8mm / 1.4um = 2000)
        baseline_mm: Physical baseline estimate in mm
        scale: Downscale factor for processing (4 = 1/4 resolution)
        
    Returns:
        DepthMap with depth in mm
    """
    cfg = config or CUDAFlowConfig()
    device = cfg.device
    
    if not torch.cuda.is_available() and device == "cuda":
        logger.warning("CUDA not available, falling back to CPU")
        device = "cpu"
    
    # Find best stereo pair
    left_idx, right_idx, baseline_px = find_best_stereo_pair(
        sensors, device=device, scale=scale
    )
    
    left = sensors[left_idx]
    right = sensors[right_idx]
    
    h, w = left.rgb_data.shape[:2]
    sh, sw = h // scale, w // scale
    
    # Prepare images
    left_gray = F.interpolate(
        rgb_to_gray_tensor(left.rgb_data, device),
        size=(sh, sw), mode='bilinear', align_corners=False
    )
    right_gray = F.interpolate(
        rgb_to_gray_tensor(right.rgb_data, device),
        size=(sh, sw), mode='bilinear', align_corners=False
    )
    
    # Compute disparity
    max_disp = min(cfg.max_displacement, int(baseline_px / scale) + 32)
    logger.info(f"Computing stereo at {sh}x{sw}, max_disp={max_disp}")
    
    cost_volume = compute_cost_volume_fast(left_gray, right_gray, max_disp)
    disparity = soft_argmin(cost_volume, cfg.temperature)
    
    # Scale disparity values back to full resolution
    disparity_full = disparity * scale
    
    # Upsample to full image resolution
    disp_upsampled = F.interpolate(
        disparity_full.unsqueeze(0).unsqueeze(0),
        size=(h, w),
        mode='bilinear',
        align_corners=False
    ).squeeze()
    
    disp_np = disp_upsampled.cpu().numpy()
    
    logger.info(f"Disparity range: {disp_np.min():.1f} to {disp_np.max():.1f} px")
    
    # Convert to depth: depth = baseline * focal / disparity
    min_disp = 0.5  # Avoid division by zero
    depth_mm = (baseline_mm * focal_length_px) / np.maximum(disp_np, min_disp)
    depth_mm = np.clip(depth_mm, 100, 100000).astype(np.float32)
    
    valid = np.isfinite(depth_mm)
    min_depth = float(depth_mm[valid].min()) if valid.any() else 100.0
    max_depth = float(depth_mm[valid].max()) if valid.any() else 100000.0
    
    logger.info(f"Depth range: {min_depth:.0f}mm to {max_depth:.0f}mm")
    
    return DepthMap(
        data=depth_mm,
        unit="mm",
        min_depth=min_depth,
        max_depth=max_depth,
    )


def load_midas_model(device: str = "cuda") -> tuple:
    """Load MiDaS depth estimation model.
    
    Args:
        device: CUDA device
        
    Returns:
        Tuple of (model, transform)
    """
    import torch
    
    midas = torch.hub.load('intel-isl/MiDaS', 'DPT_Large', trust_repo=True)
    midas.to(device).eval()
    
    midas_transforms = torch.hub.load('intel-isl/MiDaS', 'transforms', trust_repo=True)
    transform = midas_transforms.dpt_transform
    
    return midas, transform


def estimate_neural_depth(
    image: NDArray[np.float32],
    midas_model: tuple | None = None,
    device: str = "cuda",
) -> NDArray[np.float32]:
    """Estimate depth using MiDaS neural network.
    
    Args:
        image: RGB image (H, W, 3) float32 [0, 1]
        midas_model: Pre-loaded (model, transform) tuple, or None to load
        device: CUDA device
        
    Returns:
        Depth map (H, W) - higher values = closer (inverse depth)
    """
    if midas_model is None:
        midas, transform = load_midas_model(device)
    else:
        midas, transform = midas_model
    
    h, w = image.shape[:2]
    
    # Convert to uint8 for MiDaS transform
    img_uint8 = (image * 255).astype(np.uint8)
    
    # Transform and predict
    input_batch = transform(img_uint8).to(device)
    
    with torch.no_grad():
        prediction = midas(input_batch)
        prediction = F.interpolate(
            prediction.unsqueeze(1),
            size=(h, w),
            mode='bicubic',
            align_corners=False,
        ).squeeze()
    
    return prediction.cpu().numpy()


def compute_depth_nn_guided(
    sensors: list,
    config: CUDAFlowConfig | None = None,
    focal_length_px: float = 2000.0,
    baseline_mm: float = 12.0,
    scale: int = 4,
    prior_weight: float = 15.0,
    midas_model: tuple | None = None,
) -> DepthMap:
    """Compute depth using neural network guided stereo matching.
    
    Uses MiDaS to get a monocular depth prior, then refines it using
    stereo matching between sensor pairs. This combines the semantic
    understanding of neural networks with the geometric precision of
    stereo matching.
    
    Args:
        sensors: List of ExtractedSensor objects (same focal group)
        config: CUDA flow configuration
        focal_length_px: Focal length in pixels
        baseline_mm: Physical baseline estimate in mm
        scale: Downscale factor for stereo processing
        prior_weight: Weight for neural depth prior (0=no prior, higher=stronger)
        midas_model: Pre-loaded MiDaS model tuple, or None to load
        
    Returns:
        DepthMap with refined depth in mm
    """
    cfg = config or CUDAFlowConfig()
    device = cfg.device
    
    if not torch.cuda.is_available() and device == "cuda":
        logger.warning("CUDA not available, falling back to CPU")
        device = "cpu"
    
    logger.info("Computing neural network guided stereo depth")
    
    # Load MiDaS if not provided
    if midas_model is None:
        logger.info("Loading MiDaS model...")
        midas_model = load_midas_model(device)
    
    # Get neural depth from first sensor
    ref_img = sensors[0].rgb_data
    h, w = ref_img.shape[:2]
    sh, sw = h // scale, w // scale
    
    logger.info("Estimating monocular depth with MiDaS...")
    nn_depth = estimate_neural_depth(ref_img, midas_model, device)
    
    # Normalize neural depth to [0, 1]
    nn_min, nn_max = nn_depth.min(), nn_depth.max()
    nn_norm = (nn_depth - nn_min) / (nn_max - nn_min + 1e-8)
    
    # Find best stereo pair
    left_idx, right_idx, baseline_px = find_best_stereo_pair(
        sensors, device=device, scale=scale
    )
    left = sensors[left_idx]
    right = sensors[right_idx]
    
    logger.info(f"Stereo pair: sensors {left_idx} & {right_idx}, baseline={baseline_px:.0f}px")
    
    # Map neural depth to expected disparity
    # Higher neural depth = closer = higher disparity
    max_disp = min(cfg.max_displacement, int(baseline_px / scale) + 32)
    expected_disp = nn_norm * max_disp * 0.8  # Leave headroom
    
    # Downsample expected disparity
    expected_disp_small = np.array(
        Image.fromarray(expected_disp.astype(np.float32)).resize((sw, sh), Image.BILINEAR)
    )
    expected_disp_t = torch.from_numpy(expected_disp_small).to(device)
    
    # Prepare stereo images
    left_gray = F.interpolate(
        rgb_to_gray_tensor(left.rgb_data, device),
        size=(sh, sw), mode='bilinear', align_corners=False
    )
    right_gray = F.interpolate(
        rgb_to_gray_tensor(right.rgb_data, device),
        size=(sh, sw), mode='bilinear', align_corners=False
    )
    
    # Compute stereo cost volume
    logger.info(f"Computing stereo at {sh}x{sw}, max_disp={max_disp}")
    cost_volume = compute_cost_volume_fast(left_gray, right_gray, max_disp, use_census=True)
    
    # Apply neural depth prior as soft constraint
    # Cost penalty for disparities far from expected
    disp_indices = torch.arange(max_disp, device=device, dtype=torch.float32)
    disp_indices = disp_indices.view(1, max_disp, 1, 1)
    
    disp_diff = (disp_indices - expected_disp_t.unsqueeze(0).unsqueeze(0)) ** 2
    prior_cost = disp_diff / (max_disp ** 2) * prior_weight
    
    # Combine costs (census cost is lower=better, so add penalty)
    cost_guided = cost_volume + prior_cost
    
    # Extract disparity using soft argmin (negate because higher=better for softmax)
    disparity = soft_argmin(-cost_guided, cfg.temperature)
    
    # Scale and upsample to full resolution
    disparity_full = disparity * scale
    disp_upsampled = F.interpolate(
        disparity_full.unsqueeze(0).unsqueeze(0),
        size=(h, w),
        mode='bilinear',
        align_corners=False
    ).squeeze()
    
    disp_np = disp_upsampled.cpu().numpy()
    logger.info(f"Guided disparity: {disp_np.min():.1f} to {disp_np.max():.1f} px")
    
    # Convert to metric depth
    min_disp = 0.5
    depth_mm = (baseline_mm * focal_length_px) / np.maximum(disp_np, min_disp)
    depth_mm = np.clip(depth_mm, 100, 100000).astype(np.float32)
    
    valid = np.isfinite(depth_mm)
    min_depth = float(depth_mm[valid].min()) if valid.any() else 100.0
    max_depth = float(depth_mm[valid].max()) if valid.any() else 100000.0
    
    logger.info(f"Depth range: {min_depth:.0f}mm to {max_depth:.0f}mm")
    
    return DepthMap(
        data=depth_mm,
        unit="mm",
        min_depth=min_depth,
        max_depth=max_depth,
    )
