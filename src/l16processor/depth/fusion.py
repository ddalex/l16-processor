"""Depth map fusion from multiple sources.

This module combines depth maps from monocular and stereo estimation
to produce a fused, high-quality depth map.

Usage:
    from l16processor.depth.fusion import DepthFusion

    fusion = DepthFusion()
    fused_depth = fusion.fuse([mono_depth, stereo_depth1, stereo_depth2])
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from l16processor.core.logging import get_logger
from l16processor.core.types import DepthMap

logger = get_logger(__name__)


@dataclass
class DepthFusionConfig:
    """Configuration for depth fusion.

    Attributes:
        use_confidence_weighting: Weight by confidence maps
        use_edge_aware_fusion: Apply edge-aware filtering
        outlier_threshold: Threshold for outlier rejection (std devs)
        bilateral_sigma_space: Spatial sigma for bilateral filter
        bilateral_sigma_depth: Depth sigma for bilateral filter
        min_valid_sources: Minimum sources needed per pixel
    """

    use_confidence_weighting: bool = True
    use_edge_aware_fusion: bool = True
    outlier_threshold: float = 2.0
    bilateral_sigma_space: float = 5.0
    bilateral_sigma_depth: float = 0.1
    min_valid_sources: int = 1


def compute_depth_confidence(
    depth: NDArray[np.float32],
    gradient_weight: float = 0.5,
    variance_window: int = 5,
) -> NDArray[np.float32]:
    """Compute confidence map from depth gradients and local variance.

    High confidence where depth is smooth, low at edges/discontinuities.

    Args:
        depth: Depth map
        gradient_weight: Weight for gradient-based confidence
        variance_window: Window size for variance computation

    Returns:
        Confidence map in [0, 1]
    """
    # Compute gradients
    dy = np.abs(ndimage.sobel(depth, axis=0))
    dx = np.abs(ndimage.sobel(depth, axis=1))
    gradient_mag = np.sqrt(dx**2 + dy**2)

    # Normalize gradient magnitude
    grad_max = np.percentile(gradient_mag, 99)
    if grad_max > 0:
        gradient_conf = 1.0 - np.clip(gradient_mag / grad_max, 0, 1)
    else:
        gradient_conf = np.ones_like(depth)

    # Compute local variance
    local_mean = ndimage.uniform_filter(depth, size=variance_window)
    local_sqr_mean = ndimage.uniform_filter(depth**2, size=variance_window)
    local_var = np.maximum(local_sqr_mean - local_mean**2, 0)

    # Normalize variance
    var_max = np.percentile(local_var, 99)
    if var_max > 0:
        variance_conf = 1.0 - np.clip(local_var / var_max, 0, 1)
    else:
        variance_conf = np.ones_like(depth)

    # Combine
    confidence = gradient_weight * gradient_conf + (1 - gradient_weight) * variance_conf

    # Zero confidence for invalid depths
    confidence[~np.isfinite(depth)] = 0.0

    return confidence.astype(np.float32)


def align_depth_maps(
    depths: list[DepthMap],
    target_shape: tuple[int, int] | None = None,
) -> list[NDArray[np.float32]]:
    """Align depth maps to a common coordinate frame.

    Currently performs simple resize alignment. Full implementation
    would include scale/shift optimization.

    Args:
        depths: List of depth maps to align
        target_shape: Target (H, W) or None for largest

    Returns:
        List of aligned depth arrays
    """
    if not depths:
        return []

    # Determine target shape
    if target_shape is None:
        max_h = max(d.shape[0] for d in depths)
        max_w = max(d.shape[1] for d in depths)
        target_shape = (max_h, max_w)

    aligned = []
    for depth in depths:
        data = depth.data

        if data.shape != target_shape:
            # Resize using zoom
            zoom_h = target_shape[0] / data.shape[0]
            zoom_w = target_shape[1] / data.shape[1]
            data = ndimage.zoom(data, (zoom_h, zoom_w), order=1)

        aligned.append(data)

    return aligned


def weighted_median_fusion(
    depths: list[NDArray[np.float32]],
    weights: list[NDArray[np.float32]] | None = None,
) -> NDArray[np.float32]:
    """Fuse depth maps using weighted median.

    Args:
        depths: List of aligned depth maps
        weights: Optional per-pixel weights for each depth map

    Returns:
        Fused depth map
    """
    if len(depths) == 0:
        raise ValueError("No depth maps to fuse")

    if len(depths) == 1:
        return depths[0].copy()

    # Stack into array
    stacked = np.stack(depths, axis=0)  # (N, H, W)

    if weights is None:
        # Simple median
        fused = np.nanmedian(stacked, axis=0)
    else:
        # Weighted median (approximated by weighted average near median)
        weight_stack = np.stack(weights, axis=0)

        # Normalize weights
        weight_sum = np.sum(weight_stack, axis=0, keepdims=True)
        weight_sum = np.maximum(weight_sum, 1e-6)
        normalized_weights = weight_stack / weight_sum

        # Compute weighted average as approximation
        fused = np.sum(stacked * normalized_weights, axis=0)

    return fused.astype(np.float32)


def reject_outliers(
    depths: list[NDArray[np.float32]],
    threshold: float = 2.0,
) -> list[NDArray[np.float32]]:
    """Reject outlier depths based on deviation from median.

    Args:
        depths: List of depth maps
        threshold: Number of std devs for outlier threshold

    Returns:
        List of depth maps with outliers set to NaN
    """
    if len(depths) < 3:
        return depths

    stacked = np.stack(depths, axis=0)
    median = np.nanmedian(stacked, axis=0)
    mad = np.nanmedian(np.abs(stacked - median), axis=0)

    # Robust std estimate
    std = 1.4826 * mad  # MAD to std conversion for normal distribution

    result = []
    for depth in depths:
        cleaned = depth.copy()
        deviation = np.abs(depth - median)
        outlier_mask = deviation > threshold * std
        cleaned[outlier_mask] = np.nan
        result.append(cleaned)

    return result


def bilateral_filter_depth(
    depth: NDArray[np.float32],
    sigma_space: float = 5.0,
    sigma_depth: float = 0.1,
    window_size: int = 11,
) -> NDArray[np.float32]:
    """Apply bilateral filter to depth map.

    Edge-aware smoothing that preserves depth discontinuities.

    Args:
        depth: Input depth map
        sigma_space: Spatial filter sigma
        sigma_depth: Depth filter sigma
        window_size: Filter window size

    Returns:
        Filtered depth map
    """
    # Simple approximation using guided filter principles
    # Full implementation would use OpenCV bilateral filter

    h, w = depth.shape
    half_win = window_size // 2

    # Pad depth
    padded = np.pad(depth, half_win, mode="reflect")

    # Create output
    filtered = np.zeros_like(depth)
    weight_sum = np.zeros_like(depth)

    # Create spatial weights
    y_coords = np.arange(-half_win, half_win + 1)
    x_coords = np.arange(-half_win, half_win + 1)
    yy, xx = np.meshgrid(y_coords, x_coords, indexing="ij")
    spatial_weight = np.exp(-(xx**2 + yy**2) / (2 * sigma_space**2))

    for dy in range(-half_win, half_win + 1):
        for dx in range(-half_win, half_win + 1):
            # Get shifted depth
            shifted = padded[
                half_win + dy : half_win + dy + h,
                half_win + dx : half_win + dx + w,
            ]

            # Compute depth weight
            depth_diff = np.abs(depth - shifted)
            depth_weight = np.exp(-(depth_diff**2) / (2 * sigma_depth**2))

            # Combined weight
            space_w = spatial_weight[dy + half_win, dx + half_win]
            weight = space_w * depth_weight

            # Handle NaN values
            valid = np.isfinite(shifted)
            weight = np.where(valid, weight, 0)

            filtered += weight * np.nan_to_num(shifted, 0)
            weight_sum += weight

    # Normalize
    filtered = np.where(weight_sum > 0, filtered / weight_sum, depth)

    return filtered.astype(np.float32)


class DepthFusion:
    """Fuse multiple depth maps into a single high-quality output.

    This class combines depth estimates from monocular and stereo
    methods using confidence-weighted fusion with edge preservation.
    """

    def __init__(self, config: DepthFusionConfig | None = None) -> None:
        """Initialize depth fusion.

        Args:
            config: Fusion configuration
        """
        self.config = config or DepthFusionConfig()

    def fuse(
        self,
        depths: list[DepthMap],
        reference_rgb: NDArray[np.float32] | None = None,
    ) -> DepthMap:
        """Fuse multiple depth maps.

        Args:
            depths: List of depth maps to fuse
            reference_rgb: Optional RGB image for edge-aware fusion

        Returns:
            Fused depth map
        """
        if not depths:
            raise ValueError("No depth maps provided")

        if len(depths) == 1:
            return depths[0]

        logger.info("Fusing depth maps", count=len(depths))

        # Align to common shape
        target_shape = (depths[0].shape[0], depths[0].shape[1])
        aligned = align_depth_maps(depths, target_shape)

        # Get or compute confidence maps
        confidences = []
        for i, depth in enumerate(depths):
            if depth.confidence is not None:
                conf = depth.confidence
                if conf.shape != target_shape:
                    zoom_h = target_shape[0] / conf.shape[0]
                    zoom_w = target_shape[1] / conf.shape[1]
                    conf = ndimage.zoom(conf, (zoom_h, zoom_w), order=1)
            else:
                conf = compute_depth_confidence(aligned[i])
            confidences.append(conf)

        # Reject outliers
        if len(aligned) >= 3:
            aligned = reject_outliers(aligned, self.config.outlier_threshold)

        # Fuse using weighted median
        if self.config.use_confidence_weighting:
            fused = weighted_median_fusion(aligned, confidences)
        else:
            fused = weighted_median_fusion(aligned, None)

        # Apply edge-aware filtering
        if self.config.use_edge_aware_fusion:
            fused = bilateral_filter_depth(
                fused,
                self.config.bilateral_sigma_space,
                self.config.bilateral_sigma_depth,
            )

        # Compute fused confidence
        fused_confidence = np.mean(np.stack(confidences, axis=0), axis=0)

        return DepthMap(
            data=fused,
            unit=depths[0].unit,
            min_depth=min(d.min_depth for d in depths),
            max_depth=max(d.max_depth for d in depths),
            confidence=fused_confidence,
        )


def edge_aware_refinement(
    depth: DepthMap,
    rgb: NDArray[np.float32],
    epsilon: float = 0.01,
    window_radius: int = 4,
) -> DepthMap:
    """Refine depth map using guided filtering with RGB edges.

    Uses the RGB image to guide depth smoothing while preserving
    edges that correspond to RGB edges.

    Args:
        depth: Input depth map
        rgb: Guide RGB image, shape (H, W, 3)
        epsilon: Regularization parameter
        window_radius: Filter window radius

    Returns:
        Refined depth map
    """
    # Simple box filter guided filter implementation
    # Full implementation would use more sophisticated approach

    h, w = depth.shape
    window_size = 2 * window_radius + 1
    n = window_size * window_size

    # Convert RGB to grayscale for guidance
    if rgb.ndim == 3:
        guide = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    else:
        guide = rgb

    # Ensure same size
    if guide.shape != depth.shape:
        zoom_h = h / guide.shape[0]
        zoom_w = w / guide.shape[1]
        guide = ndimage.zoom(guide, (zoom_h, zoom_w), order=1)

    # Box filter means
    mean_i = ndimage.uniform_filter(guide, window_size)
    mean_p = ndimage.uniform_filter(depth.data, window_size)
    mean_ip = ndimage.uniform_filter(guide * depth.data, window_size)
    mean_ii = ndimage.uniform_filter(guide * guide, window_size)

    # Covariance and variance
    cov_ip = mean_ip - mean_i * mean_p
    var_i = mean_ii - mean_i * mean_i

    # Linear coefficients
    a = cov_ip / (var_i + epsilon)
    b = mean_p - a * mean_i

    # Filter coefficients
    mean_a = ndimage.uniform_filter(a, window_size)
    mean_b = ndimage.uniform_filter(b, window_size)

    # Output
    refined = mean_a * guide + mean_b

    return DepthMap(
        data=refined.astype(np.float32),
        unit=depth.unit,
        min_depth=depth.min_depth,
        max_depth=depth.max_depth,
        confidence=depth.confidence,
        source_sensor_id=depth.source_sensor_id,
    )
