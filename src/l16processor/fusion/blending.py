"""Image blending for multi-view fusion.

This module provides blending algorithms to combine aligned images
from multiple sensors while handling exposure differences and
maintaining consistency.

Usage:
    from l16processor.fusion.blending import ImageBlender

    blender = ImageBlender()
    fused = blender.blend(aligned_images, weights)
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from l16processor.core.logging import get_logger

logger = get_logger(__name__)


class BlendMode(Enum):
    """Blending mode for image fusion."""

    AVERAGE = auto()  # Simple average
    WEIGHTED = auto()  # Weighted average
    MEDIAN = auto()  # Pixel-wise median
    EXPOSURE_WEIGHTED = auto()  # HDR-style exposure weighting
    LAPLACIAN = auto()  # Laplacian pyramid blending


@dataclass
class BlendConfig:
    """Configuration for image blending.

    Attributes:
        mode: Blending mode
        exposure_compensation: Enable exposure compensation
        color_consistency: Enable color consistency correction
        outlier_rejection: Enable outlier pixel rejection
        outlier_threshold: Threshold for outlier detection (std devs)
        pyramid_levels: Levels for Laplacian pyramid blending
    """

    mode: BlendMode = BlendMode.WEIGHTED
    exposure_compensation: bool = True
    color_consistency: bool = True
    outlier_rejection: bool = True
    outlier_threshold: float = 2.5
    pyramid_levels: int = 4


def compute_exposure_weight(
    image: NDArray[np.float32],
    well_exposed_range: tuple[float, float] = (0.2, 0.8),
    sigma: float = 0.2,
) -> NDArray[np.float32]:
    """Compute exposure-based weight for HDR-style fusion.

    Gives higher weight to well-exposed pixels.

    Args:
        image: RGB image in [0, 1]
        well_exposed_range: Range of well-exposed values
        sigma: Width of weight falloff

    Returns:
        Weight map in [0, 1]
    """
    # Convert to luminance
    luminance = 0.299 * image[:, :, 0] + 0.587 * image[:, :, 1] + 0.114 * image[:, :, 2]

    # Center of well-exposed range
    center = (well_exposed_range[0] + well_exposed_range[1]) / 2

    # Gaussian weight centered on well-exposed range
    weight = np.exp(-((luminance - center) ** 2) / (2 * sigma ** 2))

    # Reduce weight for very dark or very bright regions
    weight *= np.clip(luminance / 0.1, 0, 1)  # Dark regions
    weight *= np.clip((1 - luminance) / 0.1, 0, 1)  # Bright regions

    return weight.astype(np.float32)


def estimate_exposure_ratio(
    source: NDArray[np.float32],
    target: NDArray[np.float32],
    mask: NDArray[np.bool_] | None = None,
) -> float:
    """Estimate exposure ratio between two images.

    Args:
        source: Source image
        target: Target image
        mask: Optional mask for valid pixels

    Returns:
        Exposure ratio (target / source)
    """
    # Use luminance
    lum_src = 0.299 * source[:, :, 0] + 0.587 * source[:, :, 1] + 0.114 * source[:, :, 2]
    lum_tgt = 0.299 * target[:, :, 0] + 0.587 * target[:, :, 1] + 0.114 * target[:, :, 2]

    # Apply mask
    if mask is not None:
        lum_src = lum_src[mask]
        lum_tgt = lum_tgt[mask]
    else:
        lum_src = lum_src.ravel()
        lum_tgt = lum_tgt.ravel()

    # Filter out very dark or saturated pixels
    valid = (lum_src > 0.05) & (lum_src < 0.95) & (lum_tgt > 0.05) & (lum_tgt < 0.95)
    lum_src = lum_src[valid]
    lum_tgt = lum_tgt[valid]

    if len(lum_src) == 0:
        return 1.0

    # Robust ratio estimation using median
    ratio = np.median(lum_tgt / np.maximum(lum_src, 1e-6))

    return float(np.clip(ratio, 0.1, 10.0))


def compensate_exposure(
    image: NDArray[np.float32],
    target_exposure: float = 1.0,
    current_exposure: float | None = None,
    reference: NDArray[np.float32] | None = None,
) -> NDArray[np.float32]:
    """Compensate image exposure.

    Args:
        image: Input image
        target_exposure: Target exposure level
        current_exposure: Current exposure (or None to estimate)
        reference: Reference image for estimation

    Returns:
        Exposure-compensated image
    """
    if current_exposure is None:
        if reference is not None:
            ratio = estimate_exposure_ratio(image, reference)
        else:
            # Estimate from image mean
            current = np.mean(image)
            ratio = target_exposure / max(current, 0.01)
    else:
        ratio = target_exposure / current_exposure

    compensated = np.clip(image * ratio, 0.0, 1.0)
    return compensated.astype(np.float32)


def estimate_color_correction(
    source: NDArray[np.float32],
    target: NDArray[np.float32],
    mask: NDArray[np.bool_] | None = None,
) -> NDArray[np.float32]:
    """Estimate per-channel color correction.

    Args:
        source: Source image to correct
        target: Target image to match
        mask: Optional mask for valid pixels

    Returns:
        Color correction gains [r_gain, g_gain, b_gain]
    """
    gains = np.ones(3, dtype=np.float32)

    for c in range(3):
        src_c = source[:, :, c]
        tgt_c = target[:, :, c]

        if mask is not None:
            src_c = src_c[mask]
            tgt_c = tgt_c[mask]
        else:
            src_c = src_c.ravel()
            tgt_c = tgt_c.ravel()

        # Filter valid pixels
        valid = (src_c > 0.05) & (src_c < 0.95) & (tgt_c > 0.05) & (tgt_c < 0.95)
        src_c = src_c[valid]
        tgt_c = tgt_c[valid]

        if len(src_c) > 0:
            ratio = np.median(tgt_c / np.maximum(src_c, 1e-6))
            gains[c] = np.clip(ratio, 0.5, 2.0)

    return gains


def apply_color_correction(
    image: NDArray[np.float32],
    gains: NDArray[np.float32],
) -> NDArray[np.float32]:
    """Apply per-channel color correction.

    Args:
        image: Input image
        gains: Color correction gains [r, g, b]

    Returns:
        Color-corrected image
    """
    corrected = image.copy()
    for c in range(min(3, image.shape[2])):
        corrected[:, :, c] = np.clip(image[:, :, c] * gains[c], 0, 1)
    return corrected.astype(np.float32)


def reject_outliers(
    images: list[NDArray[np.float32]],
    weights: list[NDArray[np.float32]] | None = None,
    threshold: float = 2.5,
) -> list[NDArray[np.float32]]:
    """Zero weight for outlier pixels.

    Args:
        images: List of aligned images
        weights: Optional weight maps (modified in place)
        threshold: Outlier threshold in std deviations

    Returns:
        Modified weights with outliers zeroed
    """
    if len(images) < 3:
        return weights if weights else [np.ones_like(img[:, :, 0]) for img in images]

    # Stack images
    stacked = np.stack(images, axis=0)  # (N, H, W, C)

    # Compute per-pixel median and MAD
    median = np.median(stacked, axis=0)  # (H, W, C)
    mad = np.median(np.abs(stacked - median), axis=0)  # (H, W, C)
    std = 1.4826 * mad + 1e-6  # Robust std estimate

    # Create or update weights
    if weights is None:
        weights = [np.ones(img.shape[:2], dtype=np.float32) for img in images]

    for i, image in enumerate(images):
        deviation = np.max(np.abs(image - median) / std, axis=-1)  # (H, W)
        outlier_mask = deviation > threshold
        weights[i] = weights[i] * (1 - outlier_mask.astype(np.float32))

    return weights


def blend_weighted(
    images: list[NDArray[np.float32]],
    weights: list[NDArray[np.float32]] | None = None,
) -> NDArray[np.float32]:
    """Blend images using weighted average.

    Args:
        images: List of aligned images
        weights: Optional per-pixel weights

    Returns:
        Blended image
    """
    if not images:
        raise ValueError("No images to blend")

    if len(images) == 1:
        return images[0].copy()

    # Default to uniform weights
    if weights is None:
        weights = [np.ones(img.shape[:2], dtype=np.float32) for img in images]

    # Stack and blend
    h, w, c = images[0].shape

    # Expand weights to 3D
    weights_3d = [w[:, :, np.newaxis] for w in weights]

    # Weighted sum
    weighted_sum = np.zeros((h, w, c), dtype=np.float32)
    weight_sum = np.zeros((h, w, 1), dtype=np.float32)

    for img, wt in zip(images, weights_3d):
        weighted_sum += img * wt
        weight_sum += wt

    # Normalize
    blended = weighted_sum / np.maximum(weight_sum, 1e-6)

    return blended.astype(np.float32)


def blend_median(
    images: list[NDArray[np.float32]],
) -> NDArray[np.float32]:
    """Blend images using pixel-wise median.

    Args:
        images: List of aligned images

    Returns:
        Blended image
    """
    if not images:
        raise ValueError("No images to blend")

    stacked = np.stack(images, axis=0)
    blended = np.median(stacked, axis=0)

    return blended.astype(np.float32)


def build_laplacian_pyramid(
    image: NDArray[np.float32],
    levels: int,
) -> list[NDArray[np.float32]]:
    """Build Laplacian pyramid for multi-scale blending.

    Args:
        image: Input image
        levels: Number of pyramid levels

    Returns:
        List of Laplacian images from fine to coarse
    """
    pyramid = []
    current = image.copy()

    for i in range(levels - 1):
        # Downsample
        h, w = current.shape[:2]
        downsampled = ndimage.zoom(current, (0.5, 0.5, 1), order=1)

        # Upsample and compute difference (Laplacian)
        upsampled = ndimage.zoom(downsampled, (2, 2, 1), order=1)

        # Handle size mismatch
        upsampled = upsampled[:h, :w]

        laplacian = current - upsampled
        pyramid.append(laplacian)

        current = downsampled

    # Add residual (coarsest level)
    pyramid.append(current)

    return pyramid


def reconstruct_from_pyramid(
    pyramid: list[NDArray[np.float32]],
) -> NDArray[np.float32]:
    """Reconstruct image from Laplacian pyramid.

    Args:
        pyramid: Laplacian pyramid from fine to coarse

    Returns:
        Reconstructed image
    """
    current = pyramid[-1].copy()

    for i in range(len(pyramid) - 2, -1, -1):
        # Upsample
        target_h, target_w = pyramid[i].shape[:2]
        upsampled = ndimage.zoom(current, (2, 2, 1), order=1)
        upsampled = upsampled[:target_h, :target_w]

        # Add Laplacian
        current = upsampled + pyramid[i]

    return current


def blend_laplacian(
    images: list[NDArray[np.float32]],
    weights: list[NDArray[np.float32]],
    levels: int = 4,
) -> NDArray[np.float32]:
    """Blend images using Laplacian pyramid.

    Provides smooth multi-scale blending.

    Args:
        images: List of aligned images
        weights: Per-pixel weight maps
        levels: Pyramid levels

    Returns:
        Blended image
    """
    if not images:
        raise ValueError("No images to blend")

    # Build pyramids for all images and weights
    image_pyramids = [build_laplacian_pyramid(img, levels) for img in images]
    weight_pyramids = [
        build_laplacian_pyramid(w[:, :, np.newaxis].repeat(3, axis=2), levels)
        for w in weights
    ]

    # Blend at each level
    blended_pyramid = []
    for level in range(levels):
        level_sum = np.zeros_like(image_pyramids[0][level])
        weight_sum = np.zeros_like(weight_pyramids[0][level])

        for i in range(len(images)):
            level_sum += image_pyramids[i][level] * weight_pyramids[i][level]
            weight_sum += weight_pyramids[i][level]

        blended_level = level_sum / np.maximum(weight_sum, 1e-6)
        blended_pyramid.append(blended_level)

    # Reconstruct
    return reconstruct_from_pyramid(blended_pyramid).astype(np.float32)


class ImageBlender:
    """Blend aligned images from multiple sensors.

    Handles exposure compensation, color consistency, and
    various blending modes.
    """

    def __init__(self, config: BlendConfig | None = None) -> None:
        """Initialize blender.

        Args:
            config: Blending configuration
        """
        self.config = config or BlendConfig()

    def blend(
        self,
        images: list[NDArray[np.float32]],
        weights: list[NDArray[np.float32]] | None = None,
        reference_idx: int = 0,
        occlusion_masks: list[NDArray[np.bool_]] | None = None,
    ) -> NDArray[np.float32]:
        """Blend multiple aligned images.

        Args:
            images: List of aligned images
            weights: Optional per-pixel weights
            reference_idx: Index of reference image for corrections
            occlusion_masks: Optional occlusion masks

        Returns:
            Blended image
        """
        if not images:
            raise ValueError("No images to blend")

        if len(images) == 1:
            return images[0].copy()

        logger.info("Blending images", count=len(images), mode=self.config.mode.name)

        # Copy images for processing
        processed = [img.copy() for img in images]
        reference = processed[reference_idx]

        # Exposure compensation
        if self.config.exposure_compensation:
            for i, img in enumerate(processed):
                if i != reference_idx:
                    processed[i] = compensate_exposure(img, reference=reference)

        # Color consistency
        if self.config.color_consistency:
            for i, img in enumerate(processed):
                if i != reference_idx:
                    gains = estimate_color_correction(img, reference)
                    processed[i] = apply_color_correction(img, gains)

        # Initialize weights
        if weights is None:
            weights = [np.ones(img.shape[:2], dtype=np.float32) for img in processed]

        # Apply occlusion masks
        if occlusion_masks is not None:
            for i, mask in enumerate(occlusion_masks):
                if mask is not None:
                    weights[i] = weights[i] * (1 - mask.astype(np.float32))

        # Outlier rejection
        if self.config.outlier_rejection and len(processed) >= 3:
            weights = reject_outliers(processed, weights, self.config.outlier_threshold)

        # Apply blend mode
        if self.config.mode == BlendMode.AVERAGE:
            return blend_weighted(processed, None)

        elif self.config.mode == BlendMode.WEIGHTED:
            return blend_weighted(processed, weights)

        elif self.config.mode == BlendMode.MEDIAN:
            return blend_median(processed)

        elif self.config.mode == BlendMode.EXPOSURE_WEIGHTED:
            # Compute exposure weights
            exp_weights = []
            for i, img in enumerate(processed):
                exp_w = compute_exposure_weight(img)
                combined = weights[i] * exp_w
                exp_weights.append(combined)
            return blend_weighted(processed, exp_weights)

        elif self.config.mode == BlendMode.LAPLACIAN:
            return blend_laplacian(processed, weights, self.config.pyramid_levels)

        else:
            raise ValueError(f"Unknown blend mode: {self.config.mode}")
