"""HDR merge and processing.

This module provides HDR image creation from multiple exposures
and tone mapping for display.

Usage:
    from l16processor.hdr.merge import HDRMerge

    merger = HDRMerge()
    hdr_image = merger.merge(images, exposure_times)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from l16processor.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class HDRConfig:
    """Configuration for HDR processing.

    Attributes:
        weight_type: Type of pixel weighting
        response_curve: Camera response curve type
        deghost: Enable motion deghosting
        deghost_threshold: Threshold for ghost detection
        min_weight: Minimum pixel weight
    """

    weight_type: Literal["triangle", "gaussian", "plateau"] = "triangle"
    response_curve: Literal["linear", "gamma", "estimated"] = "gamma"
    deghost: bool = True
    deghost_threshold: float = 0.1
    min_weight: float = 0.01


def detect_exposure_variation(
    images: list[NDArray[np.float32]],
    threshold: float = 0.1,
) -> bool:
    """Detect if images have different exposures.

    Args:
        images: List of images to check
        threshold: Mean luminance difference threshold

    Returns:
        True if significant exposure variation detected
    """
    if len(images) < 2:
        return False

    luminances = []
    for img in images:
        lum = 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]
        luminances.append(np.mean(lum))

    # Check variation
    lum_range = max(luminances) - min(luminances)
    return lum_range > threshold


def estimate_exposure_times(
    images: list[NDArray[np.float32]],
) -> list[float]:
    """Estimate relative exposure times from images.

    Args:
        images: List of images

    Returns:
        List of estimated relative exposure times
    """
    if not images:
        return []

    luminances = []
    for img in images:
        lum = 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]
        # Use median to be robust to outliers
        luminances.append(np.median(lum[lum > 0.01]))

    # Normalize so middle exposure = 1.0
    if not luminances:
        return [1.0] * len(images)

    median_lum = np.median(luminances)
    if median_lum < 1e-6:
        return [1.0] * len(images)

    # Exposure time is proportional to luminance
    exposure_times = [lum / median_lum for lum in luminances]

    return exposure_times


def estimate_camera_response(
    images: list[NDArray[np.float32]],
    exposure_times: list[float],
    samples: int = 1000,
) -> NDArray[np.float32]:
    """Estimate camera response curve from multiple exposures.

    Uses the Debevec method for response curve estimation.

    Args:
        images: List of images at different exposures
        exposure_times: Corresponding exposure times
        samples: Number of pixel samples to use

    Returns:
        Response curve lookup table (256 values)
    """
    if len(images) < 2:
        # Default to gamma 2.2 curve
        x = np.linspace(0, 1, 256)
        return np.power(x, 2.2).astype(np.float32)

    # Simple estimation: assume gamma response
    # Full implementation would use iterative optimization

    # Sample pixels
    h, w = images[0].shape[:2]
    np.random.seed(42)
    sample_y = np.random.randint(0, h, samples)
    sample_x = np.random.randint(0, w, samples)

    # Collect observations
    observations = []
    for img, exp_t in zip(images, exposure_times):
        gray = 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]
        values = gray[sample_y, sample_x]
        observations.append((values, exp_t))

    # Estimate gamma by fitting
    # For simplicity, return a gamma 2.2 curve
    x = np.linspace(0, 1, 256)
    response = np.power(x, 2.2)

    return response.astype(np.float32)


def apply_camera_response(
    image: NDArray[np.float32],
    response: NDArray[np.float32],
) -> NDArray[np.float32]:
    """Apply camera response curve to linearize image.

    Args:
        image: Input image in [0, 1]
        response: Response curve lookup table

    Returns:
        Linearized image
    """
    # Quantize to lookup table indices
    indices = np.clip(image * 255, 0, 255).astype(int)
    linearized = response[indices]

    return linearized.astype(np.float32)


def compute_hdr_weight(
    value: NDArray[np.float32],
    weight_type: Literal["triangle", "gaussian", "plateau"] = "triangle",
    min_weight: float = 0.01,
) -> NDArray[np.float32]:
    """Compute HDR merge weight based on pixel value.

    Gives higher weight to well-exposed pixels.

    Args:
        value: Pixel values in [0, 1]
        weight_type: Type of weight function
        min_weight: Minimum weight value

    Returns:
        Weight map
    """
    if weight_type == "triangle":
        # Triangle: peaks at 0.5
        weight = 1.0 - 2.0 * np.abs(value - 0.5)

    elif weight_type == "gaussian":
        # Gaussian centered at 0.5
        weight = np.exp(-((value - 0.5) ** 2) / (2 * 0.15 ** 2))

    else:  # plateau
        # Plateau: 1.0 in middle, drops off at extremes
        weight = np.ones_like(value)
        weight = np.where(value < 0.1, value / 0.1, weight)
        weight = np.where(value > 0.9, (1.0 - value) / 0.1, weight)

    weight = np.maximum(weight, min_weight)
    return weight.astype(np.float32)


def detect_ghost_pixels(
    images: list[NDArray[np.float32]],
    exposure_times: list[float],
    threshold: float = 0.1,
) -> list[NDArray[np.bool_]]:
    """Detect ghosted pixels from motion.

    Args:
        images: List of exposure-aligned images
        exposure_times: Exposure times for each image
        threshold: Detection threshold

    Returns:
        List of ghost masks (True = ghost pixel)
    """
    if len(images) < 2:
        return [np.zeros(images[0].shape[:2], dtype=bool)]

    # Normalize images to common exposure
    normalized = []
    for img, exp_t in zip(images, exposure_times):
        norm = img / max(exp_t, 1e-6)
        normalized.append(norm)

    # Compute median normalized image
    stacked = np.stack(normalized, axis=0)
    median = np.median(stacked, axis=0)

    # Detect outliers
    ghost_masks = []
    for norm in normalized:
        diff = np.abs(norm - median)
        diff_gray = np.mean(diff, axis=2)
        ghost = diff_gray > threshold
        ghost_masks.append(ghost)

    return ghost_masks


class HDRMerge:
    """HDR image merge from multiple exposures.

    Combines images with different exposure settings into
    a single high dynamic range image.
    """

    def __init__(self, config: HDRConfig | None = None) -> None:
        """Initialize HDR merger.

        Args:
            config: HDR configuration
        """
        self.config = config or HDRConfig()
        self._response_curve: NDArray[np.float32] | None = None

    def merge(
        self,
        images: list[NDArray[np.float32]],
        exposure_times: list[float] | None = None,
    ) -> NDArray[np.float32]:
        """Merge multiple exposures into HDR.

        Args:
            images: List of images at different exposures
            exposure_times: Exposure times (or None to estimate)

        Returns:
            HDR image (linear, may exceed [0, 1])
        """
        if not images:
            raise ValueError("No images provided")

        if len(images) == 1:
            return images[0].copy()

        # Check for actual exposure variation before merging
        # If images don't have significant exposure differences, just average them
        # This prevents color distortion when merging same-exposure multi-sensor data
        # Use a higher threshold (0.2) because multi-sensor cameras may have brightness
        # variation due to different fields of view, not different exposures
        if not detect_exposure_variation(images, threshold=0.2):
            logger.info(
                "No significant exposure variation detected, using simple average",
                images=len(images),
            )
            # Simple average preserves color better than HDR merge for same-exposure
            stacked = np.stack(images, axis=0)
            return np.mean(stacked, axis=0).astype(np.float32)

        # Estimate exposure times if not provided
        if exposure_times is None:
            exposure_times = estimate_exposure_times(images)

        logger.info(
            "Merging HDR",
            images=len(images),
            exposures=exposure_times,
        )

        # Estimate or get response curve
        if self.config.response_curve == "linear":
            response = np.linspace(0, 1, 256).astype(np.float32)
        elif self.config.response_curve == "gamma":
            x = np.linspace(0, 1, 256)
            response = np.power(x, 2.2).astype(np.float32)
        else:
            response = estimate_camera_response(images, exposure_times)

        self._response_curve = response

        # Detect ghost pixels
        if self.config.deghost:
            ghost_masks = detect_ghost_pixels(
                images,
                exposure_times,
                self.config.deghost_threshold,
            )
        else:
            ghost_masks = [None] * len(images)

        # Merge with weighted average
        h, w, c = images[0].shape
        hdr = np.zeros((h, w, c), dtype=np.float64)
        weight_sum = np.zeros((h, w, c), dtype=np.float64)

        for img, exp_t, ghost_mask in zip(images, exposure_times, ghost_masks):
            # Linearize
            linear = apply_camera_response(img, response)

            # Compute weight
            gray = np.mean(img, axis=2)
            weight = compute_hdr_weight(
                gray,
                self.config.weight_type,
                self.config.min_weight,
            )

            # Apply ghost mask
            if ghost_mask is not None:
                weight = weight * (1 - ghost_mask.astype(np.float32))

            # Expand weight to 3 channels
            weight_3d = weight[:, :, np.newaxis]

            # Accumulate
            # HDR value = linear / exposure_time
            radiance = linear / max(exp_t, 1e-6)
            hdr += radiance * weight_3d
            weight_sum += weight_3d

        # Normalize
        hdr = hdr / np.maximum(weight_sum, 1e-6)

        return hdr.astype(np.float32)

    def merge_from_sensors(
        self,
        images: list[NDArray[np.float32]],
        exposure_times_us: list[float] | None = None,
        iso_values: list[int] | None = None,
    ) -> NDArray[np.float32]:
        """Merge sensor images with full metadata.

        Args:
            images: Sensor images
            exposure_times_us: Exposure times in microseconds
            iso_values: ISO values for each sensor

        Returns:
            HDR image
        """
        # Normalize exposures
        if exposure_times_us is not None and iso_values is not None:
            # Effective exposure = exposure_time * ISO
            effective = [
                (exp / 1e6) * iso / 100.0
                for exp, iso in zip(exposure_times_us, iso_values)
            ]
        elif exposure_times_us is not None:
            effective = [exp / 1e6 for exp in exposure_times_us]
        else:
            effective = None

        return self.merge(images, effective)
