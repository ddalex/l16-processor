"""Multi-frame super-resolution.

This module provides multi-frame super-resolution that combines
multiple sensor images to achieve higher resolution than neural
upscaling alone.

Usage:
    from l16processor.superres.multiframe import MultiframeSR

    sr = MultiframeSR()
    hr_image = sr.process(images, flows)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from l16processor.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class MultiframeSRConfig:
    """Configuration for multi-frame super-resolution.

    Attributes:
        scale: Upscale factor
        num_iterations: Number of IBP iterations
        regularization: Regularization strength
        kernel_size: Blur kernel size for degradation model
    """

    scale: int = 2
    num_iterations: int = 10
    regularization: float = 0.01
    kernel_size: int = 3


def estimate_subpixel_shifts(
    images: list[NDArray[np.float32]],
    reference_idx: int = 0,
) -> list[NDArray[np.float32]]:
    """Estimate sub-pixel shifts between images.

    Uses phase correlation for sub-pixel accuracy.

    Args:
        images: List of images
        reference_idx: Index of reference image

    Returns:
        List of (dx, dy) shift arrays for each image
    """
    reference = images[reference_idx]
    h, w = reference.shape[:2]

    shifts = []

    for i, image in enumerate(images):
        if i == reference_idx:
            shifts.append(np.zeros((h, w, 2), dtype=np.float32))
            continue

        # Convert to grayscale
        ref_gray = 0.299 * reference[:, :, 0] + 0.587 * reference[:, :, 1] + 0.114 * reference[:, :, 2]
        img_gray = 0.299 * image[:, :, 0] + 0.587 * image[:, :, 1] + 0.114 * image[:, :, 2]

        # Phase correlation for global shift
        # In practice, would use local phase correlation for flow field
        fft_ref = np.fft.fft2(ref_gray)
        fft_img = np.fft.fft2(img_gray)

        cross_power = fft_ref * np.conj(fft_img)
        cross_power /= np.abs(cross_power) + 1e-6

        corr = np.fft.ifft2(cross_power).real

        # Find peak
        peak_y, peak_x = np.unravel_index(np.argmax(corr), corr.shape)

        # Handle wrap-around
        if peak_y > h // 2:
            peak_y -= h
        if peak_x > w // 2:
            peak_x -= w

        # Sub-pixel refinement using parabolic fitting
        # Simplified - full implementation would use 2D parabola fit
        dy, dx = float(peak_y), float(peak_x)

        # Create uniform shift field (would be flow field in full implementation)
        shift = np.zeros((h, w, 2), dtype=np.float32)
        shift[:, :, 0] = dx
        shift[:, :, 1] = dy

        shifts.append(shift)

    return shifts


def warp_to_hr_grid(
    image: NDArray[np.float32],
    shift: NDArray[np.float32],
    scale: int,
) -> NDArray[np.float32]:
    """Warp image to high-resolution grid using sub-pixel shift.

    Args:
        image: Low-resolution image
        shift: Sub-pixel shift (dx, dy) per pixel
        scale: Upscale factor

    Returns:
        Contribution to high-resolution grid
    """
    h, w = image.shape[:2]
    hr_h, hr_w = h * scale, w * scale

    # Create HR grid
    hr_image = np.zeros((hr_h, hr_w, 3), dtype=np.float32)
    hr_weight = np.zeros((hr_h, hr_w), dtype=np.float32)

    # For each LR pixel, compute its position in HR grid
    for ly in range(h):
        for lx in range(w):
            # LR pixel center in HR coordinates
            hr_y = ly * scale + scale / 2 + shift[ly, lx, 1] * scale
            hr_x = lx * scale + scale / 2 + shift[ly, lx, 0] * scale

            # Bilinear distribution to nearby HR pixels
            y0 = int(np.floor(hr_y))
            x0 = int(np.floor(hr_x))

            for dy in range(2):
                for dx in range(2):
                    hy = y0 + dy
                    hx = x0 + dx

                    if 0 <= hy < hr_h and 0 <= hx < hr_w:
                        # Bilinear weight
                        wy = 1 - abs(hr_y - hy)
                        wx = 1 - abs(hr_x - hx)
                        weight = max(0, wy * wx)

                        hr_image[hy, hx] += image[ly, lx] * weight
                        hr_weight[hy, hx] += weight

    # Normalize
    hr_weight = np.maximum(hr_weight, 1e-6)
    hr_image /= hr_weight[:, :, np.newaxis]

    return hr_image


def iterative_back_projection(
    hr_estimate: NDArray[np.float32],
    lr_images: list[NDArray[np.float32]],
    shifts: list[NDArray[np.float32]],
    scale: int,
    blur_kernel: NDArray[np.float32],
    iterations: int = 10,
    regularization: float = 0.01,
) -> NDArray[np.float32]:
    """Refine HR estimate using iterative back-projection.

    Args:
        hr_estimate: Initial HR estimate
        lr_images: List of LR images
        shifts: Sub-pixel shifts for each image
        scale: Upscale factor
        blur_kernel: Degradation blur kernel
        iterations: Number of IBP iterations
        regularization: Regularization strength

    Returns:
        Refined HR image
    """
    hr = hr_estimate.copy()
    hr_h, hr_w = hr.shape[:2]
    lr_h, lr_w = lr_images[0].shape[:2]

    for iteration in range(iterations):
        # Accumulate error
        error_sum = np.zeros_like(hr)
        weight_sum = np.zeros((hr_h, hr_w), dtype=np.float32)

        for lr_image, shift in zip(lr_images, shifts):
            # Simulate degradation: blur then downsample
            blurred = np.zeros_like(hr)
            for c in range(3):
                blurred[:, :, c] = ndimage.convolve(hr[:, :, c], blur_kernel, mode="reflect")

            # Downsample with shift
            simulated = np.zeros((lr_h, lr_w, 3), dtype=np.float32)
            for ly in range(lr_h):
                for lx in range(lr_w):
                    hy = int(ly * scale + scale / 2 + shift[ly, lx, 1] * scale)
                    hx = int(lx * scale + scale / 2 + shift[ly, lx, 0] * scale)
                    hy = np.clip(hy, 0, hr_h - 1)
                    hx = np.clip(hx, 0, hr_w - 1)
                    simulated[ly, lx] = blurred[hy, hx]

            # Compute error
            error = lr_image - simulated

            # Back-project error to HR
            for ly in range(lr_h):
                for lx in range(lr_w):
                    hy = int(ly * scale + scale / 2 + shift[ly, lx, 1] * scale)
                    hx = int(lx * scale + scale / 2 + shift[ly, lx, 0] * scale)
                    hy = np.clip(hy, 0, hr_h - 1)
                    hx = np.clip(hx, 0, hr_w - 1)
                    error_sum[hy, hx] += error[ly, lx]
                    weight_sum[hy, hx] += 1

        # Update HR with regularization
        weight_sum = np.maximum(weight_sum, 1)
        update = error_sum / weight_sum[:, :, np.newaxis]

        # Simple TV regularization
        if regularization > 0:
            for c in range(3):
                laplacian = ndimage.laplace(hr[:, :, c])
                update[:, :, c] -= regularization * laplacian

        hr += update * 0.5  # Step size

        logger.debug("IBP iteration", iter=iteration + 1, max_update=float(np.max(np.abs(update))))

    return np.clip(hr, 0, 1).astype(np.float32)


class MultiframeSR:
    """Multi-frame super-resolution processor.

    Combines multiple images with sub-pixel offsets to achieve
    higher resolution than single-image upscaling.
    """

    def __init__(self, config: MultiframeSRConfig | None = None) -> None:
        """Initialize multi-frame SR.

        Args:
            config: SR configuration
        """
        self.config = config or MultiframeSRConfig()

    def process(
        self,
        images: list[NDArray[np.float32]],
        reference_idx: int = 0,
        shifts: list[NDArray[np.float32]] | None = None,
    ) -> NDArray[np.float32]:
        """Process multiple images into high-resolution result.

        Args:
            images: List of aligned images
            reference_idx: Index of reference image
            shifts: Optional pre-computed sub-pixel shifts

        Returns:
            High-resolution image
        """
        if not images:
            raise ValueError("No images provided")

        if len(images) == 1:
            # Fall back to simple interpolation
            scale = self.config.scale
            return ndimage.zoom(images[0], (scale, scale, 1), order=3)

        logger.info(
            "Multi-frame super-resolution",
            images=len(images),
            scale=self.config.scale,
        )

        # Estimate sub-pixel shifts if not provided
        if shifts is None:
            shifts = estimate_subpixel_shifts(images, reference_idx)

        # Create initial HR estimate from all LR images
        h, w = images[0].shape[:2]
        scale = self.config.scale
        hr_h, hr_w = h * scale, w * scale

        # Initialize with upsampled reference
        hr_estimate = ndimage.zoom(images[reference_idx], (scale, scale, 1), order=1)

        # Add contributions from other images
        for image, shift in zip(images, shifts):
            contribution = warp_to_hr_grid(image, shift, scale)
            # Weight by confidence (would use flow confidence in full implementation)
            hr_estimate = 0.5 * hr_estimate + 0.5 * contribution

        # Create degradation kernel
        kernel_size = self.config.kernel_size
        kernel = np.ones((kernel_size, kernel_size), dtype=np.float32)
        kernel /= kernel.sum()

        # Refine with IBP
        hr_result = iterative_back_projection(
            hr_estimate,
            images,
            shifts,
            scale,
            kernel,
            self.config.num_iterations,
            self.config.regularization,
        )

        return hr_result
