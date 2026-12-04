"""HDR tone mapping for display.

This module provides tone mapping operators to convert HDR images
to displayable LDR format while preserving detail.

Usage:
    from l16processor.hdr.tonemap import ToneMapper

    mapper = ToneMapper()
    ldr = mapper.tonemap(hdr_image)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from l16processor.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class ToneMapConfig:
    """Configuration for tone mapping.

    Attributes:
        method: Tone mapping method
        gamma: Output gamma correction
        saturation: Color saturation adjustment
        key: Scene key for exposure adjustment
        white_point: Value mapped to white (for Reinhard)
        local_contrast: Local contrast enhancement strength
    """

    method: Literal["reinhard", "aces", "filmic", "local", "acr", "linear"] = "reinhard"
    gamma: float = 2.2
    saturation: float = 1.0
    key: float = 0.18
    white_point: float = 1.0
    local_contrast: float = 0.5


def reinhard_global(
    hdr: NDArray[np.float32],
    key: float = 0.18,
    white_point: float = 1.0,
) -> NDArray[np.float32]:
    """Apply Reinhard global tone mapping.

    Args:
        hdr: HDR image (linear)
        key: Scene key (default 0.18 for 18% gray)
        white_point: Value to map to white

    Returns:
        Tone-mapped image in [0, 1]
    """
    # Compute log-average luminance
    eps = 1e-6
    lum = 0.299 * hdr[:, :, 0] + 0.587 * hdr[:, :, 1] + 0.114 * hdr[:, :, 2]
    log_avg = np.exp(np.mean(np.log(lum + eps)))

    # Scale to key value
    scaled = hdr * (key / log_avg)

    # Apply Reinhard operator
    lum_scaled = 0.299 * scaled[:, :, 0] + 0.587 * scaled[:, :, 1] + 0.114 * scaled[:, :, 2]

    lw2 = white_point ** 2
    ldr_lum = lum_scaled * (1 + lum_scaled / lw2) / (1 + lum_scaled)

    # Reconstruct color
    ratio = ldr_lum / (lum_scaled + eps)
    ldr = scaled * ratio[:, :, np.newaxis]

    return np.clip(ldr, 0, 1).astype(np.float32)


def reinhard_local(
    hdr: NDArray[np.float32],
    key: float = 0.18,
    phi: float = 8.0,
    epsilon: float = 0.05,
    max_scale: int = 8,
) -> NDArray[np.float32]:
    """Apply Reinhard local tone mapping.

    Uses dodging and burning for local adaptation.

    Args:
        hdr: HDR image (linear)
        key: Scene key
        phi: Sharpening parameter
        epsilon: Threshold for scale selection
        max_scale: Maximum blur scale

    Returns:
        Tone-mapped image
    """
    eps = 1e-6
    lum = 0.299 * hdr[:, :, 0] + 0.587 * hdr[:, :, 1] + 0.114 * hdr[:, :, 2]
    log_avg = np.exp(np.mean(np.log(lum + eps)))

    # Scale to key
    lum_scaled = lum * (key / log_avg)

    # Build multi-scale representation
    h, w = lum.shape
    scales = []
    for s in range(max_scale):
        sigma = 1.6 * (2 ** s)
        blurred = ndimage.gaussian_filter(lum_scaled, sigma)
        scales.append(blurred)

    # Select adaptation scale per pixel
    adaptation = scales[0].copy()

    for s in range(max_scale - 1):
        v1 = scales[s]
        v2 = scales[s + 1]
        diff = np.abs(v1 - v2) / (2 ** phi * key / (s ** 2 + 1) + v1)
        use_finer = diff < epsilon
        adaptation = np.where(use_finer, v1, adaptation)

    # Apply local operator
    ldr_lum = lum_scaled / (1 + adaptation)

    # Reconstruct color
    ratio = ldr_lum / (lum_scaled + eps)
    ldr = hdr * (key / log_avg) * ratio[:, :, np.newaxis]

    return np.clip(ldr, 0, 1).astype(np.float32)


def acr_tonemap(
    hdr: NDArray[np.float32],
    ev_offset: float = 0.0,
) -> NDArray[np.float32]:
    """Apply L16 ACR-style Tone Mapping (TMO_ACR).

    Replicates the exact piecewise toe curve from L16's internal ISP.

    Args:
        hdr: HDR image (linear, RGB)
        ev_offset: Exposure offset in EV stops (defaults to 0.0)

    Returns:
        Tone-mapped image
    """
    ev_scale = 2.0 ** ev_offset
    v = hdr * ev_scale

    # Piecewise Toe Curve
    # 0 to 0.0025: black crush
    # 0.0025 to 0.0075: quadratic toe
    # > 0.0075: linear ramp

    mapped = np.zeros_like(v)

    # Mask for quadratic segment
    mask_quad = (v > 0.0025) & (v < 0.0075)
    # Mask for linear segment
    mask_lin = v >= 0.0075

    mapped[mask_quad] = (v[mask_quad] - 0.0025)**2 * 100.50251
    mapped[mask_lin] = (v[mask_lin] - 0.005) * 1.0050251

    # In actual L16, this feeds into a 1024-entry S-curve LUT.
    # We approximate the standard ACR S-curve here to prevent blowing out highlights.
    # A simple sigmoid on top of the linearized mapped values:
    s_curve = mapped / (mapped + 0.5) * 1.5
    return np.clip(s_curve, 0, 1).astype(np.float32)


def aces_tonemap(
    hdr: NDArray[np.float32],
) -> NDArray[np.float32]:
    """Apply ACES filmic tone mapping.

    Uses the fitted ACES curve by Krzysztof Narkowicz.

    Args:
        hdr: HDR image

    Returns:
        Tone-mapped image
    """
    a = 2.51
    b = 0.03
    c = 2.43
    d = 0.59
    e = 0.14

    # ACES curve
    ldr = (hdr * (a * hdr + b)) / (hdr * (c * hdr + d) + e)

    return np.clip(ldr, 0, 1).astype(np.float32)


def filmic_tonemap(
    hdr: NDArray[np.float32],
    shoulder_strength: float = 0.22,
    linear_strength: float = 0.30,
    linear_angle: float = 0.10,
    toe_strength: float = 0.20,
    toe_numerator: float = 0.01,
    toe_denominator: float = 0.30,
    white_point: float = 11.2,
) -> NDArray[np.float32]:
    """Apply Uncharted 2 filmic tone mapping.

    Args:
        hdr: HDR image
        shoulder_strength: A parameter
        linear_strength: B parameter
        linear_angle: C parameter
        toe_strength: D parameter
        toe_numerator: E parameter
        toe_denominator: F parameter
        white_point: White point value

    Returns:
        Tone-mapped image
    """

    def filmic_curve(x: NDArray) -> NDArray:
        return (
            (x * (shoulder_strength * x + linear_angle * linear_strength) + toe_strength * toe_numerator)
            / (x * (shoulder_strength * x + linear_strength) + toe_strength * toe_denominator)
            - toe_numerator / toe_denominator
        )

    numerator = filmic_curve(hdr)
    denominator = filmic_curve(np.array([white_point]))[0]

    ldr = numerator / denominator

    return np.clip(ldr, 0, 1).astype(np.float32)


def apply_gamma(
    linear: NDArray[np.float32],
    gamma: float = 2.2,
) -> NDArray[np.float32]:
    """Apply gamma correction.

    Args:
        linear: Linear image in [0, 1]
        gamma: Gamma value

    Returns:
        Gamma-corrected image
    """
    return np.power(np.clip(linear, 0, 1), 1.0 / gamma).astype(np.float32)


def adjust_saturation(
    image: NDArray[np.float32],
    factor: float,
) -> NDArray[np.float32]:
    """Adjust color saturation.

    Args:
        image: RGB image
        factor: Saturation multiplier (1.0 = no change)

    Returns:
        Saturation-adjusted image
    """
    gray = 0.299 * image[:, :, 0] + 0.587 * image[:, :, 1] + 0.114 * image[:, :, 2]
    gray_3d = gray[:, :, np.newaxis]

    adjusted = gray_3d + factor * (image - gray_3d)

    return np.clip(adjusted, 0, 1).astype(np.float32)


class ToneMapper:
    """Tone map HDR images for display.

    Converts high dynamic range images to displayable
    low dynamic range using various tone mapping operators.
    """

    def __init__(self, config: ToneMapConfig | None = None) -> None:
        """Initialize tone mapper.

        Args:
            config: Tone mapping configuration
        """
        self.config = config or ToneMapConfig()

    def tonemap(
        self,
        hdr: NDArray[np.float32],
        method: str | None = None,
    ) -> NDArray[np.float32]:
        """Apply tone mapping to HDR image.

        Args:
            hdr: HDR image (linear, may exceed [0, 1])
            method: Override tone mapping method

        Returns:
            LDR image in [0, 1]
        """
        method = method or self.config.method

        logger.debug("Applying tone mapping", method=method)

        if method == "reinhard":
            ldr = reinhard_global(
                hdr,
                key=self.config.key,
                white_point=self.config.white_point,
            )

        elif method == "local":
            ldr = reinhard_local(hdr, key=self.config.key)

        elif method == "aces":
            ldr = aces_tonemap(hdr)

        elif method == "filmic":
            ldr = filmic_tonemap(hdr, white_point=self.config.white_point)

        elif method == "acr":
            ldr = acr_tonemap(hdr)

        elif method == "linear":
            ldr = np.clip(hdr, 0.0, 1.0).astype(np.float32)

        else:
            raise ValueError(f"Unknown tone mapping method: {method}")

        # Apply saturation adjustment
        if self.config.saturation != 1.0:
            ldr = adjust_saturation(ldr, self.config.saturation)

        # Apply gamma correction
        ldr = apply_gamma(ldr, self.config.gamma)

        return ldr


def process_hdr(
    images: list[NDArray[np.float32]],
    exposure_times: list[float] | None = None,
    tonemap_method: str = "reinhard",
) -> NDArray[np.float32]:
    """Complete HDR processing pipeline.

    Args:
        images: List of exposures
        exposure_times: Exposure times for each image
        tonemap_method: Tone mapping method

    Returns:
        Final LDR image
    """
    from l16processor.hdr.merge import HDRMerge

    # Merge to HDR
    merger = HDRMerge()
    hdr = merger.merge(images, exposure_times)

    # Tone map
    mapper = ToneMapper(ToneMapConfig(method=tonemap_method))
    ldr = mapper.tonemap(hdr)

    return ldr
