"""Automatic white balance correction.

Based on Fred Weinhaus's autowhite algorithm:
1. Find the top N% of pixels closest to white
2. Calculate average R, G, B of those near-white pixels
3. Scale each channel to make those averages equal to white

Two methods:
- Method 1 (multiplicative): Scale each channel by 1.0/average ratio
- Method 2 (additive): Add (1.0 - average) to each channel
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from l16processor.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class AutoWhiteConfig:
    """Configuration for auto white balance."""

    method: Literal[1, 2] = 1  # 1=multiplicative, 2=additive
    percent: float = 1.0  # Percent of pixels closest to white to average


def rgb_to_hsv(rgb: NDArray[np.float32]) -> NDArray[np.float32]:
    """Convert RGB to HSV.

    Args:
        rgb: RGB image, shape (H, W, 3), range [0, 1]

    Returns:
        HSV image, shape (H, W, 3), H in [0, 360), S and V in [0, 1]
    """
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]

    max_c = np.maximum(np.maximum(r, g), b)
    min_c = np.minimum(np.minimum(r, g), b)
    delta = max_c - min_c

    # Value
    v = max_c

    # Saturation
    s = np.where(max_c > 0, delta / max_c, 0)

    # Hue
    h = np.zeros_like(max_c)
    mask = delta > 0

    # Red is max
    idx = mask & (max_c == r)
    h[idx] = 60 * (((g[idx] - b[idx]) / delta[idx]) % 6)

    # Green is max
    idx = mask & (max_c == g)
    h[idx] = 60 * (((b[idx] - r[idx]) / delta[idx]) + 2)

    # Blue is max
    idx = mask & (max_c == b)
    h[idx] = 60 * (((r[idx] - g[idx]) / delta[idx]) + 4)

    return np.stack([h, s, v], axis=-1)


def auto_white_balance(
    image: NDArray[np.float32],
    config: AutoWhiteConfig | None = None,
) -> NDArray[np.float32]:
    """Apply automatic white balance correction.

    Args:
        image: RGB image, shape (H, W, 3), dtype float32, range [0, 1]
        config: Auto white balance configuration

    Returns:
        White-balanced image, same shape and dtype, range [0, 1]
    """
    if config is None:
        config = AutoWhiteConfig()

    h, w, _ = image.shape

    # Convert to HSV to find near-white pixels
    # Near-white = low saturation AND high brightness
    hsv = rgb_to_hsv(image)
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]

    # Compute "whiteness" score: high value, low saturation
    # This is (1 - saturation) * value, matching the original script
    whiteness = (1.0 - saturation) * value

    # Find threshold for top percent of pixels
    flat_whiteness = whiteness.ravel()
    threshold = np.percentile(flat_whiteness, 100 - config.percent)

    # Create mask of near-white pixels
    mask = whiteness >= threshold
    num_white_pixels = mask.sum()

    if num_white_pixels == 0:
        logger.warning("No near-white pixels found, returning original image")
        return image

    logger.info(
        f"Auto white balance: using {num_white_pixels} pixels "
        f"({100 * num_white_pixels / (h * w):.2f}% of image)"
    )

    # Get average R, G, B of near-white pixels
    r_avg = image[:, :, 0][mask].mean()
    g_avg = image[:, :, 1][mask].mean()
    b_avg = image[:, :, 2][mask].mean()

    logger.info(f"Near-white averages: R={r_avg:.3f}, G={g_avg:.3f}, B={b_avg:.3f}")

    if config.method == 1:
        # Multiplicative adjustment: scale each channel
        # Avoid division by zero
        r_ratio = 1.0 / max(r_avg, 0.001)
        g_ratio = 1.0 / max(g_avg, 0.001)
        b_ratio = 1.0 / max(b_avg, 0.001)

        logger.info(f"Ratios: R={r_ratio:.3f}, G={g_ratio:.3f}, B={b_ratio:.3f}")

        result = image.copy()
        result[:, :, 0] *= r_ratio
        result[:, :, 1] *= g_ratio
        result[:, :, 2] *= b_ratio

    else:
        # Additive adjustment: add difference from 1.0
        r_diff = 1.0 - r_avg
        g_diff = 1.0 - g_avg
        b_diff = 1.0 - b_avg

        logger.info(f"Diffs: R={r_diff:.3f}, G={g_diff:.3f}, B={b_diff:.3f}")

        result = image.copy()
        result[:, :, 0] += r_diff
        result[:, :, 1] += g_diff
        result[:, :, 2] += b_diff

    # Clip to valid range
    result = np.clip(result, 0, 1)

    return result.astype(np.float32)


def auto_white_balance_gray_world(
    image: NDArray[np.float32],
) -> NDArray[np.float32]:
    """Apply gray world white balance.

    Assumes the average color of the scene should be gray.

    Args:
        image: RGB image, shape (H, W, 3), dtype float32, range [0, 1]

    Returns:
        White-balanced image, same shape and dtype, range [0, 1]
    """
    # Calculate channel averages
    r_avg = image[:, :, 0].mean()
    g_avg = image[:, :, 1].mean()
    b_avg = image[:, :, 2].mean()

    # Calculate overall gray value
    gray = (r_avg + g_avg + b_avg) / 3

    # Scale each channel to match gray
    result = image.copy()
    result[:, :, 0] *= gray / max(r_avg, 0.001)
    result[:, :, 1] *= gray / max(g_avg, 0.001)
    result[:, :, 2] *= gray / max(b_avg, 0.001)

    return np.clip(result, 0, 1).astype(np.float32)
