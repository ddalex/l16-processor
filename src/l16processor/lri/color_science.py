"""Color science utilities for L16 processing.

This module provides color space transformations, gamma correction,
and white balance application using calibrated matrices.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

# sRGB (D65) from XYZ (D65) transformation matrix
# From IEC 61966-2-1
SRGB_FROM_XYZ_D65 = np.array([
    [3.2406, -1.5372, -0.4986],
    [-0.9689, 1.8758, 0.0415],
    [0.0557, -0.2040, 1.0570]
], dtype=np.float32)

# sRGB from XYZ (D50) — used with D50-referenced forward matrices.
# Matches lri-rs BRUCE_XYZ_RGB_D50. This avoids a separate Bradford
# chromatic adaptation step since the forward_matrix already outputs D50 XYZ.
SRGB_FROM_XYZ_D50 = np.array([
    [3.1338561, -1.6168667, -0.4906146],
    [-0.9787684, 1.9161415, 0.0334540],
    [0.0719453, -0.2289914, 1.4052427],
], dtype=np.float32)

# Bradford Chromatic Adaptation Matrix: D50 to D65
BRADFORD_D50_TO_D65 = np.array([
    [0.9555766, -0.0230393, 0.0631636],
    [-0.0282895, 1.0099416, 0.0210077],
    [0.0122982, -0.0204830, 1.3299098]
], dtype=np.float32)


def apply_forward_matrix(
    rgb_linear: NDArray[np.float32],
    forward_matrix: NDArray[np.float32],
    clip: bool = True
) -> NDArray[np.float32]:
    """Apply L16 forward matrix + XYZ→sRGB conversion.

    The forward_matrix maps white-balanced camera RGB to XYZ (D50-referenced),
    confirmed by row sums equaling the D50 white point [0.9642, 1.0, 0.8252].
    We then convert XYZ D50 → sRGB linear via the D50-adapted sRGB matrix,
    matching the lri-rs reference implementation (prism/output.rs).

    Pipeline: camera_rgb → forward_matrix → XYZ(D50) → sRGB_from_XYZ_D50 → sRGB linear

    Args:
        rgb_linear: Linear RGB image, shape (H, W, 3)
        forward_matrix: 3x3 camera RGB → XYZ (D50) matrix
        clip: Whether to clip output to [0, 1]

    Returns:
        Color-corrected linear sRGB image, shape (H, W, 3)
    """
    h, w, _ = rgb_linear.shape
    flat_rgb = rgb_linear.reshape(-1, 3)

    # Combined matrix: camera RGB → XYZ (D50) → sRGB linear
    combined = SRGB_FROM_XYZ_D50 @ forward_matrix
    result = (flat_rgb @ combined.T).reshape(h, w, 3)

    if clip:
        result = np.clip(result, 0.0, 1.0)

    return result


def linear_to_srgb_gamma(linear: NDArray[np.float32]) -> NDArray[np.float32]:
    """Apply sRGB gamma correction to linear values.

    Args:
        linear: Linear values in [0, 1]

    Returns:
        Gamma-corrected values in [0, 1]
    """
    linear = np.clip(linear, 0.0, 1.0)
    srgb = np.where(
        linear <= 0.0031308,
        12.92 * linear,
        1.055 * np.power(linear, 1.0 / 2.4) - 0.055
    )
    return srgb.astype(np.float32)


def apply_white_balance(
    raw: NDArray[np.float32],
    gains: tuple[float, float, float, float],
    pattern_str: str = "RGGB"
) -> NDArray[np.float32]:
    """Apply white balance gains to Bayer data.

    Args:
        raw: Input Bayer data.
        gains: (R_gain, Gr_gain, Gb_gain, B_gain) multipliers.
        pattern_str: Bayer pattern string.

    Returns:
        White-balanced Bayer data.
    """
    from l16processor.core.types import BayerPattern
    from l16processor.lri.extractor import get_bayer_channel_indices

    try:
        pattern = BayerPattern[pattern_str]
    except KeyError:
        pattern = BayerPattern.RGGB

    result = raw.copy()
    r_idx, gr_idx, gb_idx, b_idx = get_bayer_channel_indices(pattern)

    result[r_idx[0]::2, r_idx[1]::2] *= gains[0]
    result[gr_idx[0]::2, gr_idx[1]::2] *= gains[1]
    result[gb_idx[0]::2, gb_idx[1]::2] *= gains[2]
    result[b_idx[0]::2, b_idx[1]::2] *= gains[3]

    return result
