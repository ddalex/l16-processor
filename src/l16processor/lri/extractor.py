"""LRI sensor data extraction and demosaicing.

This module provides extraction of individual sensor images from LRI files
and conversion from RAW Bayer data to RGB images.

Key Features:
    - Sensor section identification within LRI blocks
    - 10-bit packed data unpacking to 16-bit
    - Bayer pattern demosaicing (Malvar-He-Cutler algorithm)
    - Black level subtraction and white balance
    - GPU-accelerated demosaicing with PyTorch

Usage:
    from l16processor.lri.extractor import LRISensorExtractor

    with LRISensorExtractor("image.lri") as extractor:
        # Get list of available sensors
        sensors = extractor.get_sensor_info()

        # Extract and demosaic a sensor
        image = extractor.extract_sensor_rgb(sensor_id=0)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    import torch

from l16processor.core.logging import get_logger
from l16processor.core.types import BayerPattern, FocalGroup, SensorData, SensorSpec
from l16processor.lri.parser import LRIReader, MessageType
from l16processor.lri.raw import (
    L16_BAYER_PATTERN,
    L16_BLACK_LEVEL,
    L16_SENSOR_HEIGHT,
    L16_SENSOR_WIDTH,
    L16_WHITE_LEVEL,
    find_jpeg_markers,
    unpack_10bit_fast,
)
from l16processor.lri.proto import (
    BAYER_OVERRIDE_MAP,
    CameraModuleInfo,
    find_all_views,
    parse_lri_metadata,
)

logger = get_logger(__name__)


# L16 sensor specifications for each sensor ID
L16_SENSOR_SPECS: dict[int, SensorSpec] = {}

# Wide sensors (2.8mm) - IDs 0-4
for _i in range(5):
    L16_SENSOR_SPECS[_i] = SensorSpec(
        sensor_id=_i,
        focal_length_mm=2.8,
        focal_group=FocalGroup.WIDE,
    )

# Telephoto sensors (7.0mm) - IDs 5-9
for _i in range(5, 10):
    L16_SENSOR_SPECS[_i] = SensorSpec(
        sensor_id=_i,
        focal_length_mm=7.0,
        focal_group=FocalGroup.TELEPHOTO,
    )

# Ultra-telephoto sensors (15.0mm) - IDs 10-15
for _i in range(10, 16):
    L16_SENSOR_SPECS[_i] = SensorSpec(
        sensor_id=_i,
        focal_length_mm=15.0,
        focal_group=FocalGroup.ULTRA_TELEPHOTO,
    )


@dataclass
class SensorLocation:
    """Location of a sensor image within an LRI file.

    Attributes:
        sensor_id: Sensor index (0-15)
        block_index: Index of the LRI block containing this sensor
        data_offset: Offset within the block's data area
        data_length: Length of the raw data in bytes
        is_jpeg: True if data is Bayer JPEG format
        width: Image width in pixels
        height: Image height in pixels
        focal_length_mm: Sensor focal length
        focal_group: Sensor focal group (wide/tele/ultra-tele)
    """

    sensor_id: int
    block_index: int
    data_offset: int
    data_length: int
    is_jpeg: bool = False
    width: int = L16_SENSOR_WIDTH
    height: int = L16_SENSOR_HEIGHT
    focal_length_mm: float = 0.0
    focal_group: FocalGroup = FocalGroup.WIDE
    bayer_pattern: BayerPattern = L16_BAYER_PATTERN
    is_horizontal_flip: bool = False
    is_vertical_flip: bool = False
    module_info: CameraModuleInfo | None = None
    is_monochrome: bool = False
    sensor_type: int = 0


@dataclass
class ExtractedSensor:
    """Extracted and optionally processed sensor image.

    Attributes:
        sensor_id: Sensor index (0-15)
        raw_data: Raw Bayer data, shape (H, W), dtype uint16
        rgb_data: Demosaiced RGB data, shape (H, W, 3), dtype float32 [0, 1]
        bayer_pattern: Bayer pattern for this sensor
        black_level: Black level value(s)
        white_level: White level value
        exposure_time_us: Exposure time in microseconds (if known)
        iso: ISO value (if known)
        focal_length_mm: Sensor focal length
        focal_group: Focal group (wide/tele/ultra-tele)
    """

    sensor_id: int
    camera_id: int = -1  # Camera module ID from proto (for calibration lookup)
    raw_data: NDArray[np.uint16] | None = None
    rgb_data: NDArray[np.float32] | None = None
    bayer_pattern: BayerPattern = L16_BAYER_PATTERN
    black_level: int = L16_BLACK_LEVEL
    white_level: int = L16_WHITE_LEVEL
    exposure_time_us: float | None = None
    iso: int | None = None
    analog_gain: float = 1.0
    digital_gain: float = 1.0
    exposure_ns: int = 0
    lens_position: int = 0  # Focus hall code from capture metadata
    mirror_position: int = 0  # Mirror hall code
    is_horizontal_flip: bool = False
    is_vertical_flip: bool = False
    is_monochrome: bool = False
    sensor_type: int = 0
    focal_length_mm: float = 0.0
    focal_group: FocalGroup = FocalGroup.WIDE

    @property
    def has_raw(self) -> bool:
        """Check if raw data is available."""
        return self.raw_data is not None

    @property
    def has_rgb(self) -> bool:
        """Check if RGB data is available."""
        return self.rgb_data is not None

    @property
    def rgb_image(self) -> NDArray[np.float32] | None:
        """Alias for rgb_data for pipeline compatibility."""
        return self.rgb_data

    @rgb_image.setter
    def rgb_image(self, value: NDArray[np.float32] | None) -> None:
        """Set rgb_data via rgb_image alias."""
        self.rgb_data = value


# =============================================================================
# Bayer Pattern Utilities
# =============================================================================


def get_bayer_channel_indices(pattern: BayerPattern) -> tuple[tuple[int, int], ...]:
    """Get (row, col) indices for each Bayer channel.

    Returns indices in order: (R, Gr, Gb, B) for a 2x2 Bayer cell.
    
    Bayer pattern layouts (standard convention):
        RGGB: [R,Gr]  BGGR: [B,Gb]  GRBG: [Gr,R]  GBRG: [Gb,B]
              [Gb,B]        [Gr,R]        [B,Gb]        [R,Gr]

    Args:
        pattern: Bayer pattern

    Returns:
        Tuple of 4 (row, col) pairs for R, Gr, Gb, B
    """
    # (R, Gr, Gb, B) positions for each pattern
    patterns = {
        BayerPattern.RGGB: ((0, 0), (0, 1), (1, 0), (1, 1)),  # R at (0,0), Gr at (0,1), Gb at (1,0), B at (1,1)
        BayerPattern.BGGR: ((1, 1), (1, 0), (0, 1), (0, 0)),  # R at (1,1), Gr at (1,0), Gb at (0,1), B at (0,0)
        BayerPattern.GRBG: ((0, 1), (0, 0), (1, 1), (1, 0)),  # R at (0,1), Gr at (0,0), Gb at (1,1), B at (1,0)
        BayerPattern.GBRG: ((1, 0), (1, 1), (0, 0), (0, 1)),  # R at (1,0), Gr at (1,1), Gb at (0,0), B at (0,1)
    }
    return patterns[pattern]


def extract_bayer_channels(
    raw: NDArray[np.uint16 | np.float32],
    pattern: BayerPattern,
) -> tuple[NDArray, NDArray, NDArray, NDArray]:
    """Extract individual color channels from Bayer data.

    Args:
        raw: 2D Bayer array, shape (H, W)
        pattern: Bayer pattern

    Returns:
        Tuple of (R, Gr, Gb, B) arrays, each shape (H/2, W/2)
    """
    r_idx, gr_idx, gb_idx, b_idx = get_bayer_channel_indices(pattern)

    r = raw[r_idx[0] :: 2, r_idx[1] :: 2]
    gr = raw[gr_idx[0] :: 2, gr_idx[1] :: 2]
    gb = raw[gb_idx[0] :: 2, gb_idx[1] :: 2]
    b = raw[b_idx[0] :: 2, b_idx[1] :: 2]

    return r, gr, gb, b


# =============================================================================
# Black Level and White Balance
# =============================================================================


def subtract_black_level(
    raw: NDArray[np.uint16],
    black_level: int | tuple[int, int, int, int],
    pattern: BayerPattern = L16_BAYER_PATTERN,
) -> NDArray[np.float32]:
    """Subtract black level from raw Bayer data.

    Args:
        raw: Raw Bayer data, shape (H, W), dtype uint16
        black_level: Single value or per-channel (R, Gr, Gb, B)
        pattern: Bayer pattern

    Returns:
        Float32 array with black level subtracted, clipped to >= 0
    """
    result = raw.astype(np.float32)

    if isinstance(black_level, int):
        result -= black_level
    else:
        # Per-channel black levels
        r_idx, gr_idx, gb_idx, b_idx = get_bayer_channel_indices(pattern)
        result[r_idx[0] :: 2, r_idx[1] :: 2] -= black_level[0]
        result[gr_idx[0] :: 2, gr_idx[1] :: 2] -= black_level[1]
        result[gb_idx[0] :: 2, gb_idx[1] :: 2] -= black_level[2]
        result[b_idx[0] :: 2, b_idx[1] :: 2] -= black_level[3]

    return np.maximum(result, 0.0)


def apply_white_balance(
    raw: NDArray[np.float32],
    wb_gains: tuple[float, float, float, float],
    pattern: BayerPattern = L16_BAYER_PATTERN,
) -> NDArray[np.float32]:
    """Apply white balance gains to Bayer data.

    Args:
        raw: Bayer data with black level subtracted, shape (H, W)
        wb_gains: White balance multipliers (R, Gr, Gb, B)
        pattern: Bayer pattern

    Returns:
        White-balanced Bayer data
    """
    result = raw.copy()
    r_idx, gr_idx, gb_idx, b_idx = get_bayer_channel_indices(pattern)

    result[r_idx[0] :: 2, r_idx[1] :: 2] *= wb_gains[0]
    result[gr_idx[0] :: 2, gr_idx[1] :: 2] *= wb_gains[1]
    result[gb_idx[0] :: 2, gb_idx[1] :: 2] *= wb_gains[2]
    result[b_idx[0] :: 2, b_idx[1] :: 2] *= wb_gains[3]

    return result


def estimate_white_balance(
    raw: NDArray[np.float32],
    pattern: BayerPattern = L16_BAYER_PATTERN,
    method: Literal["gray_world", "white_patch"] = "gray_world",
) -> tuple[float, float, float, float]:
    """Estimate white balance coefficients from Bayer data.

    Args:
        raw: Bayer data with black level subtracted, shape (H, W)
        pattern: Bayer pattern
        method: Estimation method ("gray_world" or "white_patch")

    Returns:
        White balance multipliers (R, Gr, Gb, B), normalized so green = 1.0
    """
    r, gr, gb, b = extract_bayer_channels(raw, pattern)

    if method == "gray_world":
        # Gray world assumption: average of each channel should be equal
        r_mean = np.mean(r)
        gr_mean = np.mean(gr)
        gb_mean = np.mean(gb)
        b_mean = np.mean(b)
    else:  # white_patch
        # White patch: use the brightest pixels
        percentile = 99
        r_mean = np.percentile(r, percentile)
        gr_mean = np.percentile(gr, percentile)
        gb_mean = np.percentile(gb, percentile)
        b_mean = np.percentile(b, percentile)

    # Normalize to green channel
    g_mean = (gr_mean + gb_mean) / 2
    if g_mean < 1e-6:
        return (1.0, 1.0, 1.0, 1.0)

    r_gain = g_mean / max(r_mean, 1e-6)
    gr_gain = g_mean / max(gr_mean, 1e-6)
    gb_gain = g_mean / max(gb_mean, 1e-6)
    b_gain = g_mean / max(b_mean, 1e-6)

    return (r_gain, gr_gain, gb_gain, b_gain)


def bayer_phase_fix_ar1335(raw: NDArray[np.float32]) -> NDArray[np.float32]:
    """Correct sub-pixel Bayer phase misalignment on the AR1335 sensor.

    A 3-row vertical weighted blend (see DEEP_DIVE_RAW_DECODE.md):
    output = row_above * w_a + center_row * 0.957323 + row_below * w_b
    """
    w_center = 0.957323
    w_side = 1.0 - w_center  # 0.042677

    # We operate on the Bayer grid, shifting by 2 rows to stay on same color
    raw_above = np.roll(raw, 2, axis=0)
    raw_above[:2, :] = raw[:2, :]

    raw_below = np.roll(raw, -2, axis=0)
    raw_below[-2:, :] = raw[-2:, :]

    result = np.zeros_like(raw)

    # For even rows (phase=0), shift up by giving weight to raw_above
    result[0::2, :] = raw_above[0::2, :] * w_side + raw[0::2, :] * w_center

    # For odd rows (phase=2), shift down by giving weight to raw_below
    result[1::2, :] = raw_below[1::2, :] * w_side + raw[1::2, :] * w_center

    return result


# =============================================================================
# Malvar-He-Cutler Demosaicing
# =============================================================================

# MHC demosaicing kernels (Malvar, He, and Cutler 2004)
# These are high-quality edge-directed interpolation filters

# Kernel for interpolating G at R location
MHC_KERNEL_G_AT_R = np.array(
    [
        [0, 0, -1, 0, 0],
        [0, 0, 2, 0, 0],
        [-1, 2, 4, 2, -1],
        [0, 0, 2, 0, 0],
        [0, 0, -1, 0, 0],
    ],
    dtype=np.float32,
) / 8.0

# Kernel for interpolating G at B location (same as G at R)
MHC_KERNEL_G_AT_B = MHC_KERNEL_G_AT_R

# Kernel for interpolating R at G in R row, B column
MHC_KERNEL_R_AT_GR = np.array(
    [
        [0, 0, 0.5, 0, 0],
        [0, -1, 0, -1, 0],
        [-1, 4, 5, 4, -1],
        [0, -1, 0, -1, 0],
        [0, 0, 0.5, 0, 0],
    ],
    dtype=np.float32,
) / 8.0

# Kernel for interpolating R at G in B row, R column
MHC_KERNEL_R_AT_GB = np.array(
    [
        [0, 0, -1, 0, 0],
        [0, -1, 4, -1, 0],
        [0.5, 0, 5, 0, 0.5],
        [0, -1, 4, -1, 0],
        [0, 0, -1, 0, 0],
    ],
    dtype=np.float32,
) / 8.0

# Kernel for interpolating R at B location
MHC_KERNEL_R_AT_B = np.array(
    [
        [0, 0, -1.5, 0, 0],
        [0, 2, 0, 2, 0],
        [-1.5, 0, 6, 0, -1.5],
        [0, 2, 0, 2, 0],
        [0, 0, -1.5, 0, 0],
    ],
    dtype=np.float32,
) / 8.0

# Kernel for interpolating B at R location (same as R at B)
MHC_KERNEL_B_AT_R = MHC_KERNEL_R_AT_B

# Kernel for interpolating B at G in B row, R column
MHC_KERNEL_B_AT_GR = MHC_KERNEL_R_AT_GB

# Kernel for interpolating B at G in R row, B column
MHC_KERNEL_B_AT_GB = MHC_KERNEL_R_AT_GR


def demosaic_mhc_cpu(
    raw: NDArray[np.float32],
    pattern: BayerPattern = L16_BAYER_PATTERN,
) -> NDArray[np.float32]:
    """Demosaic Bayer data using Malvar-He-Cutler algorithm (CPU).

    This is a high-quality demosaicing algorithm that uses edge-directed
    interpolation to minimize color artifacts.

    Args:
        raw: Bayer data, shape (H, W), dtype float32
        pattern: Bayer pattern

    Returns:
        RGB image, shape (H, W, 3), dtype float32
    """
    from scipy import ndimage

    h, w = raw.shape
    r_idx, gr_idx, gb_idx, b_idx = get_bayer_channel_indices(pattern)

    # Create output channels
    r = np.zeros((h, w), dtype=np.float32)
    g = np.zeros((h, w), dtype=np.float32)
    b = np.zeros((h, w), dtype=np.float32)

    # Create masks for each Bayer position
    r_mask = np.zeros((h, w), dtype=bool)
    gr_mask = np.zeros((h, w), dtype=bool)
    gb_mask = np.zeros((h, w), dtype=bool)
    b_mask = np.zeros((h, w), dtype=bool)

    r_mask[r_idx[0] :: 2, r_idx[1] :: 2] = True
    gr_mask[gr_idx[0] :: 2, gr_idx[1] :: 2] = True
    gb_mask[gb_idx[0] :: 2, gb_idx[1] :: 2] = True
    b_mask[b_idx[0] :: 2, b_idx[1] :: 2] = True

    # Copy known values
    r[r_mask] = raw[r_mask]
    g[gr_mask] = raw[gr_mask]
    g[gb_mask] = raw[gb_mask]
    b[b_mask] = raw[b_mask]

    # Interpolate G at R locations
    g_at_r = ndimage.convolve(raw, MHC_KERNEL_G_AT_R, mode="reflect")
    g[r_mask] = g_at_r[r_mask]

    # Interpolate G at B locations
    g_at_b = ndimage.convolve(raw, MHC_KERNEL_G_AT_B, mode="reflect")
    g[b_mask] = g_at_b[b_mask]

    # Interpolate R at Gr locations
    r_at_gr = ndimage.convolve(raw, MHC_KERNEL_R_AT_GR, mode="reflect")
    r[gr_mask] = r_at_gr[gr_mask]

    # Interpolate R at Gb locations
    r_at_gb = ndimage.convolve(raw, MHC_KERNEL_R_AT_GB, mode="reflect")
    r[gb_mask] = r_at_gb[gb_mask]

    # Interpolate R at B locations
    r_at_b = ndimage.convolve(raw, MHC_KERNEL_R_AT_B, mode="reflect")
    r[b_mask] = r_at_b[b_mask]

    # Interpolate B at Gr locations
    b_at_gr = ndimage.convolve(raw, MHC_KERNEL_B_AT_GR, mode="reflect")
    b[gr_mask] = b_at_gr[gr_mask]

    # Interpolate B at Gb locations
    b_at_gb = ndimage.convolve(raw, MHC_KERNEL_B_AT_GB, mode="reflect")
    b[gb_mask] = b_at_gb[gb_mask]

    # Interpolate B at R locations
    b_at_r = ndimage.convolve(raw, MHC_KERNEL_B_AT_R, mode="reflect")
    b[r_mask] = b_at_r[r_mask]

    # Stack into RGB
    rgb = np.stack([r, g, b], axis=2)

    return rgb


def demosaic_mhc_gpu(
    raw: NDArray[np.float32] | torch.Tensor,
    pattern: BayerPattern = L16_BAYER_PATTERN,
    device: str | torch.device = "cuda",
) -> NDArray[np.float32]:
    """Demosaic Bayer data using Malvar-He-Cutler algorithm (GPU).

    GPU-accelerated version using PyTorch convolutions.

    Args:
        raw: Bayer data, shape (H, W), dtype float32
        pattern: Bayer pattern
        device: PyTorch device

    Returns:
        RGB image, shape (H, W, 3), dtype float32
    """
    import torch
    import torch.nn.functional as F

    # Convert to tensor if needed
    if isinstance(raw, np.ndarray):
        raw_tensor = torch.from_numpy(raw).to(device)
    else:
        raw_tensor = raw.to(device)

    h, w = raw_tensor.shape
    r_idx, gr_idx, gb_idx, b_idx = get_bayer_channel_indices(pattern)

    # Add batch and channel dimensions: (1, 1, H, W)
    raw_4d = raw_tensor.unsqueeze(0).unsqueeze(0)

    # Create convolution kernels as tensors
    def make_kernel(k: NDArray[np.float32]) -> torch.Tensor:
        return torch.from_numpy(k).unsqueeze(0).unsqueeze(0).to(device)

    kernel_g_at_r = make_kernel(MHC_KERNEL_G_AT_R)
    kernel_g_at_b = make_kernel(MHC_KERNEL_G_AT_B)
    kernel_r_at_gr = make_kernel(MHC_KERNEL_R_AT_GR)
    kernel_r_at_gb = make_kernel(MHC_KERNEL_R_AT_GB)
    kernel_r_at_b = make_kernel(MHC_KERNEL_R_AT_B)
    kernel_b_at_gr = make_kernel(MHC_KERNEL_B_AT_GR)
    kernel_b_at_gb = make_kernel(MHC_KERNEL_B_AT_GB)
    kernel_b_at_r = make_kernel(MHC_KERNEL_B_AT_R)

    # Apply convolutions with reflection padding
    pad_size = 2
    raw_padded = F.pad(raw_4d, (pad_size, pad_size, pad_size, pad_size), mode="reflect")

    g_at_r = F.conv2d(raw_padded, kernel_g_at_r).squeeze()
    g_at_b = F.conv2d(raw_padded, kernel_g_at_b).squeeze()
    r_at_gr = F.conv2d(raw_padded, kernel_r_at_gr).squeeze()
    r_at_gb = F.conv2d(raw_padded, kernel_r_at_gb).squeeze()
    r_at_b = F.conv2d(raw_padded, kernel_r_at_b).squeeze()
    b_at_gr = F.conv2d(raw_padded, kernel_b_at_gr).squeeze()
    b_at_gb = F.conv2d(raw_padded, kernel_b_at_gb).squeeze()
    b_at_r = F.conv2d(raw_padded, kernel_b_at_r).squeeze()

    # Create output channels
    r = torch.zeros((h, w), dtype=torch.float32, device=device)
    g = torch.zeros((h, w), dtype=torch.float32, device=device)
    b = torch.zeros((h, w), dtype=torch.float32, device=device)

    # Copy known values
    r[r_idx[0] :: 2, r_idx[1] :: 2] = raw_tensor[r_idx[0] :: 2, r_idx[1] :: 2]
    g[gr_idx[0] :: 2, gr_idx[1] :: 2] = raw_tensor[gr_idx[0] :: 2, gr_idx[1] :: 2]
    g[gb_idx[0] :: 2, gb_idx[1] :: 2] = raw_tensor[gb_idx[0] :: 2, gb_idx[1] :: 2]
    b[b_idx[0] :: 2, b_idx[1] :: 2] = raw_tensor[b_idx[0] :: 2, b_idx[1] :: 2]

    # Fill in interpolated values
    g[r_idx[0] :: 2, r_idx[1] :: 2] = g_at_r[r_idx[0] :: 2, r_idx[1] :: 2]
    g[b_idx[0] :: 2, b_idx[1] :: 2] = g_at_b[b_idx[0] :: 2, b_idx[1] :: 2]
    r[gr_idx[0] :: 2, gr_idx[1] :: 2] = r_at_gr[gr_idx[0] :: 2, gr_idx[1] :: 2]
    r[gb_idx[0] :: 2, gb_idx[1] :: 2] = r_at_gb[gb_idx[0] :: 2, gb_idx[1] :: 2]
    r[b_idx[0] :: 2, b_idx[1] :: 2] = r_at_b[b_idx[0] :: 2, b_idx[1] :: 2]
    b[gr_idx[0] :: 2, gr_idx[1] :: 2] = b_at_gr[gr_idx[0] :: 2, gr_idx[1] :: 2]
    b[gb_idx[0] :: 2, gb_idx[1] :: 2] = b_at_gb[gb_idx[0] :: 2, gb_idx[1] :: 2]
    b[r_idx[0] :: 2, r_idx[1] :: 2] = b_at_r[r_idx[0] :: 2, r_idx[1] :: 2]

    # Stack into RGB and convert back to numpy
    rgb = torch.stack([r, g, b], dim=2)
    return rgb.cpu().numpy()


def demosaic(
    raw: NDArray[np.float32],
    pattern: BayerPattern = L16_BAYER_PATTERN,
    use_gpu: bool = True,
) -> NDArray[np.float32]:
    """Demosaic Bayer data to RGB.

    Uses GPU-accelerated MHC algorithm when available, falls back to
    colour_demosaicing library for CPU processing.

    Note: the caller must ensure raw data is in correct pixel order
    (matching the declared Bayer pattern) before calling this function.
    For L16, this means applying 180° rotation to the raw data before
    demosaicing to undo the byte-reversal in 10-bit unpacking.

    Args:
        raw: Bayer data, shape (H, W), dtype float32
        pattern: Bayer pattern
        use_gpu: Whether to use GPU acceleration

    Returns:
        RGB image, shape (H, W, 3), dtype float32
    """
    # Try GPU demosaicing first
    if use_gpu:
        try:
            import torch
            if torch.cuda.is_available():
                rgb = demosaic_mhc_gpu(raw, pattern, device="cuda")
                return rgb.astype(np.float32)
        except Exception:
            pass  # Fall back to CPU

    # CPU fallback using colour_demosaicing
    import colour_demosaicing

    # Convert BayerPattern enum to string format
    pattern_str = pattern.name  # e.g., "GRBG"

    # Use bilinear interpolation (reliable, fast)
    rgb = colour_demosaicing.demosaicing_CFA_Bayer_bilinear(raw, pattern_str)

    return rgb.astype(np.float32)


# =============================================================================
# Color Correction
# =============================================================================

# Saturation enhancement matrix - increases color separation
# This is a safe alternative to a full CCM which can cause channel clipping
# Formula: (1-sat)/3 * ones + sat * identity, where sat=2.0 for 100% boost
L16_COLOR_MATRIX_D65 = np.array(
    [
        [1.667, -0.333, -0.333],
        [-0.333, 1.667, -0.333],
        [-0.333, -0.333, 1.667],
    ],
    dtype=np.float32,
)

# sRGB gamma curve parameters
SRGB_LINEAR_THRESHOLD = 0.0031308
SRGB_GAMMA = 2.4
SRGB_A = 0.055


def adaptive_desaturate(rgb: NDArray[np.float32], threshold: float = 0.8) -> NDArray[np.float32]:
    """Desaturate highlights approaching clipping to prevent color artifacts.

    When any RGB channel is near clipping (approaching 1.0 in linear space),
    the color information is unreliable. This smoothly reduces saturation
    toward white as pixels approach clipping, preventing oversaturated
    and hue-shifted highlights.

    Args:
        rgb: Linear RGB image, shape (H, W, 3), dtype float32
        threshold: Max-channel value where desaturation begins (0-1)

    Returns:
        Desaturated RGB image, same shape/dtype
    """
    max_c = np.max(rgb, axis=2)
    lum = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]
    # Smoothstep: 0 below threshold, 1 at max=1.0
    t = np.clip((max_c - threshold) / (1.0 - threshold + 1e-6), 0.0, 1.0)
    t = t * t * (3 - 2 * t)  # smoothstep
    desat = t[:, :, np.newaxis]
    return rgb * (1 - desat) + lum[:, :, np.newaxis] * desat


def apply_color_correction(
    rgb: NDArray[np.float32],
    matrix: NDArray[np.float32] = L16_COLOR_MATRIX_D65,
) -> NDArray[np.float32]:
    """Apply color correction matrix to RGB image.

    Args:
        rgb: RGB image, shape (H, W, 3), dtype float32
        matrix: 3x3 color correction matrix

    Returns:
        Color-corrected RGB image
    """
    h, w, _ = rgb.shape
    rgb_flat = rgb.reshape(-1, 3)
    corrected = rgb_flat @ matrix.T
    return corrected.reshape(h, w, 3)


def linear_to_srgb(linear: NDArray[np.float32]) -> NDArray[np.float32]:
    """Convert linear RGB to sRGB gamma-corrected space.

    Args:
        linear: Linear RGB values in [0, 1]

    Returns:
        sRGB gamma-corrected values in [0, 1]
    """
    linear = np.clip(linear, 0.0, 1.0)
    srgb = np.where(
        linear <= SRGB_LINEAR_THRESHOLD,
        12.92 * linear,
        (1.0 + SRGB_A) * np.power(linear, 1.0 / SRGB_GAMMA) - SRGB_A,
    )
    return srgb.astype(np.float32)


def srgb_to_linear(srgb: NDArray[np.float32]) -> NDArray[np.float32]:
    """Convert sRGB gamma-corrected to linear RGB.

    Args:
        srgb: sRGB values in [0, 1]

    Returns:
        Linear RGB values in [0, 1]
    """
    srgb = np.clip(srgb, 0.0, 1.0)
    threshold = 0.04045
    linear = np.where(
        srgb <= threshold,
        srgb / 12.92,
        np.power((srgb + SRGB_A) / (1.0 + SRGB_A), SRGB_GAMMA),
    )
    return linear.astype(np.float32)


def reduce_chroma_noise(
    rgb: NDArray[np.float32],
    strength: float = 0.5,
    use_gpu: bool = True,
) -> NDArray[np.float32]:
    """Reduce chrominance (color) noise while preserving luminance detail.
    
    Uses fast median filter on chroma channels in YCrCb space.
    
    Args:
        rgb: RGB image in [0, 1], shape (H, W, 3)
        strength: Noise reduction strength (0-1)
        use_gpu: Whether to use GPU acceleration
        
    Returns:
        Denoised RGB image
    """
    import cv2
    
    if strength <= 0:
        return rgb
    
    # Convert to uint8 for OpenCV
    rgb_u8 = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    
    # Convert to YCrCb (Y=luma, Cr/Cb=chroma)
    ycrcb = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2YCrCb)
    
    # Use median filter on chroma - kernel size based on strength
    # Median is fast and removes speckle noise effectively
    ksize = int(3 + strength * 4) | 1  # 3, 5, or 7 (must be odd)
    
    # Denoise Cr channel
    ycrcb[:, :, 1] = cv2.medianBlur(ycrcb[:, :, 1], ksize)
    # Denoise Cb channel  
    ycrcb[:, :, 2] = cv2.medianBlur(ycrcb[:, :, 2], ksize)
    
    # Convert back to RGB
    rgb_denoised = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB)
    
    return rgb_denoised.astype(np.float32) / 255.0


def reduce_luminance_noise(
    rgb: NDArray[np.float32],
    strength: float = 0.3,
) -> NDArray[np.float32]:
    """Reduce luminance noise using edge-preserving filter.
    
    Args:
        rgb: RGB image in [0, 1], shape (H, W, 3)
        strength: Noise reduction strength (0-1)
        
    Returns:
        Denoised RGB image
    """
    import cv2
    
    if strength <= 0:
        return rgb
    
    # Convert to uint8 for OpenCV
    rgb_u8 = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    
    # Use fastNlMeansDenoisingColored for high-quality denoising
    # h controls filter strength (higher = more denoising)
    h = int(3 + strength * 7)  # 3-10 based on strength
    
    denoised = cv2.fastNlMeansDenoisingColored(
        rgb_u8,
        None,
        h=h,
        hForColorComponents=h,
        templateWindowSize=7,
        searchWindowSize=21,
    )
    
    return denoised.astype(np.float32) / 255.0


def compute_auto_white_balance(
    rgb: NDArray[np.float32],
    method: str = "gray_world",
) -> tuple[float, float, float]:
    """Compute automatic white balance gains.
    
    Args:
        rgb: RGB image in linear space, [0, 1]
        method: "gray_world" or "white_patch"
        
    Returns:
        (R_gain, G_gain, B_gain) tuple
    """
    if method == "gray_world":
        # Gray World: Assume average color is neutral gray
        r_mean = rgb[:, :, 0].mean()
        g_mean = rgb[:, :, 1].mean()
        b_mean = rgb[:, :, 2].mean()
        
        # Normalize to green channel
        if r_mean > 0.001 and b_mean > 0.001:
            r_gain = g_mean / r_mean
            b_gain = g_mean / b_mean
            return (r_gain, 1.0, b_gain)
    
    elif method == "white_patch":
        # White Patch: Find brightest pixels and assume they're white
        # Use 95th percentile to avoid clipped pixels
        r_white = np.percentile(rgb[:, :, 0], 95)
        g_white = np.percentile(rgb[:, :, 1], 95)
        b_white = np.percentile(rgb[:, :, 2], 95)
        
        max_white = max(r_white, g_white, b_white)
        if r_white > 0.01 and g_white > 0.01 and b_white > 0.01:
            return (max_white / r_white, max_white / g_white, max_white / b_white)
    
    # Fallback to no correction
    return (1.0, 1.0, 1.0)


# =============================================================================
# Calibrated Color Helpers
# =============================================================================


def _select_illuminant(raw_normalized, bayer_pattern, cal_data):
    """Pick the calibrated illuminant whose rg/bg ratios best match the raw data.

    Args:
        raw_normalized: Normalized Bayer data, shape (H, W), float32 in [0, 1].
        bayer_pattern: BayerPattern enum for this sensor.
        cal_data: SensorCalibrationData with color_cals list.

    Returns:
        Best-matching ColorCalibrationData entry.
    """
    r, gr, gb, b = extract_bayer_channels(raw_normalized, bayer_pattern)
    g_mean = max(((float(gr.mean()) + float(gb.mean())) / 2), 1e-6)
    raw_rg = float(r.mean()) / g_mean
    raw_bg = float(b.mean()) / g_mean

    best = cal_data.color_cals[0]
    best_dist = float('inf')
    for cc in cal_data.color_cals:
        dist = (cc.rg_ratio - raw_rg) ** 2 + (cc.bg_ratio - raw_bg) ** 2
        if dist < best_dist:
            best_dist = dist
            best = cc

    logger.debug(
        "Illuminant selection",
        camera_id=cal_data.camera_id,
        raw_rg=f"{raw_rg:.3f}",
        raw_bg=f"{raw_bg:.3f}",
        selected_illuminant=best.illuminant,
        cal_rg=f"{best.rg_ratio:.3f}",
        cal_bg=f"{best.bg_ratio:.3f}",
    )
    return best


# =============================================================================
# LRI Sensor Extractor
# =============================================================================


@dataclass
class SensorExtractionConfig:
    """Configuration for sensor extraction.

    Attributes:
        black_level: Black level to subtract (or None to use default)
        white_level: White level for normalization (or None to use default)
        wb_gains: White balance gains (R, Gr, Gb, B) or None to auto-estimate
        wb_method: White balance estimation method if wb_gains is None
        apply_color_correction: Whether to apply color correction matrix
        color_matrix: Color correction matrix to use
        apply_gamma: Whether to apply sRGB gamma curve
        use_gpu: Whether to use GPU for demosaicing
        chroma_denoise: Chrominance noise reduction strength (0-1, 0=off)
        luma_denoise: Luminance noise reduction strength (0-1, 0=off)
    """

    black_level: int | tuple[int, int, int, int] | None = None
    white_level: int | None = None
    wb_gains: tuple[float, float, float] | None = None  # (R, G, B) multipliers
    wb_method: Literal["none", "gray_world", "daylight", "auto"] = "daylight"
    apply_color_correction: bool = True  # Enables saturation boost matrix
    color_matrix: NDArray[np.float32] = field(
        default_factory=lambda: L16_COLOR_MATRIX_D65
    )
    apply_gamma: bool = True
    tonemap_method: str | None = None  # E.g., 'acr', 'reinhard'
    use_gpu: bool = True
    chroma_denoise: float = 0.2  # Light chroma noise reduction (was 0.4)
    luma_denoise: float = 0.0  # Off by default (slow)
    calib_db: object | None = None  # CalibrationDB for per-sensor factory color calibration


# Daylight white balance gains (D65 illuminant for L16 sensors)
# Tuned for neutral color balance - equal channel output for gray targets
L16_DAYLIGHT_WB_GAINS = (2.0, 1.0, 1.8)  # R, G, B multipliers


class LRISensorExtractor:
    """Extract and process sensor images from LRI files.

    This class provides a high-level interface for extracting individual
    sensor images from LRI files and converting them to RGB.

    Usage:
        with LRISensorExtractor("image.lri") as extractor:
            sensors = extractor.get_sensor_locations()
            for loc in sensors:
                rgb = extractor.extract_sensor_rgb(loc.sensor_id)
    """

    def __init__(
        self,
        path: Path | str,
        config: SensorExtractionConfig | None = None,
    ) -> None:
        """Initialize sensor extractor.

        Args:
            path: Path to LRI file
            config: Extraction configuration
        """
        self.path = Path(path)
        self.config = config or SensorExtractionConfig()
        self._reader: LRIReader | None = None
        self._sensor_locations: list[SensorLocation] | None = None

    def __enter__(self) -> LRISensorExtractor:
        """Open the LRI file."""
        self.open()
        return self

    def __exit__(self, *args: object) -> None:
        """Close the LRI file."""
        self.close()

    def open(self) -> None:
        """Open the LRI file for reading."""
        if self._reader is not None:
            return
        self._reader = LRIReader(self.path)
        self._reader.open()
        logger.info("Opened LRI for extraction", path=str(self.path))

    def close(self) -> None:
        """Close the LRI file."""
        if self._reader is not None:
            self._reader.close()
            self._reader = None
            self._sensor_locations = None
        logger.debug("Closed LRI extractor")

    @property
    def reader(self) -> LRIReader:
        """Get the underlying LRI reader."""
        if self._reader is None:
            raise RuntimeError("LRI file not opened")
        return self._reader

    def get_sensor_locations(self) -> list[SensorLocation]:
        """Identify sensor images within the LRI file.

        Uses protobuf metadata to get accurate sensor data offsets.
        Scans for all views (LELR markers) to find all sensors.

        Returns:
            List of SensorLocation objects
        """
        if self._sensor_locations is not None:
            return self._sensor_locations

        locations: list[SensorLocation] = []
        lri = self.reader.lri_file

        # Read the entire file to parse protobuf metadata
        with open(self.path, "rb") as f:
            file_data = f.read()

        try:
            # Find all views in the LRI file
            views = find_all_views(file_data)

            if not views:
                # Fallback to single view parsing
                metadata = parse_lri_metadata(file_data)
                if metadata:
                    views = [(0, metadata)]

            if not views:
                logger.warning("No views found in LRI file")
                self._sensor_locations = []
                return []

            expected_10bit_size = (L16_SENSOR_WIDTH * L16_SENSOR_HEIGHT * 10) // 8

            # Determine focal group from CameraID in protobuf metadata:
            # - A1-A5 (camera_id 0-4) = 28mm WIDE sensors
            # - B1-B5 (camera_id 5-9) = 70mm TELEPHOTO sensors
            # - C1-C6 (camera_id 10-15) = 150mm ULTRA_TELEPHOTO sensors
            #
            # This matches Light's official sensor naming scheme from camera_id.proto

            # Build mapping of camera IDs to sensor properties from hw_info
            mono_cam_ids: set[int] = set()
            sensor_types: dict[int, int] = {}
            for view_offset, metadata in views:
                for hw in metadata.hw_info_modules:
                    sensor_types[hw.camera_id] = hw.sensor_type
                    if hw.is_monochrome:
                        mono_cam_ids.add(hw.camera_id)
            if mono_cam_ids:
                logger.info(f"Monochrome sensors detected: camera_ids={sorted(mono_cam_ids)}")

            # Process each view and extract modules with focal group from camera_id
            sensor_idx = 0  # Global sensor counter
            for view_idx, (view_offset, metadata) in enumerate(views):
                # Each view has camera modules (mixed focal lengths in practice!)
                for module_idx, module in enumerate(metadata.camera_modules):
                    # Calculate absolute offset: view_offset + relative data_offset
                    absolute_offset = view_offset + module.data_offset

                    # Skip if offset is out of bounds
                    if absolute_offset + expected_10bit_size > len(file_data):
                        logger.debug(
                            f"Skipping sensor at view {view_idx} module {module_idx}, "
                            f"offset {absolute_offset:,} - out of bounds"
                        )
                        continue

                    # Determine focal group from camera_id
                    cam_id = getattr(module, 'camera_id', 0)
                    if cam_id <= 4:  # A1-A5
                        focal_mm = 2.8
                        focal_group = FocalGroup.WIDE
                    elif cam_id <= 9:  # B1-B5
                        focal_mm = 7.0
                        focal_group = FocalGroup.TELEPHOTO
                    else:  # C1-C6
                        focal_mm = 15.0
                        focal_group = FocalGroup.ULTRA_TELEPHOTO

                    # Use bayer_red_override if available, else focal-group fallback
                    if module.bayer_red_override and module.bayer_red_override in BAYER_OVERRIDE_MAP:
                        bayer_pattern = BAYER_OVERRIDE_MAP[module.bayer_red_override]
                    elif focal_group == FocalGroup.TELEPHOTO:
                        bayer_pattern = BayerPattern.RGGB
                    else:
                        bayer_pattern = BayerPattern.GBRG

                    logger.debug(
                        f"Sensor {sensor_idx}: camera_id={cam_id}, "
                        f"focal_group={focal_group.name}, "
                        f"bayer_pattern={bayer_pattern.name}"
                    )

                    is_mono = (cam_id in mono_cam_ids) or (module.bayer_red_override == (-1, -1))
                    if is_mono and cam_id not in mono_cam_ids:
                        logger.info(f"Monochrome sensor detected via bayer_red_override=(-1,-1): camera_id={cam_id}")

                    locations.append(
                        SensorLocation(
                            sensor_id=sensor_idx,
                            block_index=0,  # We use absolute offsets now
                            data_offset=absolute_offset,
                            data_length=expected_10bit_size,
                            is_jpeg=False,
                            focal_length_mm=focal_mm,
                            focal_group=focal_group,
                            bayer_pattern=bayer_pattern,
                            is_horizontal_flip=module.is_horizontal_flip,
                            is_vertical_flip=module.is_vertical_flip,
                            module_info=module,
                            is_monochrome=is_mono,
                            sensor_type=sensor_types.get(cam_id, 0),
                        )
                    )
                    sensor_idx += 1

            logger.info(
                "Found sensor locations from all views",
                count=len(locations),
                views=len(views),
            )

        except Exception as e:
            logger.warning(f"Failed to parse protobuf metadata: {e}, falling back")
            # Fallback to old method if protobuf parsing fails
            # Fallback to old method if protobuf parsing fails
            locations = self._get_sensor_locations_fallback()

        self._sensor_locations = locations
        return locations

    def _get_sensor_locations_fallback(self) -> list[SensorLocation]:
        """Fallback method to identify sensors by scanning block data."""
        locations: list[SensorLocation] = []
        lri = self.reader.lri_file

        for block_idx, block in enumerate(lri.blocks):
            if block.message_type != MessageType.LIGHT_HEADER:
                continue

            if block.data_length < 1000:
                continue

            # Read block data
            data = self.reader.read_block_data(block_idx)

            # Check for BayerJPEG format
            is_bayer_jpeg = data[:4] == b"BJPG"

            if is_bayer_jpeg:
                import struct

                bjpg_header_len = 1576
                format_type = struct.unpack("<I", data[4:8])[0]
                jpeg_lengths = struct.unpack("<4I", data[8:24])

                logger.debug(
                    "Found BayerJPEG format",
                    block=block_idx,
                    format_type=format_type,
                    jpeg_lengths=jpeg_lengths,
                )

                spec = L16_SENSOR_SPECS.get(block_idx)
                total_len = bjpg_header_len + sum(jpeg_lengths)
                locations.append(
                    SensorLocation(
                        sensor_id=block_idx,
                        block_index=block_idx,
                        data_offset=0,
                        data_length=total_len,
                        is_jpeg=True,
                        focal_length_mm=spec.focal_length_mm if spec else 0.0,
                        focal_group=spec.focal_group if spec else FocalGroup.WIDE,
                    )
                )
            else:
                # Packed 10-bit format
                expected_10bit_size = (L16_SENSOR_WIDTH * L16_SENSOR_HEIGHT * 10) // 8
                num_possible = block.data_length // expected_10bit_size

                for sensor_idx in range(min(num_possible, 16)):
                    offset = sensor_idx * expected_10bit_size
                    spec = L16_SENSOR_SPECS.get(sensor_idx)

                    locations.append(
                        SensorLocation(
                            sensor_id=sensor_idx,
                            block_index=block_idx,
                            data_offset=offset,
                            data_length=expected_10bit_size,
                            is_jpeg=False,
                            focal_length_mm=spec.focal_length_mm if spec else 0.0,
                            focal_group=spec.focal_group if spec else FocalGroup.WIDE,
                        )
                    )

        return locations

    def extract_sensor_raw(self, sensor_id: int) -> ExtractedSensor:
        """Extract raw Bayer data for a sensor.

        Args:
            sensor_id: Sensor index (0-15)

        Returns:
            ExtractedSensor with raw_data populated

        Raises:
            ValueError: If sensor_id is not found
        """
        locations = self.get_sensor_locations()

        # Find location for this sensor
        loc = None
        for l in locations:
            if l.sensor_id == sensor_id:
                loc = l
                break

        if loc is None:
            raise ValueError(f"Sensor {sensor_id} not found in LRI file")

        # Read raw data directly from file using absolute offset
        with open(self.path, "rb") as f:
            f.seek(loc.data_offset)
            sensor_data = f.read(loc.data_length)

        if loc.is_jpeg:
            # For Bayer JPEG, we would need JPEG decoding
            # This is a placeholder - full implementation would decode JPEG
            logger.warning(
                "Bayer JPEG extraction not fully implemented",
                sensor_id=sensor_id,
            )
            return ExtractedSensor(
                sensor_id=sensor_id,
                raw_data=None,
                focal_length_mm=loc.focal_length_mm,
                focal_group=loc.focal_group,
            )

        # Unpack 10-bit data
        raw = unpack_10bit_fast(sensor_data, loc.width, loc.height)

        # Use bayer_pattern from location (determined in get_sensor_locations)
        bayer_pattern = loc.bayer_pattern

        analog_gain = 1.0
        digital_gain = 1.0
        exposure_ns = 0
        if loc.module_info:
            analog_gain = loc.module_info.sensor_analog_gain
            digital_gain = loc.module_info.sensor_digital_gain
            exposure_ns = loc.module_info.sensor_exposure_ns

        camera_id = loc.module_info.camera_id if loc.module_info else sensor_id
        lens_position = loc.module_info.lens_position if loc.module_info else 0
        mirror_position = loc.module_info.mirror_position if loc.module_info else 0

        return ExtractedSensor(
            sensor_id=sensor_id,
            camera_id=camera_id,
            raw_data=raw,
            bayer_pattern=bayer_pattern,
            black_level=self.config.black_level or L16_BLACK_LEVEL,
            white_level=self.config.white_level or L16_WHITE_LEVEL,
            focal_length_mm=loc.focal_length_mm,
            focal_group=loc.focal_group,
            analog_gain=analog_gain,
            digital_gain=digital_gain,
            exposure_ns=exposure_ns,
            lens_position=lens_position,
            mirror_position=mirror_position,
            is_horizontal_flip=loc.is_horizontal_flip,
            is_vertical_flip=loc.is_vertical_flip,
            is_monochrome=loc.is_monochrome,
            sensor_type=loc.sensor_type,
        )

    def extract_sensor_rgb(
        self,
        sensor_id: int,
        config: SensorExtractionConfig | None = None,
    ) -> ExtractedSensor:
        """Extract and demosaic a sensor to RGB.

        Args:
            sensor_id: Sensor index (0-15)
            config: Override extraction config (or use instance config)

        Returns:
            ExtractedSensor with rgb_data populated
        """
        cfg = config or self.config

        # Get raw data
        sensor = self.extract_sensor_raw(sensor_id)
        if sensor.raw_data is None:
            return sensor

        # Subtract black level
        black = cfg.black_level if cfg.black_level is not None else L16_BLACK_LEVEL
        white = cfg.white_level if cfg.white_level is not None else L16_WHITE_LEVEL

        raw_float = subtract_black_level(sensor.raw_data, black, sensor.bayer_pattern)

        # Normalize to [0, 1]
        max_value = white - (black if isinstance(black, int) else sum(black) // 4)
        raw_normalized = raw_float / max_value
        raw_normalized = np.clip(raw_normalized, 0.0, 1.0)

        # Apply Bayer Phase Fix for AR1335 sensors (SensorType == 2)
        # We do this before the 180 rotation to match original row coordinates
        if sensor.sensor_type == 2:
            raw_normalized = bayer_phase_fix_ar1335(raw_normalized)

        # Rotate 180° to restore original sensor pixel order.
        # L16 10-bit unpacking reverses pixel order; without this rotation,
        # the effective Bayer pattern is the 180°-conjugate of the declared one
        # (e.g., GBRG becomes GRBG), causing R/B channel swap in demosaicing.
        raw_normalized = raw_normalized[::-1, ::-1].copy()

        # Apply vignetting correction (lens shading)
        if cfg.calib_db is not None:
            cal_data = cfg.calib_db.get_sensor(sensor.camera_id)
            if cal_data and cal_data.vignetting:
                from l16processor.lri.calibration import apply_vignetting_correction
                raw_normalized = apply_vignetting_correction(
                    raw_normalized, cal_data.vignetting,
                    mirror_hall_code=sensor.mirror_position,
                )

        if sensor.is_monochrome:
            # Monochrome sensor: skip Bayer demosaicing, white balance, and CCM
            gray = raw_normalized.copy()
            # Replicate to 3-channel RGB
            rgb = np.stack([gray, gray, gray], axis=-1)
            logger.info(f"Monochrome sensor {sensor.camera_id}: skipped demosaicing")
        else:
            # Try calibrated color path (per-sensor factory calibration)
            used_calibrated = False
            if cfg.calib_db is not None:
                cal_data = cfg.calib_db.get_sensor(sensor.camera_id)
                if cal_data and cal_data.color_cals:
                    from l16processor.lri.color_science import apply_forward_matrix

                    # 1. Select illuminant from raw channel ratios
                    color_cal = _select_illuminant(raw_normalized, sensor.bayer_pattern, cal_data)

                    # 2. WB on Bayer BEFORE demosaic (DNG standard)
                    wb_r = 1.0 / color_cal.rg_ratio
                    wb_b = 1.0 / color_cal.bg_ratio
                    raw_wb = apply_white_balance(
                        raw_normalized, (wb_r, 1.0, 1.0, wb_b), sensor.bayer_pattern
                    )

                    # 3. Demosaic the white-balanced Bayer data
                    rgb = demosaic(raw_wb, sensor.bayer_pattern, use_gpu=cfg.use_gpu)

                    # 4. Color correction: forward_matrix as direct CCM
                    forward_mat = color_cal.forward_matrix.to_numpy()
                    logger.debug(
                        f"Forward matrix cam{sensor.camera_id} illuminant={color_cal.illuminant}:\n"
                        f"  Row 0: [{forward_mat[0,0]:.4f}, {forward_mat[0,1]:.4f}, {forward_mat[0,2]:.4f}]  sum={forward_mat[0].sum():.4f}\n"
                        f"  Row 1: [{forward_mat[1,0]:.4f}, {forward_mat[1,1]:.4f}, {forward_mat[1,2]:.4f}]  sum={forward_mat[1].sum():.4f}\n"
                        f"  Row 2: [{forward_mat[2,0]:.4f}, {forward_mat[2,1]:.4f}, {forward_mat[2,2]:.4f}]  sum={forward_mat[2].sum():.4f}"
                    )
                    rgb = apply_forward_matrix(rgb, forward_mat)

                    used_calibrated = True
                    logger.info(
                        f"Calibrated color for cam{sensor.camera_id}: "
                        f"illuminant={color_cal.illuminant}, "
                        f"wb_r={wb_r:.3f}, wb_b={wb_b:.3f}"
                    )

            if not used_calibrated:
                # Fallback: hardcoded WB + saturation matrix
                rgb = demosaic(raw_normalized, sensor.bayer_pattern, use_gpu=cfg.use_gpu)

                # Apply white balance
                if cfg.wb_gains is not None:
                    rgb[:, :, 0] *= cfg.wb_gains[0]
                    rgb[:, :, 1] *= cfg.wb_gains[1]
                    rgb[:, :, 2] *= cfg.wb_gains[2]
                elif cfg.wb_method == "auto":
                    wb_gains = compute_auto_white_balance(rgb, "gray_world")
                    rgb[:, :, 0] *= wb_gains[0]
                    rgb[:, :, 1] *= wb_gains[1]
                    rgb[:, :, 2] *= wb_gains[2]
                elif cfg.wb_method == "daylight":
                    rgb[:, :, 0] *= L16_DAYLIGHT_WB_GAINS[0]
                    rgb[:, :, 1] *= L16_DAYLIGHT_WB_GAINS[1]
                    rgb[:, :, 2] *= L16_DAYLIGHT_WB_GAINS[2]
                elif cfg.wb_method == "gray_world":
                    wb_gains = compute_auto_white_balance(rgb, "gray_world")
                    rgb[:, :, 0] *= wb_gains[0]
                    rgb[:, :, 1] *= wb_gains[1]
                    rgb[:, :, 2] *= wb_gains[2]

                # Apply color correction matrix
                if cfg.apply_color_correction:
                    rgb = apply_color_correction(rgb, cfg.color_matrix)

        # Adaptive desaturation: prevent clipped highlight color artifacts
        rgb = adaptive_desaturate(rgb)

        # Clip to valid range before noise reduction
        rgb = np.clip(rgb, 0.0, 1.0)

        # Apply chroma noise reduction (in linear space for best quality)
        if cfg.chroma_denoise > 0:
            rgb = reduce_chroma_noise(rgb, cfg.chroma_denoise, cfg.use_gpu)

        # Apply luminance noise reduction (optional, slow)
        if cfg.luma_denoise > 0:
            rgb = reduce_luminance_noise(rgb, cfg.luma_denoise)

        # Clip again after noise reduction
        rgb = np.clip(rgb, 0.0, 1.0)

        # Apply tone mapping
        if getattr(cfg, "tonemap_method", None):
            from l16processor.hdr.tonemap import ToneMapper, ToneMapConfig
            mapper = ToneMapper(ToneMapConfig(method=cfg.tonemap_method))
            rgb = mapper.tonemap(rgb)
        elif cfg.apply_gamma:
            # Apply standard gamma correction
            rgb = linear_to_srgb(rgb)

        return ExtractedSensor(
            sensor_id=sensor.sensor_id,
            camera_id=sensor.camera_id,
            raw_data=sensor.raw_data,
            rgb_data=rgb,
            bayer_pattern=sensor.bayer_pattern,
            black_level=sensor.black_level,
            white_level=sensor.white_level,
            focal_length_mm=sensor.focal_length_mm,
            focal_group=sensor.focal_group,
            analog_gain=sensor.analog_gain,
            digital_gain=sensor.digital_gain,
            exposure_ns=sensor.exposure_ns,
            lens_position=sensor.lens_position,
            mirror_position=sensor.mirror_position,
            is_horizontal_flip=sensor.is_horizontal_flip,
            is_vertical_flip=sensor.is_vertical_flip,
            is_monochrome=sensor.is_monochrome,
            sensor_type=sensor.sensor_type,
        )

    def extract_all_sensors_rgb(
        self,
        config: SensorExtractionConfig | None = None,
    ) -> list[ExtractedSensor]:
        """Extract and demosaic all sensors to RGB.

        Args:
            config: Override extraction config

        Returns:
            List of ExtractedSensor objects
        """
        locations = self.get_sensor_locations()
        sensors = []

        for loc in locations:
            try:
                sensor = self.extract_sensor_rgb(loc.sensor_id, config)
                sensors.append(sensor)
            except Exception as e:
                logger.warning(
                    "Failed to extract sensor",
                    sensor_id=loc.sensor_id,
                    error=str(e),
                )

        return sensors

    def to_sensor_data(self, sensor_id: int) -> SensorData:
        """Extract sensor and convert to SensorData type.

        Args:
            sensor_id: Sensor index (0-15)

        Returns:
            SensorData object for use in processing pipeline
        """
        extracted = self.extract_sensor_raw(sensor_id)

        if extracted.raw_data is None:
            raise ValueError(f"Could not extract raw data for sensor {sensor_id}")

        spec = L16_SENSOR_SPECS.get(sensor_id)
        if spec is None:
            raise ValueError(f"Unknown sensor ID: {sensor_id}")

        return SensorData(
            sensor_id=sensor_id,
            raw_data=extracted.raw_data,
            bayer_pattern=extracted.bayer_pattern,
            black_level=extracted.black_level,
            white_level=extracted.white_level,
            focal_length_mm=extracted.focal_length_mm,
        )
