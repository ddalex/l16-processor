"""Core data types for L16 Processor.

This module defines the fundamental dataclasses used throughout the processing
pipeline. All types are immutable where practical and use type hints for clarity.

Usage:
    from l16processor.core.types import SensorData, DepthMap, CameraParams
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray


class FocalGroup(Enum):
    """Focal length groups for L16 sensors."""
    WIDE = auto()          # 2.8mm, 5 sensors
    TELEPHOTO = auto()     # 7.0mm, 5 sensors
    ULTRA_TELEPHOTO = auto()  # 15.0mm, 6 sensors


class BayerPattern(Enum):
    """Bayer color filter array patterns."""
    RGGB = auto()
    BGGR = auto()
    GRBG = auto()
    GBRG = auto()


class RawFormat(Enum):
    """RAW data format in LRI files."""
    RAW_PACKED_10BPP = auto()  # Packed 10-bit per pixel
    RAW_BAYER_JPEG = auto()    # Bayer JPEG (compressed)


@dataclass(frozen=True)
class SensorSpec:
    """Hardware specifications for a sensor.

    These are fixed properties of the L16 hardware that don't change
    between captures.
    """
    sensor_id: int  # 0-15
    focal_length_mm: float  # 2.8, 7.0, or 15.0
    focal_group: FocalGroup
    width: int = 4160
    height: int = 3120
    bit_depth: int = 10
    pixel_size_um: float = 1.4  # 1.4 microns

    @property
    def resolution(self) -> tuple[int, int]:
        """Return (width, height) tuple."""
        return (self.width, self.height)

    @property
    def megapixels(self) -> float:
        """Return megapixel count."""
        return (self.width * self.height) / 1_000_000


@dataclass
class SensorData:
    """RAW data from a single L16 sensor.

    Contains the demosaiced or raw pixel data along with metadata
    about the capture and sensor configuration.

    Attributes:
        sensor_id: Sensor index (0-15)
        raw_data: Raw pixel data as numpy array. Shape depends on processing stage:
            - Raw Bayer: (H, W) uint16
            - Demosaiced: (H, W, 3) float32 in [0, 1]
        bayer_pattern: Bayer CFA pattern for this sensor
        raw_format: Original format in LRI file
        black_level: Per-channel black levels (R, Gr, Gb, B) or single value
        white_level: Saturation level (typically 1023 for 10-bit)
        exposure_time_us: Exposure time in microseconds
        iso: ISO sensitivity
        focal_length_mm: Lens focal length
        data_offset: Byte offset in LRI file where data starts
        data_size: Size of raw data in bytes
    """
    sensor_id: int
    raw_data: NDArray[np.uint16] | NDArray[np.float32]
    bayer_pattern: BayerPattern = BayerPattern.GBRG  # Default for colour_demosaicing
    raw_format: RawFormat = RawFormat.RAW_PACKED_10BPP
    black_level: int | tuple[int, int, int, int] = 42  # Confirmed from lri-rs
    white_level: int = 1023
    exposure_time_us: float | None = None
    iso: int | None = None
    focal_length_mm: float | None = None
    data_offset: int = 0
    data_size: int = 0

    @property
    def shape(self) -> tuple[int, ...]:
        """Return shape of raw_data array."""
        return self.raw_data.shape

    @property
    def is_demosaiced(self) -> bool:
        """Return True if data has been demosaiced (3 channels)."""
        return len(self.raw_data.shape) == 3 and self.raw_data.shape[2] == 3


@dataclass(frozen=True)
class CameraParams:
    """Intrinsic and extrinsic camera parameters for a sensor.

    Used for geometric transformations, projection, and multi-view fusion.

    Attributes:
        sensor_id: Sensor index (0-15)
        focal_length_px: Focal length in pixels (fx, fy)
        principal_point: Principal point (cx, cy) in pixels
        distortion: Distortion coefficients [k1, k2, p1, p2, k3]
        rotation: 3x3 rotation matrix (sensor to world)
        translation: Translation vector [tx, ty, tz] in mm
    """
    sensor_id: int
    focal_length_px: tuple[float, float]
    principal_point: tuple[float, float]
    distortion: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0)
    rotation: NDArray[np.float64] | None = None
    translation: NDArray[np.float64] | None = None

    @property
    def intrinsic_matrix(self) -> NDArray[np.float64]:
        """Return 3x3 intrinsic camera matrix K."""
        fx, fy = self.focal_length_px
        cx, cy = self.principal_point
        return np.array([
            [fx, 0, cx],
            [0, fy, cy],
            [0, 0, 1]
        ], dtype=np.float64)

    @property
    def extrinsic_matrix(self) -> NDArray[np.float64] | None:
        """Return 4x4 extrinsic matrix [R|t] or None if not available."""
        if self.rotation is None or self.translation is None:
            return None
        extrinsic = np.eye(4, dtype=np.float64)
        extrinsic[:3, :3] = self.rotation
        extrinsic[:3, 3] = self.translation
        return extrinsic


@dataclass
class DepthMap:
    """Depth map output from depth estimation.

    Attributes:
        data: Depth values as float32 array, shape (H, W)
        unit: Depth unit ("meters", "relative", "disparity")
        min_depth: Minimum valid depth value
        max_depth: Maximum valid depth value
        confidence: Optional confidence map, shape (H, W), values in [0, 1]
        source_sensor_id: Sensor ID used as reference for depth estimation
    """
    data: NDArray[np.float32]
    unit: str = "relative"
    min_depth: float = 0.0
    max_depth: float = float("inf")
    confidence: NDArray[np.float32] | None = None
    source_sensor_id: int | None = None

    @property
    def shape(self) -> tuple[int, int]:
        """Return (height, width) of depth map."""
        return (self.data.shape[0], self.data.shape[1])

    def normalize(self) -> DepthMap:
        """Return a copy with depth values normalized to [0, 1]."""
        min_val = np.nanmin(self.data)
        max_val = np.nanmax(self.data)
        if max_val - min_val < 1e-6:
            normalized = np.zeros_like(self.data)
        else:
            normalized = (self.data - min_val) / (max_val - min_val)
        return DepthMap(
            data=normalized.astype(np.float32),
            unit="relative",
            min_depth=0.0,
            max_depth=1.0,
            confidence=self.confidence,
            source_sensor_id=self.source_sensor_id,
        )


@dataclass
class ProcessingResult:
    """Result from a processing pipeline stage or complete pipeline.

    Attributes:
        output_image: Final fused/processed image, shape (H, W, 3), float32 [0, 1]
        depth_map: Estimated depth map (if depth was computed)
        source_path: Path to source LRI file
        sensors_used: List of sensor IDs that contributed to the result
        metadata: Additional metadata dict (EXIF, processing params, etc.)
        processing_time_s: Total processing time in seconds
        warnings: Any warnings generated during processing
    """
    output_image: NDArray[np.float32]
    depth_map: DepthMap | None = None
    source_path: Path | None = None
    sensors_used: list[int] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    processing_time_s: float = 0.0
    warnings: list[str] = field(default_factory=list)

    @property
    def shape(self) -> tuple[int, int, int]:
        """Return (height, width, channels) of output image."""
        return self.output_image.shape  # type: ignore

    @property
    def resolution(self) -> tuple[int, int]:
        """Return (width, height) of output image."""
        h, w = self.output_image.shape[:2]
        return (w, h)


# L16 hardware constants
L16_SENSOR_SPECS: dict[int, SensorSpec] = {}

# Wide sensors (2.8mm) - IDs 0-4
for i in range(5):
    L16_SENSOR_SPECS[i] = SensorSpec(
        sensor_id=i,
        focal_length_mm=2.8,
        focal_group=FocalGroup.WIDE,
    )

# Telephoto sensors (7.0mm) - IDs 5-9
for i in range(5, 10):
    L16_SENSOR_SPECS[i] = SensorSpec(
        sensor_id=i,
        focal_length_mm=7.0,
        focal_group=FocalGroup.TELEPHOTO,
    )

# Ultra-telephoto sensors (15.0mm) - IDs 10-15
for i in range(10, 16):
    L16_SENSOR_SPECS[i] = SensorSpec(
        sensor_id=i,
        focal_length_mm=15.0,
        focal_group=FocalGroup.ULTRA_TELEPHOTO,
    )
