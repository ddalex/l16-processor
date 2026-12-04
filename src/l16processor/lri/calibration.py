"""LRI calibration data extraction and parsing.

This module provides utilities for extracting and working with calibration
data from the Light L16 camera. The L16 embeds approximately 334KB of
calibration data that includes:

- Intrinsic parameters (focal length, principal point, distortion coefficients)
- Extrinsic parameters (rotation matrices, translation vectors between sensors)
- Color calibration data
- Lens shading correction tables

**NOTE**: This module is currently a stub. Full implementation requires
reverse-engineering the calibration data format (CAL-001* through CAL-005
tasks in PLAN.md).

See docs/hardware-architecture.md for hardware layout information.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from l16processor.lri.proto import (
        ColorCalibrationData,
        GeometricCalibrationEntry,
        VignettingCalibration,
    )


@dataclass
class SensorCalibrationData:
    """Consolidated calibration data for a single sensor."""

    camera_id: int
    color_cals: list[ColorCalibrationData] = field(default_factory=list)
    geometry: list[GeometricCalibrationEntry] = field(default_factory=list)
    vignetting: VignettingCalibration | None = None

    def get_color_cal(self, illuminant: int) -> ColorCalibrationData | None:
        """Get color calibration for a specific illuminant.

        Args:
            illuminant: Illuminant code.

        Returns:
            ColorCalibrationData or None if not found (falls back to first entry).
        """
        if not self.color_cals:
            return None
        for cal in self.color_cals:
            if cal.illuminant == illuminant:
                return cal
        return self.color_cals[0]

    def get_geometry_at_focus(self, focus_mm: float) -> GeometricCalibrationEntry | None:
        """Get geometric calibration closest to specified focus distance.

        Args:
            focus_mm: Focus distance in millimeters.

        Returns:
            GeometricCalibrationEntry or None if no geometry data.
        """
        if not self.geometry:
            return None
        # Find entry with closest focus_distance
        return min(self.geometry, key=lambda x: abs(x.focus_distance - focus_mm))

    def get_geometry_for_capture(self, lens_position: int) -> GeometricCalibrationEntry | None:
        """Get geometric calibration for a specific lens position (hall code).

        The L16 calibration LRI stores two separate concerns in the geometry entries:
          - Entries with hc > 0 and fx > 0: focus-position-dependent INTRINSICS
            (fx, fy, cx, cy, distortion); rotation=identity, translation=zero
          - Entry with hc=0.0 and fx=0: factory-calibrated EXTRINSICS
            (non-identity rotation, non-zero translation in mm); no intrinsics

        This method interpolates intrinsics from the focus-position entries and
        grafts the factory extrinsics on top. For cam0 (the calibration-frame
        origin), the extrinsics entry has R=identity and T=zero — this is
        deliberately correct, not a missing-data condition.

        Args:
            lens_position: Focus hall code from capture metadata.

        Returns:
            GeometricCalibrationEntry with valid intrinsics AND extrinsics.
        """
        if not self.geometry:
            return None

        from l16processor.lri.proto import GeometricCalibrationEntry

        # --- Split into intrinsic and extrinsic entries ---
        # Intrinsic entries: fx > 0 (actual focal-length data)
        # Extrinsic entry: fx == 0 and has hall_code=0.0 (factory geometric calibration)
        intrinsic_entries = [e for e in self.geometry if e.fx > 0]
        extrinsic_entry = next(
            (e for e in self.geometry if e.fx == 0 and e.focus_hall_code == 0.0),
            None,
        )

        if not intrinsic_entries:
            # No intrinsic data at all — return the extrinsic entry or None
            return extrinsic_entry

        # --- Interpolate intrinsics by lens position ---
        hall_entries = [e for e in intrinsic_entries if e.focus_hall_code is not None]
        if not hall_entries:
            intrinsic_result = intrinsic_entries[0]
        else:
            hall_entries.sort(key=lambda x: x.focus_hall_code)

            idx = -1
            for i in range(len(hall_entries) - 1):
                h1 = hall_entries[i].focus_hall_code
                h2 = hall_entries[i + 1].focus_hall_code
                if h1 is not None and h2 is not None:
                    if (h1 <= lens_position <= h2) or (h2 <= lens_position <= h1):
                        idx = i
                        break

            if idx != -1:
                e1 = hall_entries[idx]
                e2 = hall_entries[idx + 1]
                h1 = e1.focus_hall_code
                h2 = e2.focus_hall_code
                if h1 is not None and h2 is not None and abs(h2 - h1) > 1e-6:
                    t = (lens_position - h1) / (h2 - h1)
                    intrinsic_result = GeometricCalibrationEntry(
                        focus_distance=e1.focus_distance + t * (e2.focus_distance - e1.focus_distance),
                        focus_hall_code=float(lens_position),
                        fx=e1.fx + t * (e2.fx - e1.fx),
                        fy=e1.fy + t * (e2.fy - e1.fy),
                        cx=e1.cx + t * (e2.cx - e1.cx),
                        cy=e1.cy + t * (e2.cy - e1.cy),
                        distortion_poly=e1.distortion_poly if t < 0.5 else e2.distortion_poly,
                        distortion_cra=e1.distortion_cra if t < 0.5 else e2.distortion_cra,
                        mirror_system=e1.mirror_system,
                        mirror_actuator=e1.mirror_actuator if t < 0.5 else e2.mirror_actuator,
                    )
                else:
                    intrinsic_result = e1
            else:
                intrinsic_result = min(hall_entries, key=lambda x: abs(x.focus_hall_code - lens_position))

        # --- Graft factory extrinsics onto interpolated intrinsics ---
        if extrinsic_entry is not None:
            return GeometricCalibrationEntry(
                focus_distance=intrinsic_result.focus_distance,
                focus_hall_code=intrinsic_result.focus_hall_code,
                fx=intrinsic_result.fx,
                fy=intrinsic_result.fy,
                cx=intrinsic_result.cx,
                cy=intrinsic_result.cy,
                rotation=extrinsic_entry.rotation,
                translation=extrinsic_entry.translation,
                distortion_poly=intrinsic_result.distortion_poly,
                distortion_cra=intrinsic_result.distortion_cra,
                mirror_system=extrinsic_entry.mirror_system or intrinsic_result.mirror_system,
                mirror_actuator=extrinsic_entry.mirror_actuator or intrinsic_result.mirror_actuator,
            )

        return intrinsic_result


@dataclass
class CalibrationDB:
    """Database of factory calibration data for all sensors."""

    sensors: dict[int, SensorCalibrationData] = field(default_factory=dict)

    @classmethod
    def load_from_lri(cls, path: Path | str) -> CalibrationDB:
        """Load calibration data from an LRI file (e.g., calibration.lri).

        Args:
            path: Path to the LRI file.

        Returns:
            CalibrationDB instance.
        """
        from l16processor.lri.parser import LRIReader
        from l16processor.lri.proto import parse_light_header

        sensors: dict[int, SensorCalibrationData] = {}

        with LRIReader(str(path)) as reader:
            for i in range(reader.lri_file.block_count):
                msg = reader.read_message(i)
                if not msg:
                    continue
                header = parse_light_header(msg)
                for cal in header.module_calibrations:
                    if cal.camera_id not in sensors:
                        sensors[cal.camera_id] = SensorCalibrationData(
                            camera_id=cal.camera_id
                        )
                    s_cal = sensors[cal.camera_id]
                    s_cal.color_cals.extend(cal.color_calibrations)
                    s_cal.geometry.extend(cal.geometry)
                    if cal.vignetting:
                        s_cal.vignetting = cal.vignetting

        return cls(sensors=sensors)

    def get_sensor(self, camera_id: int) -> SensorCalibrationData | None:
        """Get calibration data for a specific sensor ID.

        Args:
            camera_id: Sensor ID (0-15).

        Returns:
            SensorCalibrationData or None if not found.
        """
        return self.sensors.get(camera_id)


@dataclass
class IntrinsicParams:
    """Camera intrinsic parameters for a single sensor.

    These describe the internal camera geometry that maps 3D points
    to 2D image coordinates.
    """

    # Focal lengths in pixels
    fx: float
    fy: float

    # Principal point (optical center) in pixels
    cx: float
    cy: float

    # Radial distortion coefficients (k1, k2, k3)
    k1: float = 0.0
    k2: float = 0.0
    k3: float = 0.0

    # Tangential distortion coefficients (p1, p2)
    p1: float = 0.0
    p2: float = 0.0

    # Image dimensions
    width: int = 4160
    height: int = 3120

    def to_matrix(self) -> NDArray[np.float64]:
        """Convert to 3x3 camera matrix.

        Returns:
            Camera intrinsic matrix K.
        """
        return np.array(
            [[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]],
            dtype=np.float64,
        )

    def distortion_vector(self) -> NDArray[np.float64]:
        """Get distortion coefficients in OpenCV format.

        Returns:
            Array of [k1, k2, p1, p2, k3].
        """
        return np.array([self.k1, self.k2, self.p1, self.p2, self.k3], dtype=np.float64)


@dataclass
class ExtrinsicParams:
    """Camera extrinsic parameters for a single sensor.

    These describe the position and orientation of the sensor
    relative to a reference coordinate system (typically sensor 0).
    """

    # Rotation matrix (3x3)
    rotation: NDArray[np.float64] = field(
        default_factory=lambda: np.eye(3, dtype=np.float64)
    )

    # Translation vector (3,)
    translation: NDArray[np.float64] = field(
        default_factory=lambda: np.zeros(3, dtype=np.float64)
    )

    def to_pose_matrix(self) -> NDArray[np.float64]:
        """Convert to 4x4 pose matrix [R|t].

        Returns:
            4x4 homogeneous transformation matrix.
        """
        pose = np.eye(4, dtype=np.float64)
        pose[:3, :3] = self.rotation
        pose[:3, 3] = self.translation
        return pose

    @classmethod
    def from_pose_matrix(cls, pose: NDArray[np.float64]) -> ExtrinsicParams:
        """Create from 4x4 pose matrix.

        Args:
            pose: 4x4 homogeneous transformation matrix.

        Returns:
            ExtrinsicParams instance.
        """
        return cls(rotation=pose[:3, :3].copy(), translation=pose[:3, 3].copy())


@dataclass
class SensorCalibration:
    """Complete calibration data for a single sensor."""

    sensor_id: int
    focal_length_mm: float  # Physical focal length (2.8, 7.0, or 15.0)

    intrinsics: IntrinsicParams
    extrinsics: ExtrinsicParams

    # Lens shading correction (optional, may be large)
    lens_shading: NDArray[np.float32] | None = None


@dataclass
class L16Calibration:
    """Complete calibration data for the Light L16 camera.

    Contains calibration parameters for all 16 sensors.
    """

    # Per-sensor calibration
    sensors: list[SensorCalibration] = field(default_factory=list)

    # Reference sensor index (typically 0)
    reference_sensor: int = 0

    # Calibration metadata
    calibration_date: str | None = None
    firmware_version: str | None = None

    # Raw calibration blob for future parsing
    raw_data: bytes | None = None

    def get_sensor(self, sensor_id: int) -> SensorCalibration | None:
        """Get calibration for a specific sensor.

        Args:
            sensor_id: Sensor index (0-15).

        Returns:
            SensorCalibration or None if not found.
        """
        for sensor in self.sensors:
            if sensor.sensor_id == sensor_id:
                return sensor
        return None


def extract_calibration(lri_path: str | Path) -> L16Calibration:
    """Extract calibration data from an LRI file.

    **NOTE**: This is currently a stub implementation that returns
    default/estimated calibration values. Full implementation
    requires reverse-engineering the calibration blob format.

    Args:
        lri_path: Path to the LRI file.

    Returns:
        L16Calibration with estimated default values.
    """
    from l16processor.lri.parser import LRIReader, parse_lri

    path = Path(lri_path)
    lri_file = parse_lri(str(path))

    calibration = L16Calibration()

    # Try to extract raw calibration blob
    with LRIReader(str(path)) as reader:
        for block in lri_file.blocks:
            # Calibration is typically in one of the early blocks
            # The exact identification requires more reverse engineering
            if block.data_length > 300000 and block.data_length < 400000:
                # Likely the calibration block (~334KB)
                try:
                    calibration.raw_data = reader.read_bytes(
                        block.offset + block.data_offset,
                        block.data_length,
                    )
                    break
                except Exception:
                    pass

    # Create default calibration for all 16 sensors
    focal_lengths = _get_sensor_focal_lengths()
    for sensor_id in range(16):
        focal_mm = focal_lengths[sensor_id]

        # Estimate focal length in pixels based on physical focal length
        # L16 sensors are 4160x3120 with 1.12μm pixels
        pixel_size_mm = 0.00112
        fx = fy = focal_mm / pixel_size_mm

        # Principal point at image center
        cx = 4160 / 2
        cy = 3120 / 2

        intrinsics = IntrinsicParams(fx=fx, fy=fy, cx=cx, cy=cy)
        extrinsics = ExtrinsicParams()  # Identity for now

        sensor_cal = SensorCalibration(
            sensor_id=sensor_id,
            focal_length_mm=focal_mm,
            intrinsics=intrinsics,
            extrinsics=extrinsics,
        )
        calibration.sensors.append(sensor_cal)

    return calibration


def _get_sensor_focal_lengths() -> dict[int, float]:
    """Get the physical focal length for each sensor.

    Returns:
        Dictionary mapping sensor_id to focal_length_mm.
    """
    return {
        # Wide (28mm equivalent)
        0: 2.8,
        1: 2.8,
        2: 2.8,
        3: 2.8,
        4: 2.8,
        # Standard (70mm equivalent)
        5: 7.0,
        6: 7.0,
        7: 7.0,
        8: 7.0,
        9: 7.0,
        # Telephoto (150mm equivalent)
        10: 15.0,
        11: 15.0,
        12: 15.0,
        13: 15.0,
        14: 15.0,
        15: 15.0,
    }


def analyze_calibration_blob(
    data: bytes,
) -> dict[str, list[tuple[int, float]]]:
    """Analyze raw calibration blob for float32 patterns.

    This is a helper function for reverse-engineering the calibration format.
    It scans the data for potential float32 values in expected ranges.

    Args:
        data: Raw calibration bytes.

    Returns:
        Dictionary with potential matches by category.
    """
    import struct

    results: dict[str, list[tuple[int, float]]] = {
        "focal_lengths": [],
        "principal_points": [],
        "rotation_values": [],
        "translation_mm": [],
        "distortion_coeffs": [],
    }

    # Scan for float32 values
    for offset in range(0, len(data) - 4, 4):
        try:
            value = struct.unpack("<f", data[offset : offset + 4])[0]

            # Skip NaN and infinity
            if not np.isfinite(value):
                continue

            # Categorize by range
            abs_val = abs(value)

            # Focal lengths in mm (2.8, 7.0, 15.0)
            if abs_val in [2.8, 7.0, 15.0] or (2.7 < abs_val < 2.9) or 6.9 < abs_val < 7.1 or 14.9 < abs_val < 15.1:
                results["focal_lengths"].append((offset, value))

            # Principal points (image center ~2080, 1560)
            elif 2000 < abs_val < 2200 or 1500 < abs_val < 1600:
                results["principal_points"].append((offset, value))

            # Rotation matrix elements (-1 to 1)
            elif -1.0 <= value <= 1.0 and abs_val > 0.001:
                results["rotation_values"].append((offset, value))

            # Translation values in mm (typically < 50mm for L16)
            elif 0.1 < abs_val < 50.0:
                results["translation_mm"].append((offset, value))

            # Distortion coefficients (typically small)
            elif 0.0001 < abs_val < 0.1:
                results["distortion_coeffs"].append((offset, value))

        except struct.error:
            continue

    return results


def compute_stereo_baseline(
    cal1: SensorCalibration,
    cal2: SensorCalibration,
) -> float:
    """Compute the stereo baseline between two sensors.

    Args:
        cal1: First sensor calibration.
        cal2: Second sensor calibration.

    Returns:
        Baseline distance in mm.
    """
    t1 = cal1.extrinsics.translation
    t2 = cal2.extrinsics.translation
    return float(np.linalg.norm(t2 - t1))


def select_stereo_pairs(
    calibration: L16Calibration,
    min_baseline: float = 5.0,
    same_focal_length: bool = True,
) -> list[tuple[int, int, float]]:
    """Select optimal sensor pairs for stereo matching.

    Args:
        calibration: Full camera calibration.
        min_baseline: Minimum baseline in mm.
        same_focal_length: Require same focal length for pairs.

    Returns:
        List of (sensor1_id, sensor2_id, baseline) tuples.
    """
    pairs: list[tuple[int, int, float]] = []

    for i, cal1 in enumerate(calibration.sensors):
        for j, cal2 in enumerate(calibration.sensors):
            if j <= i:
                continue

            if same_focal_length and cal1.focal_length_mm != cal2.focal_length_mm:
                continue

            baseline = compute_stereo_baseline(cal1, cal2)
            if baseline >= min_baseline:
                pairs.append((cal1.sensor_id, cal2.sensor_id, baseline))

    # Sort by baseline (larger is better for depth accuracy)
    pairs.sort(key=lambda x: x[2], reverse=True)

    return pairs


def apply_vignetting_correction(
    raw: NDArray[np.float32],
    vignetting: "VignettingCalibration | None",
    mirror_hall_code: int = 0,
) -> NDArray[np.float32]:
    """Apply vignetting (lens shading) correction to Bayer data.

    Selects the nearest mirror-angle vignetting grid based on the capture's
    mirror position, upscales via bilinear interpolation, and multiplies by
    the correction gain to compensate for lens falloff. The grid stores
    correction gains: center=1.0, corners>1.0 (e.g. 3.7 means corner
    receives 3.7x less light and needs boosting).

    Does NOT clip to 1.0 — downstream adaptive desaturation handles
    highlight rolloff from boosted corners.

    Args:
        raw: Input Bayer data, float32 in [0, 1].
        vignetting: Vignetting calibration with per-mirror-angle grids.
        mirror_hall_code: Mirror hall sensor reading from capture metadata.

    Returns:
        Corrected Bayer data (may exceed 1.0 in corners).
    """
    if vignetting is None:
        return raw
    grid_obj = vignetting.get_grid(mirror_hall_code)
    if grid_obj is None or not grid_obj.data:
        return raw

    # Upscale 17x13 grid to full sensor resolution (bilinear, matching Lumen)
    grid = grid_obj.to_numpy()
    gain_map = cv2.resize(
        grid, (raw.shape[1], raw.shape[0]), interpolation=cv2.INTER_LINEAR
    )

    # Multiply by correction gain to compensate for lens falloff
    # (center gain=1.0 → unchanged, corner gain=3.7 → 3.7x brighter)
    return (raw * gain_map).astype(np.float32)
