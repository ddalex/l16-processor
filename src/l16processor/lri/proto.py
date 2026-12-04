"""LRI Protobuf message parsing.

This module provides utilities for parsing protobuf messages embedded in LRI files.
The schema is based on the reverse-engineered lri-proto definitions from:
https://github.com/gennyble/lri-rs/tree/main/lri-proto/proto

Key message types:
    - LightHeader: Main metadata container (field 12 = CameraModule array)
    - CameraModule: Per-sensor capture data (exposure, gain, surface offset)
    - Surface: Raw data location (offset, size, format)

Usage:
    from l16processor.lri.proto import parse_lri_metadata, CameraModuleInfo

    with open("image.lri", "rb") as f:
        data = f.read()

    header = parse_lri_metadata(data)
    for module in header.camera_modules:
        print(f"Sensor at offset {module.data_offset}, exposure {module.sensor_exposure_ns}ns")

Proto stubs in _proto_gen/ are generated from lri-rs/lri-proto/proto/*.proto.
To regenerate after changing .proto files: bash scripts/gen_proto.sh
"""

from __future__ import annotations

import struct
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from l16processor.core.logging import get_logger
from l16processor.core.types import BayerPattern

if TYPE_CHECKING:
    pass

# Add generated proto stubs directory to path so _pb2 cross-imports resolve.
# This is needed because generated files import each other as bare module names
# (e.g. `import camera_module_pb2`), not as package-qualified names.
_PROTO_GEN_DIR = str(Path(__file__).parent / "_proto_gen")
if _PROTO_GEN_DIR not in sys.path:
    sys.path.insert(0, _PROTO_GEN_DIR)

import lightheader_pb2 as _lh  # type: ignore[import-untyped]  # noqa: E402

logger = get_logger(__name__)


# Map of (point.x, point.y) from bayer_red_override to BayerPattern
BAYER_OVERRIDE_MAP = {
    (0, 0): BayerPattern.RGGB,
    (1, 0): BayerPattern.GRBG,
    (0, 1): BayerPattern.GBRG,
    (1, 1): BayerPattern.BGGR,
}


@dataclass
class Matrix3x3F:
    """3x3 float matrix."""

    data: list[float] = field(default_factory=list)

    def to_numpy(self) -> np.ndarray:
        """Convert to numpy 3x3 array."""
        if not self.data:
            return np.eye(3, dtype=np.float32)
        return np.array(self.data, dtype=np.float32).reshape(3, 3)


@dataclass
class ColorCalibrationData:
    """Color calibration data for an illuminant."""

    illuminant: int = 0
    forward_matrix: Matrix3x3F = field(default_factory=Matrix3x3F)
    color_matrix: Matrix3x3F = field(default_factory=Matrix3x3F)
    rg_ratio: float = 1.0
    bg_ratio: float = 1.0


@dataclass
class DistortionPolynomial:
    """Distortion polynomial model."""

    center_x: float = 0.0
    center_y: float = 0.0
    norm_x: float = 1.0
    norm_y: float = 1.0
    coeffs: list[float] = field(default_factory=list)


@dataclass
class DistortionCRA:
    """Chief Ray Angle (CRA) distortion model."""
    
    center_x: float = 0.0
    center_y: float = 0.0
    sensor_distance: float = 0.0
    exit_pupil_distance: float = 0.0
    pixel_size: float = 0.0
    # List of (x, y) where x is physical radius (mm) and y is pixel displacement
    cra_table: list[tuple[float, float]] = field(default_factory=list)
    coeffs: list[tuple[float, float]] = field(default_factory=list)


@dataclass
class MirrorActuatorMappingInfo:
    transformation_type: int = 1  # 1 = TAN_HALF_THETA
    actuator_length_offset: float = 0.0
    actuator_length_scale: float = 1.0
    mirror_angle_offset: float = 0.0
    mirror_angle_scale: float = 1.0
    coeffs: list[float] = field(default_factory=list)

@dataclass
class MirrorSystemInfo:
    real_camera_location: tuple[float, float, float] = (0.0, 0.0, 0.0)
    real_camera_orientation: Matrix3x3F = field(default_factory=Matrix3x3F)
    rotation_axis: tuple[float, float, float] = (0.0, 0.0, 0.0)
    point_on_rotation_axis: tuple[float, float, float] = (0.0, 0.0, 0.0)
    mirror_normal_at_zero_degrees: tuple[float, float, float] = (0.0, 0.0, 0.0)
    flip_img_around_x: bool = False

@dataclass
class GeometricCalibrationEntry:
    """Geometric calibration at a specific focus distance."""

    focus_distance: float = 0.0
    focus_hall_code: float | None = None
    fx: float = 0.0
    fy: float = 0.0
    cx: float = 0.0
    cy: float = 0.0
    rotation: Matrix3x3F = field(default_factory=Matrix3x3F)
    translation: tuple[float, float, float] = (0.0, 0.0, 0.0)
    distortion_poly: DistortionPolynomial | None = None
    distortion_cra: DistortionCRA | None = None
    mirror_system: MirrorSystemInfo | None = None
    mirror_actuator: MirrorActuatorMappingInfo | None = None

    # Properties that fallback to poly if cra isn't there, just to keep backwards compatibility if needed
    @property
    def distortion(self) -> DistortionPolynomial | DistortionCRA | None:
        # Default to CRA, fallback to Polynomial
        return self.distortion_cra if self.distortion_cra else self.distortion_poly

    @property
    def intrinsic_matrix(self) -> np.ndarray:
        """Return 3x3 camera matrix K."""
        return np.array(
            [[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]], dtype=np.float32
        )


@dataclass
class VignettingGrid:
    """Single vignetting correction grid (gain values, center=1.0, corners>1.0)."""

    width: int = 0
    height: int = 0
    data: list[float] = field(default_factory=list)

    def to_numpy(self) -> np.ndarray:
        """Convert to numpy 2D array."""
        return np.array(self.data, dtype=np.float32).reshape(self.height, self.width)


@dataclass
class VignettingCalibration:
    """Full vignetting calibration for a camera module.

    Contains per-mirror-angle vignetting grids and inter-camera brightness
    normalization factor. Mirror cameras have multiple grids calibrated at
    different mirror positions; the correct grid is selected by hall code
    at correction time.
    """

    models: list[tuple[int, VignettingGrid]] = field(default_factory=list)
    """(hall_code, grid) pairs — one per mirror position."""

    relative_brightness: float = 1.0
    """Inter-camera brightness ratio (1.0 = reference level)."""

    def get_grid(self, mirror_hall_code: int = 0) -> VignettingGrid | None:
        """Get the nearest vignetting grid for a given mirror position."""
        if not self.models:
            return None
        if len(self.models) == 1:
            return self.models[0][1]
        # Select nearest by hall code distance
        return min(self.models, key=lambda m: abs(m[0] - mirror_hall_code))[1]


@dataclass
class FactoryModuleCalibrationData:
    """Factory calibration data for a camera module."""

    camera_id: int = 0
    color_calibrations: list[ColorCalibrationData] = field(default_factory=list)
    geometry: list[GeometricCalibrationEntry] = field(default_factory=list)
    vignetting: VignettingCalibration | None = None


@dataclass
class Point2I:
    """2D integer point."""

    x: int = 0
    y: int = 0


@dataclass
class Point2F:
    """2D float point."""

    x: float = 0.0
    y: float = 0.0


@dataclass
class SurfaceInfo:
    """Surface (raw data location) information.

    Based on lri-proto/proto/camera_module.proto::Surface.

    Fields:
        start: Top-left corner of the sensor area
        size: Width and height of the sensor image
        format: Raw format type (7 = RAW_PACKED_10BPP)
        row_stride: Bytes per row
        data_offset: Byte offset to raw data in the LRI file
    """

    start: Point2I = field(default_factory=Point2I)
    size: Point2I = field(default_factory=Point2I)
    format: int = 0  # 7 = RAW_PACKED_10BPP
    row_stride: int = 0
    data_offset: int = 0

    @property
    def width(self) -> int:
        """Image width in pixels."""
        return self.size.x

    @property
    def height(self) -> int:
        """Image height in pixels."""
        return self.size.y

    @property
    def is_packed_10bpp(self) -> bool:
        """Check if format is RAW_PACKED_10BPP."""
        return self.format == 7


@dataclass
class CameraModuleInfo:
    """Camera module (sensor) information.

    Based on lri-proto/proto/camera_module.proto::CameraModule.

    Fields (from proto):
        field 2: CameraID id
        field 3: bool is_enabled
        field 5: int32 lens_position
        field 7: float sensor_analog_gain
        field 8: uint64 sensor_exposure (nanoseconds)
        field 9: Surface sensor_data_surface
        field 10: sint32 sensor_temperature
        field 13: Point2I bayer_red_override
        field 14: float sensor_digital_gain
    """

    camera_id: int = 0
    is_enabled: bool = True
    lens_position: int = 0
    mirror_position: int = 0
    sensor_analog_gain: float = 1.0
    sensor_exposure_ns: int = 0
    sensor_digital_gain: float = 1.0
    sensor_temperature: int = 0
    bayer_red_override: tuple[int, int] | None = None
    is_horizontal_flip: bool = False
    is_vertical_flip: bool = False
    surface: SurfaceInfo = field(default_factory=SurfaceInfo)

    @property
    def exposure_us(self) -> float:
        """Exposure time in microseconds."""
        return self.sensor_exposure_ns / 1000.0

    @property
    def exposure_ms(self) -> float:
        """Exposure time in milliseconds."""
        return self.sensor_exposure_ns / 1_000_000.0

    @property
    def data_offset(self) -> int:
        """Byte offset to raw data."""
        return self.surface.data_offset

    @property
    def total_gain(self) -> float:
        """Combined analog and digital gain."""
        return self.sensor_analog_gain * self.sensor_digital_gain


@dataclass
class TimeStampInfo:
    """Timestamp information.

    Based on lri-proto/proto/time_stamp.proto::TimeStamp.
    """

    year: int = 0
    month: int = 0
    day: int = 0
    hour: int = 0
    minute: int = 0
    second: int = 0

    def to_datetime(self) -> datetime | None:
        """Convert to Python datetime."""
        try:
            return datetime(
                self.year, self.month, self.day, self.hour, self.minute, self.second
            )
        except ValueError:
            return None


@dataclass
class CameraHwInfo:
    """Hardware info for a camera module.

    Based on hw_info.proto::CameraModuleHwInfo.
    SensorType: 3 = SENSOR_AR1335_MONO, 5 = SENSOR_IMX386_MONO.
    """

    camera_id: int = 0
    sensor_type: int = 0

    @property
    def is_monochrome(self) -> bool:
        """Check if this is a monochrome sensor."""
        return self.sensor_type in (3, 5)  # AR1335_MONO, IMX386_MONO


@dataclass
class LightHeaderInfo:
    """LightHeader metadata container.

    Based on lri-proto/proto/lightheader.proto::LightHeader.

    Key fields:
        field 1/2: image_unique_id (low/high)
        field 3: TimeStamp image_time_stamp
        field 4: int32 image_focal_length
        field 12: repeated CameraModule modules
        field 13: repeated FactoryModuleCalibration module_calibrations
    """

    image_unique_id: int = 0
    timestamp: TimeStampInfo | None = None
    focal_length: int = 0
    camera_modules: list[CameraModuleInfo] = field(default_factory=list)
    module_calibrations: list[FactoryModuleCalibrationData] = field(
        default_factory=list
    )
    hw_info_modules: list[CameraHwInfo] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Adapter functions: generated proto message → our dataclasses
# ---------------------------------------------------------------------------


def _matrix_to_info(pb_mat: object) -> Matrix3x3F:
    """Convert Matrix3x3F proto message to dataclass.

    Proto uses individual named fields x00..x22 (NOT a packed data array).
    """
    return Matrix3x3F(data=[
        pb_mat.x00, pb_mat.x01, pb_mat.x02,  # type: ignore[attr-defined]
        pb_mat.x10, pb_mat.x11, pb_mat.x12,  # type: ignore[attr-defined]
        pb_mat.x20, pb_mat.x21, pb_mat.x22,  # type: ignore[attr-defined]
    ])


def _surface_to_info(pb_surface: object) -> SurfaceInfo:
    """Convert CameraModule.Surface proto message to SurfaceInfo dataclass."""
    return SurfaceInfo(
        start=Point2I(x=pb_surface.start.x, y=pb_surface.start.y),  # type: ignore[attr-defined]
        size=Point2I(x=pb_surface.size.x, y=pb_surface.size.y),  # type: ignore[attr-defined]
        format=pb_surface.format,  # type: ignore[attr-defined]
        row_stride=pb_surface.row_stride,  # type: ignore[attr-defined]
        data_offset=pb_surface.data_offset,  # type: ignore[attr-defined]
    )


def _module_to_info(pb_mod: object) -> CameraModuleInfo:
    """Convert CameraModule proto message to CameraModuleInfo dataclass."""
    result = CameraModuleInfo(
        camera_id=pb_mod.id,  # type: ignore[attr-defined]  # CameraID enum value (int 0-15)
        is_enabled=pb_mod.is_enabled,  # type: ignore[attr-defined]
        lens_position=pb_mod.lens_position,  # type: ignore[attr-defined]
        mirror_position=getattr(pb_mod, "mirror_position", 0),
        sensor_analog_gain=pb_mod.sensor_analog_gain,  # type: ignore[attr-defined]
        sensor_exposure_ns=pb_mod.sensor_exposure,  # type: ignore[attr-defined]
        sensor_digital_gain=(  # type: ignore[attr-defined]
            pb_mod.sensor_digital_gain  # type: ignore[attr-defined]
            if pb_mod.HasField("sensor_digital_gain")  # type: ignore[attr-defined]
            else 1.0
        ),
        sensor_temperature=pb_mod.sensor_temparature,  # type: ignore[attr-defined]  # proto typo: missing 'e'
        is_horizontal_flip=pb_mod.sensor_is_horizontal_flip,  # type: ignore[attr-defined]
        is_vertical_flip=pb_mod.sensor_is_vertical_flip,  # type: ignore[attr-defined]
        surface=_surface_to_info(pb_mod.sensor_data_surface),  # type: ignore[attr-defined]
    )
    if pb_mod.HasField("sensor_bayer_red_override"):  # type: ignore[attr-defined]
        ov = pb_mod.sensor_bayer_red_override  # type: ignore[attr-defined]
        result.bayer_red_override = (ov.x, ov.y)
    return result


def _color_cal_to_data(pb_cc: object) -> ColorCalibrationData:
    """Convert ColorCalibration proto message to ColorCalibrationData dataclass.

    IlluminantType enum: A=0, D50=1, D65=2, D75=3, F2=4, F7=5, F11=6, TL84=7.
    The field is named 'type' in the proto, mapped to 'illuminant' in our dataclass.
    """
    return ColorCalibrationData(
        illuminant=pb_cc.type,  # type: ignore[attr-defined]
        forward_matrix=_matrix_to_info(pb_cc.forward_matrix),  # type: ignore[attr-defined]
        color_matrix=_matrix_to_info(pb_cc.color_matrix),  # type: ignore[attr-defined]
        rg_ratio=pb_cc.rg_ratio,  # type: ignore[attr-defined]
        bg_ratio=pb_cc.bg_ratio,  # type: ignore[attr-defined]
    )


def _geo_cal_to_entries(pb_geo: object) -> list[GeometricCalibrationEntry]:
    """Convert GeometricCalibration proto message to list of GeometricCalibrationEntry."""
    entries = []
    distortion_poly = None
    distortion_cra = None

    if pb_geo.HasField("distortion"):  # type: ignore[attr-defined]
        pb_dist = pb_geo.distortion  # type: ignore[attr-defined]
        if pb_dist.HasField("polynomial"):
            poly = pb_dist.polynomial
            distortion_poly = DistortionPolynomial(
                center_x=poly.distortion_center.x,
                center_y=poly.distortion_center.y,
                norm_x=poly.normalization.x,
                norm_y=poly.normalization.y,
                coeffs=list(poly.coeffs),
            )
        if pb_dist.HasField("cra"):
            cra = pb_dist.cra
            distortion_cra = DistortionCRA(
                center_x=cra.distortion_center.x,
                center_y=cra.distortion_center.y,
                sensor_distance=cra.sensor_distance,
                exit_pupil_distance=cra.exit_pupil_distance,
                pixel_size=cra.pixel_size,
                cra_table=[(pt.x, pt.y) for pt in cra.cra],
                coeffs=[(pt.x, pt.y) for pt in cra.coeffs],
            )

    # Field name is 'per_focus_calibration' (not 'focus_bundle')
    for bundle in pb_geo.per_focus_calibration:  # type: ignore[attr-defined]
        fx = fy = cx = cy = 0.0
        rot = Matrix3x3F()
        trans: tuple[float, float, float] = (0.0, 0.0, 0.0)
        ms = None
        ma = None

        if bundle.HasField("intrinsics"):
            k = bundle.intrinsics.k_mat
            rot_data = [k.x00, k.x01, k.x02, k.x10, k.x11, k.x12, k.x20, k.x21, k.x22]
            # Camera matrix K = [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]
            fx = rot_data[0]
            cx = rot_data[2]
            fy = rot_data[4]
            cy = rot_data[5]

        if bundle.HasField("extrinsics"):
            if bundle.extrinsics.HasField("canonical"):
                canon = bundle.extrinsics.canonical
                rot = _matrix_to_info(canon.rotation)
                t = canon.translation
                trans = (t.x, t.y, t.z)
            if bundle.extrinsics.HasField("moveable_mirror"):
                mm = bundle.extrinsics.moveable_mirror
                if mm.HasField("mirror_system"):
                    ms_pb = mm.mirror_system
                    ms = MirrorSystemInfo(
                        real_camera_location=(ms_pb.real_camera_location.x, ms_pb.real_camera_location.y, ms_pb.real_camera_location.z),
                        real_camera_orientation=_matrix_to_info(ms_pb.real_camera_orientation),
                        rotation_axis=(ms_pb.rotation_axis.x, ms_pb.rotation_axis.y, ms_pb.rotation_axis.z),
                        point_on_rotation_axis=(ms_pb.point_on_rotation_axis.x, ms_pb.point_on_rotation_axis.y, ms_pb.point_on_rotation_axis.z),
                        mirror_normal_at_zero_degrees=(ms_pb.mirror_normal_at_zero_degrees.x, ms_pb.mirror_normal_at_zero_degrees.y, ms_pb.mirror_normal_at_zero_degrees.z),
                        flip_img_around_x=ms_pb.flip_img_around_x,
                    )
                if mm.HasField("mirror_actuator_mapping"):
                    ma_pb = mm.mirror_actuator_mapping
                    ma = MirrorActuatorMappingInfo(
                        transformation_type=ma_pb.transformation_type,
                        actuator_length_offset=ma_pb.actuator_length_offset,
                        actuator_length_scale=ma_pb.actuator_length_scale,
                        mirror_angle_offset=ma_pb.mirror_angle_offset,
                        mirror_angle_scale=ma_pb.mirror_angle_scale,
                        coeffs=list(ma_pb.quadratic_model.model_coeffs) if ma_pb.HasField("quadratic_model") else []
                    )

        hall_code = None
        if bundle.HasField("focus_hall_code"):
            hall_code = bundle.focus_hall_code

        entries.append(GeometricCalibrationEntry(
            focus_distance=bundle.focus_distance,
            focus_hall_code=getattr(bundle, "focus_hall_code", None),
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            rotation=rot,
            translation=trans,
            distortion_poly=distortion_poly,
            distortion_cra=distortion_cra,
            mirror_system=ms,
            mirror_actuator=ma,
        ))

    return entries
def _vignetting_to_calibration(pb_vig: object) -> VignettingCalibration | None:
    """Convert VignettingCharacterization proto to VignettingCalibration.

    Extracts all MirrorVignettingModel entries (per-mirror-angle grids)
    and the relative_brightness inter-camera normalization factor.
    """
    models: list[tuple[int, VignettingGrid]] = []
    for mirror in pb_vig.vignetting:  # type: ignore[attr-defined]
        vm = mirror.vignetting
        grid = VignettingGrid(width=vm.width, height=vm.height, data=list(vm.data))
        models.append((mirror.hall_code, grid))
    if not models:
        return None
    rel_bright = pb_vig.relative_brightness if pb_vig.HasField("relative_brightness") else 1.0  # type: ignore[attr-defined]
    return VignettingCalibration(models=models, relative_brightness=float(rel_bright))


def _factory_cal_to_data(pb_cal: object) -> FactoryModuleCalibrationData:
    """Convert FactoryModuleCalibration proto message to FactoryModuleCalibrationData."""
    result = FactoryModuleCalibrationData(
        camera_id=pb_cal.camera_id,  # type: ignore[attr-defined]  # CameraID enum value (int 0-15)
    )
    for cc in pb_cal.color:  # type: ignore[attr-defined]
        result.color_calibrations.append(_color_cal_to_data(cc))
    if pb_cal.HasField("geometry"):  # type: ignore[attr-defined]
        result.geometry = _geo_cal_to_entries(pb_cal.geometry)  # type: ignore[attr-defined]
    if pb_cal.HasField("vignetting"):  # type: ignore[attr-defined]
        result.vignetting = _vignetting_to_calibration(pb_cal.vignetting)  # type: ignore[attr-defined]
    return result


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def parse_light_header(msg_data: bytes) -> LightHeaderInfo:
    """Parse LightHeader protobuf message.

    Args:
        msg_data: Raw protobuf bytes of the LightHeader message

    Returns:
        Parsed LightHeaderInfo with camera modules and calibration data
    """
    pb = _lh.LightHeader()
    try:
        pb.ParseFromString(msg_data)
    except Exception as e:
        logger.warning("Failed to parse LightHeader", error=str(e))
        return LightHeaderInfo()

    result = LightHeaderInfo()
    result.image_unique_id = pb.image_unique_id_low | (pb.image_unique_id_high << 64)
    result.focal_length = pb.image_focal_length

    if pb.HasField("image_time_stamp"):
        ts = pb.image_time_stamp
        result.timestamp = TimeStampInfo(
            year=ts.year,
            month=ts.month,
            day=ts.day,
            hour=ts.hour,
            minute=ts.minute,
            second=ts.second,
        )

    for mod in pb.modules:
        try:
            result.camera_modules.append(_module_to_info(mod))
        except Exception as e:
            logger.debug("Failed to parse camera module", error=str(e))

    for cal in pb.module_calibration:
        try:
            result.module_calibrations.append(_factory_cal_to_data(cal))
        except Exception as e:
            logger.debug("Failed to parse factory calibration", error=str(e))

    # Parse hw_info (field 18) for sensor type (monochrome detection)
    if pb.HasField("hw_info"):
        for cam in pb.hw_info.camera:
            try:
                result.hw_info_modules.append(CameraHwInfo(
                    camera_id=cam.id,
                    sensor_type=cam.sensor,
                ))
            except Exception as e:
                logger.debug("Failed to parse hw_info camera entry", error=str(e))

    logger.debug(
        "Parsed LightHeader",
        num_modules=len(result.camera_modules),
        focal_length=result.focal_length,
    )
    return result


def parse_lri_metadata(lri_data: bytes) -> LightHeaderInfo | None:
    """Parse LRI file and extract LightHeader metadata.

    Args:
        lri_data: Complete LRI file data

    Returns:
        LightHeaderInfo or None if parsing fails
    """
    if len(lri_data) < 32:
        logger.warning("LRI data too short for header")
        return None

    # Check magic
    if lri_data[:4] != b"LELR":
        logger.warning("Invalid LRI magic")
        return None

    # Parse block header
    try:
        msg_offset = struct.unpack("<Q", lri_data[12:20])[0]
        msg_len = struct.unpack("<I", lri_data[20:24])[0]

        if msg_offset + msg_len > len(lri_data):
            logger.warning(
                "Message extends beyond file",
                msg_offset=msg_offset,
                msg_len=msg_len,
                file_len=len(lri_data),
            )
            return None

        msg_data = lri_data[msg_offset : msg_offset + msg_len]
        return parse_light_header(msg_data)

    except Exception as e:
        logger.warning("Failed to parse LRI metadata", error=str(e))
        return None


def find_all_views(lri_data: bytes) -> list[tuple[int, LightHeaderInfo]]:
    """Find all LRI views (LELR markers) in the file and parse their metadata.

    An LRI file can contain multiple views, each starting with a LELR marker.
    Each view has its own set of sensor data with offsets relative to the view.

    Args:
        lri_data: Complete LRI file data

    Returns:
        List of (view_offset, LightHeaderInfo) tuples
    """
    views = []
    pos = 0

    while pos < len(lri_data) - 32:
        # Find next LELR marker
        marker_pos = lri_data.find(b"LELR", pos)
        if marker_pos == -1:
            break

        # Parse the view header
        if marker_pos + 32 > len(lri_data):
            break

        header = lri_data[marker_pos : marker_pos + 32]
        try:
            msg_rel_offset = struct.unpack("<Q", header[12:20])[0]
            msg_len = struct.unpack("<I", header[20:24])[0]

            # Sanity checks - process all views with valid offsets
            if msg_len > 0:
                msg_abs_offset = marker_pos + msg_rel_offset
                if msg_abs_offset + msg_len <= len(lri_data):
                    msg_data = lri_data[msg_abs_offset : msg_abs_offset + msg_len]

                    # Try to parse the metadata
                    metadata = parse_light_header(msg_data)
                    if metadata and len(metadata.camera_modules) > 0:
                        views.append((marker_pos, metadata))
                        logger.debug(
                            f"Found view at offset {marker_pos:,} with "
                            f"{len(metadata.camera_modules)} camera modules"
                        )

        except Exception as e:
            logger.debug(f"Failed to parse view at {marker_pos}: {e}")

        # Move to next position
        pos = marker_pos + 1

    logger.info(f"Found {len(views)} views in LRI file")
    return views
