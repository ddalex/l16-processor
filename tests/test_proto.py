"""Tests for LRI Protobuf parsing."""

from l16processor.core.types import BayerPattern
from l16processor.lri.proto import (
    BAYER_OVERRIDE_MAP,
    CameraModuleInfo,
    parse_light_header,
)


def _encode_varint(value: int) -> bytes:
    """Encode a non-negative integer as protobuf base-128 varint."""
    out = bytearray()
    while value >= 0x80:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


def test_parse_camera_module_bayer_override():
    """Test parsing CameraModule with bayer_red_override (field 13) via LightHeader."""
    # Point2I: field 1 x=1 (varint), field 2 y=0 (varint)
    point_data = bytes([(1 << 3) | 0, 1, (2 << 3) | 0, 0])

    # CameraModule: field 2 id=0, field 13 sensor_bayer_red_override
    mod_data = (
        bytes([(2 << 3) | 0, 0])
        + bytes([(13 << 3) | 2])
        + _encode_varint(len(point_data))
        + point_data
    )

    # LightHeader: field 12 modules (length-delimited)
    header_data = bytes([(12 << 3) | 2]) + _encode_varint(len(mod_data)) + mod_data

    header = parse_light_header(header_data)
    assert len(header.camera_modules) == 1
    module = header.camera_modules[0]
    assert module.bayer_red_override == (1, 0)
    assert BAYER_OVERRIDE_MAP[module.bayer_red_override] == BayerPattern.GRBG


def test_camera_module_info_default():
    """Test CameraModuleInfo default values."""
    module = CameraModuleInfo()
    assert module.bayer_red_override is None
    assert module.camera_id == 0
    assert module.is_enabled is True


def test_bayer_override_map():
    """Test BAYER_OVERRIDE_MAP contents."""
    assert BAYER_OVERRIDE_MAP[(0, 0)] == BayerPattern.RGGB
    assert BAYER_OVERRIDE_MAP[(1, 0)] == BayerPattern.GRBG
    assert BAYER_OVERRIDE_MAP[(0, 1)] == BayerPattern.GBRG
    assert BAYER_OVERRIDE_MAP[(1, 1)] == BayerPattern.BGGR
