"""LRI metadata extraction.

This module provides utilities for extracting metadata from LRI files,
including EXIF data, GPS coordinates, timestamps, and exposure settings.

The Light L16 stores metadata in protobuf format within specific blocks.
Until the full protobuf schema is reverse-engineered (see LRI-002* tasks),
this module provides basic metadata extraction from known patterns.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from l16processor.lri.parser import LRIReader, MessageType, parse_lri


@dataclass
class GPSData:
    """GPS location data from LRI file."""

    latitude: float
    longitude: float
    altitude: float | None = None
    timestamp: datetime | None = None
    accuracy: float | None = None

    def to_exif_format(self) -> dict[str, tuple[tuple[int, int], ...]]:
        """Convert to EXIF GPS IFD format.

        Returns:
            Dictionary with EXIF GPS tags in rational format.
        """
        lat_ref = "N" if self.latitude >= 0 else "S"
        lon_ref = "E" if self.longitude >= 0 else "W"

        lat = abs(self.latitude)
        lon = abs(self.longitude)

        lat_deg = int(lat)
        lat_min = int((lat - lat_deg) * 60)
        lat_sec = int(((lat - lat_deg) * 60 - lat_min) * 60 * 100)

        lon_deg = int(lon)
        lon_min = int((lon - lon_deg) * 60)
        lon_sec = int(((lon - lon_deg) * 60 - lon_min) * 60 * 100)

        result = {
            "GPSLatitudeRef": lat_ref,
            "GPSLongitudeRef": lon_ref,
            "GPSLatitude": ((lat_deg, 1), (lat_min, 1), (lat_sec, 100)),
            "GPSLongitude": ((lon_deg, 1), (lon_min, 1), (lon_sec, 100)),
        }

        if self.altitude is not None:
            alt_ref = 0 if self.altitude >= 0 else 1
            result["GPSAltitudeRef"] = alt_ref
            result["GPSAltitude"] = (int(abs(self.altitude) * 100), 100)

        return result


@dataclass
class ExposureSettings:
    """Camera exposure settings."""

    exposure_time: float  # seconds
    iso: int
    aperture: float  # f-number
    focal_length: float  # mm

    @property
    def exposure_time_rational(self) -> tuple[int, int]:
        """Get exposure time as rational for EXIF."""
        if self.exposure_time >= 1:
            return (int(self.exposure_time), 1)
        else:
            denom = int(1 / self.exposure_time)
            return (1, denom)


@dataclass
class SensorMetadata:
    """Per-sensor metadata."""

    sensor_id: int
    focal_length_mm: float  # 2.8, 7.0, or 15.0
    sensor_width: int
    sensor_height: int
    exposure_time: float | None = None
    iso: int | None = None
    gain: float | None = None
    offset_x: int | None = None
    offset_y: int | None = None


@dataclass
class LRIMetadata:
    """Complete metadata extracted from an LRI file."""

    # File info
    filename: str
    file_size: int

    # Capture timestamp
    capture_time: datetime | None = None

    # Device info
    device_model: str = "Light L16"
    device_manufacturer: str = "Light"
    software_version: str | None = None

    # Exposure (from reference sensor)
    exposure: ExposureSettings | None = None

    # GPS
    gps: GPSData | None = None

    # Per-sensor metadata
    sensors: list[SensorMetadata] = field(default_factory=list)

    # Raw protobuf data for future parsing
    raw_light_header: bytes | None = None
    raw_view_preferences: bytes | None = None
    raw_gps_data: bytes | None = None

    def to_exif_dict(self) -> dict[str, object]:
        """Convert to EXIF dictionary format.

        Returns:
            Dictionary suitable for embedding in output images.
        """
        exif: dict[str, object] = {
            "Make": self.device_manufacturer,
            "Model": self.device_model,
        }

        if self.software_version:
            exif["Software"] = self.software_version

        if self.capture_time:
            exif["DateTime"] = self.capture_time.strftime("%Y:%m:%d %H:%M:%S")
            exif["DateTimeOriginal"] = exif["DateTime"]
            exif["DateTimeDigitized"] = exif["DateTime"]

        if self.exposure:
            exif["ExposureTime"] = self.exposure.exposure_time_rational
            exif["ISOSpeedRatings"] = self.exposure.iso
            exif["FNumber"] = (int(self.exposure.aperture * 10), 10)
            exif["FocalLength"] = (int(self.exposure.focal_length * 10), 10)
            # L16 uses a 1/2.3" equivalent sensor
            exif["FocalLengthIn35mmFilm"] = int(self.exposure.focal_length * 5.6)

        return exif


def extract_metadata(lri_path: str | Path) -> LRIMetadata:
    """Extract metadata from an LRI file.

    Args:
        lri_path: Path to the LRI file.

    Returns:
        LRIMetadata object with extracted information.

    Note:
        Full metadata extraction requires the protobuf schema (LRI-002* tasks).
        This implementation extracts what's possible without full schema.
    """
    path = Path(lri_path)
    lri_file = parse_lri(str(path))

    metadata = LRIMetadata(
        filename=path.name,
        file_size=path.stat().st_size,
    )

    with LRIReader(str(path)) as reader:
        # Extract raw protobuf data from known block types
        for block in lri_file.blocks:
            if block.message_length > 0:
                try:
                    msg_data = reader.read_bytes(
                        block.offset + block.message_offset,
                        block.message_length,
                    )

                    if block.message_type == MessageType.LIGHT_HEADER:
                        metadata.raw_light_header = msg_data
                        _parse_light_header(msg_data, metadata)

                    elif block.message_type == MessageType.VIEW_PREFERENCES:
                        metadata.raw_view_preferences = msg_data

                    elif block.message_type == MessageType.GPS_DATA:
                        metadata.raw_gps_data = msg_data
                        _parse_gps_data(msg_data, metadata)

                except Exception:
                    # Continue if we can't parse a block
                    continue

    return metadata


def _parse_light_header(data: bytes, metadata: LRIMetadata) -> None:
    """Parse LightHeader protobuf message (partial).

    This extracts what we can without the full schema.
    Known patterns are documented in docs/lri-format.md.
    """
    # The Light header contains embedded timestamps and device info
    # Full parsing requires the protobuf schema

    # Try to extract capture timestamp from common patterns
    # Timestamps are often stored as Unix epoch (int64) or string

    # Look for 8-byte timestamp pattern (Unix milliseconds)
    if len(data) >= 32:
        # Try offsets known to contain timestamps
        for offset in [8, 16, 24]:
            try:
                ts = struct.unpack("<Q", data[offset : offset + 8])[0]
                # Check if it looks like a reasonable timestamp (2015-2030)
                if 1420070400000 < ts < 1893456000000:  # 2015-2030 in ms
                    metadata.capture_time = datetime.fromtimestamp(ts / 1000)
                    break
            except (struct.error, ValueError, OSError):
                continue


def _parse_gps_data(data: bytes, metadata: LRIMetadata) -> None:
    """Parse GPS data from protobuf message (partial).

    GPS data typically includes lat/lon as double precision floats.
    """
    if len(data) < 16:
        return

    # GPS coordinates are typically stored as consecutive doubles
    # Try common offsets
    for offset in [0, 8, 16]:
        if offset + 16 > len(data):
            break

        try:
            lat = struct.unpack("<d", data[offset : offset + 8])[0]
            lon = struct.unpack("<d", data[offset + 8 : offset + 16])[0]

            # Validate coordinates are in reasonable range
            if -90 <= lat <= 90 and -180 <= lon <= 180:
                # Check they're not zero or suspiciously round
                if abs(lat) > 0.001 and abs(lon) > 0.001:
                    metadata.gps = GPSData(latitude=lat, longitude=lon)

                    # Try to extract altitude (often follows lat/lon)
                    if offset + 24 <= len(data):
                        try:
                            alt = struct.unpack("<d", data[offset + 16 : offset + 24])[
                                0
                            ]
                            # Reasonable altitude range
                            if -500 < alt < 10000:
                                metadata.gps.altitude = alt
                        except struct.error:
                            pass

                    break
        except struct.error:
            continue


def get_sensor_focal_lengths() -> dict[int, float]:
    """Get the focal length for each L16 sensor.

    The L16 has 16 sensors across 3 focal lengths:
    - Sensors 0-4: 2.8mm (wide, 28mm equivalent)
    - Sensors 5-9: 7.0mm (standard, 70mm equivalent)
    - Sensors 10-15: 15.0mm (telephoto, 150mm equivalent)

    Returns:
        Dictionary mapping sensor_id to focal_length_mm.
    """
    return {
        # Wide (28mm eq)
        0: 2.8,
        1: 2.8,
        2: 2.8,
        3: 2.8,
        4: 2.8,
        # Standard (70mm eq)
        5: 7.0,
        6: 7.0,
        7: 7.0,
        8: 7.0,
        9: 7.0,
        # Telephoto (150mm eq)
        10: 15.0,
        11: 15.0,
        12: 15.0,
        13: 15.0,
        14: 15.0,
        15: 15.0,
    }


def get_sensor_positions() -> dict[int, tuple[float, float]]:
    """Get the physical position of each sensor on the camera body.

    Returns:
        Dictionary mapping sensor_id to (x, y) position in mm from center.
    """
    # These are approximate positions based on the L16 layout
    # The actual values should be extracted from calibration data
    return {
        0: (-15.0, 20.0),
        1: (-5.0, 20.0),
        2: (5.0, 20.0),
        3: (15.0, 20.0),
        4: (-15.0, 10.0),
        5: (-5.0, 10.0),
        6: (5.0, 10.0),
        7: (15.0, 10.0),
        8: (-15.0, 0.0),
        9: (-5.0, 0.0),
        10: (5.0, 0.0),
        11: (15.0, 0.0),
        12: (-15.0, -10.0),
        13: (-5.0, -10.0),
        14: (5.0, -10.0),
        15: (15.0, -10.0),
    }
