"""Raw sensor data extraction from LRI files.

This module provides utilities for extracting raw sensor image data from
LRI files. Full sensor metadata extraction requires protobuf parsing,
which is handled separately.

Note:
    The location of individual sensor images within LRI blocks is specified
    in the protobuf message (specifically in CameraModule.sensor_data_surface).
    This module provides lower-level utilities for working with raw data once
    the offsets are known.

Raw Formats:
    - RAW_PACKED_10BPP: 10-bit packed Bayer data (5 bytes = 4 pixels)
    - RAW_BAYER_JPEG: JPEG-compressed Bayer data (one JPEG per Bayer channel)
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from l16processor.core.logging import get_logger
from l16processor.core.types import BayerPattern, SensorData
from l16processor.lri.parser import (
    LRIReader,
    MessageType,
)

logger = get_logger(__name__)

# JPEG markers
JPEG_SOI = b"\xff\xd8"  # Start of Image
JPEG_EOI = b"\xff\xd9"  # End of Image
JPEG_SOS = b"\xff\xda"  # Start of Scan


@dataclass
class RawImageLocation:
    """Location of a raw image within an LRI block.

    Attributes:
        block_index: Index of the block containing the image
        data_offset: Offset from the start of the block's data area
        data_length: Length of the raw data in bytes
        width: Image width in pixels
        height: Image height in pixels
        row_stride: Bytes per row (0 for Bayer JPEG)
        is_bayer_jpeg: True if RAW_BAYER_JPEG format
        sensor_id: Camera sensor ID (if known)
    """

    block_index: int
    data_offset: int
    data_length: int
    width: int
    height: int
    row_stride: int
    is_bayer_jpeg: bool = False
    sensor_id: int | None = None


def unpack_10bit(data: bytes, width: int, height: int) -> np.ndarray:
    """Unpack 10-bit packed Bayer data into a 16-bit array (L16 format).

    The L16 uses a reverse-byte-order 10-bit packing scheme. The data must be
    reversed before unpacking, then each 5 bytes contains 4 pixels packed
    in big-endian order.

    This is a reference implementation; use unpack_10bit_fast() for better
    performance.

    Args:
        data: Raw packed 10-bit data
        width: Image width in pixels (must be multiple of 4)
        height: Image height in pixels

    Returns:
        2D numpy array of shape (height, width) with dtype uint16

    Raises:
        ValueError: If dimensions are invalid
    """
    if width % 4 != 0:
        raise ValueError(f"Width must be multiple of 4, got {width}")

    count = width * height
    required = (count * 5) // 4  # 5 bytes per 4 pixels

    if len(data) < required:
        raise ValueError(
            f"Data too short: got {len(data)} bytes, "
            f"need {required} for {width}x{height}"
        )

    # CRITICAL: Reverse the byte array before unpacking (lri-rs algorithm)
    packd = np.frombuffer(data[:required], dtype=np.uint8)[::-1].copy()

    # Pre-allocate output array
    output = np.zeros((height, width), dtype=np.uint16)

    # Process in groups of 5 bytes = 4 pixels
    for i in range(count // 4):
        byte_offset = i * 5
        b0, b1, b2, b3, b4 = packd[byte_offset : byte_offset + 5]

        # Combine into 40-bit value (big-endian)
        long_val = (int(b0) << 32) | (int(b1) << 24) | (int(b2) << 16) | (int(b3) << 8) | int(b4)

        # Extract 4 10-bit pixels
        p4 = long_val & 0x3FF
        p3 = (long_val >> 10) & 0x3FF
        p2 = (long_val >> 20) & 0x3FF
        p1 = (long_val >> 30) & 0x3FF

        # Store 4 pixels (in order: p1, p2, p3, p4)
        row, col = divmod(i * 4, width)
        output[row, col] = p1
        output[row, col + 1] = p2
        output[row, col + 2] = p3
        output[row, col + 3] = p4

    return output


def unpack_10bit_fast(data: bytes, width: int, height: int) -> np.ndarray:
    """Fast vectorized unpacking of 10-bit packed Bayer data (L16 format).

    The L16 uses a reverse-byte-order 10-bit packing scheme. The data must be
    reversed before unpacking, then each 5 bytes contains 4 pixels packed
    in big-endian order (MSB first).

    This algorithm matches the lri-rs reference implementation which:
    1. Reverses the packed byte array
    2. Unpacks 5-byte chunks into 4 pixels using big-endian bit extraction

    Args:
        data: Raw packed 10-bit data
        width: Image width in pixels (must be multiple of 4)
        height: Image height in pixels

    Returns:
        2D numpy array of shape (height, width) with dtype uint16
    """
    if width % 4 != 0:
        raise ValueError(f"Width must be multiple of 4, got {width}")

    count = width * height
    required = (count * 5) // 4  # 5 bytes per 4 pixels

    if len(data) < required:
        raise ValueError(
            f"Data too short: got {len(data)} bytes, "
            f"need {required} for {width}x{height}"
        )

    # CRITICAL: Reverse the byte array before unpacking (lri-rs algorithm)
    # This is required because the L16 stores data in reverse byte order
    packd = np.frombuffer(data[:required], dtype=np.uint8)[::-1].copy()

    # Reshape to (N, 5) chunks
    n_chunks = len(packd) // 5
    chunks = packd[: n_chunks * 5].reshape(-1, 5)

    # Extract individual bytes as uint64 for bit manipulation
    # This matches lri-rs: combine 5 bytes into a 40-bit value (big-endian)
    b0 = chunks[:, 0].astype(np.uint64)
    b1 = chunks[:, 1].astype(np.uint64)
    b2 = chunks[:, 2].astype(np.uint64)
    b3 = chunks[:, 3].astype(np.uint64)
    b4 = chunks[:, 4].astype(np.uint64)

    # Combine into 40-bit value (big-endian)
    long_val = (b0 << 32) | (b1 << 24) | (b2 << 16) | (b3 << 8) | b4

    # Extract 4 10-bit pixels from the 40-bit value
    # After byte reversal, pixels are in reverse order: b4, b3, b2, b1
    p4 = (long_val & 0x3FF).astype(np.uint16)
    p3 = ((long_val >> 10) & 0x3FF).astype(np.uint16)
    p2 = ((long_val >> 20) & 0x3FF).astype(np.uint16)
    p1 = ((long_val >> 30) & 0x3FF).astype(np.uint16)

    # Interleave - note the order matches lri-rs: b1, b2, b3, b4
    output = np.empty(n_chunks * 4, dtype=np.uint16)
    output[0::4] = p1
    output[1::4] = p2
    output[2::4] = p3
    output[3::4] = p4

    return output[:count].reshape(height, width)


def find_jpeg_markers(
    data: bytes,
    max_count: int = 100,
) -> Iterator[tuple[int, int]]:
    """Find JPEG image boundaries in raw data.

    Scans for JPEG SOI (0xFFD8) and EOI (0xFFD9) markers to locate
    embedded JPEG images. This is useful for RAW_BAYER_JPEG format
    where Bayer channels are stored as separate JPEGs.

    Args:
        data: Raw data to search
        max_count: Maximum number of JPEGs to find

    Yields:
        Tuples of (start_offset, end_offset) for each JPEG found
    """
    count = 0
    pos = 0

    while count < max_count:
        # Find SOI marker
        soi_pos = data.find(JPEG_SOI, pos)
        if soi_pos == -1:
            break

        # Find EOI marker after SOI
        eoi_pos = data.find(JPEG_EOI, soi_pos + 2)
        if eoi_pos == -1:
            break

        # EOI is 2 bytes, so end is eoi_pos + 2
        yield (soi_pos, eoi_pos + 2)

        pos = eoi_pos + 2
        count += 1


def extract_block_data_area(
    reader: LRIReader,
    block_index: int,
) -> bytes:
    """Extract the entire data area from a block.

    The data area is the region between the block header (32 bytes)
    and the protobuf message. For LightHeader blocks, this contains
    the raw sensor images.

    Args:
        reader: Open LRIReader instance
        block_index: Index of the block to extract

    Returns:
        Raw bytes of the data area
    """
    return reader.read_block_data(block_index)


def count_jpegs_in_block(reader: LRIReader, block_index: int) -> int:
    """Count the number of JPEG images in a block's data area.

    Args:
        reader: Open LRIReader instance
        block_index: Index of the block to scan

    Returns:
        Number of JPEG images found
    """
    data = reader.read_block_data(block_index)
    return sum(1 for _ in find_jpeg_markers(data))


def analyze_lri_data(path: Path | str) -> dict:
    """Analyze an LRI file and return a summary of its data content.

    This function scans the LRI file and provides statistics about
    its contents, including block sizes and potential JPEG images.

    Args:
        path: Path to the LRI file

    Returns:
        Dictionary with analysis results
    """
    from l16processor.lri.parser import parse_lri

    lri = parse_lri(path)

    result = {
        "path": str(path),
        "file_size": lri.file_size,
        "block_count": lri.block_count,
        "blocks": [],
    }

    with LRIReader(path) as reader:
        for i, block in enumerate(lri.blocks):
            block_info = {
                "index": i,
                "type": block.message_type.name if isinstance(
                    block.message_type, MessageType
                ) else f"Unknown({block.message_type})",
                "block_length": block.block_length,
                "data_length": block.data_length,
                "message_length": block.message_length,
            }

            # For large LightHeader blocks, count JPEGs
            if (
                block.message_type == MessageType.LIGHT_HEADER
                and block.data_length > 1000
            ):
                data = reader.read_block_data(i)

                # Check for JPEG markers
                jpeg_count = sum(1 for _ in find_jpeg_markers(data))
                block_info["jpeg_count"] = jpeg_count

                # Check first bytes
                if data[:2] == JPEG_SOI:
                    block_info["starts_with_jpeg"] = True
                else:
                    block_info["starts_with_jpeg"] = False
                    block_info["first_bytes"] = data[:8].hex()

            result["blocks"].append(block_info)

    return result


# L16 sensor specifications
L16_SENSOR_WIDTH = 4160
L16_SENSOR_HEIGHT = 3120
L16_BITS_PER_PIXEL = 10
L16_BLACK_LEVEL = 42  # Confirmed from lri-rs reference implementation
L16_WHITE_LEVEL = 1023

# Default Bayer pattern for colour_demosaicing library
# Note: The L16 uses per-sensor SBRO (Sensor Bayer Red Offset) values stored
# in the LRI protobuf metadata. The actual pattern varies by sensor:
#   SBRO (0,0) = BGGR, (1,0) = GRBG, (0,1) = GBRG, (1,1) = RGGB
# Due to convention differences between libraries, colour_demosaicing needs
# GBRG when lri-rs reports GRBG (R/B channels are swapped between libraries).
L16_BAYER_PATTERN = BayerPattern.GBRG


def create_sensor_data_from_raw(
    raw_data: np.ndarray,
    sensor_id: int,
    bayer_pattern: BayerPattern = L16_BAYER_PATTERN,
) -> SensorData:
    """Create a SensorData object from unpacked raw data.

    Args:
        raw_data: 2D uint16 array of raw Bayer data
        sensor_id: Camera sensor ID (0-15)
        bayer_pattern: Bayer pattern for the sensor

    Returns:
        SensorData object with the raw data
    """
    from l16processor.core.types import L16_SENSOR_SPECS

    if sensor_id not in L16_SENSOR_SPECS:
        raise ValueError(f"Unknown sensor ID: {sensor_id}")

    spec = L16_SENSOR_SPECS[sensor_id]

    return SensorData(
        sensor_id=sensor_id,
        spec=spec,
        raw_data=raw_data,
        black_level=L16_BLACK_LEVEL,
        white_level=L16_WHITE_LEVEL,
        bayer_pattern=bayer_pattern,
    )
