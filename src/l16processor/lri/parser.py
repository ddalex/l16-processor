"""LRI file parser for Light L16 raw image files.

This module provides parsing of LRI (Light Raw Image) files, which contain
multi-sensor capture data from the Light L16 camera.

File format:
    - Multiple blocks, each starting with a 32-byte header
    - Header signature: "LELR" (little-endian)
    - Blocks contain protobuf messages and raw sensor data

Reference:
    https://github.com/gennyble/lri-rs/blob/master/LRI.md
"""

from __future__ import annotations

import mmap
import struct
from collections.abc import Iterator
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import BinaryIO

from l16processor.core.logging import get_logger

logger = get_logger(__name__)

# Constants
LRI_SIGNATURE = b"LELR"
BLOCK_HEADER_SIZE = 32


class MessageType(IntEnum):
    """LRI block message types."""

    LIGHT_HEADER = 0
    VIEW_PREFERENCES = 1
    GPS_DATA = 2


class RawFormat(IntEnum):
    """Raw image data format types.

    Based on the Surface.format field in protobuf.
    """

    RAW_PACKED_10BPP = 0
    RAW_BAYER_JPEG = 1


@dataclass
class BlockHeader:
    """Parsed LRI block header (32 bytes).

    Attributes:
        offset: Absolute file offset where this block starts
        block_length: Total length of the block in bytes
        message_offset: Offset of protobuf message from block start
        message_length: Length of protobuf message in bytes
        message_type: Type of message (0=LightHeader, 1=ViewPreferences, 2=GPSData)
    """

    offset: int
    block_length: int
    message_offset: int
    message_length: int
    message_type: MessageType

    @property
    def data_offset(self) -> int:
        """Offset of the data area (after block header)."""
        return self.offset + BLOCK_HEADER_SIZE

    @property
    def message_absolute_offset(self) -> int:
        """Absolute file offset of the protobuf message."""
        return self.offset + self.message_offset

    @property
    def data_length(self) -> int:
        """Length of data between header and protobuf message."""
        return self.message_offset - BLOCK_HEADER_SIZE

    def __str__(self) -> str:
        type_name = self.message_type.name if isinstance(
            self.message_type, MessageType
        ) else f"Unknown({self.message_type})"
        return (
            f"Block(offset={self.offset}, len={self.block_length}, "
            f"type={type_name}, msg_len={self.message_length})"
        )


@dataclass
class LRIFile:
    """Parsed LRI file structure.

    Attributes:
        path: Path to the LRI file
        file_size: Total file size in bytes
        blocks: List of parsed block headers
    """

    path: Path
    file_size: int
    blocks: list[BlockHeader] = field(default_factory=list)

    @property
    def block_count(self) -> int:
        """Number of blocks in the file."""
        return len(self.blocks)

    @property
    def light_header_blocks(self) -> list[BlockHeader]:
        """Blocks containing LightHeader protobuf messages."""
        return [b for b in self.blocks if b.message_type == MessageType.LIGHT_HEADER]

    @property
    def view_preference_blocks(self) -> list[BlockHeader]:
        """Blocks containing ViewPreferences protobuf messages."""
        return [b for b in self.blocks if b.message_type == MessageType.VIEW_PREFERENCES]

    @property
    def gps_data_blocks(self) -> list[BlockHeader]:
        """Blocks containing GPSData protobuf messages."""
        return [b for b in self.blocks if b.message_type == MessageType.GPS_DATA]

    def summary(self) -> str:
        """Return a human-readable summary of the LRI file."""
        lines = [
            f"LRI File: {self.path.name}",
            f"Size: {self.file_size:,} bytes ({self.file_size / 1024 / 1024:.2f} MB)",
            f"Blocks: {self.block_count}",
            "",
        ]

        for i, block in enumerate(self.blocks):
            type_name = block.message_type.name if isinstance(
                block.message_type, MessageType
            ) else f"Unknown({block.message_type})"
            size_str = f"{block.block_length:,}"
            if block.block_length > 1024 * 1024:
                size_str += f" ({block.block_length / 1024 / 1024:.1f} MB)"
            lines.append(f"  [{i}] {type_name}: {size_str}")

        return "\n".join(lines)


class LRIParseError(Exception):
    """Error parsing LRI file."""

    pass


def parse_block_header(data: bytes, offset: int = 0) -> BlockHeader:
    """Parse a 32-byte block header.

    Args:
        data: At least 32 bytes of header data
        offset: File offset where this header is located

    Returns:
        Parsed BlockHeader

    Raises:
        LRIParseError: If header is invalid
    """
    if len(data) < BLOCK_HEADER_SIZE:
        raise LRIParseError(
            f"Header data too short: {len(data)} bytes, need {BLOCK_HEADER_SIZE}"
        )

    signature = data[0:4]
    if signature != LRI_SIGNATURE:
        raise LRIParseError(
            f"Invalid signature at offset {offset}: "
            f"expected {LRI_SIGNATURE!r}, got {signature!r}"
        )

    # Unpack header fields (all little-endian)
    block_length = struct.unpack("<Q", data[4:12])[0]
    message_offset = struct.unpack("<Q", data[12:20])[0]
    message_length = struct.unpack("<I", data[20:24])[0]
    message_type_raw = data[24]

    # Convert to MessageType enum if valid
    try:
        message_type = MessageType(message_type_raw)
    except ValueError:
        # Keep raw value for unknown types
        message_type = message_type_raw  # type: ignore

    return BlockHeader(
        offset=offset,
        block_length=block_length,
        message_offset=message_offset,
        message_length=message_length,
        message_type=message_type,
    )


def iterate_blocks(
    f: BinaryIO,
    file_size: int | None = None,
) -> Iterator[BlockHeader]:
    """Iterate over block headers in an LRI file.

    Args:
        f: Open file object positioned at start
        file_size: Total file size (if known)

    Yields:
        BlockHeader for each block in the file

    Raises:
        LRIParseError: If a block header is invalid
    """
    if file_size is None:
        f.seek(0, 2)
        file_size = f.tell()
        f.seek(0)

    offset = 0
    while offset < file_size:
        f.seek(offset)
        header_data = f.read(BLOCK_HEADER_SIZE)

        if len(header_data) < BLOCK_HEADER_SIZE:
            if len(header_data) == 0:
                break
            raise LRIParseError(
                f"Truncated header at offset {offset}: "
                f"got {len(header_data)} bytes"
            )

        block = parse_block_header(header_data, offset)
        yield block

        offset += block.block_length


def parse_lri(path: Path | str) -> LRIFile:
    """Parse an LRI file and return its structure.

    This function parses the block index without loading image data.

    Args:
        path: Path to the LRI file

    Returns:
        LRIFile with parsed block headers

    Raises:
        LRIParseError: If the file is not a valid LRI
        FileNotFoundError: If the file doesn't exist
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"LRI file not found: {path}")

    file_size = path.stat().st_size

    logger.info("Parsing LRI file", path=str(path), size=file_size)

    blocks = []
    with open(path, "rb") as f:
        for block in iterate_blocks(f, file_size):
            blocks.append(block)
            logger.debug(
                "Found block",
                index=len(blocks) - 1,
                type=block.message_type.name if isinstance(
                    block.message_type, MessageType
                ) else str(block.message_type),
                length=block.block_length,
            )

    lri_file = LRIFile(path=path, file_size=file_size, blocks=blocks)
    logger.info(
        "Parsed LRI file",
        blocks=len(blocks),
        light_headers=len(lri_file.light_header_blocks),
    )

    return lri_file


def validate_lri(path: Path | str) -> bool:
    """Check if a file is a valid LRI file.

    Performs a quick validation by checking the signature of the first block.

    Args:
        path: Path to the file to validate

    Returns:
        True if the file appears to be a valid LRI file
    """
    path = Path(path)
    if not path.exists():
        return False

    try:
        with open(path, "rb") as f:
            header = f.read(BLOCK_HEADER_SIZE)
            if len(header) < BLOCK_HEADER_SIZE:
                return False
            return header[0:4] == LRI_SIGNATURE
    except OSError:
        return False


class LRIReader:
    """Memory-mapped LRI file reader for efficient data access.

    This class provides efficient access to LRI file data using memory mapping,
    which is especially useful for large files with multiple sensor images.

    Usage:
        with LRIReader("/path/to/image.lri") as reader:
            print(reader.lri_file.summary())
            data = reader.read_block_data(0)
    """

    def __init__(self, path: Path | str) -> None:
        """Initialize LRI reader.

        Args:
            path: Path to the LRI file
        """
        self.path = Path(path)
        self._file: BinaryIO | None = None
        self._mmap: mmap.mmap | None = None
        self._lri_file: LRIFile | None = None

    def __enter__(self) -> LRIReader:
        """Open the LRI file for reading."""
        self.open()
        return self

    def __exit__(self, *args: object) -> None:
        """Close the LRI file."""
        self.close()

    def open(self) -> None:
        """Open the LRI file and parse its structure."""
        if self._file is not None:
            return

        self._lri_file = parse_lri(self.path)
        self._file = open(self.path, "rb")  # noqa: SIM115 - Intentionally kept open for mmap
        self._mmap = mmap.mmap(
            self._file.fileno(),
            0,
            access=mmap.ACCESS_READ,
        )

        logger.debug("Opened LRI file", path=str(self.path))

    def close(self) -> None:
        """Close the LRI file and release resources."""
        if self._mmap is not None:
            self._mmap.close()
            self._mmap = None

        if self._file is not None:
            self._file.close()
            self._file = None

        logger.debug("Closed LRI file", path=str(self.path))

    @property
    def lri_file(self) -> LRIFile:
        """Get the parsed LRI file structure."""
        if self._lri_file is None:
            raise RuntimeError("LRI file not opened")
        return self._lri_file

    @property
    def is_open(self) -> bool:
        """Check if the file is currently open."""
        return self._mmap is not None

    def read_block_data(self, block_index: int) -> bytes:
        """Read the data section of a block (between header and message).

        Args:
            block_index: Index of the block to read

        Returns:
            Raw bytes of the block's data section

        Raises:
            RuntimeError: If file is not open
            IndexError: If block index is out of range
        """
        if self._mmap is None:
            raise RuntimeError("LRI file not opened")

        if block_index < 0 or block_index >= len(self.lri_file.blocks):
            raise IndexError(
                f"Block index {block_index} out of range "
                f"(0-{len(self.lri_file.blocks) - 1})"
            )

        block = self.lri_file.blocks[block_index]
        start = block.data_offset
        end = start + block.data_length

        return bytes(self._mmap[start:end])

    def read_message(self, block_index: int) -> bytes:
        """Read the protobuf message from a block.

        Args:
            block_index: Index of the block to read

        Returns:
            Raw protobuf message bytes

        Raises:
            RuntimeError: If file is not open
            IndexError: If block index is out of range
        """
        if self._mmap is None:
            raise RuntimeError("LRI file not opened")

        if block_index < 0 or block_index >= len(self.lri_file.blocks):
            raise IndexError(
                f"Block index {block_index} out of range "
                f"(0-{len(self.lri_file.blocks) - 1})"
            )

        block = self.lri_file.blocks[block_index]
        start = block.message_absolute_offset
        end = start + block.message_length

        return bytes(self._mmap[start:end])

    def read_raw(self, offset: int, length: int) -> bytes:
        """Read raw bytes from the file.

        Args:
            offset: Absolute file offset
            length: Number of bytes to read

        Returns:
            Raw bytes

        Raises:
            RuntimeError: If file is not open
            ValueError: If offset/length are invalid
        """
        if self._mmap is None:
            raise RuntimeError("LRI file not opened")

        if offset < 0 or offset + length > len(self._mmap):
            raise ValueError(
                f"Invalid read range: offset={offset}, length={length}, "
                f"file_size={len(self._mmap)}"
            )

        return bytes(self._mmap[offset:offset + length])
