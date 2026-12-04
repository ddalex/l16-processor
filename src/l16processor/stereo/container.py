"""Binary .l16s stereoscopic RAW container reader and writer.

The .l16s container stores hardware-synchronized stereo raw sensor pairs
(e.g., cam0 + cam4) along with Bayer layout and per-frame exposure/gain
metadata. The layout is shared verbatim with the Android native C++ core
(l16_stereo_core.cpp).

File Header (64 bytes, little-endian):
    magic:        8 bytes  "L16SRAW1"
    version:      uint32   (1)
    left_cam_id:  uint32   (e.g. 0)
    right_cam_id: uint32   (e.g. 4)
    raw_width:    uint32   (e.g. 4160)
    raw_height:   uint32   (e.g. 3120)
    raw_format:   uint32   (7 = RAW_PACKED_10BPP)
    left_bayer:   uint32   (0=RGGB, 1=GRBG, 2=GBRG, 3=BGGR)
    right_bayer:  uint32   (0=RGGB, 1=GRBG, 2=GBRG, 3=BGGR)
    fps_num:      uint32
    fps_den:      uint32
    frame_count:  uint32
    flags:        uint32
    reserved:     12 bytes

Per-Frame Record:
    magic:        4 bytes  "FRAM"
    frame_index:  uint32
    timestamp_ns: uint64
    left_exp_ns:  uint64
    right_exp_ns: uint64
    left_gain:    float32
    right_gain:   float32
    left_bytes:   uint32
    right_bytes:  uint32
    left_payload:  left_bytes bytes
    right_payload: right_bytes bytes
"""

from __future__ import annotations

import struct
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from l16processor.core.types import BayerPattern

FILE_MAGIC = b"L16SRAW1"
FILE_HEADER_FMT = "<8sIIIIIIIIIIII8s"
FILE_HEADER_SIZE = struct.calcsize(FILE_HEADER_FMT)  # 64 bytes

FRAME_MAGIC = b"FRAM"
FRAME_HEADER_FMT = "<4sIQQQffII"
FRAME_HEADER_SIZE = struct.calcsize(FRAME_HEADER_FMT)  # 48 bytes

RAW_BAYER_CODE_MAP: dict[BayerPattern, int] = {
    BayerPattern.RGGB: 0,
    BayerPattern.GRBG: 1,
    BayerPattern.GBRG: 2,
    BayerPattern.BGGR: 3,
}

CODE_TO_BAYER_MAP: dict[int, BayerPattern] = {v: k for k, v in RAW_BAYER_CODE_MAP.items()}


@dataclass
class StereoContainerHeader:
    """Global header for a .l16s stereoscopic raw video container."""

    version: int = 1
    left_cam_id: int = 0
    right_cam_id: int = 4
    raw_width: int = 4160
    raw_height: int = 3120
    raw_format: int = 7
    left_bayer: BayerPattern = BayerPattern.GRBG
    right_bayer: BayerPattern = BayerPattern.GBRG
    fps_num: int = 10
    fps_den: int = 1
    frame_count: int = 0
    flags: int = 0

    @property
    def fps(self) -> float:
        """Frames per second."""
        return float(self.fps_num) / float(max(self.fps_den, 1))

    def pack(self) -> bytes:
        """Serialize header to 64-byte little-endian struct."""
        return struct.pack(
            FILE_HEADER_FMT,
            FILE_MAGIC,
            int(self.version),
            int(self.left_cam_id),
            int(self.right_cam_id),
            int(self.raw_width),
            int(self.raw_height),
            int(self.raw_format),
            RAW_BAYER_CODE_MAP[self.left_bayer],
            RAW_BAYER_CODE_MAP[self.right_bayer],
            int(self.fps_num),
            int(self.fps_den),
            int(self.frame_count),
            int(self.flags),
            b"\x00" * 8,
        )

    @classmethod
    def unpack(cls, data: bytes) -> StereoContainerHeader:
        """Deserialize 64-byte little-endian header."""
        if len(data) < FILE_HEADER_SIZE:
            raise ValueError(f".l16s header too short: {len(data)} < {FILE_HEADER_SIZE}")
        (
            magic,
            version,
            left_cam_id,
            right_cam_id,
            raw_width,
            raw_height,
            raw_format,
            left_bayer_code,
            right_bayer_code,
            fps_num,
            fps_den,
            frame_count,
            flags,
            _reserved,
        ) = struct.unpack(FILE_HEADER_FMT, data[:FILE_HEADER_SIZE])
        if magic != FILE_MAGIC:
            raise ValueError(f"Invalid .l16s magic: {magic!r}, expected {FILE_MAGIC!r}")
        return cls(
            version=version,
            left_cam_id=left_cam_id,
            right_cam_id=right_cam_id,
            raw_width=raw_width,
            raw_height=raw_height,
            raw_format=raw_format,
            left_bayer=CODE_TO_BAYER_MAP.get(left_bayer_code, BayerPattern.GRBG),
            right_bayer=CODE_TO_BAYER_MAP.get(right_bayer_code, BayerPattern.GBRG),
            fps_num=fps_num,
            fps_den=fps_den,
            frame_count=frame_count,
            flags=flags,
        )


@dataclass
class StereoFrameHeader:
    """Per-frame metadata header inside a .l16s file."""

    frame_index: int
    timestamp_ns: int
    left_exp_ns: int
    right_exp_ns: int
    left_gain: float
    right_gain: float
    left_bytes: int
    right_bytes: int

    def pack(self) -> bytes:
        """Serialize frame header to little-endian struct."""
        return struct.pack(
            FRAME_HEADER_FMT,
            FRAME_MAGIC,
            int(self.frame_index),
            int(self.timestamp_ns),
            int(self.left_exp_ns),
            int(self.right_exp_ns),
            float(self.left_gain),
            float(self.right_gain),
            int(self.left_bytes),
            int(self.right_bytes),
        )

    @classmethod
    def unpack(cls, data: bytes) -> StereoFrameHeader:
        """Deserialize frame header."""
        if len(data) < FRAME_HEADER_SIZE:
            raise ValueError(f"Frame header too short: {len(data)} < {FRAME_HEADER_SIZE}")
        (
            magic,
            frame_index,
            timestamp_ns,
            left_exp_ns,
            right_exp_ns,
            left_gain,
            right_gain,
            left_bytes,
            right_bytes,
        ) = struct.unpack(FRAME_HEADER_FMT, data[:FRAME_HEADER_SIZE])
        if magic != FRAME_MAGIC:
            raise ValueError(f"Invalid frame magic: {magic!r}, expected {FRAME_MAGIC!r}")
        return cls(
            frame_index=frame_index,
            timestamp_ns=timestamp_ns,
            left_exp_ns=left_exp_ns,
            right_exp_ns=right_exp_ns,
            left_gain=left_gain,
            right_gain=right_gain,
            left_bytes=left_bytes,
            right_bytes=right_bytes,
        )


class L16StereoContainerWriter:
    """Streaming writer for .l16s stereoscopic RAW container files."""

    def __init__(self, path: Path | str, header: StereoContainerHeader) -> None:
        self.path = Path(path)
        self.header = header
        self._fp: BinaryIO | None = None
        self._frames_written = 0

    def __enter__(self) -> L16StereoContainerWriter:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fp = open(self.path, "wb")
        self._fp.write(self.header.pack())
        self._frames_written = 0
        return self

    def write_frame(
        self,
        left_raw_bytes: bytes,
        right_raw_bytes: bytes,
        *,
        timestamp_ns: int = 0,
        left_exp_ns: int = 0,
        right_exp_ns: int = 0,
        left_gain: float = 1.0,
        right_gain: float = 1.0,
    ) -> int:
        """Append one synchronized stereo pair to the container."""
        if self._fp is None:
            raise RuntimeError("Container writer is not open")
        idx = self._frames_written
        fh = StereoFrameHeader(
            frame_index=idx,
            timestamp_ns=timestamp_ns,
            left_exp_ns=left_exp_ns,
            right_exp_ns=right_exp_ns,
            left_gain=left_gain,
            right_gain=right_gain,
            left_bytes=len(left_raw_bytes),
            right_bytes=len(right_raw_bytes),
        )
        self._fp.write(fh.pack())
        self._fp.write(left_raw_bytes)
        self._fp.write(right_raw_bytes)
        self._frames_written += 1
        return idx

    def close(self) -> None:
        """Patch total frame count into file header and close."""
        if self._fp is not None:
            self.header.frame_count = self._frames_written
            self._fp.seek(0)
            self._fp.write(self.header.pack())
            self._fp.close()
            self._fp = None

    def __exit__(self, *args: object) -> None:
        self.close()


class L16StereoContainerReader:
    """Streaming reader for .l16s stereoscopic RAW container files."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._fp: BinaryIO | None = None
        self.header: StereoContainerHeader | None = None

    def __enter__(self) -> L16StereoContainerReader:
        self.open()
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def open(self) -> None:
        """Open file and parse 64-byte container header."""
        if self._fp is not None:
            return
        self._fp = open(self.path, "rb")  # noqa: SIM115
        self.header = StereoContainerHeader.unpack(self._fp.read(FILE_HEADER_SIZE))

    def close(self) -> None:
        """Close underlying file handle."""
        if self._fp is not None:
            self._fp.close()
            self._fp = None

    def iter_frames(self) -> Iterator[tuple[StereoFrameHeader, bytes, bytes]]:
        """Yield ``(frame_header, left_raw_bytes, right_raw_bytes)`` sequentially."""
        if self._fp is None:
            self.open()
        assert self._fp is not None
        self._fp.seek(FILE_HEADER_SIZE)
        while True:
            hdr_bytes = self._fp.read(FRAME_HEADER_SIZE)
            if not hdr_bytes:
                break
            if len(hdr_bytes) < FRAME_HEADER_SIZE:
                raise EOFError("Truncated frame header in .l16s file")
            fh = StereoFrameHeader.unpack(hdr_bytes)
            left_data = self._fp.read(fh.left_bytes)
            right_data = self._fp.read(fh.right_bytes)
            if len(left_data) != fh.left_bytes or len(right_data) != fh.right_bytes:
                raise EOFError(f"Truncated frame payload at frame {fh.frame_index}")
            yield fh, left_data, right_data
