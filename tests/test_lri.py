"""Tests for LRI file parsing."""

from pathlib import Path

import pytest

from l16processor.lri import (
    BLOCK_HEADER_SIZE,
    LRI_SIGNATURE,
    BlockHeader,
    LRIFile,
    LRIParseError,
    LRIReader,
    MessageType,
    parse_block_header,
    parse_lri,
    validate_lri,
)


class TestConstants:
    """Test LRI format constants."""

    def test_signature(self) -> None:
        assert LRI_SIGNATURE == b"LELR"
        assert len(LRI_SIGNATURE) == 4

    def test_header_size(self) -> None:
        assert BLOCK_HEADER_SIZE == 32


class TestMessageType:
    """Test MessageType enum."""

    def test_light_header(self) -> None:
        assert MessageType.LIGHT_HEADER == 0
        assert MessageType.LIGHT_HEADER.name == "LIGHT_HEADER"

    def test_view_preferences(self) -> None:
        assert MessageType.VIEW_PREFERENCES == 1

    def test_gps_data(self) -> None:
        assert MessageType.GPS_DATA == 2


class TestBlockHeader:
    """Test BlockHeader dataclass."""

    def test_creation(self) -> None:
        header = BlockHeader(
            offset=0,
            block_length=1000,
            message_offset=500,
            message_length=100,
            message_type=MessageType.LIGHT_HEADER,
        )
        assert header.offset == 0
        assert header.block_length == 1000
        assert header.message_offset == 500
        assert header.message_length == 100
        assert header.message_type == MessageType.LIGHT_HEADER

    def test_data_offset(self) -> None:
        header = BlockHeader(
            offset=100,
            block_length=1000,
            message_offset=500,
            message_length=100,
            message_type=MessageType.LIGHT_HEADER,
        )
        # data_offset = offset + BLOCK_HEADER_SIZE
        assert header.data_offset == 100 + 32

    def test_message_absolute_offset(self) -> None:
        header = BlockHeader(
            offset=100,
            block_length=1000,
            message_offset=500,
            message_length=100,
            message_type=MessageType.LIGHT_HEADER,
        )
        # message_absolute_offset = offset + message_offset
        assert header.message_absolute_offset == 100 + 500

    def test_data_length(self) -> None:
        header = BlockHeader(
            offset=0,
            block_length=1000,
            message_offset=500,
            message_length=100,
            message_type=MessageType.LIGHT_HEADER,
        )
        # data_length = message_offset - BLOCK_HEADER_SIZE
        assert header.data_length == 500 - 32

    def test_str_representation(self) -> None:
        header = BlockHeader(
            offset=0,
            block_length=1000,
            message_offset=500,
            message_length=100,
            message_type=MessageType.LIGHT_HEADER,
        )
        s = str(header)
        assert "offset=0" in s
        assert "len=1000" in s
        assert "LIGHT_HEADER" in s


class TestParseBlockHeader:
    """Test parse_block_header function."""

    def test_valid_header(self) -> None:
        # Construct a valid 32-byte header
        import struct

        header_bytes = (
            b"LELR"  # signature
            + struct.pack("<Q", 1000)  # block_length
            + struct.pack("<Q", 500)  # message_offset
            + struct.pack("<I", 100)  # message_length
            + bytes([0])  # message_type = LIGHT_HEADER
            + bytes(7)  # reserved
        )

        header = parse_block_header(header_bytes, offset=0)
        assert header.block_length == 1000
        assert header.message_offset == 500
        assert header.message_length == 100
        assert header.message_type == MessageType.LIGHT_HEADER

    def test_with_offset(self) -> None:
        import struct

        header_bytes = (
            b"LELR"
            + struct.pack("<Q", 2000)
            + struct.pack("<Q", 1000)
            + struct.pack("<I", 200)
            + bytes([1])  # VIEW_PREFERENCES
            + bytes(7)
        )

        header = parse_block_header(header_bytes, offset=12345)
        assert header.offset == 12345
        assert header.message_type == MessageType.VIEW_PREFERENCES

    def test_invalid_signature(self) -> None:
        header_bytes = b"XXXX" + bytes(28)
        with pytest.raises(LRIParseError, match="Invalid signature"):
            parse_block_header(header_bytes)

    def test_too_short(self) -> None:
        header_bytes = b"LELR" + bytes(10)  # Only 14 bytes
        with pytest.raises(LRIParseError, match="too short"):
            parse_block_header(header_bytes)


class TestValidateLRI:
    """Test validate_lri function."""

    def test_valid_file(self, sample_lri_path: Path) -> None:
        assert validate_lri(sample_lri_path) is True

    def test_nonexistent_file(self, tmp_path: Path) -> None:
        assert validate_lri(tmp_path / "nonexistent.lri") is False

    def test_invalid_signature(self, tmp_path: Path) -> None:
        # Create a file with wrong signature
        invalid_file = tmp_path / "invalid.lri"
        invalid_file.write_bytes(b"XXXX" + bytes(28))
        assert validate_lri(invalid_file) is False

    def test_too_short(self, tmp_path: Path) -> None:
        # Create a file that's too short
        short_file = tmp_path / "short.lri"
        short_file.write_bytes(b"LELR")  # Only 4 bytes
        assert validate_lri(short_file) is False


class TestParseLRI:
    """Test parse_lri function with real LRI file."""

    def test_parse_sample_file(self, sample_lri_path: Path) -> None:
        lri = parse_lri(sample_lri_path)

        assert lri.path == sample_lri_path
        assert lri.file_size > 0
        assert lri.block_count > 0

    def test_blocks_have_valid_types(self, sample_lri_path: Path) -> None:
        lri = parse_lri(sample_lri_path)

        for block in lri.blocks:
            # All blocks should have valid message types
            assert isinstance(block.message_type, (MessageType, int))
            assert block.block_length > 0
            assert block.message_length > 0

    def test_light_header_blocks_exist(self, sample_lri_path: Path) -> None:
        lri = parse_lri(sample_lri_path)

        # LRI files should have at least one LightHeader block
        assert len(lri.light_header_blocks) >= 1

    def test_summary(self, sample_lri_path: Path) -> None:
        lri = parse_lri(sample_lri_path)
        summary = lri.summary()

        assert lri.path.name in summary
        assert "MB" in summary
        assert "Blocks" in summary

    def test_nonexistent_file(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            parse_lri(tmp_path / "nonexistent.lri")


class TestLRIFile:
    """Test LRIFile dataclass methods."""

    def test_block_count(self) -> None:
        lri = LRIFile(
            path=Path("/test.lri"),
            file_size=1000,
            blocks=[
                BlockHeader(0, 500, 32, 100, MessageType.LIGHT_HEADER),
                BlockHeader(500, 500, 32, 50, MessageType.VIEW_PREFERENCES),
            ],
        )
        assert lri.block_count == 2

    def test_filter_by_type(self) -> None:
        lri = LRIFile(
            path=Path("/test.lri"),
            file_size=1000,
            blocks=[
                BlockHeader(0, 300, 32, 100, MessageType.LIGHT_HEADER),
                BlockHeader(300, 300, 32, 50, MessageType.VIEW_PREFERENCES),
                BlockHeader(600, 200, 32, 30, MessageType.GPS_DATA),
                BlockHeader(800, 200, 32, 80, MessageType.LIGHT_HEADER),
            ],
        )

        assert len(lri.light_header_blocks) == 2
        assert len(lri.view_preference_blocks) == 1
        assert len(lri.gps_data_blocks) == 1


class TestLRIReader:
    """Test LRIReader class."""

    def test_context_manager(self, sample_lri_path: Path) -> None:
        with LRIReader(sample_lri_path) as reader:
            assert reader.is_open
            assert reader.lri_file.block_count > 0

    def test_open_close(self, sample_lri_path: Path) -> None:
        reader = LRIReader(sample_lri_path)
        assert not reader.is_open

        reader.open()
        assert reader.is_open

        reader.close()
        assert not reader.is_open

    def test_read_message(self, sample_lri_path: Path) -> None:
        with LRIReader(sample_lri_path) as reader:
            # Read first block's protobuf message
            message = reader.read_message(0)
            assert len(message) > 0
            # Message length should match header
            expected_len = reader.lri_file.blocks[0].message_length
            assert len(message) == expected_len

    def test_read_block_data(self, sample_lri_path: Path) -> None:
        with LRIReader(sample_lri_path) as reader:
            # Read first block's data section
            data = reader.read_block_data(0)
            # Data length should be message_offset - header_size
            expected_len = reader.lri_file.blocks[0].data_length
            assert len(data) == expected_len

    def test_read_raw(self, sample_lri_path: Path) -> None:
        with LRIReader(sample_lri_path) as reader:
            # Read the signature
            sig = reader.read_raw(0, 4)
            assert sig == b"LELR"

    def test_invalid_block_index(self, sample_lri_path: Path) -> None:
        with LRIReader(sample_lri_path) as reader:
            with pytest.raises(IndexError):
                reader.read_message(9999)

    def test_read_without_open(self, sample_lri_path: Path) -> None:
        reader = LRIReader(sample_lri_path)
        with pytest.raises(RuntimeError, match="not opened"):
            reader.read_message(0)

    def test_lri_file_property_without_open(self, sample_lri_path: Path) -> None:
        reader = LRIReader(sample_lri_path)
        with pytest.raises(RuntimeError, match="not opened"):
            _ = reader.lri_file


class TestSampleFileStructure:
    """Tests that verify the expected structure of the sample LRI file.

    These tests document the known structure of L16_00078.lri.
    """

    def test_has_9_blocks(self, sample_lri_path: Path) -> None:
        """The sample file should have 9 blocks."""
        lri = parse_lri(sample_lri_path)
        assert lri.block_count == 9

    def test_has_7_light_headers(self, sample_lri_path: Path) -> None:
        """The sample file should have 7 LightHeader blocks."""
        lri = parse_lri(sample_lri_path)
        assert len(lri.light_header_blocks) == 7

    def test_has_2_view_preferences(self, sample_lri_path: Path) -> None:
        """The sample file should have 2 ViewPreferences blocks."""
        lri = parse_lri(sample_lri_path)
        assert len(lri.view_preference_blocks) == 2

    def test_first_two_blocks_are_large(self, sample_lri_path: Path) -> None:
        """First two blocks should be ~81 MB each (contain image data)."""
        lri = parse_lri(sample_lri_path)

        # First block should be ~81 MB
        assert lri.blocks[0].block_length > 80_000_000

        # Second block should also be ~81 MB
        assert lri.blocks[1].block_length > 80_000_000

    def test_file_size(self, sample_lri_path: Path) -> None:
        """File size should be approximately 162 MB."""
        lri = parse_lri(sample_lri_path)
        assert lri.file_size > 160_000_000
        assert lri.file_size < 200_000_000
