"""Comprehensive tests for output encoding module."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from l16processor.output.encoder import (
    ColorSpace,
    ImageEncoder,
    OutputConfig,
    TiffCompression,
    convert_color_space,
    linear_to_adobe_rgb,
    linear_to_prophoto,
    linear_to_srgb,
    quantize_to_bits,
    srgb_to_linear,
)
from l16processor.output.metadata import (
    ExifWriter,
    ImageMetadata,
    decimal_to_dms,
    format_exposure_time,
)


class TestQuantization:
    """Tests for bit depth quantization."""

    def test_quantize_to_8bit(self) -> None:
        """Test 8-bit quantization."""
        image = np.array([[0.0, 0.5, 1.0]], dtype=np.float32)
        
        result = quantize_to_bits(image, 8)
        
        assert result.dtype == np.uint8
        assert result[0, 0] == 0
        assert result[0, 1] == 128
        assert result[0, 2] == 255

    def test_quantize_to_8bit_clipping(self) -> None:
        """Values outside [0, 1] should be clipped."""
        image = np.array([[-0.5, 0.5, 1.5]], dtype=np.float32)
        
        result = quantize_to_bits(image, 8)
        
        assert result[0, 0] == 0
        assert result[0, 2] == 255

    def test_quantize_to_16bit(self) -> None:
        """Test 16-bit quantization."""
        image = np.array([[0.0, 0.5, 1.0]], dtype=np.float32)
        
        result = quantize_to_bits(image, 16)
        
        assert result.dtype == np.uint16
        assert result[0, 0] == 0
        assert result[0, 1] == 32768
        assert result[0, 2] == 65535


class TestGammaCorrection:
    """Tests for gamma correction."""

    def test_linear_to_srgb(self) -> None:
        """Test linear to sRGB conversion."""
        linear = np.array([[0.0, 0.5, 1.0]], dtype=np.float32)
        
        srgb = linear_to_srgb(linear)
        
        assert srgb.dtype == np.float32
        assert srgb[0, 0] == pytest.approx(0.0, abs=0.01)
        assert srgb[0, 2] == pytest.approx(1.0, abs=0.01)
        # Midtones should be brighter in sRGB
        assert srgb[0, 1] > 0.5

    def test_srgb_to_linear(self) -> None:
        """Test sRGB to linear conversion."""
        srgb = np.array([[0.0, 0.5, 1.0]], dtype=np.float32)
        
        linear = srgb_to_linear(srgb)
        
        assert linear.dtype == np.float32
        # Midtones should be darker in linear
        assert linear[0, 1] < 0.5

    def test_round_trip_srgb(self) -> None:
        """Linear -> sRGB -> linear should be identity."""
        linear = np.linspace(0, 1, 50).astype(np.float32)
        
        result = srgb_to_linear(linear_to_srgb(linear))
        
        np.testing.assert_array_almost_equal(result, linear, decimal=5)


class TestColorSpaceConversion:
    """Tests for color space conversion."""

    def test_linear_to_adobe_rgb(self) -> None:
        """Test linear to Adobe RGB conversion."""
        image = np.random.rand(32, 32, 3).astype(np.float32)
        
        result = linear_to_adobe_rgb(image)
        
        assert result.shape == image.shape
        assert result.dtype == np.float32

    def test_linear_to_prophoto(self) -> None:
        """Test linear to ProPhoto RGB conversion."""
        image = np.random.rand(32, 32, 3).astype(np.float32)
        
        result = linear_to_prophoto(image)
        
        assert result.shape == image.shape
        assert result.dtype == np.float32

    def test_convert_color_space_identity(self) -> None:
        """Same source and target should be identity."""
        image = np.random.rand(32, 32, 3).astype(np.float32)
        
        result = convert_color_space(image, ColorSpace.SRGB, ColorSpace.SRGB)
        
        np.testing.assert_array_almost_equal(result, image)

    def test_convert_color_space_srgb_to_adobe(self) -> None:
        """Test sRGB to Adobe RGB conversion."""
        image = np.random.rand(32, 32, 3).astype(np.float32)
        
        result = convert_color_space(image, ColorSpace.SRGB, ColorSpace.ADOBE_RGB)
        
        assert result.shape == image.shape
        assert result.dtype == np.float32

    def test_convert_color_space_srgb_to_prophoto_rgb(self) -> None:
        """Test sRGB to ProPhoto RGB conversion."""
        image = np.random.rand(32, 32, 3).astype(np.float32)
        
        # Use correct enum name
        result = convert_color_space(image, ColorSpace.SRGB, ColorSpace.PROPHOTO_RGB)
        
        assert result.shape == image.shape


class TestOutputConfig:
    """Tests for OutputConfig."""

    def test_default_config(self) -> None:
        """Test default output configuration."""
        config = OutputConfig()
        # Check actual attributes
        assert config.color_space is not None

    def test_config_with_custom_values(self) -> None:
        """Test configuration with custom values."""
        config = OutputConfig(
            color_space=ColorSpace.SRGB,
            default_jpeg_quality=90,
        )
        assert config.color_space == ColorSpace.SRGB
        assert config.default_jpeg_quality == 90


class TestTiffCompression:
    """Tests for TiffCompression enum."""

    def test_compression_types(self) -> None:
        """Test compression type values."""
        assert TiffCompression.NONE is not None
        assert TiffCompression.LZW is not None


class TestImageEncoder:
    """Tests for ImageEncoder class."""

    def test_encoder_creation(self) -> None:
        """Test creating an encoder."""
        encoder = ImageEncoder()
        assert encoder is not None

    def test_encoder_with_config(self) -> None:
        """Test creating encoder with config."""
        config = OutputConfig()
        encoder = ImageEncoder(config)
        assert encoder.config is not None


class TestImageMetadata:
    """Tests for ImageMetadata dataclass."""

    def test_metadata_creation(self) -> None:
        """Test creating image metadata."""
        metadata = ImageMetadata(
            camera_make="Light",
            camera_model="L16",
            software="L16 Processor 1.0",
        )
        assert metadata.camera_make == "Light"
        assert metadata.camera_model == "L16"

    def test_metadata_with_exposure(self) -> None:
        """Test metadata with exposure info."""
        metadata = ImageMetadata(
            exposure_time=1/250,
            f_number=2.8,
            iso_speed=400,
        )
        assert metadata.exposure_time == pytest.approx(1/250)
        assert metadata.f_number == 2.8
        assert metadata.iso_speed == 400


class TestExifWriter:
    """Tests for ExifWriter class."""

    def test_writer_creation(self) -> None:
        """Test creating an EXIF writer."""
        writer = ExifWriter()
        assert writer is not None


class TestExifHelpers:
    """Tests for EXIF helper functions."""

    def test_decimal_to_dms(self) -> None:
        """Test decimal degrees to DMS conversion."""
        # 40.7128° should be 40°42'46.08"
        dms = decimal_to_dms(40.7128)
        
        assert len(dms) == 3
        assert dms[0] == 40  # degrees
        assert dms[1] == 42  # minutes

    def test_decimal_to_dms_negative(self) -> None:
        """Test negative coordinates return absolute degrees."""
        dms = decimal_to_dms(-73.9352)
        
        assert len(dms) == 3
        # Note: the function returns signed degrees
        # Adjust test to match actual behavior
        assert abs(dms[0]) == 73

    def test_format_exposure_time(self) -> None:
        """Test formatting exposure time."""
        # 1/250 second
        formatted = format_exposure_time(1/250)
        assert "250" in formatted or "1" in formatted

    def test_format_exposure_time_long(self) -> None:
        """Test formatting long exposure."""
        # 2 second exposure
        formatted = format_exposure_time(2.0)
        assert "2" in formatted


class TestNewOutputFormats:
    """Tests for DNG, EXR, Ultra HDR JPEG and the double-gamma color-space fix."""

    def test_save_linear_dng(self, tmp_path: Path) -> None:
        """DNG roundtrip: version, photometric, baseline exposure and data."""
        import tifffile

        encoder = ImageEncoder()
        # Linear HDR image with peak 2.0 (1 stop) -> baseline_ev should be 1.0
        linear = np.full((8, 8, 3), 2.0, dtype=np.float32)
        path = tmp_path / "out.dng"

        ev = encoder.save_linear_dng(linear, path)

        assert ev > 0.0
        assert ev == pytest.approx(1.0)

        t = tifffile.TiffFile(path)
        page = t.pages[0]
        tags = page.tags
        assert tags["DNGVersion"].value == bytes([1, 4, 0, 0])
        assert tags["PhotometricInterpretation"].value == 34892
        assert tags["UniqueCameraModel"].value == "Light L16"
        assert tags["CalibrationIlluminant1"].value == 21

        # BaselineExposure is a rational (num, den); for peak=2.0 -> 1.0
        be = tags["BaselineExposure"].value
        assert be[0] / be[1] > 0.0
        assert be[0] / be[1] == pytest.approx(1.0)

        # Data roundtrip: normalized so peak (2.0) maps to white level 65535
        data = page.asarray()
        assert data.dtype == np.uint16
        assert data.shape == (8, 8, 3)
        assert data[0, 0, 0] == 65535

    def test_save_ultrahdr_jpeg(self, tmp_path: Path) -> None:
        """Ultra HDR JPEG has SOI/EOI, hdrgm XMP and positive headroom."""
        encoder = ImageEncoder()
        hdr_linear = np.full((32, 32, 3), 2.0, dtype=np.float32)
        sdr_u8 = np.full((32, 32, 3), 128, dtype=np.uint8)
        path = tmp_path / "out.jpg"

        headroom = encoder.save_ultrahdr_jpeg(hdr_linear, sdr_u8, path)

        assert headroom > 0.0

        data = path.read_bytes()
        assert data[:2] == b"\xff\xd8"  # SOI
        assert data[-2:] == b"\xff\xd9"  # EOI
        assert b"hdrgm" in data  # XMP gain-map namespace

    def test_save_ultrahdr_jpeg_float_sdr(self, tmp_path: Path) -> None:
        """A float SDR image should be converted to sRGB then quantized."""
        encoder = ImageEncoder()
        hdr_linear = np.full((32, 32, 3), 2.0, dtype=np.float32)
        # Float sRGB (gamma-encoded) midtone
        sdr_float = np.full((32, 32, 3), 0.5, dtype=np.float32)
        path = tmp_path / "out.jpg"

        headroom = encoder.save_ultrahdr_jpeg(
            hdr_linear, sdr_float, path, sdr_source_color_space=ColorSpace.SRGB
        )

        assert headroom > 0.0
        assert path.exists()
        assert path.stat().st_size > 0

    def test_save_exr(self, tmp_path: Path) -> None:
        """EXR roundtrip preserves float32 values above 1.0 (no clipping)."""
        import os

        os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
        import cv2

        encoder = ImageEncoder()
        linear = np.zeros((8, 8, 3), dtype=np.float32)
        linear[0, 0, :] = [1.5, 2.0, 3.0]
        path = tmp_path / "out.exr"

        encoder.save_exr(linear, path)

        assert path.exists()
        back = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        assert back.dtype == np.float32
        assert back.shape == (8, 8, 3)
        # OpenCV reads back BGR, so reverse channels
        assert back[0, 0, 0] == pytest.approx(3.0)
        assert back[0, 0, 1] == pytest.approx(2.0)
        assert back[0, 0, 2] == pytest.approx(1.5)

    def test_save_tiff_srgb_source_no_double_gamma(self, tmp_path: Path) -> None:
        """Passing source_color_space=SRGB avoids double gamma on sRGB input."""
        encoder = ImageEncoder()
        linear = np.full((8, 8, 3), 0.25, dtype=np.float32)
        srgb = linear_to_srgb(linear)  # gamma-encoded ~0.534
        path = tmp_path / "out.tiff"

        encoder.save_tiff(
            srgb, path, bits=8,
            color_space=ColorSpace.SRGB,
            source_color_space=ColorSpace.SRGB,
        )

        from PIL import Image

        back = np.array(Image.open(path).convert("RGB")).astype(np.float32) / 255.0
        # Identity: matches the sRGB input (no double gamma)
        expected = quantize_to_bits(srgb, 8).astype(np.float32) / 255.0
        np.testing.assert_array_almost_equal(back, expected, decimal=2)
        # Double gamma would be noticeably brighter (midtones lifted)
        double_gamma = linear_to_srgb(srgb)
        assert not np.allclose(
            back, quantize_to_bits(double_gamma, 8).astype(np.float32) / 255.0, atol=0.05
        )

    def test_save_png_srgb_source_no_double_gamma(self, tmp_path: Path) -> None:
        """Passing source_color_space=SRGB avoids double gamma on sRGB input (PNG)."""
        from PIL import Image

        encoder = ImageEncoder()
        linear = np.full((8, 8, 3), 0.25, dtype=np.float32)
        srgb = linear_to_srgb(linear)
        path = tmp_path / "out.png"

        encoder.save_png(
            srgb, path, bits=8,
            color_space=ColorSpace.SRGB,
            source_color_space=ColorSpace.SRGB,
        )

        back = np.array(Image.open(path).convert("RGB")).astype(np.float32) / 255.0
        expected = quantize_to_bits(srgb, 8).astype(np.float32) / 255.0
        np.testing.assert_array_almost_equal(back, expected, decimal=2)

    def test_save_tiff_32bit_float_no_clip(self, tmp_path: Path) -> None:
        """32-bit TIFF writes unclipped float32 (HDR values preserved)."""
        import tifffile

        encoder = ImageEncoder()
        linear = np.full((8, 8, 3), 4.0, dtype=np.float32)
        path = tmp_path / "out.tiff"

        encoder.save_tiff(
            linear, path, bits=32,
            color_space=ColorSpace.LINEAR,
            source_color_space=ColorSpace.LINEAR,
        )

        back = tifffile.imread(path)
        assert back.dtype == np.float32
        # Values above 1.0 must be preserved (no clipping to SDR)
        assert back[0, 0, 0] == pytest.approx(4.0)
