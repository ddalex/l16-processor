"""Tests for core/types.py module."""

import numpy as np
import pytest

from l16processor.core.types import (
    BayerPattern,
    CameraParams,
    DepthMap,
    FocalGroup,
    L16_SENSOR_SPECS,
    ProcessingResult,
    RawFormat,
    SensorData,
    SensorSpec,
)


class TestSensorSpec:
    """Tests for SensorSpec dataclass."""
    
    def test_sensor_spec_creation(self):
        """Test creating a SensorSpec."""
        spec = SensorSpec(
            sensor_id=0,
            focal_length_mm=2.8,
            focal_group=FocalGroup.WIDE,
        )
        assert spec.sensor_id == 0
        assert spec.focal_length_mm == 2.8
        assert spec.focal_group == FocalGroup.WIDE
        assert spec.width == 4160
        assert spec.height == 3120
        assert spec.bit_depth == 10
    
    def test_sensor_spec_resolution(self):
        """Test resolution property."""
        spec = SensorSpec(sensor_id=0, focal_length_mm=2.8, focal_group=FocalGroup.WIDE)
        assert spec.resolution == (4160, 3120)
    
    def test_sensor_spec_megapixels(self):
        """Test megapixels property."""
        spec = SensorSpec(sensor_id=0, focal_length_mm=2.8, focal_group=FocalGroup.WIDE)
        assert abs(spec.megapixels - 12.979) < 0.01


class TestL16SensorSpecs:
    """Tests for L16_SENSOR_SPECS constant."""
    
    def test_has_16_sensors(self):
        """L16 should have specs for 16 sensors."""
        assert len(L16_SENSOR_SPECS) == 16
    
    def test_wide_sensors(self):
        """Sensors 0-4 should be wide angle (2.8mm)."""
        for i in range(5):
            spec = L16_SENSOR_SPECS[i]
            assert spec.focal_length_mm == 2.8
            assert spec.focal_group == FocalGroup.WIDE
    
    def test_telephoto_sensors(self):
        """Sensors 5-9 should be telephoto (7.0mm)."""
        for i in range(5, 10):
            spec = L16_SENSOR_SPECS[i]
            assert spec.focal_length_mm == 7.0
            assert spec.focal_group == FocalGroup.TELEPHOTO
    
    def test_ultra_telephoto_sensors(self):
        """Sensors 10-15 should be ultra-telephoto (15.0mm)."""
        for i in range(10, 16):
            spec = L16_SENSOR_SPECS[i]
            assert spec.focal_length_mm == 15.0
            assert spec.focal_group == FocalGroup.ULTRA_TELEPHOTO


class TestSensorData:
    """Tests for SensorData dataclass."""
    
    def test_sensor_data_raw(self):
        """Test SensorData with raw Bayer data."""
        raw = np.zeros((3120, 4160), dtype=np.uint16)
        data = SensorData(sensor_id=0, raw_data=raw)
        
        assert data.sensor_id == 0
        assert data.shape == (3120, 4160)
        assert data.is_demosaiced is False
        # Default pattern is GBRG (for colour_demosaicing library compatibility)
        assert data.bayer_pattern == BayerPattern.GBRG
    
    def test_sensor_data_demosaiced(self):
        """Test SensorData with demosaiced RGB data."""
        rgb = np.zeros((3120, 4160, 3), dtype=np.float32)
        data = SensorData(sensor_id=0, raw_data=rgb)
        
        assert data.shape == (3120, 4160, 3)
        assert data.is_demosaiced is True


class TestCameraParams:
    """Tests for CameraParams dataclass."""
    
    def test_intrinsic_matrix(self):
        """Test intrinsic matrix construction."""
        params = CameraParams(
            sensor_id=0,
            focal_length_px=(3000.0, 3000.0),
            principal_point=(2080.0, 1560.0),
        )
        
        K = params.intrinsic_matrix
        assert K.shape == (3, 3)
        assert K[0, 0] == 3000.0  # fx
        assert K[1, 1] == 3000.0  # fy
        assert K[0, 2] == 2080.0  # cx
        assert K[1, 2] == 1560.0  # cy
        assert K[2, 2] == 1.0
    
    def test_extrinsic_matrix_none(self):
        """Test extrinsic matrix is None when rotation/translation missing."""
        params = CameraParams(
            sensor_id=0,
            focal_length_px=(3000.0, 3000.0),
            principal_point=(2080.0, 1560.0),
        )
        assert params.extrinsic_matrix is None
    
    def test_extrinsic_matrix(self):
        """Test extrinsic matrix construction."""
        rotation = np.eye(3)
        translation = np.array([1.0, 2.0, 3.0])
        
        params = CameraParams(
            sensor_id=0,
            focal_length_px=(3000.0, 3000.0),
            principal_point=(2080.0, 1560.0),
            rotation=rotation,
            translation=translation,
        )
        
        E = params.extrinsic_matrix
        assert E is not None
        assert E.shape == (4, 4)
        np.testing.assert_array_equal(E[:3, :3], rotation)
        np.testing.assert_array_equal(E[:3, 3], translation)
        assert E[3, 3] == 1.0


class TestDepthMap:
    """Tests for DepthMap dataclass."""
    
    def test_depth_map_creation(self):
        """Test creating a DepthMap."""
        depth = np.random.rand(480, 640).astype(np.float32)
        dm = DepthMap(data=depth)
        
        assert dm.shape == (480, 640)
        assert dm.unit == "relative"
    
    def test_depth_map_normalize(self):
        """Test depth map normalization."""
        depth = np.array([[10.0, 20.0], [30.0, 40.0]], dtype=np.float32)
        dm = DepthMap(data=depth, min_depth=10.0, max_depth=40.0)
        
        normalized = dm.normalize()
        assert normalized.unit == "relative"
        assert normalized.data.min() == pytest.approx(0.0)
        assert normalized.data.max() == pytest.approx(1.0)


class TestProcessingResult:
    """Tests for ProcessingResult dataclass."""
    
    def test_processing_result(self):
        """Test ProcessingResult creation."""
        image = np.zeros((1080, 1920, 3), dtype=np.float32)
        result = ProcessingResult(
            output_image=image,
            sensors_used=[0, 1, 2],
            processing_time_s=1.5,
        )
        
        assert result.shape == (1080, 1920, 3)
        assert result.resolution == (1920, 1080)
        assert len(result.sensors_used) == 3
        assert result.processing_time_s == 1.5


class TestEnums:
    """Tests for enum types."""
    
    def test_focal_groups(self):
        """Test FocalGroup enum values."""
        assert FocalGroup.WIDE.name == "WIDE"
        assert FocalGroup.TELEPHOTO.name == "TELEPHOTO"
        assert FocalGroup.ULTRA_TELEPHOTO.name == "ULTRA_TELEPHOTO"
    
    def test_bayer_patterns(self):
        """Test BayerPattern enum values."""
        patterns = [BayerPattern.RGGB, BayerPattern.BGGR, BayerPattern.GRBG, BayerPattern.GBRG]
        assert len(patterns) == 4
    
    def test_raw_formats(self):
        """Test RawFormat enum values."""
        assert RawFormat.RAW_PACKED_10BPP.name == "RAW_PACKED_10BPP"
        assert RawFormat.RAW_BAYER_JPEG.name == "RAW_BAYER_JPEG"
