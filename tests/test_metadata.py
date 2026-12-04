"""Tests for LRI metadata extraction."""

from __future__ import annotations

import numpy as np
import pytest


class TestGPSData:
    """Tests for GPSData class."""

    def test_gps_data_creation(self) -> None:
        """Test creating GPSData with coordinates."""
        from l16processor.lri.metadata import GPSData

        gps = GPSData(latitude=37.7749, longitude=-122.4194)
        assert gps.latitude == 37.7749
        assert gps.longitude == -122.4194
        assert gps.altitude is None

    def test_gps_data_with_altitude(self) -> None:
        """Test GPSData with altitude."""
        from l16processor.lri.metadata import GPSData

        gps = GPSData(latitude=37.7749, longitude=-122.4194, altitude=100.5)
        assert gps.altitude == 100.5

    def test_to_exif_format_north_east(self) -> None:
        """Test EXIF conversion for northern and eastern coordinates."""
        from l16processor.lri.metadata import GPSData

        gps = GPSData(latitude=37.7749, longitude=122.4194)
        exif = gps.to_exif_format()

        assert exif["GPSLatitudeRef"] == "N"
        assert exif["GPSLongitudeRef"] == "E"
        assert len(exif["GPSLatitude"]) == 3  # degrees, minutes, seconds
        assert len(exif["GPSLongitude"]) == 3

    def test_to_exif_format_south_west(self) -> None:
        """Test EXIF conversion for southern and western coordinates."""
        from l16processor.lri.metadata import GPSData

        gps = GPSData(latitude=-33.8688, longitude=-151.2093)
        exif = gps.to_exif_format()

        assert exif["GPSLatitudeRef"] == "S"
        assert exif["GPSLongitudeRef"] == "W"

    def test_to_exif_format_with_altitude(self) -> None:
        """Test EXIF conversion includes altitude."""
        from l16processor.lri.metadata import GPSData

        gps = GPSData(latitude=37.7749, longitude=-122.4194, altitude=100.5)
        exif = gps.to_exif_format()

        assert "GPSAltitude" in exif
        assert exif["GPSAltitudeRef"] == 0  # Above sea level


class TestExposureSettings:
    """Tests for ExposureSettings class."""

    def test_exposure_settings_creation(self) -> None:
        """Test creating ExposureSettings."""
        from l16processor.lri.metadata import ExposureSettings

        exposure = ExposureSettings(
            exposure_time=1 / 250,
            iso=400,
            aperture=2.8,
            focal_length=7.0,
        )
        assert exposure.exposure_time == pytest.approx(0.004, abs=0.001)
        assert exposure.iso == 400
        assert exposure.aperture == 2.8
        assert exposure.focal_length == 7.0

    def test_exposure_time_rational_fast_shutter(self) -> None:
        """Test rational format for fast shutter speeds."""
        from l16processor.lri.metadata import ExposureSettings

        exposure = ExposureSettings(
            exposure_time=1 / 1000,
            iso=100,
            aperture=4.0,
            focal_length=15.0,
        )
        rational = exposure.exposure_time_rational
        assert rational == (1, 1000)

    def test_exposure_time_rational_slow_shutter(self) -> None:
        """Test rational format for slow shutter speeds."""
        from l16processor.lri.metadata import ExposureSettings

        exposure = ExposureSettings(
            exposure_time=2.0,
            iso=100,
            aperture=11.0,
            focal_length=2.8,
        )
        rational = exposure.exposure_time_rational
        assert rational == (2, 1)


class TestLRIMetadata:
    """Tests for LRIMetadata class."""

    def test_metadata_creation(self) -> None:
        """Test creating LRIMetadata."""
        from l16processor.lri.metadata import LRIMetadata

        metadata = LRIMetadata(filename="test.lri", file_size=50000000)
        assert metadata.filename == "test.lri"
        assert metadata.file_size == 50000000
        assert metadata.device_model == "Light L16"
        assert metadata.device_manufacturer == "Light"

    def test_to_exif_dict_basic(self) -> None:
        """Test basic EXIF dictionary conversion."""
        from l16processor.lri.metadata import LRIMetadata

        metadata = LRIMetadata(
            filename="test.lri",
            file_size=50000000,
            software_version="1.2.3",
        )
        exif = metadata.to_exif_dict()

        assert exif["Make"] == "Light"
        assert exif["Model"] == "Light L16"
        assert exif["Software"] == "1.2.3"

    def test_to_exif_dict_with_exposure(self) -> None:
        """Test EXIF dictionary with exposure settings."""
        from l16processor.lri.metadata import ExposureSettings, LRIMetadata

        metadata = LRIMetadata(
            filename="test.lri",
            file_size=50000000,
            exposure=ExposureSettings(
                exposure_time=1 / 250,
                iso=400,
                aperture=2.8,
                focal_length=7.0,
            ),
        )
        exif = metadata.to_exif_dict()

        assert "ExposureTime" in exif
        assert exif["ISOSpeedRatings"] == 400
        assert "FNumber" in exif
        assert "FocalLength" in exif


class TestSensorInfo:
    """Tests for sensor information functions."""

    def test_get_sensor_focal_lengths(self) -> None:
        """Test getting focal lengths for all sensors."""
        from l16processor.lri.metadata import get_sensor_focal_lengths

        focal_lengths = get_sensor_focal_lengths()
        assert len(focal_lengths) == 16

        # Wide sensors (0-4)
        for i in range(5):
            assert focal_lengths[i] == 2.8

        # Standard sensors (5-9)
        for i in range(5, 10):
            assert focal_lengths[i] == 7.0

        # Telephoto sensors (10-15)
        for i in range(10, 16):
            assert focal_lengths[i] == 15.0

    def test_get_sensor_positions(self) -> None:
        """Test getting sensor positions."""
        from l16processor.lri.metadata import get_sensor_positions

        positions = get_sensor_positions()
        assert len(positions) == 16

        # All positions should be (x, y) tuples
        for sensor_id, pos in positions.items():
            assert 0 <= sensor_id <= 15
            assert len(pos) == 2
            x, y = pos
            assert isinstance(x, float)
            assert isinstance(y, float)


class TestCalibration:
    """Tests for calibration module."""

    def test_intrinsic_params_creation(self) -> None:
        """Test creating IntrinsicParams."""
        from l16processor.lri.calibration import IntrinsicParams

        intrinsics = IntrinsicParams(
            fx=2500.0,
            fy=2500.0,
            cx=2080.0,
            cy=1560.0,
        )
        assert intrinsics.fx == 2500.0
        assert intrinsics.fy == 2500.0
        assert intrinsics.cx == 2080.0
        assert intrinsics.cy == 1560.0

    def test_intrinsic_params_to_matrix(self) -> None:
        """Test converting intrinsics to matrix."""
        from l16processor.lri.calibration import IntrinsicParams

        intrinsics = IntrinsicParams(
            fx=2500.0,
            fy=2500.0,
            cx=2080.0,
            cy=1560.0,
        )
        K = intrinsics.to_matrix()

        assert K.shape == (3, 3)
        assert K[0, 0] == 2500.0  # fx
        assert K[1, 1] == 2500.0  # fy
        assert K[0, 2] == 2080.0  # cx
        assert K[1, 2] == 1560.0  # cy
        assert K[2, 2] == 1.0

    def test_distortion_vector(self) -> None:
        """Test getting distortion coefficients."""
        from l16processor.lri.calibration import IntrinsicParams

        intrinsics = IntrinsicParams(
            fx=2500.0,
            fy=2500.0,
            cx=2080.0,
            cy=1560.0,
            k1=0.1,
            k2=-0.2,
            p1=0.001,
            p2=-0.001,
            k3=0.05,
        )
        dist = intrinsics.distortion_vector()

        assert dist.shape == (5,)
        assert dist[0] == 0.1  # k1
        assert dist[1] == -0.2  # k2
        assert dist[2] == 0.001  # p1
        assert dist[3] == -0.001  # p2
        assert dist[4] == 0.05  # k3

    def test_extrinsic_params_creation(self) -> None:
        """Test creating ExtrinsicParams."""
        from l16processor.lri.calibration import ExtrinsicParams

        extrinsics = ExtrinsicParams()

        # Default is identity rotation and zero translation
        assert extrinsics.rotation.shape == (3, 3)
        assert extrinsics.translation.shape == (3,)
        assert np.allclose(extrinsics.rotation, np.eye(3))
        assert np.allclose(extrinsics.translation, np.zeros(3))

    def test_extrinsic_to_pose_matrix(self) -> None:
        """Test converting extrinsics to pose matrix."""
        from l16processor.lri.calibration import ExtrinsicParams

        extrinsics = ExtrinsicParams(
            rotation=np.eye(3),
            translation=np.array([1.0, 2.0, 3.0]),
        )
        pose = extrinsics.to_pose_matrix()

        assert pose.shape == (4, 4)
        assert np.allclose(pose[:3, :3], np.eye(3))
        assert np.allclose(pose[:3, 3], [1.0, 2.0, 3.0])
        assert pose[3, 3] == 1.0

    def test_extrinsic_from_pose_matrix(self) -> None:
        """Test creating extrinsics from pose matrix."""
        from l16processor.lri.calibration import ExtrinsicParams

        pose = np.eye(4)
        pose[:3, 3] = [10.0, 20.0, 30.0]

        extrinsics = ExtrinsicParams.from_pose_matrix(pose)

        assert np.allclose(extrinsics.rotation, np.eye(3))
        assert np.allclose(extrinsics.translation, [10.0, 20.0, 30.0])

    def test_sensor_calibration_creation(self) -> None:
        """Test creating SensorCalibration."""
        from l16processor.lri.calibration import (
            ExtrinsicParams,
            IntrinsicParams,
            SensorCalibration,
        )

        cal = SensorCalibration(
            sensor_id=5,
            focal_length_mm=7.0,
            intrinsics=IntrinsicParams(
                fx=2500.0, fy=2500.0, cx=2080.0, cy=1560.0
            ),
            extrinsics=ExtrinsicParams(),
        )

        assert cal.sensor_id == 5
        assert cal.focal_length_mm == 7.0
        assert cal.lens_shading is None

    def test_l16_calibration_get_sensor(self) -> None:
        """Test getting sensor from L16Calibration."""
        from l16processor.lri.calibration import (
            ExtrinsicParams,
            IntrinsicParams,
            L16Calibration,
            SensorCalibration,
        )

        calibration = L16Calibration()
        calibration.sensors.append(
            SensorCalibration(
                sensor_id=3,
                focal_length_mm=2.8,
                intrinsics=IntrinsicParams(
                    fx=2500.0, fy=2500.0, cx=2080.0, cy=1560.0
                ),
                extrinsics=ExtrinsicParams(),
            )
        )

        found = calibration.get_sensor(3)
        assert found is not None
        assert found.sensor_id == 3

        not_found = calibration.get_sensor(10)
        assert not_found is None

    def test_compute_stereo_baseline(self) -> None:
        """Test computing stereo baseline."""
        from l16processor.lri.calibration import (
            ExtrinsicParams,
            IntrinsicParams,
            SensorCalibration,
            compute_stereo_baseline,
        )

        cal1 = SensorCalibration(
            sensor_id=0,
            focal_length_mm=2.8,
            intrinsics=IntrinsicParams(
                fx=2500.0, fy=2500.0, cx=2080.0, cy=1560.0
            ),
            extrinsics=ExtrinsicParams(translation=np.array([0.0, 0.0, 0.0])),
        )

        cal2 = SensorCalibration(
            sensor_id=1,
            focal_length_mm=2.8,
            intrinsics=IntrinsicParams(
                fx=2500.0, fy=2500.0, cx=2080.0, cy=1560.0
            ),
            extrinsics=ExtrinsicParams(translation=np.array([10.0, 0.0, 0.0])),
        )

        baseline = compute_stereo_baseline(cal1, cal2)
        assert baseline == pytest.approx(10.0)

    def test_select_stereo_pairs(self) -> None:
        """Test selecting stereo pairs."""
        from l16processor.lri.calibration import (
            ExtrinsicParams,
            IntrinsicParams,
            L16Calibration,
            SensorCalibration,
            select_stereo_pairs,
        )

        calibration = L16Calibration()

        # Add three sensors with same focal length
        for i, tx in enumerate([0.0, 10.0, 30.0]):
            calibration.sensors.append(
                SensorCalibration(
                    sensor_id=i,
                    focal_length_mm=2.8,
                    intrinsics=IntrinsicParams(
                        fx=2500.0, fy=2500.0, cx=2080.0, cy=1560.0
                    ),
                    extrinsics=ExtrinsicParams(
                        translation=np.array([tx, 0.0, 0.0])
                    ),
                )
            )

        pairs = select_stereo_pairs(calibration, min_baseline=5.0)

        # Should find pairs with baselines >= 5mm
        assert len(pairs) >= 1
        # Pairs should be sorted by baseline (largest first)
        baselines = [p[2] for p in pairs]
        assert baselines == sorted(baselines, reverse=True)
