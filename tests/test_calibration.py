"""Tests for CalibrationDB and related classes."""

import pytest
from pathlib import Path
from l16processor.lri.calibration import CalibrationDB, SensorCalibrationData
from l16processor.lri.proto import (
    ColorCalibrationData,
    GeometricCalibrationEntry,
    Matrix3x3F,
    VignettingCalibration,
)

def test_sensor_calibration_data_get_color_cal():
    """Test get_color_cal with fallback."""
    cal1 = ColorCalibrationData(illuminant=1)
    cal2 = ColorCalibrationData(illuminant=2)
    
    sensor_cal = SensorCalibrationData(
        camera_id=0,
        color_cals=[cal1, cal2]
    )
    
    # Match
    assert sensor_cal.get_color_cal(1) == cal1
    assert sensor_cal.get_color_cal(2) == cal2
    
    # Fallback to first if no match
    assert sensor_cal.get_color_cal(3) == cal1
    
    # None if empty
    empty_cal = SensorCalibrationData(camera_id=0)
    assert empty_cal.get_color_cal(1) is None

def test_sensor_calibration_data_get_geometry_at_focus():
    """Test get_geometry_at_focus selects closest entry."""
    entry1 = GeometricCalibrationEntry(focus_distance=1000.0)
    entry2 = GeometricCalibrationEntry(focus_distance=5000.0)
    
    sensor_cal = SensorCalibrationData(
        camera_id=0,
        geometry=[entry1, entry2]
    )
    
    assert sensor_cal.get_geometry_at_focus(1200.0) == entry1
    assert sensor_cal.get_geometry_at_focus(4000.0) == entry2
    assert sensor_cal.get_geometry_at_focus(0.0) == entry1
    
    # None if empty
    empty_cal = SensorCalibrationData(camera_id=0)
    assert empty_cal.get_geometry_at_focus(1000.0) is None

@pytest.mark.skipif(not Path("lightcal/calibration.lri").exists(), reason="calibration.lri not found")
def test_calibration_db_load_from_lri():
    """Test loading CalibrationDB from the actual calibration.lri file."""
    db = CalibrationDB.load_from_lri("lightcal/calibration.lri")
    
    # Expect 16 sensors
    assert len(db.sensors) == 16
    
    # Check sensor 5 (telephoto)
    s5 = db.get_sensor(5)
    assert s5 is not None
    assert s5.camera_id == 5
    
    # Based on our previous debug run, we know some properties
    # Block 0 has geometry, Block 3 has color cals
    assert len(s5.geometry) > 0
    assert len(s5.color_cals) > 0
    
    # Test get_sensor
    assert db.get_sensor(99) is None
