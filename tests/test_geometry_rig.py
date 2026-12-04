"""Tests for unified CameraRig, mirror kinematics, and epipolar geometry."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from l16processor.core.types import FocalGroup
from l16processor.fusion.mirror import (
    compute_effective_extrinsics,
    compute_mirror_angle,
    get_camera_extrinsics,
)
from l16processor.geometry.epipolar import epipolar_filter_flow, epipolar_flow_to_depth
from l16processor.geometry.rig import CameraRig, CameraView, build_camera_rig
from l16processor.lri.calibration import CalibrationDB, SensorCalibrationData
from l16processor.lri.proto import (
    GeometricCalibrationEntry,
    Matrix3x3F,
    MirrorActuatorMappingInfo,
    MirrorSystemInfo,
)


@dataclass
class _DummySensor:
    camera_id: int
    focal_group: FocalGroup
    rgb_image: np.ndarray
    lens_position: int = 8500
    mirror_position: int = 0
    is_monochrome: bool = False
    analog_gain: float = 1.0
    digital_gain: float = 1.0


def test_mirror_polynomial_and_householder_orthogonality() -> None:
    """Verify 6-term mirror actuator polynomial and Householder reflection orthogonality."""
    mapping = MirrorActuatorMappingInfo(
        transformation_type=0,
        actuator_length_offset=658.0,
        actuator_length_scale=173.928146,
        mirror_angle_offset=40.9950676,
        mirror_angle_scale=3.25743699,
        coeffs=[0.0, 0.0, 1.0, 0.007282727, -1.00001979, -0.005826182],
    )
    angle_center = compute_mirror_angle(658.0, mapping)
    assert np.isclose(angle_center, 40.9950676 + 0.005826182 * 3.25743699, atol=1e-4)

    ms = MirrorSystemInfo(
        real_camera_location=(18.65, 7.36, -5.64),
        real_camera_orientation=Matrix3x3F(
            data=[-0.3618, 0.4929, 0.7913, -0.4682, 0.6379, -0.6115, -0.8062, -0.5917, 0.0]
        ),
        rotation_axis=(0.6584, 0.7500, -0.0633),
        point_on_rotation_axis=(26.41, 0.90, -1.46),
        mirror_normal_at_zero_degrees=(0.8112, -0.5848, -0.0041),
        flip_img_around_x=False,
    )
    R_eff, t_eff = compute_effective_extrinsics(ms, angle_center)
    assert R_eff.shape == (3, 3)
    assert t_eff.shape == (3,)
    assert np.allclose(R_eff.T @ R_eff, np.eye(3), atol=1e-6)
    assert np.isclose(np.linalg.det(R_eff), 1.0, atol=1e-6)
    # Reflected optical axis should point predominantly forward (+Z)
    assert R_eff[2, 2] > 0.85

    entry = GeometricCalibrationEntry(fx=8290.0, mirror_system=ms, mirror_actuator=mapping)
    R_get, t_get = get_camera_extrinsics(entry, mirror_hall_code=658)
    assert np.allclose(R_get, R_eff, atol=1e-5)
    assert np.allclose(t_get, t_eff, atol=1e-5)


def test_camera_rig_se3_and_epipolar_constraint() -> None:
    """Verify CameraRig relative poses, cam0 origin handling, and Fundamental matrix constraint."""
    K0 = np.array([[500.0, 0.0, 160.0], [0.0, 500.0, 120.0], [0.0, 0.0, 1.0]])
    K1 = K0.copy()
    theta = np.radians(2.0)
    R1 = np.array(
        [
            [np.cos(theta), 0.0, np.sin(theta)],
            [0.0, 1.0, 0.0],
            [-np.sin(theta), 0.0, np.cos(theta)],
        ]
    )
    img = np.zeros((240, 320, 3), dtype=np.float32)
    v0 = CameraView(0, FocalGroup.WIDE, img, False, K0, np.eye(3), np.zeros(3))
    v1 = CameraView(1, FocalGroup.WIDE, img, False, K1, R1, np.array([40.0, 5.0, 0.0]))
    rig = CameraRig(views=[v0, v1], reference_idx=0)

    R_rel, t_rel = rig.relative_pose(0, 1)
    R_back, t_back = rig.relative_pose(1, 0)
    assert np.allclose(R_back @ R_rel, np.eye(3), atol=1e-9)
    assert np.allclose(R_back @ t_rel + t_back, np.zeros(3), atol=1e-9)

    # Project 3D world points and verify x1^T F x0 == 0
    pts_w = np.array([[100.0, -50.0, 1000.0], [-200.0, 120.0, 1500.0], [0.0, 0.0, 800.0]])
    F_01 = rig.fundamental_matrix(0, 1)
    for X in pts_w:
        p0 = v0.K @ (v0.R_w2c @ X + v0.t_w2c)
        p0 /= p0[2]
        p1 = v1.K @ (v1.R_w2c @ X + v1.t_w2c)
        p1 /= p1[2]
        assert abs(float(p1 @ F_01 @ p0)) < 1e-8


def test_build_camera_rig_cam0_origin() -> None:
    """cam0 has R=I, t=0 in factory calibration and must stay calibration-eligible."""
    intr0 = GeometricCalibrationEntry(focus_hall_code=8500.0, fx=3377.0, fy=3377.0, cx=160.0, cy=120.0)
    extr0 = GeometricCalibrationEntry(focus_hall_code=0.0, fx=0.0, rotation=Matrix3x3F(), translation=(0.0, 0.0, 0.0))

    intr2 = GeometricCalibrationEntry(focus_hall_code=9700.0, fx=3376.0, fy=3376.0, cx=160.0, cy=120.0)
    extr2 = GeometricCalibrationEntry(
        focus_hall_code=0.0,
        fx=0.0,
        rotation=Matrix3x3F(data=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]),
        translation=(-10.0, 20.0, 0.0),
    )

    calib_db = CalibrationDB(
        sensors={
            0: SensorCalibrationData(camera_id=0, geometry=[intr0, extr0]),
            2: SensorCalibrationData(camera_id=2, geometry=[intr2, extr2]),
        }
    )
    img = np.ones((240, 320, 3), dtype=np.float32) * 0.5
    s0 = _DummySensor(camera_id=0, focal_group=FocalGroup.WIDE, rgb_image=img)
    s2 = _DummySensor(camera_id=2, focal_group=FocalGroup.WIDE, rgb_image=img)

    rig = build_camera_rig([s0, s2], calib_db=calib_db, undistort=False)
    # cam2 preferred reference first, cam0 second with baseline sqrt(10^2 + 20^2)
    assert rig.views[0].camera_id == 2
    assert rig.views[1].camera_id == 0
    assert rig.views[1].has_calibration is True
    assert np.isclose(rig.baselines_mm()[1], np.hypot(10.0, 20.0), atol=1e-5)


def test_epipolar_filter_flow_and_depth() -> None:
    """Epipolar flow filter rejects off-epipolar noise and triangulates exact metric depth."""
    h, w = 64, 64
    K = np.array([[400.0, 0.0, 32.0], [0.0, 400.0, 32.0], [0.0, 0.0, 1.0]])
    R_rel = np.eye(3)
    # Baseline along +X in ref -> P_sec = P_ref + [-40, 0, 0] => shift dx = -40 * 400 / Z
    t_rel = np.array([-40.0, 0.0, 0.0])
    z_true = 1000.0
    dx_true = -40.0 * 400.0 / z_true  # -16.0 px

    flow = np.zeros((h, w, 2), dtype=np.float32)
    flow[..., 0] = dx_true
    flow[..., 1] = 0.5  # slight vertical noise (< threshold -> projected back to 0)
    # Corrupt top-left quadrant with large off-epipolar error
    flow[:16, :16, 1] = 12.0

    filtered, valid = epipolar_filter_flow(flow, K, K, R_rel, t_rel, max_epipolar_err_px=2.0)
    assert not np.any(valid[:16, :16])
    assert np.all(valid[20:, 20:])
    assert np.allclose(filtered[20:, 20:, 1], 0.0, atol=1e-5)
    assert np.allclose(filtered[20:, 20:, 0], dx_true, atol=1e-5)

    depth_mm, conf = epipolar_flow_to_depth(flow, K, K, R_rel, t_rel)
    assert np.allclose(depth_mm[20:, 20:], z_true, rtol=1e-3)
    assert np.all(conf[20:, 20:] > 0.9)
