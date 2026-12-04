"""Periscope mirror kinematics for Light L16 folded-optics sensors (70mm & 150mm).

Computes mirror tilt angle from actuator Hall codes via the calibrated
polynomial model and applies Householder reflection to obtain the effective
virtual camera pose (R_eff, t_eff) in the L16 calibration coordinate frame.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from l16processor.lri.proto import (
        GeometricCalibrationEntry,
        MirrorActuatorMappingInfo,
        MirrorSystemInfo,
    )


def compute_mirror_angle(
    hall_code: float,
    mapping: MirrorActuatorMappingInfo,
) -> float:
    """Compute mirror angle in degrees from actuator Hall code.

    Evaluates the calibrated conic/quadratic model stored in
    ``MirrorActuatorMappingInfo``:
      ``x = (hall_code - actuator_length_offset) / actuator_length_scale``
      ``angle = mirror_angle_offset + y * mirror_angle_scale``
    where the 6-element ``coeffs`` encodes:
      ``c0 * y^2 + c1 * x * y + c2 * y + c3 * x^2 + c4 * x + c5 = 0``.
    Falls back to linear mapping ``y = x`` when coefficients are absent or
    degenerate.
    """
    length_scale = mapping.actuator_length_scale
    if abs(length_scale) < 1e-9:
        length_scale = 1.0

    x = (float(hall_code) - float(mapping.actuator_length_offset)) / float(length_scale)
    coeffs = mapping.coeffs

    y = x
    if coeffs and len(coeffs) >= 6:
        c0, c1, c2, c3, c4, c5 = (float(v) for v in coeffs[:6])
        a_q = c0
        b_q = c1 * x + c2
        c_q = c3 * x * x + c4 * x + c5
        if abs(a_q) < 1e-12:
            if abs(b_q) > 1e-9:
                y = -c_q / b_q
        else:
            disc = b_q * b_q - 4.0 * a_q * c_q
            if disc >= 0.0:
                sqrt_d = math.sqrt(disc)
                r1 = (-b_q + sqrt_d) / (2.0 * a_q)
                r2 = (-b_q - sqrt_d) / (2.0 * a_q)
                y = r1 if abs(r1 - x) <= abs(r2 - x) else r2
    elif coeffs and len(coeffs) == 3:
        c0, c1, c2 = (float(v) for v in coeffs)
        y = c0 * x * x + c1 * x + c2

    return float(mapping.mirror_angle_offset) + y * float(mapping.mirror_angle_scale)


def compute_effective_extrinsics(
    mirror_system: MirrorSystemInfo,
    mirror_angle_deg: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute effective camera-to-world rotation and translation after reflection.

    Args:
        mirror_system: Static physical properties of the periscope mirror.
        mirror_angle_deg: Mirror tilt angle in degrees.

    Returns:
        Tuple ``(R_eff, t_eff)`` with ``R_eff`` shape ``(3, 3)`` float64
        (proper rotation with ``det == +1``) and ``t_eff`` shape ``(3,)``
        float64 in mm.
    """
    n0 = np.array(mirror_system.mirror_normal_at_zero_degrees, dtype=np.float64)
    n0_norm = float(np.linalg.norm(n0))
    if n0_norm < 1e-9:
        raise ValueError("Mirror normal at zero degrees is zero")
    n0 = n0 / n0_norm

    axis = np.array(mirror_system.rotation_axis, dtype=np.float64)
    axis_norm = float(np.linalg.norm(axis))
    if axis_norm < 1e-9:
        raise ValueError("Mirror rotation axis is zero")
    axis = axis / axis_norm

    # Rodrigues rotation of the zero-degree mirror normal around rotation_axis
    theta = math.radians(float(mirror_angle_deg))
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    K_axis = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ],
        dtype=np.float64,
    )
    R_tilt = np.eye(3, dtype=np.float64) + sin_t * K_axis + (1.0 - cos_t) * (K_axis @ K_axis)

    n_tilt = R_tilt @ n0
    n_tilt = n_tilt / np.linalg.norm(n_tilt)

    # Householder reflection across mirror plane
    R_reflect = np.eye(3, dtype=np.float64) - 2.0 * np.outer(n_tilt, n_tilt)

    R_cam = np.array(mirror_system.real_camera_orientation.to_numpy(), dtype=np.float64)

    # Mirror reflection inverts handedness (det = -1). Sensor readout/ISP compensates
    # the mirror parity flip: flip_img_around_x=True maps to Y-axis parity in cam coords,
    # flip_img_around_x=False maps to X-axis parity, yielding det(R_eff) = +1.
    R_flip = (
        np.diag([1.0, -1.0, 1.0])
        if mirror_system.flip_img_around_x
        else np.diag([-1.0, 1.0, 1.0])
    )
    R_eff = R_reflect @ R_cam @ R_flip

    # Re-orthogonalize via SVD to prevent floating-point drift
    u, _, vt = np.linalg.svd(R_eff)
    R_eff = u @ vt
    if np.linalg.det(R_eff) < 0:
        u[:, -1] *= -1.0
        R_eff = u @ vt

    # Reflect camera optical center across the mirror plane
    p_cam = np.array(mirror_system.real_camera_location, dtype=np.float64)
    p0 = np.array(mirror_system.point_on_rotation_axis, dtype=np.float64)
    dist_to_plane = float(np.dot(p_cam - p0, n_tilt))
    t_eff = p_cam - 2.0 * dist_to_plane * n_tilt

    return R_eff, t_eff


def has_valid_mirror_model(entry: GeometricCalibrationEntry | None) -> bool:
    """Return True if calibration entry contains a usable mirror model."""
    if entry is None or entry.mirror_system is None or entry.mirror_actuator is None:
        return False
    n0 = np.asarray(entry.mirror_system.mirror_normal_at_zero_degrees, dtype=np.float64)
    ax = np.asarray(entry.mirror_system.rotation_axis, dtype=np.float64)
    return float(np.linalg.norm(n0)) > 1e-6 and float(np.linalg.norm(ax)) > 1e-6


def get_camera_extrinsics(
    entry: GeometricCalibrationEntry,
    mirror_hall_code: int = 0,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Get effective rotation and translation for a sensor in calibration frame.

    Automatically handles periscope mirror-based cameras (70mm/150mm) by
    evaluating the actuator polynomial and Householder reflection.
    """
    if has_valid_mirror_model(entry):
        assert entry.mirror_system is not None and entry.mirror_actuator is not None
        angle = compute_mirror_angle(float(mirror_hall_code), entry.mirror_actuator)
        return compute_effective_extrinsics(entry.mirror_system, angle)

    R = np.array(entry.rotation.to_numpy(), dtype=np.float64)
    t = np.array(entry.translation, dtype=np.float64)
    return R, t
