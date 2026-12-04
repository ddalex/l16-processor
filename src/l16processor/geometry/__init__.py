"""Unified multi-view geometry for Light L16 camera arrays.

Provides:
- CameraRig / CameraView: consistent calibrated intrinsics, SE(3) poses,
  periscope mirror kinematics, epipolar matrices, and serialization.
- Bundle adjustment: prior-regularized multi-view optimization refining
  extrinsics and 3D feature landmarks across all sensors in a focal group.
- Epipolar filtering: projects/gates dense optical flow along calibrated
  epipolar lines and converts epipolar parallax to metric depth.
"""

from __future__ import annotations

from l16processor.geometry.bundle_adjust import (
    BundleAdjustmentConfig,
    BundleAdjustmentResult,
    bundle_adjust_from_observations,
    bundle_adjust_rig,
)
from l16processor.geometry.epipolar import (
    epipolar_filter_flow,
    epipolar_flow_to_depth,
)
from l16processor.geometry.rig import (
    PREFERRED_REFERENCE_CAMERAS,
    CameraRig,
    CameraView,
    build_camera_rig,
    skew_symmetric,
)

__all__ = [
    "PREFERRED_REFERENCE_CAMERAS",
    "BundleAdjustmentConfig",
    "BundleAdjustmentResult",
    "CameraRig",
    "CameraView",
    "build_camera_rig",
    "bundle_adjust_from_observations",
    "bundle_adjust_rig",
    "epipolar_filter_flow",
    "epipolar_flow_to_depth",
    "skew_symmetric",
]
