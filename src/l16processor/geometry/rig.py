"""Unified multi-view CameraRig representation for Light L16 sensor groups."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from l16processor.core.logging import get_logger
from l16processor.core.types import FocalGroup
from l16processor.fusion.mirror import get_camera_extrinsics, has_valid_mirror_model

if TYPE_CHECKING:
    from l16processor.lri.calibration import CalibrationDB

logger = get_logger(__name__)

PREFERRED_REFERENCE_CAMERAS: dict[FocalGroup, int] = {
    FocalGroup.WIDE: 2,              # A3
    FocalGroup.TELEPHOTO: 8,         # B4 (central)
    FocalGroup.ULTRA_TELEPHOTO: 12,  # C3
}

DEFAULT_FOCAL_PX: dict[FocalGroup, float] = {
    FocalGroup.WIDE: 3376.0,
    FocalGroup.TELEPHOTO: 8290.0,
    FocalGroup.ULTRA_TELEPHOTO: 18500.0,
}


def skew_symmetric(v: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return 3x3 skew-symmetric matrix [v]_x for cross product v x u = [v]_x @ u."""
    return np.array(
        [
            [0.0, -float(v[2]), float(v[1])],
            [float(v[2]), 0.0, -float(v[0])],
            [-float(v[1]), float(v[0]), 0.0],
        ],
        dtype=np.float64,
    )


@dataclass
class CameraView:
    """Single calibrated camera view in a multi-view L16 rig.

    Pose convention (camera-to-world, world = reference camera frame):
        ``P_world = R_c2w @ P_cam + t_c2w``
        ``P_cam   = R_w2c @ P_world + t_w2c``
    where ``t_c2w`` is the camera optical center in world mm.
    """

    camera_id: int
    focal_group: FocalGroup
    image: NDArray[np.float32]  # (H, W, 3) float32 sRGB [0, 1]
    is_monochrome: bool
    K: NDArray[np.float64]      # (3, 3) post-undistort intrinsic matrix
    R_c2w: NDArray[np.float64]  # (3, 3) camera-to-world rotation
    t_c2w: NDArray[np.float64]  # (3,) camera center in world frame (mm)
    relative_brightness: float = 1.0
    total_gain: float = 1.0
    rotated_180: bool = False
    has_calibration: bool = True

    @property
    def height(self) -> int:
        return int(self.image.shape[0])

    @property
    def width(self) -> int:
        return int(self.image.shape[1])

    @property
    def R_w2c(self) -> NDArray[np.float64]:
        """World-to-camera rotation."""
        return self.R_c2w.T

    @property
    def t_w2c(self) -> NDArray[np.float64]:
        """World-to-camera translation (mm)."""
        return -self.R_c2w.T @ self.t_c2w

    @property
    def projection_matrix(self) -> NDArray[np.float64]:
        """3x4 projection matrix P = K [R_w2c | t_w2c]."""
        Rt = np.hstack([self.R_w2c, self.t_w2c.reshape(3, 1)])
        return self.K @ Rt

    def copy_with_pose(
        self,
        R_c2w: NDArray[np.float64],
        t_c2w: NDArray[np.float64],
    ) -> CameraView:
        """Return shallow copy sharing image buffer with updated pose."""
        return CameraView(
            camera_id=self.camera_id,
            focal_group=self.focal_group,
            image=self.image,
            is_monochrome=self.is_monochrome,
            K=self.K.copy(),
            R_c2w=np.array(R_c2w, dtype=np.float64),
            t_c2w=np.array(t_c2w, dtype=np.float64).reshape(3),
            relative_brightness=self.relative_brightness,
            total_gain=self.total_gain,
            rotated_180=self.rotated_180,
            has_calibration=self.has_calibration,
        )


@dataclass
class CameraRig:
    """Multi-view calibrated camera rig for a single L16 capture or focal group."""

    views: list[CameraView] = field(default_factory=list)
    reference_idx: int = 0

    def __post_init__(self) -> None:
        if self.views and not (0 <= self.reference_idx < len(self.views)):
            raise ValueError(f"Invalid reference_idx={self.reference_idx} for {len(self.views)} views")

    @property
    def reference_view(self) -> CameraView:
        return self.views[self.reference_idx]

    def relative_pose(
        self,
        src_idx: int,
        dst_idx: int,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Relative rigid transform from src camera frame to dst camera frame.

        Satisfies ``P_dst = R_rel @ P_src + t_rel``.
        """
        src = self.views[src_idx]
        dst = self.views[dst_idx]
        R_rel = dst.R_w2c @ src.R_c2w
        t_rel = dst.R_w2c @ (src.t_c2w - dst.t_c2w)
        return R_rel, t_rel

    def homography_at_infinity(self, src_idx: int, dst_idx: int) -> NDArray[np.float64]:
        """Infinite-depth planar homography mapping src pixels -> dst pixels."""
        src = self.views[src_idx]
        dst = self.views[dst_idx]
        R_rel, _ = self.relative_pose(src_idx, dst_idx)
        H = dst.K @ R_rel @ np.linalg.inv(src.K)
        if abs(H[2, 2]) > 1e-12:
            H = H / H[2, 2]
        return H

    def essential_matrix(self, src_idx: int, dst_idx: int) -> NDArray[np.float64]:
        """Essential matrix E satisfying ``x_dst^T @ E @ x_src = 0``."""
        R_rel, t_rel = self.relative_pose(src_idx, dst_idx)
        return skew_symmetric(t_rel) @ R_rel

    def fundamental_matrix(self, src_idx: int, dst_idx: int) -> NDArray[np.float64]:
        """Fundamental matrix F satisfying ``u_dst^T @ F @ u_src = 0``."""
        src = self.views[src_idx]
        dst = self.views[dst_idx]
        E = self.essential_matrix(src_idx, dst_idx)
        return np.linalg.inv(dst.K).T @ E @ np.linalg.inv(src.K)

    def epipolar_lines(
        self,
        pts_src: NDArray[np.float64],
        src_idx: int,
        dst_idx: int,
    ) -> NDArray[np.float64]:
        """Compute normalized epipolar lines (a, b, c) in dst for pts_src (N, 2)."""
        F = self.fundamental_matrix(src_idx, dst_idx)
        ones = np.ones((pts_src.shape[0], 1), dtype=np.float64)
        pts_h = np.hstack([pts_src.astype(np.float64), ones])  # (N, 3)
        lines = (F @ pts_h.T).T  # (N, 3)
        norms = np.hypot(lines[:, 0], lines[:, 1])
        safe_norms = np.where(norms > 1e-12, norms, 1.0)[:, None]
        return lines / safe_norms

    def baselines_mm(self) -> list[float]:
        """Euclidean distance (mm) from each view center to the reference camera."""
        t_ref = self.reference_view.t_c2w
        return [float(np.linalg.norm(v.t_c2w - t_ref)) for v in self.views]

    def secondary_baselines_mm(self) -> list[float]:
        """Baselines (mm) for all views excluding ``reference_idx``."""
        t_ref = self.reference_view.t_c2w
        return [
            float(np.linalg.norm(v.t_c2w - t_ref))
            for i, v in enumerate(self.views)
            if i != self.reference_idx
        ]

    def scaled(self, scale: float) -> CameraRig:
        """Return a copy of the rig with intrinsics scaled by ``scale`` (images unchanged)."""
        views_scaled = []
        for v in self.views:
            K_s = v.K.copy()
            K_s[0, 0] *= scale
            K_s[1, 1] *= scale
            K_s[0, 2] *= scale
            K_s[1, 2] *= scale
            views_scaled.append(
                CameraView(
                    camera_id=v.camera_id,
                    focal_group=v.focal_group,
                    image=v.image,
                    is_monochrome=v.is_monochrome,
                    K=K_s,
                    R_c2w=v.R_c2w.copy(),
                    t_c2w=v.t_c2w.copy(),
                    relative_brightness=v.relative_brightness,
                    total_gain=v.total_gain,
                    rotated_180=v.rotated_180,
                    has_calibration=v.has_calibration,
                )
            )
        return CameraRig(views=views_scaled, reference_idx=self.reference_idx)

    def to_dict(self) -> dict[str, Any]:
        """Serialize rig intrinsics and extrinsics (without image arrays) to JSON-ready dict."""
        return {
            "reference_idx": self.reference_idx,
            "views": [
                {
                    "camera_id": v.camera_id,
                    "focal_group": v.focal_group.name,
                    "height": v.height,
                    "width": v.width,
                    "is_monochrome": v.is_monochrome,
                    "K": v.K.tolist(),
                    "R_c2w": v.R_c2w.tolist(),
                    "t_c2w": v.t_c2w.tolist(),
                    "relative_brightness": v.relative_brightness,
                    "total_gain": v.total_gain,
                    "rotated_180": v.rotated_180,
                    "has_calibration": v.has_calibration,
                }
                for v in self.views
            ],
        }

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        images_by_cam_id: dict[int, NDArray[np.float32]],
    ) -> CameraRig:
        """Reconstruct CameraRig from serialized dict and image map."""
        views: list[CameraView] = []
        for entry in data["views"]:
            cid = int(entry["camera_id"])
            img = images_by_cam_id.get(cid)
            if img is None:
                h, w = int(entry["height"]), int(entry["width"])
                img = np.zeros((h, w, 3), dtype=np.float32)
            views.append(
                CameraView(
                    camera_id=cid,
                    focal_group=FocalGroup[entry["focal_group"]],
                    image=img,
                    is_monochrome=bool(entry["is_monochrome"]),
                    K=np.array(entry["K"], dtype=np.float64),
                    R_c2w=np.array(entry["R_c2w"], dtype=np.float64),
                    t_c2w=np.array(entry["t_c2w"], dtype=np.float64),
                    relative_brightness=float(entry.get("relative_brightness", 1.0)),
                    total_gain=float(entry.get("total_gain", 1.0)),
                    rotated_180=bool(entry.get("rotated_180", False)),
                    has_calibration=bool(entry.get("has_calibration", True)),
                )
            )
        return cls(views=views, reference_idx=int(data.get("reference_idx", 0)))


def _effective_K_after_undistort(
    geo: Any | None,
    img_shape: tuple[int, int],
    focal_group: FocalGroup,
    target_fx: float | None,
) -> NDArray[np.float64]:
    """Compute effective 3x3 intrinsic matrix accounting for undistortion zoom."""
    h, w = img_shape
    if geo is None or geo.fx <= 0:
        f_default = DEFAULT_FOCAL_PX.get(focal_group, 3376.0)
        return np.array(
            [[f_default, 0.0, w / 2.0], [0.0, f_default, h / 2.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    fx = float(geo.fx)
    fy = float(geo.fy) if geo.fy > 0 else fx
    cx = float(geo.cx)
    cy = float(geo.cy)

    dist = getattr(geo, "distortion", None)
    if dist is not None and target_fx is not None and target_fx > 0:
        scale = float(target_fx) / fx
        dist_cx = float(getattr(dist, "center_x", cx))
        dist_cy = float(getattr(dist, "center_y", cy))
        fx = fx * scale
        fy = fy * scale
        cx = dist_cx + (cx - dist_cx) * scale
        cy = dist_cy + (cy - dist_cy) * scale

    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)


def build_camera_rig(
    sensors: list[Any],
    calib_db: CalibrationDB | None = None,
    reference_cam_id: int | None = None,
    undistort: bool = True,
    normalize_focal: bool = True,
    use_cuda: bool = False,
) -> CameraRig:
    """Build a unified CameraRig in the reference camera's coordinate frame.

    Handles:
      - Selecting and ordering the reference camera (index 0).
      - Per-capture focus-dependent intrinsics and factory extrinsics.
      - Periscope mirror kinematics for 70mm/150mm sensors.
      - ``cam0`` as calibration coordinate origin (``R=I, t=0``).
      - Native L16 polynomial/CRA undistortion with consistent ``K`` scaling.
    """
    from l16processor.fusion.lens_correction import (
        L16LensProfiles,
        undistort_batch,
        undistort_image,
    )

    valid_sensors = [s for s in sensors if getattr(s, "rgb_image", None) is not None]
    if not valid_sensors:
        raise ValueError("No sensors with rgb_image available to build CameraRig")

    focal_group: FocalGroup = valid_sensors[0].focal_group
    pref_id = (
        reference_cam_id
        if reference_cam_id is not None
        else PREFERRED_REFERENCE_CAMERAS.get(focal_group)
    )

    ordered = list(valid_sensors)
    if pref_id is not None:
        for i, s in enumerate(ordered):
            if s.camera_id == pref_id:
                if i != 0:
                    ordered[0], ordered[i] = ordered[i], ordered[0]
                break

    sensor_geos = []
    if calib_db is not None:
        for s in ordered:
            cal_data = calib_db.get_sensor(s.camera_id)
            geo = (
                cal_data.get_geometry_for_capture(getattr(s, "lens_position", 0))
                if cal_data is not None
                else None
            )
            sensor_geos.append(geo)
    else:
        sensor_geos = [None] * len(ordered)

    has_calib = any(g is not None and g.fx > 0 for g in sensor_geos)
    valid_fx = [float(g.fx) for g in sensor_geos if g is not None and g.fx > 0]
    target_fx = float(np.median(valid_fx)) if (normalize_focal and valid_fx) else None

    # Undistort images
    images: list[NDArray[np.float32]] = []
    if undistort:
        if has_calib:
            for s, geo in zip(ordered, sensor_geos):
                img = np.asarray(s.rgb_image, dtype=np.float32)
                if geo is not None and getattr(geo, "distortion", None) is not None:
                    img = undistort_image(
                        img,
                        geo.distortion,
                        use_cuda=use_cuda,
                        target_fx=target_fx,
                        source_fx=float(geo.fx) if geo.fx > 0 else None,
                    )
                images.append(np.asarray(img, dtype=np.float32))
        else:
            lens_profile = L16LensProfiles.get_profile(focal_group)
            images = undistort_batch(
                [np.asarray(s.rgb_image, dtype=np.float32) for s in ordered],
                lens_profile,
            )
    else:
        images = [np.asarray(s.rgb_image, dtype=np.float32) for s in ordered]

    # Collect raw poses in calibration global frame (cam0 origin)
    raw_R: list[NDArray[np.float64]] = []
    raw_t: list[NDArray[np.float64]] = []
    cam_calib_ok: list[bool] = []

    for s, geo in zip(ordered, sensor_geos):
        if geo is not None and geo.fx > 0:
            mirror_hc = int(getattr(s, "mirror_position", 0))
            if has_valid_mirror_model(geo):
                R_i, t_i = get_camera_extrinsics(geo, mirror_hc)
                cam_calib_ok.append(True)
            else:
                # L16 non-mirror factory extrinsics store w2c (P_cam = R_w2c @ P_w + t_w2c).
                # Convert to CameraView's c2w convention so epipolar lines & poses match.
                R_w2c = (
                    np.array(geo.rotation.to_numpy(), dtype=np.float64)
                    if geo.rotation.data
                    else np.eye(3, dtype=np.float64)
                )
                t_w2c = np.array(geo.translation, dtype=np.float64).reshape(3)
                R_i = R_w2c.T
                t_i = -R_i @ t_w2c
                cam_calib_ok.append(True)
            raw_R.append(R_i)
            raw_t.append(t_i.reshape(3))
        else:
            raw_R.append(np.eye(3, dtype=np.float64))
            raw_t.append(np.zeros(3, dtype=np.float64))
            cam_calib_ok.append(False)

    # Transform all poses into reference camera's coordinate frame:
    # P_ref = R_ref^T @ (R_i @ P_i + t_i - t_ref)
    R_ref = raw_R[0]
    t_ref = raw_t[0]
    R_ref_T = R_ref.T

    views: list[CameraView] = []
    for i, (s, img, geo) in enumerate(zip(ordered, images, sensor_geos)):
        R_c2w = R_ref_T @ raw_R[i]
        t_c2w = R_ref_T @ (raw_t[i] - t_ref)
        K_eff = _effective_K_after_undistort(
            geo,
            (img.shape[0], img.shape[1]),
            s.focal_group,
            target_fx if undistort else None,
        )

        # If image dimensions differ from 4160x3120 (e.g. preview downsampling), scale K
        if geo is not None and geo.cx > 0 and img.shape[1] < geo.cx * 0.9:
            # Assume standard sensor width 4160 if downsampled without pre-scaling
            scale_down = img.shape[1] / 4160.0
            K_eff[0, :] *= scale_down
            K_eff[1, :] *= scale_down

        cal_data = calib_db.get_sensor(s.camera_id) if calib_db is not None else None
        rel_bright = (
            float(cal_data.vignetting.relative_brightness)
            if cal_data is not None and cal_data.vignetting is not None
            else 1.0
        )
        total_gain = float(getattr(s, "analog_gain", 1.0)) * float(getattr(s, "digital_gain", 1.0))

        views.append(
            CameraView(
                camera_id=int(s.camera_id),
                focal_group=s.focal_group,
                image=img,
                is_monochrome=bool(getattr(s, "is_monochrome", False)),
                K=K_eff,
                R_c2w=R_c2w,
                t_c2w=t_c2w,
                relative_brightness=rel_bright,
                total_gain=total_gain,
                rotated_180=False,
                has_calibration=cam_calib_ok[i],
            )
        )

    return CameraRig(views=views, reference_idx=0)
