"""Factory-calibrated epipolar rectification, radiometry matching, and LUT export."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
from numpy.typing import NDArray

from l16processor.core.logging import get_logger
from l16processor.fusion.mirror import get_camera_extrinsics, has_valid_mirror_model
from l16processor.lri.proto import DistortionCRA, DistortionPolynomial

if TYPE_CHECKING:
    from l16processor.lri.calibration import CalibrationDB

logger = get_logger(__name__)

LUT_MAGIC = b"L16L"
LUT_HEADER_FMT = "<4sIIIIIIIIfff"
LUT_HEADER_SIZE = struct.calcsize(LUT_HEADER_FMT)  # 48 bytes
LUT_FLAG_Q12_4 = 1
LUT_OOB_I16 = -32768


@dataclass
class StereoPairConfig:
    """Configuration for L16 stereoscopic pair rectification."""

    left_cam_id: int = 0
    right_cam_id: int = 4
    eye_width: int = 1920
    eye_height: int = 1080
    alpha: float = 0.0
    match_exposure: bool = True
    swap_eyes: bool = False


def _apply_forward_distortion(
    x_u: NDArray[np.float64],
    y_u: NDArray[np.float64],
    dist: DistortionPolynomial | DistortionCRA | None,
    src_w: int,
    src_h: int,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Map undistorted full-sensor coordinates (4160x3120) to distorted source pixels."""
    if dist is None:
        return x_u.astype(np.float32), y_u.astype(np.float32)

    scale_x = float(src_w) / 4160.0
    scale_y = float(src_h) / 3120.0

    # Coordinates are passed in full 4160x3120 frame, then scaled to src_w x src_h at the end.
    cx = float(dist.center_x)
    cy = float(dist.center_y)
    dx = x_u - cx
    dy = y_u - cy

    if isinstance(dist, DistortionPolynomial):
        coeffs = dist.coeffs
        c0 = float(coeffs[0]) if len(coeffs) > 0 else 0.0
        c1 = float(coeffs[1]) if len(coeffs) > 1 else 0.0
        c4 = float(coeffs[4]) if len(coeffs) > 4 else 0.0
        norm_x = float(dist.norm_x) if dist.norm_x > 0 else 4160.0
        norm_y = float(dist.norm_y) if dist.norm_y > 0 else 3120.0
        rx = dx / norm_x
        ry = dy / norm_y
        r2 = rx * rx + ry * ry
        r4 = r2 * r2
        r10 = r4 * r4 * r2
        factor = 1.0 + c0 * r2 + c1 * r4 + c4 * r10
    elif isinstance(dist, DistortionCRA) and dist.cra_table:
        r_px = np.hypot(dx, dy)
        r_mm = r_px * float(dist.pixel_size)
        cra_x = np.array([pt[0] for pt in dist.cra_table], dtype=np.float64)
        cra_y = np.array([pt[1] for pt in dist.cra_table], dtype=np.float64)
        delta_px = np.interp(r_mm, cra_x, cra_y, left=cra_y[0], right=cra_y[-1])
        factor = np.where(r_px > 1e-6, (r_px + delta_px) / np.maximum(r_px, 1e-6), 1.0)
    else:
        factor = 1.0

    map_x = (cx + dx * factor) * scale_x
    map_y = (cy + dy * factor) * scale_y
    return map_x.astype(np.float32), map_y.astype(np.float32)


def _compose_rectify_remap(
    K_full: NDArray[np.float64],
    R_rect: NDArray[np.float64],
    P_rect: NDArray[np.float64],
    dist: DistortionPolynomial | DistortionCRA | None,
    src_size: tuple[int, int],
    dst_size: tuple[int, int],
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Build single-pass backward remap grids (dst -> distorted source pixel)."""
    src_w, src_h = src_size
    dst_w, dst_h = dst_size

    u, v = np.meshgrid(
        np.arange(dst_w, dtype=np.float64),
        np.arange(dst_h, dtype=np.float64),
        indexing="xy",
    )

    P_sub = P_rect[:3, :3]
    H_inv = R_rect.T @ np.linalg.inv(P_sub)

    X = H_inv[0, 0] * u + H_inv[0, 1] * v + H_inv[0, 2]
    Y = H_inv[1, 0] * u + H_inv[1, 1] * v + H_inv[1, 2]
    Z = H_inv[2, 0] * u + H_inv[2, 1] * v + H_inv[2, 2]
    Z = np.where(np.abs(Z) < 1e-9, 1e-9, Z)

    x_norm = X / Z
    y_norm = Y / Z

    # Project ray onto camera's full-res 4160x3120 undistorted pixel coordinates
    x_u = K_full[0, 0] * x_norm + K_full[0, 2]
    y_u = K_full[1, 1] * y_norm + K_full[1, 2]

    return _apply_forward_distortion(x_u, y_u, dist, src_w, src_h)


@dataclass
class StereoRectifier:
    """Precomputed single-pass epipolar rectifier for an L16 stereo sensor pair."""

    left_cam_id: int
    right_cam_id: int
    src_size: tuple[int, int]
    eye_size: tuple[int, int]
    map_lx: NDArray[np.float32]
    map_ly: NDArray[np.float32]
    map_rx: NDArray[np.float32]
    map_ry: NDArray[np.float32]
    K_left: NDArray[np.float64]
    K_right: NDArray[np.float64]
    R1: NDArray[np.float64]
    R2: NDArray[np.float64]
    P1: NDArray[np.float64]
    P2: NDArray[np.float64]
    Q: NDArray[np.float64]
    R_rel: NDArray[np.float64]
    T_rel: NDArray[np.float64]
    baseline_mm: float
    hfov_deg: float

    @classmethod
    def from_calibration(
        cls,
        calib_db: CalibrationDB,
        config: StereoPairConfig | None = None,
        src_size: tuple[int, int] = (4160, 3120),
    ) -> StereoRectifier:
        """Build rectifier from factory CalibrationDB."""
        cfg = config or StereoPairConfig()
        l_id = cfg.left_cam_id
        r_id = cfg.right_cam_id

        def _pose_and_geo(cid: int) -> tuple[Any, NDArray[np.float64], NDArray[np.float64]]:
            cal = calib_db.get_sensor(cid)
            if cal is None:
                raise ValueError(f"Camera {cid} not found in calibration database")
            geo = cal.get_geometry_for_capture(0)
            if geo is None:
                raise ValueError(f"Camera {cid} has no geometric calibration")
            if has_valid_mirror_model(geo):
                R_c2w, t_c2w = get_camera_extrinsics(geo, 0)
                R_w2c = R_c2w.T
                t_w2c = -R_w2c @ t_c2w
            else:
                # L16 factory GeometricCalibrationEntry stores world-to-camera pose
                # P_cam = R_w2c @ P_world + t_w2c (verified to 0.5px epipolar error).
                R_w2c = (
                    geo.rotation.to_numpy().astype(np.float64)
                    if geo.rotation.data
                    else np.eye(3, dtype=np.float64)
                )
                t_w2c = np.array(geo.translation, dtype=np.float64).reshape(3)
            return geo, R_w2c, t_w2c

        geo_L, R_L, t_L = _pose_and_geo(l_id)
        geo_R, R_R, t_R = _pose_and_geo(r_id)

        # OpenCV stereo convention: P_R = R_rel @ P_L + T_rel.
        # Since P_L = R_L @ P_w + t_L and P_R = R_R @ P_w + t_R:
        # P_R = (R_R @ R_L.T) @ P_L + (t_R - (R_R @ R_L.T) @ t_L)
        R_rel = R_R @ R_L.T
        T_rel = t_R - R_rel @ t_L

        # Ensure orthoscopic stereo polarity (T_rel[0] < 0 -> right camera shifted +X in world)
        if (T_rel[0] > 0.0) != bool(cfg.swap_eyes):
            logger.info(
                f"Reordering cam{l_id}/cam{r_id} for orthoscopic left->right baseline"
            )
            l_id, r_id = r_id, l_id
            geo_L, R_L, t_L, geo_R, R_R, t_R = geo_R, R_R, t_R, geo_L, R_L, t_L
            R_rel = R_R @ R_L.T
            T_rel = t_R - R_rel @ t_L

        K_L_full = np.array(
            [
                [float(geo_L.fx), 0.0, float(geo_L.cx)],
                [0.0, float(geo_L.fy if geo_L.fy > 0 else geo_L.fx), float(geo_L.cy)],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        K_R_full = np.array(
            [
                [float(geo_R.fx), 0.0, float(geo_R.cx)],
                [0.0, float(geo_R.fy if geo_R.fy > 0 else geo_R.fx), float(geo_R.cy)],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

        # Scale intrinsics to src_size for stereoRectify field-of-view estimation
        src_w, src_h = src_size
        eye_size = (int(cfg.eye_width), int(cfg.eye_height))
        sx_src = src_w / 4160.0
        sy_src = src_h / 3120.0
        K_L_src = K_L_full.copy()
        K_L_src[0, :] *= sx_src
        K_L_src[1, :] *= sy_src
        K_R_src = K_R_full.copy()
        K_R_src[0, :] *= sx_src
        K_R_src[1, :] *= sy_src

        dist_zero = np.zeros(5, dtype=np.float64)
        R1, R2, P1, P2, Q, _roi1, _roi2 = cv2.stereoRectify(
            K_L_src,
            dist_zero,
            K_R_src,
            dist_zero,
            (src_w, src_h),
            R_rel,
            T_rel,
            flags=cv2.CALIB_ZERO_DISPARITY,
            alpha=float(cfg.alpha),
            newImageSize=eye_size,
        )

        map_lx, map_ly = _compose_rectify_remap(
            K_L_full, R1, P1, geo_L.distortion, src_size, eye_size
        )
        map_rx, map_ry = _compose_rectify_remap(
            K_R_full, R2, P2, geo_R.distortion, src_size, eye_size
        )

        baseline_mm = float(np.linalg.norm(T_rel))
        hfov_deg = float(2.0 * np.degrees(np.arctan2(eye_size[0] / 2.0, P1[0, 0])))

        return cls(
            left_cam_id=l_id,
            right_cam_id=r_id,
            src_size=src_size,
            eye_size=eye_size,
            map_lx=map_lx,
            map_ly=map_ly,
            map_rx=map_rx,
            map_ry=map_ry,
            K_left=K_L_src,
            K_right=K_R_src,
            R1=R1,
            R2=R2,
            P1=P1,
            P2=P2,
            Q=Q,
            R_rel=R_rel,
            T_rel=T_rel,
            baseline_mm=baseline_mm,
            hfov_deg=hfov_deg,
        )

    def rectify_pair(
        self,
        left_rgb: NDArray[np.float32],
        right_rgb: NDArray[np.float32],
        interpolation: int = cv2.INTER_LINEAR,
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        """Rectify a raw left/right RGB pair in a single remap pass per eye."""
        rect_l = cv2.remap(
            left_rgb,
            self.map_lx,
            self.map_ly,
            interpolation=interpolation,
            borderMode=cv2.BORDER_CONSTANT,
        )
        rect_r = cv2.remap(
            right_rgb,
            self.map_rx,
            self.map_ry,
            interpolation=interpolation,
            borderMode=cv2.BORDER_CONSTANT,
        )
        return rect_l, rect_r

    def export_android_lut(
        self,
        output_path: Path | str,
        quantized_q12_4: bool = True,
    ) -> Path:
        """Export single-pass stereo rectification lookup tables for Android C++ engine."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        src_w, src_h = self.src_size
        dst_w, dst_h = self.eye_size
        flags = LUT_FLAG_Q12_4 if quantized_q12_4 else 0

        header = struct.pack(
            LUT_HEADER_FMT,
            LUT_MAGIC,
            1,
            self.left_cam_id,
            self.right_cam_id,
            src_w,
            src_h,
            dst_w,
            dst_h,
            flags,
            self.baseline_mm,
            self.hfov_deg,
            float(self.P1[0, 0]),
        )

        with open(out, "wb") as f:
            f.write(header)
            if quantized_q12_4:
                for arr, limit in (
                    (self.map_lx, float(src_w - 1)),
                    (self.map_ly, float(src_h - 1)),
                    (self.map_rx, float(src_w - 1)),
                    (self.map_ry, float(src_h - 1)),
                ):
                    oob = (arr < 0.0) | (arr >= limit)
                    q = np.rint(arr * 16.0)
                    q = np.clip(q, -32767, 32767).astype(np.int16)
                    q[oob] = LUT_OOB_I16
                    f.write(np.ascontiguousarray(q).tobytes())
            else:
                for arr in (self.map_lx, self.map_ly, self.map_rx, self.map_ry):
                    f.write(np.ascontiguousarray(arr, dtype=np.float32).tobytes())

        return out


def match_radiometry(
    left_rgb: NDArray[np.float32],
    right_rgb: NDArray[np.float32],
    ema_gains: NDArray[np.float64] | None = None,
    ema_decay: float = 0.85,
) -> tuple[NDArray[np.float32], NDArray[np.float64]]:
    """Match right-eye luminance and color balance to left-eye reference robustly.

    Uses 10th-90th percentile statistics over the valid overlapping region so specular
    outliers or border padding do not skew exposure gains.
    """
    valid = (left_rgb.sum(axis=2) > 1e-3) & (right_rgb.sum(axis=2) > 1e-3)
    if int(np.count_nonzero(valid)) < 64:
        gains = np.ones(3, dtype=np.float64) if ema_gains is None else ema_gains.copy()
        return right_rgb, gains

    gains = np.ones(3, dtype=np.float64)
    for c in range(3):
        lv = left_rgb[:, :, c][valid]
        rv = right_rgb[:, :, c][valid]
        lo_l, hi_l = np.percentile(lv, [10.0, 90.0])
        lo_r, hi_r = np.percentile(rv, [10.0, 90.0])
        mask_l = (lv >= lo_l) & (lv <= hi_l)
        mask_r = (rv >= lo_r) & (rv <= hi_r)
        mean_l = float(lv[mask_l].mean()) if np.any(mask_l) else float(lv.mean())
        mean_r = float(rv[mask_r].mean()) if np.any(mask_r) else float(rv.mean())
        if mean_r > 1e-4:
            gains[c] = float(np.clip(mean_l / mean_r, 0.5, 2.0))

    if ema_gains is not None:
        gains = ema_decay * ema_gains + (1.0 - ema_decay) * gains

    matched = right_rgb * gains.reshape(1, 1, 3).astype(np.float32)
    matched = np.clip(matched, 0.0, 1.0).astype(np.float32)
    return matched, gains
