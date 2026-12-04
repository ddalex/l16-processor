"""Raw-domain (Bayer / monochrome) view construction for raw-native Gaussian splatting.

Every sensor is kept on its **native, distorted photosite grid**: no demosaicing, no white balance,
no vignetting correction and no resampling of the measured data.  Everything that is not the raw
sample itself (CFA layout, shading, color matrix, exposure, noise statistics) is described as a
forward model that is applied to the *rendered* image instead.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
import torch
from numpy.typing import NDArray
from scipy.optimize import nnls

from l16processor.core.logging import get_logger
from l16processor.dslr.raw_isp import (
    _blend_factory_illuminants,
    _estimate_scene_chromaticity,
    suppress_raw_hot_dead_pixels,
)
from l16processor.lri.color_science import SRGB_FROM_XYZ_D50
from l16processor.lri.extractor import (
    L16_COLOR_MATRIX_D65,
    L16_DAYLIGHT_WB_GAINS,
    get_bayer_channel_indices,
)
from l16processor.lri.raw import L16_BLACK_LEVEL, L16_WHITE_LEVEL

logger = get_logger(__name__)

SAT_LEVEL = 0.94  # normalized raw level above which a photosite is considered clipped
# Fallback noise constants (normalized raw units at unit gain). The hdr/extreme.py constants
# (0.0035 / 0.0022) describe post-ISP linear frames; measured AR1335 raw photon-transfer data on
# L16_00025 gives var ~ 4e-6 + 3.3e-4 * mean, so the defaults below are set near those values.
DEFAULT_READ_SIGMA = 0.002
DEFAULT_SHOT_K = 3.5e-4


@dataclass
class RawSplatView:
    """One sensor, as raw measurements on its native grid plus its forward-model description."""

    camera_id: int
    is_monochrome: bool
    raw: NDArray[np.float32]            # (H, W) (raw-BL)/(WL-BL); NOT clipped, NOT demosaiced
    cfa_index: NDArray[np.uint8]        # (H, W) 0=R 1=G 2=B (all 1 for mono)
    valid: NDArray[np.bool_]            # (H, W) unsaturated (+1px dilation), not hot/dead
    shading_grid: NDArray[np.float32] | None  # (13, 17) vignetting *gain* grid (>=1), or None
    M_cam_from_scene: NDArray[np.float32]     # (3, 3) scene-linear sRGB -> camera raw RGB (WB included)
    expo: float                         # exposure*gain*rel_brightness relative to the reference view
    noise_a: float                      # var(raw) = noise_a + noise_b * mean   (raw-normalized units)
    noise_b: float
    K_native: NDArray[np.float64]       # (3, 3) native-grid intrinsics (calibration fx, fy, cx, cy)
    cra: Any | None                     # DistortionCRA (distortion model) or None
    R_c2w: NDArray[np.float64]
    t_c2w: NDArray[np.float64]
    rig_index: int                      # index of this camera in the CameraRig
    noise_fit_ok: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def height(self) -> int:
        return int(self.raw.shape[0])

    @property
    def width(self) -> int:
        return int(self.raw.shape[1])

    @property
    def R_w2c(self) -> NDArray[np.float64]:
        return self.R_c2w.T

    @property
    def t_w2c(self) -> NDArray[np.float64]:
        return -self.R_c2w.T @ self.t_c2w

    def shading_map(self, width: int, height: int) -> NDArray[np.float32]:
        """Shading *attenuation* ``S = 1 / gain`` bilinearly resized to ``(height, width)``."""
        if self.shading_grid is None:
            return np.ones((height, width), dtype=np.float32)
        gain = cv2.resize(self.shading_grid, (width, height), interpolation=cv2.INTER_LINEAR)
        return (1.0 / np.maximum(gain, 1e-3)).astype(np.float32)


def build_cfa_index(shape: tuple[int, int], pattern: Any, is_monochrome: bool) -> NDArray[np.uint8]:
    """Per-photosite color index (0=R, 1=G, 2=B) for a given Bayer pattern."""
    h, w = shape
    idx = np.ones((h, w), dtype=np.uint8)
    if is_monochrome:
        return idx
    r_idx, _gr, _gb, b_idx = get_bayer_channel_indices(pattern)
    idx[r_idx[0] :: 2, r_idx[1] :: 2] = 0
    idx[b_idx[0] :: 2, b_idx[1] :: 2] = 2
    return idx


def fit_noise_params(
    raw: NDArray[np.float32],
    cfa_index: NDArray[np.uint8],
    valid: NDArray[np.bool_],
    is_monochrome: bool,
    gain: float = 1.0,
) -> tuple[float, float, bool]:
    """Per-sensor ``var = a + b * mean`` from a robust adjacent-pixel difference estimator.

    Uses same-color neighbours (stride 2 for Bayer), bins by local mean and takes the median of
    ``d^2 / (2 * 0.4549)`` per bin, which is insensitive to edges as long as they are a minority.
    Falls back to the ``hdr/extreme.py`` constants scaled by ``gain`` when the fit is unstable.
    """
    fb_a = (DEFAULT_READ_SIGMA * gain) ** 2
    fb_b = DEFAULT_SHOT_K * gain
    step = 1 if is_monochrome else 2
    h, w = raw.shape
    if h < 8 * step or w < 8 * step:
        return fb_a, fb_b, False

    left, right = raw[:, :-step], raw[:, step:]
    vm = valid[:, :-step] & valid[:, step:] & (cfa_index[:, :-step] == cfa_index[:, step:])
    mean = 0.5 * (left + right)
    d2 = (left - right) ** 2
    m = mean[vm]
    q = d2[vm]
    if m.size < 100_000:
        return fb_a, fb_b, False

    def _winsor_var(qs: NDArray[np.float32]) -> float:
        """Variance from squared neighbour differences, robust to edges AND to integer quantization.

        Iterated winsorized mean of ``d^2`` (clip at 3 sigma_d, Gaussian-corrected by 1/0.995); the
        median is unusable here because raw values are integer DN (d^2 takes only {0,1,4,...}).
        """
        lim = float(np.percentile(qs, 99.0)) + 1e-9
        v = float(np.mean(np.minimum(qs, lim))) / 2.0
        for _ in range(4):
            lim = 9.0 * 2.0 * max(v, 1e-9)  # (3 sigma_d)^2 with sigma_d^2 = 2 v
            v = float(np.mean(np.minimum(qs, lim))) / (2.0 * 0.995)
        return v

    edges = np.geomspace(0.004, 0.85, 22)
    cen, var = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (m >= lo) & (m < hi)
        if int(sel.sum()) < 4000:
            continue
        cen.append(float(np.mean(m[sel])))
        var.append(_winsor_var(q[sel]))
    if len(cen) < 4:
        return fb_a, fb_b, False
    cen_a = np.array(cen)
    var_a = np.array(var)
    A = np.stack([np.ones_like(cen_a), cen_a], axis=1)
    wgt = 1.0 / np.maximum(var_a, 1e-8)
    sol, _res = nnls(A * wgt[:, None] ** 0.5, var_a * wgt**0.5)
    a, b = float(sol[0]), float(sol[1])
    a = max(a, 1e-7)  # quantization floor (1/12 DN^2 ~ 9e-8)
    if not (np.isfinite(a) and np.isfinite(b)) or b <= 0.0:
        return fb_a, fb_b, False
    logger.debug(f"Raw noise fit: a={a:.2e} b={b:.2e} (fallback a={fb_a:.2e} b={fb_b:.2e}) bins={len(cen)}")
    # sanity band relative to fallback: reject wild fits
    if not (a <= fb_a * 32.0 and fb_b / 16.0 <= b <= fb_b * 16.0):
        return fb_a, fb_b, False
    return a, b, True


def estimate_global_illuminant(
    ref_sensor: Any,
) -> tuple[float, float] | None:
    """Scene chromaticity ``(raw_rg, raw_bg)`` from the reference (color) sensor's raw data."""
    raw = _normalized_raw(ref_sensor, clip=True)
    sat = raw >= SAT_LEVEL
    return _estimate_scene_chromaticity(raw, ref_sensor.bayer_pattern, sat)


def _normalized_raw(sensor: Any, clip: bool) -> NDArray[np.float32]:
    denom = float(L16_WHITE_LEVEL - L16_BLACK_LEVEL)
    raw = (sensor.raw_data.astype(np.float32) - float(L16_BLACK_LEVEL)) / denom
    if clip:
        raw = np.clip(raw, 0.0, 1.0)
    # Same 180 degree orientation convention as extractor.extract_sensor_rgb / dslr.raw_isp
    return np.ascontiguousarray(raw[::-1, ::-1])


def _camera_matrix(
    cal: Any | None,
    est: tuple[float, float] | None,
) -> NDArray[np.float32]:
    """Scene-linear sRGB -> camera raw RGB matrix (white balance folded in) for a color sensor."""
    if cal is not None and getattr(cal, "color_cals", None) and est is not None:
        rg, bg, fwd = _blend_factory_illuminants(cal.color_cals, est[0], est[1])
        wb = np.diag([1.0 / max(rg, 1e-4), 1.0, 1.0 / max(bg, 1e-4)]).astype(np.float64)
        scene_from_cam = (SRGB_FROM_XYZ_D50 @ fwd).astype(np.float64) @ wb
    else:
        scene_from_cam = np.asarray(L16_COLOR_MATRIX_D65, dtype=np.float64) @ np.diag(
            np.asarray(L16_DAYLIGHT_WB_GAINS, dtype=np.float64)
        )
    return np.linalg.inv(scene_from_cam).astype(np.float32)


def build_raw_splat_views(
    sensors: list[Any],
    rig: Any,
    calib_db: Any,
) -> list[RawSplatView]:
    """Build one :class:`RawSplatView` per rig view (same ordering as ``rig.views``).

    ``sensors`` are extracted sensors carrying ``raw_data``.  Poses come from the (bundle-adjusted)
    rig; intrinsics are the *native* calibrated ones (no focal normalization, no undistortion).
    """
    by_id = {int(s.camera_id): s for s in sensors if getattr(s, "raw_data", None) is not None}
    ref_view = rig.reference_view
    ref_sensor = by_id.get(int(ref_view.camera_id))
    if ref_sensor is None:
        raise ValueError(f"Reference camera {ref_view.camera_id} has no raw data for raw-native splatting")

    est = estimate_global_illuminant(ref_sensor)
    logger.info(f"Raw splat global illuminant: rg={est[0]:.3f} bg={est[1]:.3f}")

    def _ev(s: Any) -> float:
        cal = calib_db.get_sensor(s.camera_id) if calib_db is not None else None
        rb = 1.0
        if cal is not None and cal.vignetting is not None:
            rb = float(cal.vignetting.relative_brightness) or 1.0
        return max(float(s.exposure_ns) * float(s.analog_gain) * float(s.digital_gain) * rb, 1.0)

    ref_ev = _ev(ref_sensor)
    views: list[RawSplatView] = []
    for rig_idx, rv in enumerate(rig.views):
        s = by_id.get(int(rv.camera_id))
        if s is None:
            raise ValueError(f"Camera {rv.camera_id} in rig has no raw data")
        cal = calib_db.get_sensor(s.camera_id) if calib_db is not None else None
        geo = cal.get_geometry_for_capture(getattr(s, "lens_position", 0)) if cal is not None else None

        raw = _normalized_raw(s, clip=False)
        h, w = raw.shape
        mono = bool(s.is_monochrome)
        cfa = build_cfa_index((h, w), s.bayer_pattern, mono)

        sat = raw >= SAT_LEVEL
        sat = cv2.dilate(sat.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        # Hot/dead photosites are *masked* (never repaired): find them with the existing detector.
        raw_c = np.clip(raw, 0.0, 1.0)
        fixed = suppress_raw_hot_dead_pixels(raw_c, s.bayer_pattern, is_monochrome=mono)
        bad = fixed != raw_c
        valid = ~(sat | bad)

        grid = None
        if cal is not None and cal.vignetting is not None:
            g_obj = cal.vignetting.get_grid(getattr(s, "mirror_position", 0))
            if g_obj is not None and g_obj.data:
                grid = np.asarray(g_obj.to_numpy(), dtype=np.float32)

        gain_total = float(s.analog_gain) * float(s.digital_gain)
        a, b, ok = fit_noise_params(raw, cfa, valid, mono, gain=gain_total)

        if geo is not None and geo.fx > 0:
            fx = float(geo.fx)
            fy = float(geo.fy) if geo.fy > 0 else fx
            K = np.array([[fx, 0.0, float(geo.cx)], [0.0, fy, float(geo.cy)], [0.0, 0.0, 1.0]], dtype=np.float64)
            cra = getattr(geo, "distortion", None)
            if cra is not None and not hasattr(cra, "cra_table"):
                logger.warning(f"cam{s.camera_id}: non-CRA distortion model, treating as ideal pinhole")
                cra = None
        else:
            K = np.array(rv.K, dtype=np.float64)
            cra = None

        M = (
            np.eye(3, dtype=np.float32)
            if mono
            else _camera_matrix(cal, est)
        )
        views.append(
            RawSplatView(
                camera_id=int(s.camera_id),
                is_monochrome=mono,
                raw=raw,
                cfa_index=cfa,
                valid=valid,
                shading_grid=grid,
                M_cam_from_scene=M,
                expo=float(_ev(s) / ref_ev),
                noise_a=a,
                noise_b=b,
                K_native=K,
                cra=cra,
                R_c2w=np.asarray(rv.R_c2w, dtype=np.float64),
                t_c2w=np.asarray(rv.t_c2w, dtype=np.float64),
                rig_index=rig_idx,
                noise_fit_ok=ok,
            )
        )
        logger.info(
            f"Raw view cam{s.camera_id}: mono={mono} pattern={s.bayer_pattern.name} expo={views[-1].expo:.3f} "
            f"valid={float(valid.mean()):.3f} noise a={a:.2e} b={b:.2e} fit_ok={ok}"
        )
    return views


def to_tensor(x: NDArray[Any], device: torch.device | str, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(x)).to(device=device, dtype=dtype)
