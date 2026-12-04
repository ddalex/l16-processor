"""Linear-domain per-sensor RAW ISP front-end for DSLR-grade L16 processing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from l16processor.core.logging import get_logger
from l16processor.core.types import BayerPattern, FocalGroup
from l16processor.fusion.lens_correction import undistort_image
from l16processor.lri.calibration import CalibrationDB, apply_vignetting_correction
from l16processor.lri.color_science import SRGB_FROM_XYZ_D50
from l16processor.lri.extractor import (
    L16_COLOR_MATRIX_D65,
    L16_DAYLIGHT_WB_GAINS,
    LRISensorExtractor,
    apply_white_balance,
    bayer_phase_fix_ar1335,
    extract_bayer_channels,
    get_bayer_channel_indices,
)
from l16processor.lri.proto import ColorCalibrationData
from l16processor.lri.raw import L16_BLACK_LEVEL, L16_WHITE_LEVEL

logger = get_logger(__name__)

_DEFAULT_CALIB_PATH = Path(__file__).resolve().parents[3] / "lightcal" / "calibration.lri"

_OPENCV_EA_CODES: dict[BayerPattern, int] = {
    BayerPattern.RGGB: cv2.COLOR_BayerBG2RGB_EA,
    BayerPattern.GRBG: cv2.COLOR_BayerGB2RGB_EA,
    BayerPattern.GBRG: cv2.COLOR_BayerGR2RGB_EA,
    BayerPattern.BGGR: cv2.COLOR_BayerRG2RGB_EA,
}


@dataclass
class LinearSensorFrame:
    """Undistorted linear radiance image + masks + calibration metadata for one sensor."""

    camera_id: int
    focal_group: FocalGroup
    linear_rgb: NDArray[np.float32]  # (H, W, 3) linear sRGB (may exceed 1.0 before tone map)
    valid_mask: NDArray[np.bool_]    # (H, W) True where lens undistort landed inside sensor
    sat_mask: NDArray[np.bool_]      # (H, W) True where raw sensor hit saturation ceiling
    is_monochrome: bool
    exposure_ns: int
    total_gain: float
    relative_brightness: float
    exposure_scale_to_ref: float
    lens_position: int = 0
    mirror_position: int = 0
    sharpness_score: float = 1.0
    raw_bayer: NDArray[np.float32] | None = None
    bayer_pattern: BayerPattern | None = None


def _compute_optical_sharpness(
    img: NDArray[np.float32],
    valid_mask: NDArray[np.bool_] | None = None,
    ev_scale: float = 1.0,
) -> float:
    """Compute exposure-scaled top-15% Tenengrad sharpness on the central 60% ROI.

    Uses fixed physical exposure scaling instead of per-camera p90 normalization so
    edge finger occlusion cannot deflate p90 and inflate sharpness, and pre-blurs
    lightly to suppress high-frequency shot noise.
    """
    if img.ndim == 3:
        lum = (0.2126 * img[:, :, 0] + 0.7152 * img[:, :, 1] + 0.0722 * img[:, :, 2]).astype(np.float32)
    else:
        lum = img.astype(np.float32, copy=False)

    h, w = lum.shape
    y0, y1 = int(h * 0.20), int(h * 0.80)
    x0, x1 = int(w * 0.20), int(w * 0.80)
    use_roi = (y1 - y0 >= 16) and (x1 - x0 >= 16)
    y_roi = lum[y0:y1, x0:x1] if use_roi else lum
    if valid_mask is not None and valid_mask.shape == lum.shape:
        m_roi = valid_mask[y0:y1, x0:x1] if use_roi else valid_mask
    else:
        m_roi = np.ones_like(y_roi, dtype=bool)

    if int(np.count_nonzero(m_roi)) < 64:
        return 0.0
    perc = np.power(np.clip(y_roi * np.float32(ev_scale), 0.0, 1.0), 1.0 / 2.2).astype(np.float32)
    perc = cv2.GaussianBlur(perc, (0, 0), sigmaX=0.8, sigmaY=0.8)
    gx = cv2.Sobel(perc, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(perc, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    g_vals = grad[m_roi]
    if g_vals.size == 0:
        return 0.0
    thr = float(np.percentile(g_vals, 85.0))
    top = g_vals[g_vals >= thr]
    return float(np.mean(top)) if top.size > 0 else float(np.mean(g_vals))


def suppress_raw_hot_dead_pixels(
    raw_norm: NDArray[np.float32],
    pattern: BayerPattern,
    is_monochrome: bool = False,
) -> NDArray[np.float32]:
    """Remove isolated single-pixel hot/dead defects inside same-color Bayer subplanes.

    Only replaces extreme single-pixel impulses exceeding ``max(0.05, 0.35 * median)``
    above neighborhood median (or dead pixels <0.0005 when local median >0.05) so crisp
    real star/text/edge detail is preserved untouched.
    """
    out = raw_norm.copy()
    if is_monochrome:
        med = cv2.medianBlur(out, 3)
        hot = (out - med) > np.maximum(0.05, 0.35 * med)
        dead = (out < 0.0005) & (med > 0.05)
        mask = hot | dead
        out[mask] = med[mask]
        return out

    r_idx, gr_idx, gb_idx, b_idx = get_bayer_channel_indices(pattern)
    for py, px in (r_idx, gr_idx, gb_idx, b_idx):
        sub = out[py::2, px::2]
        med = cv2.medianBlur(sub, 3)
        hot = (sub - med) > np.maximum(0.05, 0.35 * med)
        dead = (sub < 0.0005) & (med > 0.05)
        mask = hot | dead
        if np.any(mask):
            sub_fixed = sub.copy()
            sub_fixed[mask] = med[mask]
            out[py::2, px::2] = sub_fixed
    return out


def demosaic_linear_ea(
    raw_wb: NDArray[np.float32],
    pattern: BayerPattern,
) -> NDArray[np.float32]:
    """Fast edge-aware 16-bit Bayer demosaicing preserving HDR peak values without clipping."""
    peak = max(float(np.max(raw_wb)), 1.0)
    scaled = np.clip(raw_wb / peak, 0.0, 1.0)
    u16 = np.rint(scaled * 65535.0).astype(np.uint16)
    rgb_u16 = cv2.cvtColor(u16, _OPENCV_EA_CODES[pattern])
    return (rgb_u16.astype(np.float32) / 65535.0) * np.float32(peak)


def correct_lateral_ca_linear(
    linear_rgb: NDArray[np.float32],
    ca_r: float = 1.0005,
    ca_b: float = 0.9995,
) -> NDArray[np.float32]:
    """Correct radial (lateral) chromatic aberration via sub-pixel R/B channel scaling about image center.

    Each color channel is re-mapped by scaling its radial distance from the image center by its
    channel factor, so R and B are pulled in/out fractionally relative to G.
    """
    out = linear_rgb.astype(np.float32, copy=True)
    h, w, _ = linear_rgb.shape
    cy = (h - 1) / 2.0
    cx = (w - 1) / 2.0
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dy = yy - cy
    dx = xx - cx

    def _remap(channel: NDArray[np.float32], ca: float) -> NDArray[np.float32]:
        if ca == 1.0:
            return channel
        map_x = cx + dx * ca
        map_y = cy + dy * ca
        mapped = cv2.remap(
            channel,
            map_x,
            map_y,
            cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        return np.maximum(mapped, 0.0)

    out[:, :, 0] = _remap(linear_rgb[:, :, 0], ca_r)
    out[:, :, 2] = _remap(linear_rgb[:, :, 2], ca_b)
    return out


def _estimate_scene_chromaticity(
    raw_norm: NDArray[np.float32],
    pattern: BayerPattern,
    sat_mask: NDArray[np.bool_],
) -> tuple[float, float]:
    """Robust Minkowski p=6 Shades-of-Gray chromaticity estimate (raw_rg, raw_bg)."""
    r, gr, gb, b = extract_bayer_channels(raw_norm, pattern)
    g = 0.5 * (gr + gb)
    r_idx, _, _, _ = get_bayer_channel_indices(pattern)
    # Valid mid-range pixels (exclude dark noise floor and near-saturated pixels)
    sat_half = sat_mask[r_idx[0] :: 2, r_idx[1] :: 2]
    mask = (~sat_half) & (g > 0.015) & (g < 0.85) & (r > 0.005) & (b > 0.005)
    if int(np.count_nonzero(mask)) < 256:
        mask = np.ones_like(g, dtype=bool)

    p = 6.0
    rm = float(np.power(np.mean(np.power(r[mask].astype(np.float64), p)), 1.0 / p))
    gm = float(np.power(np.mean(np.power(g[mask].astype(np.float64), p)), 1.0 / p))
    bm = float(np.power(np.mean(np.power(b[mask].astype(np.float64), p)), 1.0 / p))
    gm = max(gm, 1e-6)
    return float(np.clip(rm / gm, 0.25, 1.5)), float(np.clip(bm / gm, 0.25, 1.5))


def _blend_factory_illuminants(
    color_cals: list[ColorCalibrationData],
    est_rg: float,
    est_bg: float,
) -> tuple[float, float, NDArray[np.float32]]:
    """Smoothly interpolate WB ratios and 3x3 D50 forward matrix across factory illuminants."""
    if len(color_cals) == 1:
        cc = color_cals[0]
        return float(cc.rg_ratio), float(cc.bg_ratio), cc.forward_matrix.to_numpy()

    weights = []
    for cc in color_cals:
        d2 = (float(cc.rg_ratio) - est_rg) ** 2 + (float(cc.bg_ratio) - est_bg) ** 2
        weights.append(1.0 / (d2 + 1e-4))
    w_arr = np.array(weights, dtype=np.float64)
    w_arr /= np.sum(w_arr)

    rg_blend = sum(float(w) * float(cc.rg_ratio) for w, cc in zip(w_arr, color_cals))
    bg_blend = sum(float(w) * float(cc.bg_ratio) for w, cc in zip(w_arr, color_cals))
    fm_blend = np.zeros((3, 3), dtype=np.float32)
    for w, cc in zip(w_arr, color_cals):
        fm_blend += np.float32(w) * cc.forward_matrix.to_numpy()

    # Keep scene estimate gently anchored toward factory illuminant manifold
    rg_final = 0.65 * rg_blend + 0.35 * est_rg
    bg_final = 0.65 * bg_blend + 0.35 * est_bg
    return float(rg_final), float(bg_final), fm_blend


def load_calibration_db(lri_path: Path | str, calib_path: Path | None = None) -> CalibrationDB:
    """Prefer per-unit factory calibration embedded inside the LRI file."""
    if calib_path is not None:
        return CalibrationDB.load_from_lri(calib_path)
    try:
        embedded = CalibrationDB.load_from_lri(Path(lri_path))
        if embedded.sensors:
            return embedded
    except Exception as exc:
        logger.debug("Embedded LRI calibration load failed, using default", error=str(exc))
    return CalibrationDB.load_from_lri(_DEFAULT_CALIB_PATH)


def extract_linear_sensors(
    lri_path: Path | str,
    focal_group: FocalGroup = FocalGroup.WIDE,
    calib_path: Path | None = None,
    camera_ids_filter: list[int] | None = None,
    ev_scale_clamp: tuple[float, float] = (0.25, 4.0),
) -> tuple[list[LinearSensorFrame], CalibrationDB]:
    """Extract, debayer, color-calibrate, and undistort sensors in linear float32 radiance."""
    calib_db = load_calibration_db(lri_path, calib_path)
    raw_items = []

    with LRISensorExtractor(lri_path) as ext:
        locs = ext.get_sensor_locations()
        for loc in locs:
            if loc.focal_group != focal_group:
                continue
            cid = loc.module_info.camera_id if loc.module_info else loc.sensor_id
            if camera_ids_filter is not None and cid not in camera_ids_filter:
                continue
            sensor = ext.extract_sensor_raw(loc.sensor_id)
            if sensor.raw_data is None:
                continue
            raw_items.append(sensor)

    if not raw_items:
        raise ValueError(f"No valid sensors found for focal group {focal_group.name} in {lri_path}")

    denom = float(L16_WHITE_LEVEL - L16_BLACK_LEVEL)

    def _prepare_raw(sensor) -> tuple[NDArray[np.float32], NDArray[np.bool_], float]:
        raw_norm = np.clip((sensor.raw_data.astype(np.float32) - float(L16_BLACK_LEVEL)) / denom, 0.0, 1.0)
        if not sensor.is_monochrome and sensor.sensor_type == 2:
            raw_norm = bayer_phase_fix_ar1335(raw_norm)
        raw_norm = raw_norm[::-1, ::-1].copy()
        raw_norm = suppress_raw_hot_dead_pixels(
            raw_norm, sensor.bayer_pattern, is_monochrome=sensor.is_monochrome
        )
        # Flag saturated raw photosites before vignetting boost (strict <= 0.94 margin)
        sat_mask = raw_norm >= 0.94

        cal = calib_db.get_sensor(sensor.camera_id)
        rel_b = 1.0
        if cal is not None and cal.vignetting is not None:
            raw_norm = apply_vignetting_correction(
                raw_norm, cal.vignetting, mirror_hall_code=sensor.mirror_position
            )
            rel_b = float(cal.vignetting.relative_brightness) or 1.0
        return raw_norm, sat_mask, rel_b

    prepared_raw_map: dict[int, tuple[NDArray[np.float32], NDArray[np.bool_], float]] = {}
    for sensor in raw_items:
        prepared_raw_map[id(sensor)] = _prepare_raw(sensor)

    color_sensors = [s for s in raw_items if not s.is_monochrome]
    if not color_sensors:
        color_sensors = raw_items

    # Dynamically pick the sharpest well-exposed color camera, preferring central A3 cam2 when crisp
    ev_raw_map: dict[int, float] = {}
    for s in color_sensors:
        _, _, rb = prepared_raw_map[id(s)]
        ev_raw_map[id(s)] = max(float(s.exposure_ns) * float(s.analog_gain) * float(s.digital_gain) * rb, 1.0)
    median_ev = float(np.median(list(ev_raw_map.values())))

    color_scores: dict[int, tuple[float, float, float]] = {}
    for s in color_sensors:
        rn, sm, _ = prepared_raw_map[id(s)]
        if s.is_monochrome:
            sub = rn
        else:
            _, (gy, gx), _, _ = get_bayer_channel_indices(s.bayer_pattern)
            sub = rn[gy::2, gx::2]
        ev_scale_sel = float(np.clip(median_ev / ev_raw_map[id(s)], ev_scale_clamp[0], ev_scale_clamp[1]))
        sharp = _compute_optical_sharpness(sub, ev_scale=ev_scale_sel)
        sat_frac = float(np.mean(sm))
        color_scores[id(s)] = (sharp, sat_frac, ev_raw_map[id(s)])

    non_sat = [s for s in color_sensors if color_scores[id(s)][1] < 0.20]
    if non_sat:
        pool = non_sat
    else:
        # Overexposed / split-exposure scene: pick from the least-saturated sensors (e.g. 10ms vs 20ms)
        min_sat = min(color_scores[id(s)][1] for s in color_sensors)
        pool = [s for s in color_sensors if color_scores[id(s)][1] <= min_sat + 0.05]
    max_sharp = max(color_scores[id(s)][0] for s in pool)
    sharp_pool = [s for s in pool if color_scores[id(s)][0] >= 0.88 * max_sharp]
    pref_id = 2 if focal_group == FocalGroup.WIDE else color_sensors[0].camera_id
    pref_match = next((s for s in sharp_pool if s.camera_id == pref_id), None)
    if pref_match is not None:
        ref_raw_sensor = pref_match
    else:
        ref_raw_sensor = max(
            sharp_pool,
            key=lambda s: (round(color_scores[id(s)][2], 1), color_scores[id(s)][0]),
        )

    # Order: reference first, remaining RGB sensors next, monochrome sensors last
    ordered = [ref_raw_sensor] + [s for s in color_sensors if id(s) != id(ref_raw_sensor)] + [
        s for s in raw_items if s.is_monochrome
    ]

    # Estimate global scene chromaticity on reference sensor first
    ref_norm, ref_sat, ref_rb = prepared_raw_map[id(ref_raw_sensor)]
    est_rg_ref, est_bg_ref = _estimate_scene_chromaticity(ref_norm, ref_raw_sensor.bayer_pattern, ref_sat)
    ref_ev = max(float(ref_raw_sensor.exposure_ns) * float(ref_raw_sensor.analog_gain) * float(ref_raw_sensor.digital_gain) * ref_rb, 1.0)

    cal_ref = calib_db.get_sensor(ref_raw_sensor.camera_id)
    focal_valid = [s for s in ordered if calib_db.get_sensor(s.camera_id) is not None]
    fx_vals = []
    for s in focal_valid:
        cal = calib_db.get_sensor(s.camera_id)
        if cal is not None:
            geo = cal.get_geometry_for_capture(s.lens_position)
            if geo is not None and geo.fx > 0:
                fx_vals.append(float(geo.fx))
    target_fx = float(np.median(fx_vals)) if fx_vals else None

    prepared_frames: list[LinearSensorFrame] = []
    for idx, sensor in enumerate(ordered):
        raw_norm, sat_mask, rel_b = prepared_raw_map[id(sensor)]

        sensor_ev = max(
            float(sensor.exposure_ns) * float(sensor.analog_gain) * float(sensor.digital_gain) * rel_b,
            1.0,
        )
        ev_scale = float(np.clip(ref_ev / sensor_ev, ev_scale_clamp[0], ev_scale_clamp[1]))

        cal = calib_db.get_sensor(sensor.camera_id)
        if sensor.is_monochrome:
            lin_rgb = np.stack([raw_norm, raw_norm, raw_norm], axis=-1).astype(np.float32)
        elif cal is not None and cal.color_cals:
            est_rg, est_bg = (
                (est_rg_ref, est_bg_ref)
                if idx == 0
                else _estimate_scene_chromaticity(raw_norm, sensor.bayer_pattern, sat_mask)
            )
            # Blend illuminants consistently toward reference chromaticity if cal matches
            rg_ratio, bg_ratio, fwd_mat = _blend_factory_illuminants(cal.color_cals, est_rg, est_bg)
            wb_r = 1.0 / max(rg_ratio, 1e-4)
            wb_b = 1.0 / max(bg_ratio, 1e-4)
            raw_wb = apply_white_balance(raw_norm, (wb_r, 1.0, 1.0, wb_b), sensor.bayer_pattern)
            lin_cam = demosaic_linear_ea(raw_wb, sensor.bayer_pattern)
            # Prevent magenta highlight cast: when raw photosites clip at 1.0, G clips first
            # while R/B are boosted by wb_r/wb_b (~1.7-1.9x). Smoothly desaturate clipped
            # highlights toward neutral [G, G, G] in camera space before the forward matrix.
            if np.any(sat_mask):
                sat_blur = cv2.GaussianBlur(
                    cv2.dilate(sat_mask.astype(np.float32), np.ones((3, 3), dtype=np.uint8)),
                    (7, 7),
                    0,
                )
                sat_w = np.clip(sat_blur, 0.0, 1.0)[..., None]
                neutral_cam = np.repeat(lin_cam[:, :, 1:2], 3, axis=2)
                lin_cam = (lin_cam * (1.0 - sat_w) + neutral_cam * sat_w).astype(np.float32)
            combined = (SRGB_FROM_XYZ_D50 @ fwd_mat).astype(np.float32)
            h, w, _ = lin_cam.shape
            lin_rgb = (lin_cam.reshape(-1, 3) @ combined.T).reshape(h, w, 3)
            lin_rgb = np.maximum(lin_rgb, 0.0).astype(np.float32)
        else:
            lin_cam = demosaic_linear_ea(raw_norm, sensor.bayer_pattern)
            lin_cam[:, :, 0] *= L16_DAYLIGHT_WB_GAINS[0]
            lin_cam[:, :, 1] *= L16_DAYLIGHT_WB_GAINS[1]
            lin_cam[:, :, 2] *= L16_DAYLIGHT_WB_GAINS[2]
            lin_rgb = np.maximum(lin_cam @ L16_COLOR_MATRIX_D65.T, 0.0).astype(np.float32)

        # Propagate raw saturation conservatively (dilate 1px so demosaic neighbors of clipped sites are marked)
        sat_u8 = cv2.dilate(sat_mask.astype(np.uint8), np.ones((3, 3), dtype=np.uint8), iterations=1)
        valid_u8 = np.ones(raw_norm.shape, dtype=np.float32)

        geo = cal.get_geometry_for_capture(sensor.lens_position) if cal is not None else None
        if geo is not None and geo.distortion is not None:
            lin_rgb = undistort_image(
                lin_rgb,
                geo.distortion,
                use_cuda=False,
                target_fx=target_fx,
                source_fx=float(geo.fx) if geo.fx > 0 else None,
            )
            valid_u8 = undistort_image(
                valid_u8,
                geo.distortion,
                use_cuda=False,
                target_fx=target_fx,
                source_fx=float(geo.fx) if geo.fx > 0 else None,
            )
            sat_f = undistort_image(
                sat_u8.astype(np.float32),
                geo.distortion,
                use_cuda=False,
                target_fx=target_fx,
                source_fx=float(geo.fx) if geo.fx > 0 else None,
            )
            sat_final = sat_f > 0.25
        else:
            sat_final = sat_u8 > 0

        valid_mask = valid_u8 > 0.99
        lin_clean = np.maximum(lin_rgb, 0.0).astype(np.float32)
        sharp_undist = _compute_optical_sharpness(lin_clean, valid_mask, ev_scale=ev_scale)
        # Preserve the post-black-level/hot-pixel/vignetting raw Bayer (pre-demosaic) for color sensors
        raw_bayer = raw_norm if not sensor.is_monochrome else None
        bayer_pat = sensor.bayer_pattern if not sensor.is_monochrome else None
        prepared_frames.append(
            LinearSensorFrame(
                camera_id=int(sensor.camera_id),
                focal_group=sensor.focal_group,
                linear_rgb=lin_clean,
                valid_mask=valid_mask,
                sat_mask=sat_final,
                is_monochrome=sensor.is_monochrome,
                exposure_ns=int(sensor.exposure_ns),
                total_gain=float(sensor.analog_gain) * float(sensor.digital_gain),
                relative_brightness=rel_b,
                exposure_scale_to_ref=ev_scale,
                lens_position=int(sensor.lens_position),
                mirror_position=int(sensor.mirror_position),
                sharpness_score=sharp_undist,
                raw_bayer=raw_bayer,
                bayer_pattern=bayer_pat,
            )
        )

    _ = cal_ref
    logger.info(
        "Extracted linear sensors for DSLR ISP",
        count=len(prepared_frames),
        ref_cam=prepared_frames[0].camera_id,
        mono_cams=[f.camera_id for f in prepared_frames if f.is_monochrome],
        sharpness={f.camera_id: round(f.sharpness_score, 4) for f in prepared_frames},
    )
    return prepared_frames, calib_db
