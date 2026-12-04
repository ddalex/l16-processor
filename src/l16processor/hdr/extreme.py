"""Extreme HDR multi-sensor & multi-bracket radiance fusion, local AgX tone mapping, and Ultra HDR export.

Supports:
- Single-shot firmware split-exposure / stacked `.lri` files
- Multi-LRI wide-EV manual-shutter bracket bursts (e.g. -4, -2, 0, +2, +4 EV) or `hdr_set_*.json` manifests
- Exposure-chained alignment (homography + epipolar-constrained DIS flow) across 6-10+ EV brightness gaps
- Optimal physical photon + read-noise inverse-variance fusion for both highlight rescue and shadow lifting
- Strict moving-object anti-ghosting via noise-normalized patch residuals
- Halo-free guided-filter local dynamic range compression feeding AgX filmic curve
- Scene-referred 32-bit float OpenEXR (`.exr`), 32-bit float TIFF, SDR JPEG, and Ultra HDR Gain-Map JPEG (ISO 21496-1 / XMP `hdrgm`)
"""

from __future__ import annotations

import io
import json
import math
import os
import struct
from dataclasses import dataclass, field
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

import cv2
import numpy as np
import tifffile
from numpy.typing import NDArray
from PIL import Image

from l16processor.core.logging import get_logger
from l16processor.core.types import FocalGroup
from l16processor.dslr.denoise import denoise_dslr_post_fusion, guided_filter
from l16processor.dslr.develop import (
    _apply_vibrance_oklab_approx,
    _auto_exposure_scale,
    _auto_wb_polish,
    agx_filmic_tonemap,
)
from l16processor.dslr.fusion import (
    _calibrated_fundamental_in_warped_canvas,
    _calibrated_homography_to_ref,
    _largest_valid_inscribed_rect,
    _luminance,
    _refine_homography_sift,
    _warp_with_bidirectional_dis,
)
from l16processor.dslr.raw_isp import LinearSensorFrame, extract_linear_sensors
from l16processor.lri.calibration import CalibrationDB

logger = get_logger(__name__)

_MP_TIFF_OFFSET_IN_FILE = 10
_MP_APP2_SIZE = 90


def _srgb_to_linear(srgb: NDArray[np.float32]) -> NDArray[np.float32]:
    x = np.clip(srgb, 0.0, 1.0).astype(np.float32)
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4)).astype(np.float32)


@dataclass
class ExtremeHDRConfig:
    """Configuration for multi-sensor / multi-bracket Extreme HDR processing."""

    focal_group: FocalGroup = FocalGroup.WIDE
    calib_path: Path | None = None
    read_noise_sigma: float = 0.0035
    shot_noise_gain: float = 0.0022
    min_sharpness_ratio: float = 0.72
    dis_max_flow: float = 340.0
    fb_max_err_px: float = 2.5
    max_epipolar_err_px: float = 4.5
    max_flow_jacobian: float = 0.28
    ghost_z_threshold: float = 3.2
    enable_mono_fusion: bool = True
    mono_luminance_weight: float = 1.8
    local_tonemap_strength: float = 0.65
    detail_boost: float = 1.12
    target_midtone: float = 0.155
    exposure_ev: float = 0.0
    vibrance: float = 1.08
    sharpen_amount: float = 0.24
    max_gainmap_stops: float = 4.0
    export_exr: bool = True
    export_tiff32: bool = True
    export_gainmap_jpeg: bool = True
    jpeg_quality: int = 95
    crop_valid_bounds: bool = True


@dataclass
class ExtremeBracketFrame:
    """LinearSensorFrame annotated with its source bracket index and absolute exposure value."""

    frame: LinearSensorFrame
    bracket_index: int
    abs_ev: float


@dataclass
class ExtremeHDRStats:
    """Quantitative diagnostics from Extreme HDR fusion and development."""

    input_lri_count: int
    total_frames_loaded: int
    fused_color_frames: int
    fused_mono_frames: int
    skipped_defocused: int
    ref_cam_id: int
    ref_bracket_index: int
    exposure_span_ev: float
    measured_dr_ev: float
    highlight_recovered_pct: float
    shadow_lifted_pct: float
    ghost_rejected_pct: float
    gainmap_headroom_stops: float = 0.0
    crop_box: tuple[int, int, int, int] = (0, 0, 0, 0)
    fused_cam_ev_offsets: list[tuple[int, int, float]] = field(default_factory=list)


@dataclass
class ExtremeHDRResult:
    """Outputs and diagnostics from the Extreme HDR pipeline."""

    linear_hdr: NDArray[np.float32]
    sdr_float: NDArray[np.float32]
    sdr_u8: NDArray[np.uint8]
    stats: ExtremeHDRStats
    sdr_jpg_path: Path | None = None
    ultrahdr_jpg_path: Path | None = None
    exr_path: Path | None = None
    tiff32_path: Path | None = None
    report_path: Path | None = None


def resolve_hdr_input_paths(inputs: Path | str | list[Path | str]) -> list[Path]:
    """Resolve a single .lri, directory of .lri files, list of .lri paths, or hdr_set_*.json manifest."""
    raw_list: list[Path] = (
        [Path(inputs)] if isinstance(inputs, (str, Path)) else [Path(p) for p in inputs]
    )
    resolved: list[Path] = []
    for p in raw_list:
        if p.is_dir():
            lris = sorted(p.glob("*.lri"))
            resolved.extend(lris)
        elif p.suffix.lower() == ".json":
            data = json.loads(p.read_text(encoding="utf-8"))
            shots = data.get("shots", [])
            for item in shots:
                fname = item.get("filename") if isinstance(item, dict) else str(item)
                if fname:
                    cand = Path(fname)
                    if not cand.is_absolute():
                        cand = p.parent / cand
                    if cand.exists():
                        resolved.append(cand)
        else:
            resolved.append(p)

    # Deduplicate preserving order
    unique: list[Path] = []
    seen: set[Path] = set()
    for path in resolved:
        rp = path.resolve()
        if rp not in seen:
            seen.add(rp)
            unique.append(path)
    if not unique:
        raise ValueError(f"No .lri inputs found from {inputs}")
    return unique


def _abs_exposure_value(frame: LinearSensorFrame) -> float:
    return max(
        float(frame.exposure_ns) * max(float(frame.total_gain), 1e-4) * max(float(frame.relative_brightness), 1e-4),
        1.0,
    )


def load_extreme_hdr_frames(
    inputs: Path | str | list[Path | str],
    config: ExtremeHDRConfig | None = None,
) -> tuple[list[ExtremeBracketFrame], CalibrationDB, int]:
    """Load one or more LRI files without ±2 EV clamping, selecting a crisp mid-EV anchor frame."""
    cfg = config or ExtremeHDRConfig()
    paths = resolve_hdr_input_paths(inputs)

    all_brackets: list[ExtremeBracketFrame] = []
    calib_db: CalibrationDB | None = None
    for b_idx, lri_path in enumerate(paths):
        frames, cdb = extract_linear_sensors(
            lri_path,
            focal_group=cfg.focal_group,
            calib_path=cfg.calib_path,
            ev_scale_clamp=(1.0 / 512.0, 512.0),
        )
        if calib_db is None:
            calib_db = cdb
        for fr in frames:
            all_brackets.append(
                ExtremeBracketFrame(frame=fr, bracket_index=b_idx, abs_ev=_abs_exposure_value(fr))
            )

    assert calib_db is not None
    if not all_brackets:
        raise ValueError("No sensor frames extracted for Extreme HDR")

    color_items = [b for b in all_brackets if not b.frame.is_monochrome]
    mono_items = [b for b in all_brackets if b.frame.is_monochrome]
    pool = color_items if color_items else all_brackets

    # Choose the anchor frame near the median log-exposure with low clipping and high sharpness
    log_evs = np.array([math.log2(b.abs_ev) for b in pool], dtype=np.float64)
    med_log_ev = float(np.median(log_evs))

    # Candidates within 1.25 EV of median exposure (fall back to all if none)
    mid_pool = [b for b in pool if abs(math.log2(b.abs_ev) - med_log_ev) <= 1.25] or pool
    low_sat_pool = [b for b in mid_pool if float(np.mean(b.frame.sat_mask)) < 0.25] or mid_pool
    max_sharp = max((b.frame.sharpness_score for b in low_sat_pool), default=1.0)
    sharp_pool = [b for b in low_sat_pool if b.frame.sharpness_score >= 0.85 * max_sharp] or low_sat_pool

    pref_cam = 2 if cfg.focal_group == FocalGroup.WIDE else sharp_pool[0].frame.camera_id
    pref_matches = [b for b in sharp_pool if b.frame.camera_id == pref_cam]
    if pref_matches:
        anchor = min(pref_matches, key=lambda b: abs(math.log2(b.abs_ev) - med_log_ev))
    else:
        anchor = min(
            sharp_pool,
            key=lambda b: (abs(math.log2(b.abs_ev) - med_log_ev), -b.frame.sharpness_score),
        )

    anchor_ev = anchor.abs_ev
    for item in all_brackets:
        item.frame.exposure_scale_to_ref = float(np.clip(anchor_ev / item.abs_ev, 1.0 / 512.0, 512.0))

    # Order color frames outward from anchor by |log2 EV offset| for exposure-chained alignment
    other_colors = [b for b in color_items if b is not anchor]
    other_colors.sort(key=lambda b: (abs(math.log2(b.abs_ev / anchor_ev)), b.bracket_index, b.frame.camera_id))
    ordered = [anchor] + other_colors + mono_items
    return ordered, calib_db, len(paths)


def _to_hdr_flow_u8(
    linear_lum: NDArray[np.float32],
    ref_scale_percentile: float | None = None,
) -> NDArray[np.uint8]:
    """Noise-safe log2 tone compression to uint8 for SIFT + DIS alignment across wide EV gaps."""
    pos = np.maximum(linear_lum, 0.0)
    if ref_scale_percentile is None:
        valid = pos[pos > 1e-4]
        anchor = float(np.percentile(valid, 85.0)) if valid.size > 64 else 0.25
    else:
        anchor = ref_scale_percentile
    anchor = max(anchor, 0.02)
    # Softly suppress pure read-noise floor before log stretch so CLAHE does not chase dark grain
    smooth = cv2.GaussianBlur(pos, (3, 3), 0.75)
    norm = smooth / np.float32(anchor)
    log_u = np.log1p(norm * 14.0) / np.log1p(14.0 * 4.0)
    u8 = np.clip(log_u * 255.0, 0.0, 255.0).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=1.4, tileGridSize=(8, 8))
    return clahe.apply(u8)


def _sensor_saturation_taper(
    linear_rgb_raw: NDArray[np.float32],
    sat_mask: NDArray[np.bool_],
) -> NDArray[np.float32]:
    """Smooth [0, 1] reliability taper approaching raw saturation knee (0 at clipped photosites)."""
    max_c = np.max(linear_rgb_raw, axis=2)
    taper = np.clip((0.95 - max_c) / 0.13, 0.0, 1.0).astype(np.float32)
    taper = taper * taper
    taper[sat_mask] = 0.0
    return taper


def _physical_variance_in_ref_units(
    raw_linear_rgb: NDArray[np.float32],
    scale_to_ref: float,
    read_sigma: float,
    shot_gain: float,
) -> NDArray[np.float32]:
    """Physical per-pixel variance Var(s * y) = s^2 * (sigma_read^2 + k_shot * y_lum)."""
    y_raw = np.maximum(_luminance(raw_linear_rgb), 0.0)
    var_raw = (read_sigma * read_sigma) + (shot_gain * y_raw)
    return (np.float32(scale_to_ref * scale_to_ref) * var_raw).astype(np.float32)


def _match_wide_ev_rgb_gains(
    running_hdr: NDArray[np.float32],
    running_valid_w: NDArray[np.float32],
    sec_warped_raw: NDArray[np.float32],
    sec_valid: NDArray[np.bool_],
    sec_sat: NDArray[np.bool_],
    nominal_scale: float,
    read_sigma: float,
) -> tuple[NDArray[np.float32], float]:
    """Match per-channel linear gain on mutually high-SNR, unsaturated overlap without selection bias."""
    run_y = _luminance(running_hdr)
    sec_raw_y = _luminance(sec_warped_raw)

    # Box-smooth luminance before thresholding so positive noise spikes cannot create truncation bias
    run_s = cv2.boxFilter(run_y, cv2.CV_32F, (5, 5))
    sec_s = cv2.boxFilter(sec_raw_y, cv2.CV_32F, (5, 5))
    sec_nom_s = sec_s * np.float32(nominal_scale)

    # Erode unsaturated mask so 5x5 box smoothing never mixes saturated pixels into gain ratios
    strict_unsat = cv2.erode((~sec_sat).astype(np.uint8), np.ones((7, 7), dtype=np.uint8)) > 0
    strict_run_ok = cv2.erode((running_valid_w > 1e-2).astype(np.uint8), np.ones((7, 7), dtype=np.uint8)) > 0
    snr_floor = max(read_sigma * 10.0, 0.035)
    ok = (
        sec_valid
        & strict_unsat
        & strict_run_ok
        & (sec_s > snr_floor)
        & (sec_s < 0.78)
        & (run_s > snr_floor)
        & (sec_nom_s > 1e-4)
    )
    min_pixels = max(600, int(0.015 * run_y.size))
    if int(np.count_nonzero(ok)) < min_pixels:
        return np.array([nominal_scale, nominal_scale, nominal_scale], dtype=np.float32), nominal_scale

    ratios = run_s[ok] / np.maximum(sec_nom_s[ok], 1e-6)
    rel_adj = float(np.clip(np.median(ratios), 0.88, 1.14))
    ev_gain = float(nominal_scale * rel_adj)

    gains = np.empty(3, dtype=np.float32)
    for c in range(3):
        r_c = cv2.boxFilter(running_hdr[:, :, c], cv2.CV_32F, (5, 5))
        s_c = cv2.boxFilter(sec_warped_raw[:, :, c], cv2.CV_32F, (5, 5))
        c_ratios = r_c[ok] / np.maximum(s_c[ok] * np.float32(ev_gain), 1e-6)
        gains[c] = np.float32(ev_gain * float(np.clip(np.median(c_ratios), 0.88, 1.14)))
    return gains, ev_gain


def fuse_extreme_hdr_linear(
    brackets: list[ExtremeBracketFrame],
    calib_db: CalibrationDB,
    config: ExtremeHDRConfig | None = None,
    input_lri_count: int = 1,
) -> tuple[NDArray[np.float32], ExtremeHDRStats]:
    """Exposure-chained, inverse-variance linear Extreme HDR fusion with motion anti-ghosting."""
    cfg = config or ExtremeHDRConfig()
    anchor_b = brackets[0]
    ref = anchor_b.frame
    h, w = ref.linear_rgb.shape[:2]

    # Initialize running radiance & inverse-variance weight from anchor frame
    ref_taper = _sensor_saturation_taper(ref.linear_rgb, ref.sat_mask)
    ref_var = _physical_variance_in_ref_units(ref.linear_rgb, 1.0, cfg.read_noise_sigma, cfg.shot_noise_gain)
    inv_var_ref = np.where(ref.valid_mask, ref_taper / np.maximum(ref_var, 1e-10), 0.0).astype(np.float32)

    # Tiny anchor fallback weight where ref is clipped so no pixel ever divides by zero
    clipped_fallback_w = np.where(ref.valid_mask & (ref_taper <= 0.0), 1e-4, 0.0).astype(np.float32)
    accum_w = (inv_var_ref + clipped_fallback_w).astype(np.float32)
    accum_rgb = (ref.linear_rgb * accum_w[:, :, None]).astype(np.float32)

    # Track reference saturation & noisy shadow masks for diagnostic coverage reporting
    ref_y = _luminance(ref.linear_rgb)
    ref_clipped_mask = ref.sat_mask | (np.max(ref.linear_rgb, axis=2) >= 0.90)
    ref_shadow_mask = ref.valid_mask & (ref_y < cfg.read_noise_sigma * 8.0)

    recovered_hl_mask = np.zeros((h, w), dtype=bool)
    lifted_shadow_mask = np.zeros((h, w), dtype=bool)
    ghost_reject_accum = np.zeros((h, w), dtype=bool)

    color_secs = [b for b in brackets[1:] if not b.frame.is_monochrome]
    mono_secs = [b for b in brackets[1:] if b.frame.is_monochrome]

    fused_color_count = 1
    fused_mono_count = 0
    skipped_defocused = 0
    fused_cam_ev_offsets: list[tuple[int, int, float]] = [(ref.camera_id, anchor_b.bracket_index, 0.0)]
    used_abs_evs: list[float] = [anchor_b.abs_ev]

    for sec_b in color_secs:
        sec = sec_b.frame
        ev_offset = math.log2(sec_b.abs_ev / anchor_b.abs_ev)
        same_bracket = sec_b.bracket_index == anchor_b.bracket_index

        # Sharpness gate: allow slightly softer score on extreme EV brackets (>1.5 EV away) where contrast drops
        s_ratio = (
            float(sec.sharpness_score) / max(float(ref.sharpness_score), 1e-6)
            if (sec.sharpness_score > 0.0 and ref.sharpness_score > 0.0)
            else 1.0
        )
        is_extreme_ev = abs(ev_offset) >= 1.25
        if (not is_extreme_ev) and s_ratio < cfg.min_sharpness_ratio:
            skipped_defocused += 1
            logger.info(
                f"Skipping defocused cam{sec.camera_id} (b={sec_b.bracket_index}, sharp_ratio={s_ratio:.2f})"
            )
            continue

        # Build running HDR radiance snapshot for exposure-chained alignment
        running_hdr = accum_rgb / np.maximum(accum_w[:, :, None], 1e-8)
        run_y = _luminance(running_hdr)
        sec_y_scaled = _luminance(sec.linear_rgb) * np.float32(sec.exposure_scale_to_ref)

        # Match dynamic-range ceiling between running HDR and this bracket so clipped areas match cleanly in flow
        run_p995 = float(np.percentile(run_y, 99.5)) if run_y.size > 0 else 1.0
        common_ceil = float(min(max(run_p995, 0.05), 0.94 * sec.exposure_scale_to_ref))
        run_y_flow = np.minimum(run_y, np.float32(common_ceil))
        sec_y_flow = np.minimum(sec_y_scaled, np.float32(common_ceil))

        pos_run = run_y_flow[run_y_flow > 1e-4]
        shared_p85 = float(np.percentile(pos_run, 85.0)) if pos_run.size > 64 else max(common_ceil * 0.5, 0.02)
        run_u8 = _to_hdr_flow_u8(run_y_flow, ref_scale_percentile=shared_p85)
        sec_u8 = _to_hdr_flow_u8(sec_y_flow, ref_scale_percentile=shared_p85)

        H_cal = _calibrated_homography_to_ref(ref, sec, calib_db)
        H_ref, H_delta, inliers = _refine_homography_sift(sec_u8, run_u8, H_cal)
        # Apply strict calibrated epipolar projection ONLY when both frames came from the same instant LRI
        F_warped = (
            _calibrated_fundamental_in_warped_canvas(ref, sec, calib_db, H_delta)
            if same_bracket
            else None
        )
        logger.debug(
            f"ExtremeHDR align cam{sec.camera_id} (b={sec_b.bracket_index}, ev={ev_offset:+.2f})",
            inliers=inliers,
            same_bracket=same_bracket,
        )

        warped_raw, w_valid, w_sat, fb_conf = _warp_with_bidirectional_dis(
            sec.linear_rgb,
            sec.valid_mask,
            sec.sat_mask,
            sec_u8,
            run_u8,
            H_ref,
            cfg.dis_max_flow,
            cfg.fb_max_err_px,
            F_warped=F_warped,
            max_epipolar_err_px=cfg.max_epipolar_err_px,
            max_flow_jacobian=cfg.max_flow_jacobian,
        )

        rgb_gains, ev_gain = _match_wide_ev_rgb_gains(
            running_hdr,
            accum_w,
            warped_raw,
            w_valid,
            w_sat,
            sec.exposure_scale_to_ref,
            cfg.read_noise_sigma,
        )
        warped_scene = (warped_raw * rgb_gains.reshape(1, 1, 3)).astype(np.float32)

        # Physical variance of this frame in reference units + running estimate variance (1 / accum_w)
        sec_taper = _sensor_saturation_taper(warped_raw, w_sat)
        sec_var = _physical_variance_in_ref_units(
            warped_raw, ev_gain, cfg.read_noise_sigma, cfg.shot_noise_gain
        )
        run_var = (1.0 / np.maximum(accum_w, 1e-4)).astype(np.float32)

        # Noise-normalized signed 7x7 patch z-score catches moving objects & parallax ghosting accurately
        # across arbitrary EV gaps (while averaging out independent sensor shot noise ~7x)
        diff_patch = cv2.boxFilter(warped_scene - running_hdr, cv2.CV_32F, (7, 7))
        abs_diff = np.mean(np.abs(diff_patch), axis=2)
        # Expected patch-mean std (7x7 averaging reduces independent noise by ~1/5, plus small calibration tolerance)
        combined_std = np.sqrt(np.maximum((sec_var + run_var) / 16.0, 0.0) + (0.045 * np.maximum(run_y, 0.0)) ** 2)
        z_score = abs_diff / np.maximum(combined_std, 1e-5)

        w_ghost = np.exp(-0.5 * (np.maximum(z_score - 1.2, 0.0) / max(cfg.ghost_z_threshold, 1.0)) ** 2).astype(
            np.float32
        )

        # Where running estimate is clipped (tiny accum_w <= 1e-3), do NOT let clipped reference veto dark-bracket rescue
        run_is_clipped = accum_w <= 1e-2
        can_rescue_hl = run_is_clipped & w_valid & (sec_taper > 0.05) & (fb_conf > 0.35)
        w_ghost = np.where(can_rescue_hl, np.maximum(w_ghost, 0.90), w_ghost)

        # Where running estimate is severely noise-dominated in deep shadows and this frame is a bright bracket
        # (+EV, ev_gain < 0.7), relax z-score slightly only when geometry is rock solid
        sec_is_brighter = ev_gain < 0.75
        if sec_is_brighter:
            in_deep_shadow = (run_y < cfg.read_noise_sigma * 6.0) & (fb_conf > 0.55)
            w_ghost = np.where(
                in_deep_shadow,
                np.exp(-0.5 * (np.maximum(z_score - 2.0, 0.0) / (cfg.ghost_z_threshold * 1.5)) ** 2).astype(np.float32),
                w_ghost,
            )

        # Record pixels actively rejected for motion/parallax ghosting on valid non-saturated overlap
        ghost_overlap = w_valid & (sec_taper > 0.2) & (~run_is_clipped) & (fb_conf > 0.5)
        ghost_reject_accum |= ghost_overlap & (w_ghost < 0.25)

        sharp_w = 1.0 if is_extreme_ev else float(np.clip((s_ratio - 0.68) / 0.28, 0.20, 1.0) ** 2)
        inv_var_sec = np.where(w_valid, sec_taper / np.maximum(sec_var, 1e-10), 0.0).astype(np.float32)
        w_sec = inv_var_sec * fb_conf * w_ghost * np.float32(sharp_w)

        if np.any(can_rescue_hl):
            recovered_hl_mask |= can_rescue_hl & ref_clipped_mask
        if sec_is_brighter:
            lifted_shadow_mask |= ref_shadow_mask & (w_sec > accum_w * 0.5)

        accum_rgb += warped_scene * w_sec[:, :, None]
        accum_w += w_sec
        fused_color_count += 1
        fused_cam_ev_offsets.append((sec.camera_id, sec_b.bracket_index, round(ev_offset, 2)))
        used_abs_evs.append(sec_b.abs_ev)

    fused_rgb = (accum_rgb / np.maximum(accum_w[:, :, None], 1e-8)).astype(np.float32)
    fused_y = _luminance(fused_rgb)

    # Optional monochrome luminance refinement (cam1)
    if cfg.enable_mono_fusion and mono_secs:
        pos_f = fused_y[fused_y > 1e-4]
        shared_p85 = float(np.percentile(pos_f, 85.0)) if pos_f.size > 64 else 0.25
        fused_u8 = _to_hdr_flow_u8(fused_y, ref_scale_percentile=shared_p85)
        y_mono_accum = np.zeros((h, w), dtype=np.float32)
        w_mono_accum = np.zeros((h, w), dtype=np.float32)

        for mono_b in mono_secs:
            mono = mono_b.frame
            same_bracket = mono_b.bracket_index == anchor_b.bracket_index
            mono_y_init = _luminance(mono.linear_rgb)
            ref_pos = fused_y > 0.01
            mono_pos = mono_y_init > 0.01
            init_scale = (
                float(np.median(fused_y[ref_pos]) / max(float(np.median(mono_y_init[mono_pos])), 1e-4))
                if (np.any(ref_pos) and np.any(mono_pos))
                else mono.exposure_scale_to_ref
            )
            mono_u8 = _to_hdr_flow_u8(mono_y_init * np.float32(init_scale), ref_scale_percentile=shared_p85)
            H_cal = _calibrated_homography_to_ref(ref, mono, calib_db)
            H_ref, H_delta_m, _ = _refine_homography_sift(mono_u8, fused_u8, H_cal)
            F_warped_m = (
                _calibrated_fundamental_in_warped_canvas(ref, mono, calib_db, H_delta_m)
                if same_bracket
                else None
            )

            warped_m3, w_valid, w_sat, fb_conf = _warp_with_bidirectional_dis(
                mono.linear_rgb,
                mono.valid_mask,
                mono.sat_mask,
                mono_u8,
                fused_u8,
                H_ref,
                cfg.dis_max_flow,
                cfg.fb_max_err_px,
                F_warped=F_warped_m,
                max_epipolar_err_px=cfg.max_epipolar_err_px,
                max_flow_jacobian=cfg.max_flow_jacobian,
            )
            m_y_raw = _luminance(warped_m3)
            ok_m = w_valid & (~w_sat) & (fused_y > 0.02) & (fused_y < 0.85) & (m_y_raw > 0.015) & (m_y_raw < 0.80)
            g_mono = (
                float(np.median(fused_y[ok_m] / np.maximum(m_y_raw[ok_m], 1e-5)))
                if int(np.count_nonzero(ok_m)) >= 400
                else init_scale
            )
            m_y = m_y_raw * np.float32(g_mono)

            lf_rgb = cv2.GaussianBlur(fused_y, (0, 0), sigmaX=24.0, sigmaY=24.0)
            lf_mono = cv2.GaussianBlur(m_y, (0, 0), sigmaX=24.0, sigmaY=24.0)
            spec_ratio = np.clip(lf_rgb / np.maximum(lf_mono, 1e-4), 0.65, 1.55).astype(np.float32)
            m_y_matched = m_y * spec_ratio

            m_taper = _sensor_saturation_taper(warped_m3, w_sat)
            m_var = _physical_variance_in_ref_units(
                warped_m3, g_mono, cfg.read_noise_sigma, cfg.shot_noise_gain
            )
            run_var = (1.0 / np.maximum(accum_w, 1e-4)).astype(np.float32)
            diff_m = np.abs(cv2.boxFilter(m_y_matched - fused_y, cv2.CV_32F, (7, 7)))
            std_m = np.sqrt(np.maximum((m_var + run_var) / 16.0, 0.0) + (0.05 * np.maximum(fused_y, 0.0)) ** 2)
            w_ghost_m = np.exp(-0.5 * (np.maximum(diff_m / np.maximum(std_m, 1e-5) - 1.2, 0.0) / cfg.ghost_z_threshold) ** 2).astype(
                np.float32
            )

            w_m = np.where(w_valid, m_taper / np.maximum(m_var, 1e-10), 0.0).astype(np.float32)
            w_m = w_m * fb_conf * w_ghost_m * np.float32(cfg.mono_luminance_weight)
            y_mono_accum += m_y_matched * w_m
            w_mono_accum += w_m
            fused_mono_count += 1
            fused_cam_ev_offsets.append(
                (mono.camera_id, mono_b.bracket_index, round(math.log2(mono_b.abs_ev / anchor_b.abs_ev), 2))
            )
            used_abs_evs.append(mono_b.abs_ev)

        if np.any(w_mono_accum > 0):
            y_final = (accum_w * fused_y + y_mono_accum) / np.maximum(accum_w + w_mono_accum, 1e-8)
            lum_scale = y_final / np.maximum(fused_y, 1e-6)
            safe_dark = fused_y < 1e-4
            fused_rgb = np.where(
                safe_dark[:, :, None],
                y_final[:, :, None],
                fused_rgb * lum_scale[:, :, None],
            ).astype(np.float32)

    if cfg.crop_valid_bounds and not np.all(ref.valid_mask):
        y0, y1, x0, x1 = _largest_valid_inscribed_rect(ref.valid_mask, margin=4)
        fused_rgb = fused_rgb[y0:y1, x0:x1]
    else:
        y0, y1, x0, x1 = 0, h, 0, w

    fused_rgb = np.maximum(fused_rgb, 0.0).astype(np.float32)

    # Measure physical exposure span & achieved linear scene dynamic range (EV)
    ev_span = math.log2(max(used_abs_evs) / max(min(used_abs_evs), 1e-6)) if len(used_abs_evs) >= 2 else 0.0
    fy_crop = _luminance(fused_rgb)
    pos_crop = fy_crop[fy_crop > 1e-6]
    if pos_crop.size > 64:
        p_hi = float(np.percentile(pos_crop, 99.95))
        # Noise-bounded shadow floor scales down with exposure span & sqrt(N) fusion
        min_scale = min(anchor_b.abs_ev / max(used_abs_evs), 1.0)
        eff_noise_floor = max(cfg.read_noise_sigma * min_scale / math.sqrt(max(fused_color_count, 1)), 1e-5)
        p_lo = max(float(np.percentile(pos_crop, 0.5)), eff_noise_floor)
        measured_dr = max(0.0, math.log2(max(p_hi, 1e-5) / p_lo))
    else:
        measured_dr = 0.0

    stats = ExtremeHDRStats(
        input_lri_count=input_lri_count,
        total_frames_loaded=len(brackets),
        fused_color_frames=fused_color_count,
        fused_mono_frames=fused_mono_count,
        skipped_defocused=skipped_defocused,
        ref_cam_id=ref.camera_id,
        ref_bracket_index=anchor_b.bracket_index,
        exposure_span_ev=round(ev_span, 2),
        measured_dr_ev=round(measured_dr, 2),
        highlight_recovered_pct=round(float(np.mean(recovered_hl_mask) * 100.0), 3),
        shadow_lifted_pct=round(float(np.mean(lifted_shadow_mask) * 100.0), 3),
        ghost_rejected_pct=round(float(np.mean(ghost_reject_accum) * 100.0), 3),
        crop_box=(y0, y1, x0, x1),
        fused_cam_ev_offsets=fused_cam_ev_offsets,
    )
    logger.info("Extreme HDR linear fusion complete", **stats.__dict__)
    return fused_rgb, stats


def tonemap_extreme_hdr_local_agx(
    linear_hdr: NDArray[np.float32],
    config: ExtremeHDRConfig | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.uint8]]:
    """Develop scene-referred Extreme HDR into halo-free local-compressed SDR + aligned linear HDR.

    Returns:
        (hdr_normalized, sdr_float, sdr_u8) where ``hdr_normalized`` is white-balanced & exposure-fitted
        scene-referred linear HDR aligned to SDR diffuse white = 1.0 (for EXR + Ultra HDR Gain-Map export).
    """
    cfg = config or ExtremeHDRConfig()
    hdr = np.maximum(linear_hdr, 0.0).astype(np.float32)

    hdr = _auto_wb_polish(hdr, max_shift=0.09)
    ev_scale = _auto_exposure_scale(hdr, target_mid=cfg.target_midtone) * (2.0 ** cfg.exposure_ev)
    hdr = (hdr * np.float32(ev_scale)).astype(np.float32)

    hdr, sigma_y = denoise_dslr_post_fusion(hdr, luma_strength=0.95, chroma_strength=1.15)
    hdr_master = np.maximum(hdr, 0.0).astype(np.float32)

    # Halo-free edge-preserving guided-filter local dynamic range compression in log2 luminance
    y = np.maximum(_luminance(hdr_master), 1e-6)
    h, w = y.shape
    log_y = np.log2(y + np.float32(1e-4)).astype(np.float32)

    p_lo, p_hi = np.percentile(log_y, [1.0, 99.5])
    scene_span_ev = float(max(p_hi - p_lo, 1.0))

    if cfg.local_tonemap_strength > 0.01 and scene_span_ev > 8.5:
        radius = max(16, min(96, max(h, w) // 28))
        base = guided_filter(log_y, log_y, radius=radius, eps=0.14)
        detail = log_y - base

        # Compress only excess DR beyond ~10.5 EV softly toward natural photographic target
        target_span = 10.5
        ideal_alpha = target_span / scene_span_ev
        alpha = float(1.0 - cfg.local_tonemap_strength * (1.0 - np.clip(ideal_alpha, 0.42, 1.0)))
        pivot = float(np.median(base))
        base_comp = pivot + np.float32(alpha) * (base - np.float32(pivot))

        # Protect deep shadows from boosting noise in detail layer
        shadow_gate = np.clip((y - 0.008) / 0.03, 0.25, 1.0).astype(np.float32)
        log_out = base_comp + (1.0 + np.float32(cfg.detail_boost - 1.0) * shadow_gate) * detail
        y_comp = np.maximum(np.power(2.0, log_out) - np.float32(1e-4), 0.0).astype(np.float32)

        # Preserve hue cleanly with gentle desaturation exponent (0.93) on strongly compressed extremes
        ratio = np.clip(y_comp / np.maximum(y, 1e-6), 0.05, 16.0)
        hdr_for_agx = np.maximum(hdr_master * ratio[:, :, None], 0.0).astype(np.float32)
    else:
        hdr_for_agx = hdr_master

    srgb = agx_filmic_tonemap(hdr_for_agx)
    srgb = _apply_vibrance_oklab_approx(srgb, cfg.vibrance)

    if cfg.sharpen_amount > 0.005:
        y_now = _luminance(srgb)
        y_blur = cv2.GaussianBlur(y_now, (0, 0), sigmaX=0.75, sigmaY=0.75)
        hp = y_now - y_blur
        thresh = max(sigma_y * 3.5, 0.016)
        noise_gate = np.clip((np.abs(hp) - thresh) / thresh, 0.0, 1.0).astype(np.float32)
        shadow_gate = np.clip((y_now - 0.08) / 0.18, 0.0, 1.0).astype(np.float32)
        y_sharp = np.clip(y_now + cfg.sharpen_amount * noise_gate * shadow_gate * np.clip(hp, -0.05, 0.05), 0.0, 1.0)
        srgb = np.clip(srgb * (y_sharp / np.maximum(y_now, 1e-4))[:, :, None], 0.0, 1.0).astype(np.float32)

    srgb_u8 = np.clip(np.rint(srgb * 255.0), 0, 255).astype(np.uint8)
    return hdr_master, srgb, srgb_u8


def _inject_jpeg_app_segments(jpeg_bytes: bytes, segments: list[bytes]) -> bytes:
    """Insert APPn segments immediately after SOI (FFD8) of an encoded JPEG."""
    if len(jpeg_bytes) < 2 or jpeg_bytes[:2] != b"\xff\xd8":
        raise ValueError("Invalid JPEG stream missing SOI")
    return b"\xff\xd8" + b"".join(segments) + jpeg_bytes[2:]


def _build_xmp_app1_segment(xmp_xml: str) -> bytes:
    payload = b"http://ns.adobe.com/xap/1.0/\x00" + xmp_xml.encode("utf-8")
    return struct.pack(">HH", 0xFFE1, len(payload) + 2) + payload


def _build_mpf_app2_segment(primary_total_size: int, gainmap_size: int, gainmap_offset_from_tiff: int) -> bytes:
    """Build CIPA DC-007 MPF APP2 marker indexing Primary + GainMap secondary JPEG."""
    app2 = bytearray()
    app2 += struct.pack(">HH", 0xFFE2, _MP_APP2_SIZE - 2)
    app2 += b"MPF\x00"
    app2 += b"II*\x00" + struct.pack("<I", 8)
    # 3 IFD tags: MPFVersion (0xB000), NumberOfImages (0xB001), MPEntry (0xB002)
    app2 += struct.pack("<H", 3)
    app2 += struct.pack("<HHI4s", 0xB000, 7, 4, b"0100")
    app2 += struct.pack("<HHII", 0xB001, 4, 1, 2)
    app2 += struct.pack("<HHII", 0xB002, 7, 32, 50)
    app2 += struct.pack("<I", 0)
    # Entry 0: Primary baseline image (type 0x030000)
    app2 += struct.pack("<IIII", 0x030000, primary_total_size, 0, 0)
    # Entry 1: Secondary GainMap image (type 0x000000)
    app2 += struct.pack("<IIII", 0x000000, gainmap_size, gainmap_offset_from_tiff, 0)
    assert len(app2) == _MP_APP2_SIZE
    return bytes(app2)


def build_ultrahdr_gainmap_jpeg(
    hdr_linear: NDArray[np.float32],
    sdr_u8: NDArray[np.uint8],
    max_stops: float = 4.0,
    quality: int = 95,
) -> tuple[bytes, float]:
    """Encode an Ultra HDR / ISO 21496-1 / XMP ``hdrgm`` Gain-Map JPEG readable on iPhone XDR, macOS, Chrome & Android."""
    sdr_lin = _srgb_to_linear(sdr_u8.astype(np.float32) / 255.0)
    y_sdr = np.maximum(_luminance(sdr_lin), 0.0)
    y_hdr = np.maximum(_luminance(hdr_linear), 0.0)

    # Align diffuse midtones of HDR to SDR so SDR=1.0 corresponds to 0.0 gain-map stops
    mid_mask = (y_sdr > 0.10) & (y_sdr < 0.70) & (y_hdr > 1e-4)
    if int(np.count_nonzero(mid_mask)) > 256:
        mid_scale = float(np.median(y_sdr[mid_mask] / np.maximum(y_hdr[mid_mask], 1e-5)))
        y_hdr_aligned = y_hdr * np.float32(np.clip(mid_scale, 0.25, 4.0))
    else:
        y_hdr_aligned = y_hdr

    offset = np.float32(1.0 / 64.0)
    log_gain = np.log2((y_hdr_aligned + offset) / (y_sdr + offset)).astype(np.float32)

    # If a large featureless area (>25% of frame, e.g. hard-clipped overcast sky) is near white,
    # attenuate gain-map boost in flat saturated regions so clipped skies don't glow painfully on HDR screens.
    hi_mask = y_sdr > 0.85
    if float(np.mean(hi_mask)) > 0.25:
        grad_x = cv2.Sobel(y_sdr, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(y_sdr, cv2.CV_32F, 0, 1, ksize=3)
        flat_hi = hi_mask & (np.hypot(grad_x, grad_y) < 0.03)
        flat_w = cv2.GaussianBlur(flat_hi.astype(np.float32), (15, 15), 0)
        log_gain = log_gain * (1.0 - 0.85 * flat_w)

    p999 = float(np.percentile(log_gain, 99.9))
    gain_max = float(np.clip(max(p999, 0.25), 0.25, max_stops))
    gain_min = 0.0

    norm_gm = np.clip((log_gain - gain_min) / max(gain_max - gain_min, 1e-4), 0.0, 1.0)
    # Mild 2x downsampling of gain map keeps file tiny with zero visible banding (standard Ultra HDR practice)
    gh = max(16, norm_gm.shape[0] // 2)
    gw = max(16, norm_gm.shape[1] // 2)
    gm_small = cv2.resize(norm_gm, (gw, gh), interpolation=cv2.INTER_AREA)
    gm_u8 = np.clip(np.rint(gm_small * 255.0), 0, 255).astype(np.uint8)

    # Encode gain-map JPEG with hdrgm XMP metadata
    gm_xmp = (
        '<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="L16ExtremeHDR">'
        '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        '<rdf:Description rdf:about="" '
        'xmlns:hdrgm="http://ns.adobe.com/hdr-gain-map/1.0/" '
        'hdrgm:Version="1.0" '
        f'hdrgm:GainMapMin="{gain_min:.6f}" '
        f'hdrgm:GainMapMax="{gain_max:.6f}" '
        'hdrgm:Gamma="1.0" '
        'hdrgm:OffsetSDR="0.015625" '
        'hdrgm:OffsetHDR="0.015625" '
        'hdrgm:HDRCapacityMin="0.0" '
        f'hdrgm:HDRCapacityMax="{gain_max:.6f}" '
        'hdrgm:BaseRenditionIsHDR="False"/>'
        "</rdf:RDF></x:xmpmeta>"
    )
    gm_buf = io.BytesIO()
    Image.fromarray(gm_u8, mode="L").save(gm_buf, format="JPEG", quality=90)
    gm_jpeg = _inject_jpeg_app_segments(gm_buf.getvalue(), [_build_xmp_app1_segment(gm_xmp)])

    # Encode primary SDR JPEG with GContainer XMP + MPF APP2 pointing to the appended GainMap JPEG
    primary_xmp = (
        '<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="L16ExtremeHDR">'
        '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        '<rdf:Description rdf:about="" '
        'xmlns:hdrgm="http://ns.adobe.com/hdr-gain-map/1.0/" '
        'xmlns:Container="http://ns.google.com/photos/1.0/container/" '
        'xmlns:Item="http://ns.google.com/photos/1.0/container/item/" '
        'hdrgm:Version="1.0">'
        "<Container:Directory><rdf:Seq>"
        '<rdf:li rdf:parseType="Resource"><Container:Item '
        'Item:Semantic="Primary" Item:Mime="image/jpeg"/></rdf:li>'
        '<rdf:li rdf:parseType="Resource"><Container:Item '
        f'Item:Semantic="GainMap" Item:Mime="image/jpeg" Item:Length="{len(gm_jpeg)}"/></rdf:li>'
        "</rdf:Seq></Container:Directory>"
        "</rdf:Description></rdf:RDF></x:xmpmeta>"
    )
    xmp_seg = _build_xmp_app1_segment(primary_xmp)

    pri_buf = io.BytesIO()
    Image.fromarray(sdr_u8, mode="RGB").save(pri_buf, format="JPEG", quality=quality, subsampling=0)
    pri_raw = pri_buf.getvalue()

    # Exact byte geometry: SOI(2) + xmp_seg + mpf_seg(90) + pri_raw[2:]
    # TIFF header inside MPF starts at 2 + len(xmp_seg) + 8
    primary_total = len(pri_raw) + len(xmp_seg) + _MP_APP2_SIZE
    tiff_header_pos = 2 + len(xmp_seg) + 8
    gm_offset_from_tiff = primary_total - tiff_header_pos
    mpf_seg = _build_mpf_app2_segment(primary_total, len(gm_jpeg), gm_offset_from_tiff)

    primary_final = _inject_jpeg_app_segments(pri_raw, [xmp_seg, mpf_seg])
    assert len(primary_final) == primary_total
    return primary_final + gm_jpeg, round(gain_max, 2)


def process_extreme_hdr(
    inputs: Path | str | list[Path | str],
    output_dir: Path | str,
    stem: str | None = None,
    config: ExtremeHDRConfig | None = None,
) -> ExtremeHDRResult:
    """Run full Extreme HDR pipeline from LRI(s)/manifest -> EXR + 32f TIFF + SDR JPG + Ultra HDR Gain-Map JPG."""
    cfg = config or ExtremeHDRConfig()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = resolve_hdr_input_paths(inputs)
    out_stem = stem or paths[0].stem

    brackets, calib_db, n_lris = load_extreme_hdr_frames(paths, cfg)
    linear_hdr, stats = fuse_extreme_hdr_linear(brackets, calib_db, cfg, input_lri_count=n_lris)
    hdr_master, sdr_float, sdr_u8 = tonemap_extreme_hdr_local_agx(linear_hdr, cfg)

    sdr_jpg_path = out_dir / f"{out_stem}_extreme_hdr_sdr.jpg"
    Image.fromarray(sdr_u8, mode="RGB").save(
        sdr_jpg_path, format="JPEG", quality=cfg.jpeg_quality, subsampling=0
    )

    ultrahdr_jpg_path: Path | None = None
    if cfg.export_gainmap_jpeg:
        uhdr_bytes, headroom = build_ultrahdr_gainmap_jpeg(
            hdr_master, sdr_u8, max_stops=cfg.max_gainmap_stops, quality=cfg.jpeg_quality
        )
        stats.gainmap_headroom_stops = headroom
        ultrahdr_jpg_path = out_dir / f"{out_stem}_extreme_hdr_ultrahdr.jpg"
        ultrahdr_jpg_path.write_bytes(uhdr_bytes)

    exr_path: Path | None = None
    if cfg.export_exr:
        exr_path = out_dir / f"{out_stem}_extreme_hdr.exr"
        # OpenCV expects BGR channel order for OpenEXR float32
        ok = cv2.imwrite(str(exr_path), cv2.cvtColor(hdr_master, cv2.COLOR_RGB2BGR))
        if not ok:
            logger.warning("OpenEXR write failed via OpenCV", path=str(exr_path))
            exr_path = None

    tiff32_path: Path | None = None
    if cfg.export_tiff32:
        tiff32_path = out_dir / f"{out_stem}_extreme_hdr_32f.tiff"
        tifffile.imwrite(str(tiff32_path), hdr_master.astype(np.float32), photometric="rgb")

    report_path = out_dir / f"{out_stem}_extreme_hdr_report.json"
    report_data = {
        "inputs": [str(p) for p in paths],
        "stats": stats.__dict__,
        "outputs": {
            "sdr_jpg": str(sdr_jpg_path),
            "ultrahdr_jpg": str(ultrahdr_jpg_path) if ultrahdr_jpg_path else None,
            "exr": str(exr_path) if exr_path else None,
            "tiff32": str(tiff32_path) if tiff32_path else None,
        },
    }
    report_path.write_text(json.dumps(report_data, indent=2), encoding="utf-8")

    return ExtremeHDRResult(
        linear_hdr=hdr_master,
        sdr_float=sdr_float,
        sdr_u8=sdr_u8,
        stats=stats,
        sdr_jpg_path=sdr_jpg_path,
        ultrahdr_jpg_path=ultrahdr_jpg_path,
        exr_path=exr_path,
        tiff32_path=tiff32_path,
        report_path=report_path,
    )
