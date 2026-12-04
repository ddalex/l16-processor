"""Stereoscopic video processing pipeline for Light L16 LRI sequences and .l16s containers."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray

from l16processor.core.logging import get_logger
from l16processor.core.types import BayerPattern
from l16processor.lri.calibration import CalibrationDB
from l16processor.lri.color_science import apply_forward_matrix
from l16processor.lri.extractor import (
    L16_COLOR_MATRIX_D65,
    L16_DAYLIGHT_WB_GAINS,
    LRISensorExtractor,
    _select_illuminant,
    apply_color_correction,
    apply_white_balance,
    bayer_phase_fix_ar1335,
    demosaic,
    linear_to_srgb,
    subtract_black_level,
)
from l16processor.lri.raw import (
    L16_BLACK_LEVEL,
    L16_WHITE_LEVEL,
    unpack_10bit_fast,
)
from l16processor.stereo.container import L16StereoContainerReader
from l16processor.stereo.encoder import encode_sbs_mp4, encode_spatial_mvhevc
from l16processor.stereo.rectify import StereoPairConfig, StereoRectifier, match_radiometry

logger = get_logger(__name__)

_DEFAULT_CALIB_PATH = Path(__file__).resolve().parents[3] / "lightcal" / "calibration.lri"


@dataclass
class StereoVideoConfig:
    """Configuration for stereoscopic video post-processing."""

    left_cam_id: int = 0
    right_cam_id: int = 4
    eye_width: int = 1920
    eye_height: int = 1080
    alpha: float = 0.0
    fps: float = 24.0
    interpolate_factor: int = 1
    output_format: Literal["sbs", "spatial", "both"] = "sbs"
    codec: Literal["h264", "hevc"] = "h264"
    crf: int = 18
    match_exposure: bool = True
    swap_eyes: bool = False
    still_duration_s: float = 2.0
    calib_path: Path | None = None
    audio_path: Path | None = None


@dataclass
class StereoVideoResult:
    """Outputs and calibrated stereo geometry summary."""

    sbs_path: Path | None = None
    spatial_path: Path | None = None
    spatial_manifest_path: Path | None = None
    frame_count: int = 0
    fps: float = 24.0
    baseline_mm: float = 43.2
    hfov_deg: float = 60.0
    left_cam_id: int = 0
    right_cam_id: int = 4
    eye_size: tuple[int, int] = (1920, 1080)


def _process_raw_sensor_to_srgb(
    raw_u16: NDArray[np.uint16],
    bayer_pattern: BayerPattern,
    camera_id: int,
    *,
    calib_db: CalibrationDB | None,
    sensor_type: int = 2,
    apply_phase_fix: bool = True,
    rotate_180_from_unpack: bool = True,
) -> NDArray[np.float32]:
    """Convert raw 10-bit uint16 Bayer array into linearized + sRGB float32 [0, 1]."""
    raw_f = subtract_black_level(raw_u16, L16_BLACK_LEVEL, bayer_pattern)
    raw_norm = np.clip(raw_f / float(L16_WHITE_LEVEL - L16_BLACK_LEVEL), 0.0, 1.0)
    if apply_phase_fix and sensor_type == 2:
        raw_norm = bayer_phase_fix_ar1335(raw_norm)
    if rotate_180_from_unpack:
        raw_norm = raw_norm[::-1, ::-1].copy()

    used_cal = False
    if calib_db is not None:
        cal_data = calib_db.get_sensor(camera_id)
        if cal_data is not None and cal_data.color_cals:
            color_cal = _select_illuminant(raw_norm, bayer_pattern, cal_data)
            wb_r = 1.0 / color_cal.rg_ratio
            wb_b = 1.0 / color_cal.bg_ratio
            raw_wb = apply_white_balance(raw_norm, (wb_r, 1.0, 1.0, wb_b), bayer_pattern)
            rgb = demosaic(raw_wb, bayer_pattern, use_gpu=False)
            rgb = apply_forward_matrix(rgb, color_cal.forward_matrix.to_numpy())
            used_cal = True

    if not used_cal:
        rgb = demosaic(raw_norm, bayer_pattern, use_gpu=False)
        rgb[:, :, 0] *= L16_DAYLIGHT_WB_GAINS[0]
        rgb[:, :, 1] *= L16_DAYLIGHT_WB_GAINS[1]
        rgb[:, :, 2] *= L16_DAYLIGHT_WB_GAINS[2]
        rgb = apply_color_correction(rgb, L16_COLOR_MATRIX_D65)

    rgb = np.clip(rgb, 0.0, 1.0)
    return linear_to_srgb(rgb).astype(np.float32)


def extract_stereo_pair_from_lri(
    lri_path: Path | str,
    left_cam_id: int = 0,
    right_cam_id: int = 4,
    calib_db: CalibrationDB | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Fast-extract ONLY the two stereo sensors from an LRI file without decoding all 16."""
    with LRISensorExtractor(lri_path) as ext:
        locs = ext.get_sensor_locations()
        by_cam = {}
        for loc in locs:
            if loc.module_info is not None:
                by_cam[int(loc.module_info.camera_id)] = loc
        if left_cam_id not in by_cam or right_cam_id not in by_cam:
            raise ValueError(
                f"Stereo pair cam{left_cam_id}+cam{right_cam_id} not found in {lri_path}; "
                f"available={sorted(by_cam.keys())}"
            )

        out = {}
        for cid in (left_cam_id, right_cam_id):
            loc = by_cam[cid]
            with open(lri_path, "rb") as f:
                f.seek(loc.data_offset)
                raw_bytes = f.read(loc.data_length)
            raw_u16 = unpack_10bit_fast(raw_bytes, loc.width, loc.height)
            out[cid] = _process_raw_sensor_to_srgb(
                raw_u16,
                loc.bayer_pattern,
                cid,
                calib_db=calib_db,
                sensor_type=loc.sensor_type,
                rotate_180_from_unpack=True,
            )
        return out[left_cam_id], out[right_cam_id]


def extract_stereo_pair_from_raw_bytes(
    left_raw: bytes,
    right_raw: bytes,
    width: int,
    height: int,
    left_cam_id: int,
    right_cam_id: int,
    left_bayer: BayerPattern,
    right_bayer: BayerPattern,
    left_exp_ns: int = 0,
    right_exp_ns: int = 0,
    left_gain: float = 1.0,
    right_gain: float = 1.0,
    calib_db: CalibrationDB | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Decode one frame from a .l16s stereo raw container (exact raw bytes as stored in LRI)."""
    left_u16 = unpack_10bit_fast(left_raw, width, height)
    right_u16 = unpack_10bit_fast(right_raw, width, height)

    left_rgb = _process_raw_sensor_to_srgb(
        left_u16, left_bayer, left_cam_id, calib_db=calib_db, rotate_180_from_unpack=True
    )
    right_rgb = _process_raw_sensor_to_srgb(
        right_u16, right_bayer, right_cam_id, calib_db=calib_db, rotate_180_from_unpack=True
    )

    if left_exp_ns > 0 and right_exp_ns > 0 and left_gain > 0 and right_gain > 0:
        ratio = (left_exp_ns * left_gain) / (right_exp_ns * right_gain)
        ratio = float(np.clip(ratio, 0.5, 2.0))
        if abs(ratio - 1.0) > 0.02:
            # Apply mild exposure compensation in approximate linear domain
            lin_r = np.power(np.clip(right_rgb, 0.0, 1.0), 2.2) * ratio
            right_rgb = np.power(np.clip(lin_r, 0.0, 1.0), 1.0 / 2.2).astype(np.float32)

    return left_rgb, right_rgb


def _warp_flow(img: NDArray[np.float32], flow: NDArray[np.float32]) -> NDArray[np.float32]:
    h, w = img.shape[:2]
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(
        img,
        grid_x + flow[:, :, 0],
        grid_y + flow[:, :, 1],
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def interpolate_stereo_frames(
    prev_l: NDArray[np.float32],
    prev_r: NDArray[np.float32],
    next_l: NDArray[np.float32],
    next_r: NDArray[np.float32],
    factor: int = 2,
) -> list[tuple[NDArray[np.float32], NDArray[np.float32]]]:
    """Generate ``factor - 1`` intermediate stereo frames using bidirectional DIS optical flow."""
    if factor <= 1:
        return []

    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    g_pl = cv2.cvtColor((np.clip(prev_l, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    g_nl = cv2.cvtColor((np.clip(next_l, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    g_pr = cv2.cvtColor((np.clip(prev_r, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    g_nr = cv2.cvtColor((np.clip(next_r, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)

    # Backward warp coordinates: flow_01 gives shift from next->prev in prev coordinates, etc.
    flow_nl_to_pl = dis.calc(g_nl, g_pl, None)
    flow_pl_to_nl = dis.calc(g_pl, g_nl, None)
    flow_nr_to_pr = dis.calc(g_nr, g_pr, None)
    flow_pr_to_nr = dis.calc(g_pr, g_nr, None)

    out: list[tuple[NDArray[np.float32], NDArray[np.float32]]] = []
    for k in range(1, factor):
        t = float(k) / float(factor)
        wl = (1.0 - t) * _warp_flow(prev_l, flow_pl_to_nl * (-t)) + t * _warp_flow(
            next_l, flow_nl_to_pl * (-(1.0 - t))
        )
        wr = (1.0 - t) * _warp_flow(prev_r, flow_pr_to_nr * (-t)) + t * _warp_flow(
            next_r, flow_nr_to_pr * (-(1.0 - t))
        )
        out.append((np.clip(wl, 0.0, 1.0).astype(np.float32), np.clip(wr, 0.0, 1.0).astype(np.float32)))
    return out


def _load_calib(calib_path: Path | None, input_path: Path | str | Sequence[Path | str] | None = None) -> CalibrationDB:
    if calib_path is not None:
        if not calib_path.exists():
            raise FileNotFoundError(f"Calibration LRI not found: {calib_path}")
        return CalibrationDB.load_from_lri(calib_path)

    # Auto-detect calibration embedded inside input .lri if available (per-unit factory cal)
    probe_lri: Path | None = None
    if isinstance(input_path, (list, tuple)) and input_path:
        probe_lri = Path(input_path[0])
    elif isinstance(input_path, (str, Path)):
        p = Path(input_path)
        if p.is_dir():
            cands = sorted(p.glob("*.lri"))
            if cands:
                probe_lri = cands[0]
        elif p.suffix.lower() == ".lri":
            probe_lri = p

    if probe_lri is not None and probe_lri.exists():
        try:
            embedded = CalibrationDB.load_from_lri(probe_lri)
            if embedded.sensors:
                return embedded
        except Exception:
            pass

    if not _DEFAULT_CALIB_PATH.exists():
        raise FileNotFoundError(f"Calibration LRI not found: {_DEFAULT_CALIB_PATH}")
    return CalibrationDB.load_from_lri(_DEFAULT_CALIB_PATH)


def _iter_source_pairs(
    input_path: Path | str | Sequence[Path | str],
    rectifier: StereoRectifier,
    calib_db: CalibrationDB,
    config: StereoVideoConfig,
) -> tuple[Iterator[tuple[NDArray[np.float32], NDArray[np.float32]]], float]:
    """Yield raw (or already-SBS) rectified stereo pairs depending on input kind."""
    effective_fps = float(config.fps)

    if isinstance(input_path, (list, tuple)):
        lri_files = sorted(Path(p) for p in input_path)
    else:
        p = Path(input_path)
        if p.is_dir():
            lri_files = sorted(p.glob("*.lri"))
            if not lri_files:
                raise FileNotFoundError(f"No .lri files found in directory: {p}")
        elif p.suffix.lower() == ".l16s":
            reader = L16StereoContainerReader(p)
            reader.open()
            assert reader.header is not None
            hdr = reader.header
            effective_fps = hdr.fps if config.fps == 24.0 and hdr.fps > 0 else float(config.fps)

            def _gen_l16s() -> Iterator[tuple[NDArray[np.float32], NDArray[np.float32]]]:
                try:
                    for fh, lraw, rraw in reader.iter_frames():
                        yield extract_stereo_pair_from_raw_bytes(
                            lraw,
                            rraw,
                            hdr.raw_width,
                            hdr.raw_height,
                            hdr.left_cam_id,
                            hdr.right_cam_id,
                            hdr.left_bayer,
                            hdr.right_bayer,
                            fh.left_exp_ns,
                            fh.right_exp_ns,
                            fh.left_gain,
                            fh.right_gain,
                            calib_db=calib_db,
                        )
                finally:
                    reader.close()

            return _gen_l16s(), effective_fps
        elif p.suffix.lower() in (".mp4", ".mov", ".mkv"):
            cap = cv2.VideoCapture(str(p))
            if not cap.isOpened():
                raise ValueError(f"Cannot open video file: {p}")
            vid_fps = cap.get(cv2.CAP_PROP_FPS) or float(config.fps)

            def _gen_mp4() -> Iterator[tuple[NDArray[np.float32], NDArray[np.float32]]]:
                try:
                    while True:
                        ok, bgr = cap.read()
                        if not ok:
                            break
                        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                        mid = rgb.shape[1] // 2
                        l_eye = rgb[:, :mid]
                        r_eye = rgb[:, mid:]
                        if (l_eye.shape[1], l_eye.shape[0]) != rectifier.eye_size:
                            l_eye = cv2.resize(l_eye, rectifier.eye_size, interpolation=cv2.INTER_AREA)
                            r_eye = cv2.resize(r_eye, rectifier.eye_size, interpolation=cv2.INTER_AREA)
                        yield l_eye, r_eye
                finally:
                    cap.release()

            return _gen_mp4(), float(vid_fps)
        else:
            lri_files = [p]

    if len(lri_files) == 1:
        n_repeat = max(int(round(config.still_duration_s * effective_fps)), 1)

        def _gen_single_lri() -> Iterator[tuple[NDArray[np.float32], NDArray[np.float32]]]:
            l_raw, r_raw = extract_stereo_pair_from_lri(
                lri_files[0], rectifier.left_cam_id, rectifier.right_cam_id, calib_db=calib_db
            )
            rect_l, rect_r = rectifier.rectify_pair(l_raw, r_raw)
            if config.match_exposure:
                rect_r, _ = match_radiometry(rect_l, rect_r)
            for _ in range(n_repeat):
                yield rect_l, rect_r

        return _gen_single_lri(), effective_fps

    def _gen_lri_seq() -> Iterator[tuple[NDArray[np.float32], NDArray[np.float32]]]:
        for lri_file in lri_files:
            yield extract_stereo_pair_from_lri(
                lri_file, rectifier.left_cam_id, rectifier.right_cam_id, calib_db=calib_db
            )

    return _gen_lri_seq(), effective_fps


def process_stereo_video(
    input_path: Path | str | Sequence[Path | str],
    output_path: Path | str,
    config: StereoVideoConfig | None = None,
) -> StereoVideoResult:
    """Process an LRI file/sequence, .l16s raw video, or SBS MP4 into calibrated stereo video."""
    cfg = config or StereoVideoConfig()
    calib_db = _load_calib(cfg.calib_path, input_path=input_path)
    pair_cfg = StereoPairConfig(
        left_cam_id=cfg.left_cam_id,
        right_cam_id=cfg.right_cam_id,
        eye_width=cfg.eye_width,
        eye_height=cfg.eye_height,
        alpha=cfg.alpha,
        match_exposure=cfg.match_exposure,
        swap_eyes=cfg.swap_eyes,
    )
    rectifier = StereoRectifier.from_calibration(calib_db, pair_cfg, src_size=(4160, 3120))

    raw_iter, src_fps = _iter_source_pairs(input_path, rectifier, calib_db, cfg)
    already_rectified = False
    if isinstance(input_path, (str, Path)):
        p = Path(input_path)
        if p.is_file() and p.suffix.lower() in (".lri", ".mp4", ".mov", ".mkv"):
            already_rectified = True

    out_fps = float(src_fps) * max(int(cfg.interpolate_factor), 1)
    frame_counter = {"count": 0}

    def _rectified_stream() -> Iterator[tuple[NDArray[np.float32], NDArray[np.float32]]]:
        ema_state: NDArray[np.float64] | None = None
        prev_pair: tuple[NDArray[np.float32], NDArray[np.float32]] | None = None

        for raw_l, raw_r in raw_iter:
            if already_rectified:
                rect_l, rect_r = raw_l, raw_r
            else:
                rect_l, rect_r = rectifier.rectify_pair(raw_l, raw_r)
                if cfg.match_exposure:
                    rect_r, ema_state = match_radiometry(rect_l, rect_r, ema_gains=ema_state)

            if prev_pair is not None and cfg.interpolate_factor > 1:
                mids = interpolate_stereo_frames(
                    prev_pair[0], prev_pair[1], rect_l, rect_r, factor=cfg.interpolate_factor
                )
                for mid in mids:
                    frame_counter["count"] += 1
                    yield mid

            frame_counter["count"] += 1
            yield rect_l, rect_r
            prev_pair = (rect_l, rect_r)

    out = Path(output_path)
    result = StereoVideoResult(
        fps=out_fps,
        baseline_mm=rectifier.baseline_mm,
        hfov_deg=rectifier.hfov_deg,
        left_cam_id=rectifier.left_cam_id,
        right_cam_id=rectifier.right_cam_id,
        eye_size=rectifier.eye_size,
    )

    if cfg.output_format == "sbs":
        result.sbs_path = encode_sbs_mp4(
            _rectified_stream(),
            out,
            cfg.eye_width,
            cfg.eye_height,
            fps=out_fps,
            codec=cfg.codec,
            crf=cfg.crf,
            baseline_mm=rectifier.baseline_mm,
            hfov_deg=rectifier.hfov_deg,
            audio_path=cfg.audio_path,
        )
        result.frame_count = frame_counter["count"]
    elif cfg.output_format == "spatial":
        info = encode_spatial_mvhevc(
            _rectified_stream(),
            out,
            cfg.eye_width,
            cfg.eye_height,
            fps=out_fps,
            crf=cfg.crf,
            baseline_mm=rectifier.baseline_mm,
            hfov_deg=rectifier.hfov_deg,
            audio_path=cfg.audio_path,
        )
        result.spatial_path = info.output_path
        result.spatial_manifest_path = info.manifest_path
        result.frame_count = frame_counter["count"]
    else:
        sbs_out = out.with_name(f"{out.stem}_sbs.mp4")
        spatial_out = out.with_name(f"{out.stem}_spatial.mov")
        result.sbs_path = encode_sbs_mp4(
            _rectified_stream(),
            sbs_out,
            cfg.eye_width,
            cfg.eye_height,
            fps=out_fps,
            codec=cfg.codec,
            crf=cfg.crf,
            baseline_mm=rectifier.baseline_mm,
            hfov_deg=rectifier.hfov_deg,
            audio_path=cfg.audio_path,
        )
        result.frame_count = frame_counter["count"]
        # Re-package already-encoded SBS file directly into Spatial dual-track HEVC without re-decoding LRI
        sbs_iter, _ = _iter_source_pairs(sbs_out, rectifier, calib_db, cfg)
        info = encode_spatial_mvhevc(
            sbs_iter,
            spatial_out,
            cfg.eye_width,
            cfg.eye_height,
            fps=out_fps,
            crf=cfg.crf,
            baseline_mm=rectifier.baseline_mm,
            hfov_deg=rectifier.hfov_deg,
            audio_path=cfg.audio_path,
        )
        result.spatial_path = info.output_path
        result.spatial_manifest_path = info.manifest_path

    return result
