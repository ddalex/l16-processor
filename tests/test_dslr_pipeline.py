"""Tests for the DSLR-grade raw linear multi-view ISP, fusion, develop, and CPU undistortion."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

from l16processor.cli import create_parser, main
from l16processor.core.types import BayerPattern, FocalGroup
from l16processor.dslr import (
    DSLRDevelopConfig,
    DSLRFusionConfig,
    DSLRQualityMetrics,
    LinearSensorFrame,
    develop_dslr_look,
    evaluate_dslr_quality,
    extract_linear_sensors,
    fuse_linear_multiview_dslr,
    suppress_raw_hot_dead_pixels,
)
from l16processor.fusion.lens_correction import undistort_image
from l16processor.lri.calibration import CalibrationDB
from l16processor.lri.extractor import LRISensorExtractor
from l16processor.lri.proto import DistortionCRA, DistortionPolynomial

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_l16_00078_cam1_mono_detection() -> None:
    """cam1 in samples/L16_00078.lri must be detected as monochrome even with hw_info.sensor=2."""
    lri_path = REPO_ROOT / "samples" / "L16_00078.lri"
    if not lri_path.exists():
        pytest.skip(f"Missing sample LRI: {lri_path}")

    with LRISensorExtractor(lri_path) as ext:
        locs = ext.get_sensor_locations()

    wide_mono = {
        loc.module_info.camera_id: loc.is_monochrome
        for loc in locs
        if loc.focal_group == FocalGroup.WIDE and loc.module_info is not None
    }
    assert wide_mono.get(1) is True
    for cid in (0, 2, 3, 4):
        if cid in wide_mono:
            assert wide_mono[cid] is False


def test_cpu_undistort_poly_and_cra() -> None:
    """CPU undistort_image must support both DistortionPolynomial and DistortionCRA without CUDA."""
    h, w = 128, 160
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.stack(
        [
            0.2 + 0.6 * (xx / float(w)),
            0.2 + 0.6 * (yy / float(h)),
            np.full((h, w), 0.5, dtype=np.float32),
        ],
        axis=-1,
    )

    poly = DistortionPolynomial(
        center_x=w * 0.5,
        center_y=h * 0.5,
        norm_x=float(w),
        norm_y=float(h),
        coeffs=[-0.12, 0.02, 0.0, 0.0, 0.0],
    )
    out_poly = undistort_image(img, poly, use_cuda=False)
    assert out_poly.shape == img.shape
    assert np.all(np.isfinite(out_poly))
    # Center stays well-preserved while corners warp slightly outward/inward
    assert np.allclose(out_poly[h // 2, w // 2], img[h // 2, w // 2], atol=1e-2)

    cra = DistortionCRA(
        center_x=w * 0.5,
        center_y=h * 0.5,
        pixel_size=0.001,
        cra_table=[(0.0, 0.0), (0.04, 1.5), (0.08, 4.0)],
    )
    out_cra = undistort_image(img, cra, use_cuda=False)
    assert out_cra.shape == img.shape
    assert np.all(np.isfinite(out_cra))
    assert np.allclose(out_cra[h // 2, w // 2], img[h // 2, w // 2], atol=1e-2)


def test_suppress_raw_hot_dead_pixels() -> None:
    """Isolated single-pixel hot and dead sites must be cleaned without blurring valid ramp."""
    h, w = 64, 64
    base = np.full((h, w), 0.25, dtype=np.float32)

    bayer = base.copy()
    bayer[16, 16] = 1.0  # hot red pixel (even, even)
    bayer[31, 31] = 0.0  # dead blue pixel (odd, odd)
    cleaned_bayer = suppress_raw_hot_dead_pixels(bayer, BayerPattern.RGGB, is_monochrome=False)
    assert abs(float(cleaned_bayer[16, 16]) - 0.25) < 1e-3
    assert abs(float(cleaned_bayer[31, 31]) - 0.25) < 1e-3

    mono = base.copy()
    mono[20, 20] = 0.99
    mono[40, 40] = 0.0
    cleaned_mono = suppress_raw_hot_dead_pixels(mono, BayerPattern.RGGB, is_monochrome=True)
    assert abs(float(cleaned_mono[20, 20]) - 0.25) < 1e-3
    assert abs(float(cleaned_mono[40, 40]) - 0.25) < 1e-3


def test_fuse_linear_multiview_dslr_noise_highlight_ghost_and_crop() -> None:
    """Fusion must reduce noise, recover highlights, suppress ghosts, integrate mono, and crop borders."""
    rng = np.random.default_rng(42)
    h, w = 240, 320

    # Rich textured base scene so DIS optical flow locks accurately at zero disparity
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    tex = 0.28 + 0.10 * np.sin(xx * 0.14) * np.cos(yy * 0.14) + 0.06 * np.sin(xx * 0.05 + yy * 0.07)
    clean_rgb = np.stack([tex, tex * 0.95, tex * 0.85], axis=-1).astype(np.float32)
    # Flat test patch in upper-right to measure noise reduction accurately
    clean_rgb[25:95, 195:285, :] = 0.30

    # Valid mask with 8px black border (simulating lens undistortion margin)
    valid_mask = np.zeros((h, w), dtype=bool)
    valid_mask[8 : h - 8, 8 : w - 8] = True

    # Reference cam2: saturated block [35:75, 35:85] + additive noise
    ref_sat = np.zeros((h, w), dtype=bool)
    ref_sat[35:75, 35:85] = True
    ref_rgb = np.clip(clean_rgb + rng.normal(0.0, 0.025, clean_rgb.shape).astype(np.float32), 0.0, 1.5)
    ref_rgb[ref_sat] = 1.0
    ref_rgb[~valid_mask] = 0.0

    # Bracketed shorter-exposure cam0 (scale_to_ref = 2.0): holds true 1.6 HDR value unclipped at 0.80
    sec0_true = clean_rgb.copy() * 0.5
    sec0_true[35:75, 35:85, :] = 0.80  # 1.60 in reference linear units!
    sec0_rgb = np.clip(sec0_true + rng.normal(0.0, 0.012, clean_rgb.shape).astype(np.float32), 0.0, 1.0)
    sec0_rgb[~valid_mask] = 0.0

    # Normal exposure cam3 with an anomalous bright ghost box [140:185, 140:195]
    sec3_true = clean_rgb.copy()
    sec3_true[140:185, 140:195, :] = 0.85
    sec3_rgb = np.clip(sec3_true + rng.normal(0.0, 0.022, clean_rgb.shape).astype(np.float32), 0.0, 1.2)
    sec3_rgb[~valid_mask] = 0.0

    # Monochrome cam1 with 1.8x photon QE
    mono_luma = (0.2126 * clean_rgb[:, :, 0] + 0.7152 * clean_rgb[:, :, 1] + 0.0722 * clean_rgb[:, :, 2]) * 1.8
    mono_noisy = np.clip(mono_luma + rng.normal(0.0, 0.014, (h, w)).astype(np.float32), 0.0, 1.0)
    mono_rgb = np.stack([mono_noisy, mono_noisy, mono_noisy], axis=-1)
    mono_rgb[~valid_mask] = 0.0

    frames = [
        LinearSensorFrame(
            camera_id=2,
            focal_group=FocalGroup.WIDE,
            linear_rgb=ref_rgb,
            valid_mask=valid_mask,
            sat_mask=ref_sat,
            is_monochrome=False,
            exposure_ns=40_000_000,
            total_gain=1.0,
            relative_brightness=1.0,
            exposure_scale_to_ref=1.0,
        ),
        LinearSensorFrame(
            camera_id=0,
            focal_group=FocalGroup.WIDE,
            linear_rgb=sec0_rgb,
            valid_mask=valid_mask,
            sat_mask=np.zeros((h, w), dtype=bool),
            is_monochrome=False,
            exposure_ns=20_000_000,
            total_gain=1.0,
            relative_brightness=1.0,
            exposure_scale_to_ref=2.0,
        ),
        LinearSensorFrame(
            camera_id=3,
            focal_group=FocalGroup.WIDE,
            linear_rgb=sec3_rgb,
            valid_mask=valid_mask,
            sat_mask=np.zeros((h, w), dtype=bool),
            is_monochrome=False,
            exposure_ns=40_000_000,
            total_gain=1.0,
            relative_brightness=1.0,
            exposure_scale_to_ref=1.0,
        ),
        LinearSensorFrame(
            camera_id=1,
            focal_group=FocalGroup.WIDE,
            linear_rgb=mono_rgb,
            valid_mask=valid_mask,
            sat_mask=np.zeros((h, w), dtype=bool),
            is_monochrome=True,
            exposure_ns=40_000_000,
            total_gain=1.0,
            relative_brightness=0.5,
            exposure_scale_to_ref=2.0,
        ),
    ]

    fused, stats = fuse_linear_multiview_dslr(frames, CalibrationDB(), DSLRFusionConfig())

    # 1. Valid crop removes outer invalid border
    y0, y1, x0, x1 = stats.crop_box
    assert (y0, x0) == (12, 12)
    assert fused.shape == (y1 - y0, x1 - x0, 3)

    # 2. Highlight recovery raises clipped ref block (~1.0) toward true 1.6 HDR value
    assert stats.recovered_highlight_pct > 1.0
    fused_hl = float(np.mean(fused[45 - y0 : 65 - y0, 45 - x0 : 75 - x0]))
    assert fused_hl > 1.25

    # 3. Anti-ghosting rejects cam3's fake bright patch in [150:175, 150:185]
    ghost_region = fused[150 - y0 : 175 - y0, 150 - x0 : 185 - x0]
    ref_ghost_region = ref_rgb[150:175, 150:185]
    assert float(np.mean(ghost_region)) < float(np.mean(ref_ghost_region)) + 0.08

    # 4. Monochrome coverage is high & noise in flat patch [25:95, 195:285] drops significantly
    assert stats.mono_coverage_pct > 50.0
    flat_fused_std = float(np.std(fused[35 - y0 : 85 - y0, 205 - x0 : 275 - x0, 1]))
    flat_ref_std = float(np.std(ref_rgb[35:85, 205:275, 1]))
    assert flat_fused_std < flat_ref_std * 0.72


def test_deterministic_clipped_highlight_recovery_from_short_exposure() -> None:
    """Clipped ref must deterministically recover true HDR radiance from a 0.5x-exposure bracketed sensor."""
    rng = np.random.default_rng(42)
    h, w = 240, 320

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    tex = 0.28 + 0.10 * np.sin(xx * 0.14) * np.cos(yy * 0.14) + 0.06 * np.sin(xx * 0.05 + yy * 0.07)
    clean_rgb = np.stack([tex, tex * 0.95, tex * 0.85], axis=-1).astype(np.float32)

    # Valid mask with 8px black border (simulating lens undistortion margin)
    valid_mask = np.zeros((h, w), dtype=bool)
    valid_mask[8 : h - 8, 8 : w - 8] = True

    # Large central patch: true radiance 1.6 (clipped at 1.0 in the reference)
    hl_patch = np.zeros((h, w), dtype=bool)
    hl_patch[60:180, 80:240] = True

    # Reference cam2: clipped at 1.0 in the patch
    ref_rgb = np.clip(clean_rgb + rng.normal(0.0, 0.010, clean_rgb.shape).astype(np.float32), 0.0, 1.5)
    ref_rgb[hl_patch] = 1.0
    ref_rgb[~valid_mask] = 0.0

    # Bracketed shorter-exposure cam0 (scale_to_ref = 2.0): holds true 1.6 HDR value unclipped at 0.80
    sec_rgb = clean_rgb * 0.5
    sec_rgb[hl_patch] = 0.80
    sec_rgb = np.clip(sec_rgb + rng.normal(0.0, 0.005, clean_rgb.shape).astype(np.float32), 0.0, 1.0)
    sec_rgb[~valid_mask] = 0.0

    frames = [
        LinearSensorFrame(
            camera_id=2,
            focal_group=FocalGroup.WIDE,
            linear_rgb=ref_rgb,
            valid_mask=valid_mask,
            sat_mask=hl_patch,
            is_monochrome=False,
            exposure_ns=40_000_000,
            total_gain=1.0,
            relative_brightness=1.0,
            exposure_scale_to_ref=1.0,
        ),
        LinearSensorFrame(
            camera_id=0,
            focal_group=FocalGroup.WIDE,
            linear_rgb=sec_rgb,
            valid_mask=valid_mask,
            sat_mask=np.zeros((h, w), dtype=bool),
            is_monochrome=False,
            exposure_ns=20_000_000,
            total_gain=1.0,
            relative_brightness=1.0,
            exposure_scale_to_ref=2.0,
        ),
    ]

    fused, stats = fuse_linear_multiview_dslr(frames, CalibrationDB(), DSLRFusionConfig())

    # Highlight recovery raises the clipped patch (~1.0) toward the true 1.6 HDR value
    assert stats.recovered_highlight_pct > 5.0
    y0, x0 = stats.crop_box[0], stats.crop_box[2]
    fused_patch = fused[65 - y0 : 175 - y0, 85 - x0 : 235 - x0]
    assert float(np.mean(fused_patch)) > 1.45


def test_develop_dslr_look_and_quality_metrics() -> None:
    """develop_dslr_look and evaluate_dslr_quality must return valid finite HDR-tonemapped results."""
    rng = np.random.default_rng(7)
    hdr = np.full((128, 160, 3), 0.18, dtype=np.float32)
    hdr[20:60, 20:80, :] = 1.6
    noisy_hdr = np.clip(hdr + rng.normal(0.0, 0.02, hdr.shape).astype(np.float32), 0.0, 4.0)

    srgb_f32, srgb_u8 = develop_dslr_look(noisy_hdr, DSLRDevelopConfig())
    assert srgb_f32.shape == hdr.shape
    assert srgb_u8.dtype == np.uint8
    assert float(srgb_f32.min()) >= 0.0 and float(srgb_f32.max()) <= 1.0

    metrics = evaluate_dslr_quality(srgb_u8)
    assert isinstance(metrics, DSLRQualityMetrics)
    assert metrics.flat_region_snr_db > 35.0
    assert metrics.chroma_noise_std_u8 < 2.0


def test_cli_dslr_fusion_method(tmp_path: Path) -> None:
    """CLI --fusion-method dslr must enable fusion and bypass redundant legacy HDR stage."""
    fake_lri = tmp_path / "dummy.lri"
    fake_lri.write_bytes(b"L16")

    parser = create_parser()
    out_file = tmp_path / "out.jpg"
    args = parser.parse_args([str(fake_lri), str(out_file), "--fusion-method", "dslr"])
    assert args.fusion_method == "dslr"

    mock_pipeline = MagicMock()
    mock_pipeline.run.return_value = MagicMock(
        success=True,
        total_time_seconds=0.1,
        output_paths=None,
        output_path=out_file,
        stage_times={},
        depth_map=None,
    )

    with patch("l16processor.cli.Pipeline", return_value=mock_pipeline) as mock_cls:
        rc = main([str(fake_lri), str(out_file), "--fusion-method", "dslr", "--quiet"])

    assert rc == 0
    cfg = mock_cls.call_args.args[0]
    assert cfg.fusion_method == "dslr"
    assert cfg.enable_fusion is True
    assert cfg.enable_hdr is False


def test_defocused_secondary_camera_rejection() -> None:
    """Severely defocused secondary cameras must be rejected via skipped_defocused_cams."""
    h, w = 128, 160
    valid_mask = np.ones((h, w), dtype=bool)
    sat_mask = np.zeros((h, w), dtype=bool)
    base = np.full((h, w, 3), 0.25, dtype=np.float32)

    frames = [
        LinearSensorFrame(
            camera_id=2,
            focal_group=FocalGroup.WIDE,
            linear_rgb=base.copy(),
            valid_mask=valid_mask,
            sat_mask=sat_mask,
            is_monochrome=False,
            exposure_ns=20_000_000,
            total_gain=1.0,
            relative_brightness=1.0,
            exposure_scale_to_ref=1.0,
            sharpness_score=0.30,
        ),
        LinearSensorFrame(
            camera_id=3,
            focal_group=FocalGroup.WIDE,
            linear_rgb=base.copy(),
            valid_mask=valid_mask,
            sat_mask=sat_mask,
            is_monochrome=False,
            exposure_ns=20_000_000,
            total_gain=1.0,
            relative_brightness=1.0,
            exposure_scale_to_ref=1.0,
            sharpness_score=0.10,
        ),
    ]
    _, stats = fuse_linear_multiview_dslr(frames, CalibrationDB(), DSLRFusionConfig())
    assert 3 in stats.skipped_defocused_cams
    assert 3 not in stats.fused_color_cams


def test_per_unit_calibration_and_dynamic_ref_selection() -> None:
    """L16_00078 must pick sharp cam0/cam4 over blurry cam2; L16_00025 must pick clean central cam2."""
    lri_078 = REPO_ROOT / "samples" / "L16_00078.lri"
    lri_025 = REPO_ROOT / "l16-processor" / "samples" / "L16_00025.lri"
    if not lri_078.exists() or not lri_025.exists():
        pytest.skip("Sample LRIs missing")

    frames_078, db_078 = extract_linear_sensors(lri_078, FocalGroup.WIDE, calib_path=None)
    assert frames_078[0].camera_id in (0, 4)
    cal2_078 = db_078.get_sensor(2)
    assert cal2_078 is not None and cal2_078.get_geometry_for_capture(0).fx < 3365.0

    frames_025, db_025 = extract_linear_sensors(lri_025, FocalGroup.WIDE, calib_path=None)
    assert frames_025[0].camera_id == 2
    cal2_025 = db_025.get_sensor(2)
    assert cal2_025 is not None and cal2_025.get_geometry_for_capture(0).fx > 3370.0


def test_isoluminant_red_on_black_logo_preservation() -> None:
    """Isoluminant red-on-black strokes stay crisp while dark warm-brown flat surfaces stay blotch-free."""
    rng = np.random.default_rng(123)
    h, w = 160, 200
    valid_mask = np.ones((h, w), dtype=bool)
    sat_mask = np.zeros((h, w), dtype=bool)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    bg = np.full((h, w, 3), 0.012, dtype=np.float32)
    # Subtle textured border outside the dark apron so DIS flow locks on background
    border = (yy < 30) | (yy >= 135) | (xx < 45) | (xx >= 155)
    tex = 0.045 + 0.020 * np.sin(xx * 0.16) * np.cos(yy * 0.16)
    bg[border] = tex[border, None]

    # Dark warm-brown cabinet patch away from apron logo with realistic R/B chroma blotches
    cabinet_mask = np.zeros((h, w), dtype=bool)
    cabinet_mask[15:45, 130:190] = True
    bg[cabinet_mask] = np.array([0.085, 0.040, 0.014], dtype=np.float32)

    # Isoluminant red logo emblem + two 3-px vertical legs on the dark apron
    logo_mask = np.zeros((h, w), dtype=bool)
    logo_mask[55:80, 80:115] = True
    legs_mask = np.zeros((h, w), dtype=bool)
    legs_mask[80:110, 84:87] = True
    legs_mask[80:110, 108:111] = True
    emblem = logo_mask | legs_mask

    clean_rgb = bg.copy()
    clean_rgb[emblem] = np.array([0.068, 0.001, 0.001], dtype=np.float32)

    blotch_ref = cv2.GaussianBlur(rng.normal(0.0, 0.014, (h, w, 3)).astype(np.float32), (9, 9), 2.5)
    blotch_sec = cv2.GaussianBlur(rng.normal(0.0, 0.014, (h, w, 3)).astype(np.float32), (9, 9), 2.5)
    ref_noise = rng.normal(0.0, 0.0025, clean_rgb.shape).astype(np.float32)
    sec_noise = rng.normal(0.0, 0.0025, clean_rgb.shape).astype(np.float32)
    ref_noise[cabinet_mask] += blotch_ref[cabinet_mask]
    sec_noise[cabinet_mask] += blotch_sec[cabinet_mask]

    ref_rgb = np.clip(clean_rgb + ref_noise, 0.0, 1.0)

    # Secondary cam3 with a 3-px horizontal shift on the red emblem simulating residual parallax
    sec3_clean = bg.copy()
    sec3_shifted = np.roll(emblem, shift=3, axis=1)
    sec3_clean[sec3_shifted] = np.array([0.068, 0.001, 0.001], dtype=np.float32)
    sec3_rgb = np.clip(sec3_clean + sec_noise, 0.0, 1.0)

    # Monochrome cam1 panchromatic sensor (red emblem appears 2.0x brighter than BT.709 Y)
    mono_luma = 0.2126 * clean_rgb[:, :, 0] + 0.7152 * clean_rgb[:, :, 1] + 0.0722 * clean_rgb[:, :, 2]
    mono_luma[emblem] *= 2.0
    mono_noisy = np.clip(mono_luma + rng.normal(0.0, 0.002, (h, w)).astype(np.float32), 0.0, 1.0)
    mono_rgb = np.stack([mono_noisy, mono_noisy, mono_noisy], axis=-1).astype(np.float32)

    frames = [
        LinearSensorFrame(
            camera_id=2,
            focal_group=FocalGroup.WIDE,
            linear_rgb=ref_rgb,
            valid_mask=valid_mask,
            sat_mask=sat_mask,
            is_monochrome=False,
            exposure_ns=20_000_000,
            total_gain=1.0,
            relative_brightness=1.0,
            exposure_scale_to_ref=1.0,
        ),
        LinearSensorFrame(
            camera_id=3,
            focal_group=FocalGroup.WIDE,
            linear_rgb=sec3_rgb,
            valid_mask=valid_mask,
            sat_mask=sat_mask,
            is_monochrome=False,
            exposure_ns=20_000_000,
            total_gain=1.0,
            relative_brightness=1.0,
            exposure_scale_to_ref=1.0,
        ),
        LinearSensorFrame(
            camera_id=1,
            focal_group=FocalGroup.WIDE,
            linear_rgb=mono_rgb,
            valid_mask=valid_mask,
            sat_mask=sat_mask,
            is_monochrome=True,
            exposure_ns=20_000_000,
            total_gain=1.0,
            relative_brightness=1.0,
            exposure_scale_to_ref=1.0,
        ),
    ]

    fused, _ = fuse_linear_multiview_dslr(frames, CalibrationDB(), DSLRFusionConfig())
    _, srgb_u8 = develop_dslr_look(fused, DSLRDevelopConfig())
    f32 = srgb_u8.astype(np.float32)
    redness = f32[:, :, 0] - 0.5 * (f32[:, :, 1] + f32[:, :, 2])

    assert float(np.mean(redness[legs_mask])) > 95.0

    # Measure 4..10 px dark apron ring around emblem (must stay inside apron bounds)
    em_u8 = emblem.astype(np.uint8)
    ring = (
        (cv2.dilate(em_u8, np.ones((21, 21), np.uint8)) > 0)
        & (cv2.dilate(em_u8, np.ones((7, 7), np.uint8)) == 0)
        & (~border)
        & (~cabinet_mask)
    )
    assert float(np.mean(redness[ring])) < 8.0

    cab_ycrcb = cv2.cvtColor(srgb_u8[20:40, 135:185], cv2.COLOR_RGB2YCrCb).astype(np.float32)
    cr_c, cb_c = cab_ycrcb[:, :, 1], cab_ycrcb[:, :, 2]
    hf_cr = float(
        np.median(np.abs(0.5 * (cr_c[0:-1:2, 0:-1:2] - cr_c[0:-1:2, 1::2] - cr_c[1::2, 0:-1:2] + cr_c[1::2, 1::2])))
        / 0.6745
    )
    hf_cb = float(
        np.median(np.abs(0.5 * (cb_c[0:-1:2, 0:-1:2] - cb_c[0:-1:2, 1::2] - cb_c[1::2, 0:-1:2] + cb_c[1::2, 1::2])))
        / 0.6745
    )
    assert 0.5 * (hf_cr + hf_cb) < 1.0
    assert evaluate_dslr_quality(srgb_u8).chroma_noise_std_u8 < 0.8


def test_wiener_deconvolve_and_lateral_ca_preserve_radiance():
    """Linear Wiener PSF deconv sharpens blurred edges without ringing; lateral CA preserves non-negativity."""
    from l16processor.dslr.develop import wiener_deconvolve_linear
    from l16processor.dslr.raw_isp import correct_lateral_ca_linear

    h, w = 96, 96
    sharp = np.full((h, w, 3), 0.15, dtype=np.float32)
    sharp[:, w // 2 :] = 0.65
    blurred = cv2.GaussianBlur(sharp, (0, 0), sigmaX=0.85, sigmaY=0.85)

    deconv = wiener_deconvolve_linear(blurred, psf_sigma=0.75, nsr=0.015, strength=0.6)
    assert deconv.shape == blurred.shape
    assert float(deconv.min()) >= 0.0
    assert abs(float(deconv.mean()) - float(blurred.mean())) < 0.01
    # Edge gradient at center should increase after Wiener deconvolution
    g_before = float(np.max(np.abs(np.diff(blurred[h // 2, :, 1]))))
    g_after = float(np.max(np.abs(np.diff(deconv[h // 2, :, 1]))))
    assert g_after > g_before

    ca_out = correct_lateral_ca_linear(deconv, ca_r=1.0005, ca_b=0.9995)
    assert ca_out.shape == deconv.shape
    assert float(ca_out.min()) >= 0.0


def test_ar1335_noise_params_and_mono_hf_only():
    """AR1335 noise scales with gain; mono_hf_only injects HF texture while preserving LF luminance."""
    from l16processor.dslr.fusion import _ar1335_noise_params

    rv1, sk1 = _ar1335_noise_params(1.0)
    rv8, sk8 = _ar1335_noise_params(8.0)
    assert rv8 > rv1 > 0.0
    assert sk8 > sk1 > 0.0

    h, w = 80, 80
    base = np.full((h, w, 3), 0.30, dtype=np.float32)
    # Add fine 2px checkerboard texture ONLY to mono sensor
    yy, xx = np.mgrid[0:h, 0:w]
    hf_pattern = (((yy // 2 + xx // 2) % 2) * 2 - 1).astype(np.float32) * 0.04
    mono_rgb = np.repeat(np.clip(0.30 + hf_pattern, 0.01, 1.0)[:, :, None], 3, axis=2)

    valid = np.ones((h, w), dtype=bool)
    sat = np.zeros((h, w), dtype=bool)
    frames = [
        LinearSensorFrame(
            camera_id=2,
            focal_group=FocalGroup.WIDE,
            linear_rgb=base,
            valid_mask=valid,
            sat_mask=sat,
            is_monochrome=False,
            exposure_ns=10_000_000,
            total_gain=2.0,
            relative_brightness=1.0,
            exposure_scale_to_ref=1.0,
        ),
        LinearSensorFrame(
            camera_id=1,
            focal_group=FocalGroup.WIDE,
            linear_rgb=mono_rgb,
            valid_mask=valid,
            sat_mask=sat,
            is_monochrome=True,
            exposure_ns=10_000_000,
            total_gain=2.0,
            relative_brightness=1.0,
            exposure_scale_to_ref=1.0,
        ),
    ]
    fused, stats = fuse_linear_multiview_dslr(
        frames, CalibrationDB(), DSLRFusionConfig(mono_hf_only=True, crop_valid_bounds=False)
    )
    assert stats.fused_mono_cams == [1]
    assert abs(float(fused.mean()) - 0.30) < 0.01
    # High-frequency std should be injected from mono
    assert float(fused[16:-16, 16:-16, 1].std()) > 0.005
