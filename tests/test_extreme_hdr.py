"""Tests for Light L16 Extreme HDR fusion, anti-ghosting, Ultra HDR gain maps, and CLI."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

import cv2
import numpy as np
import pytest
import tifffile
from PIL import Image

from l16processor.core.types import FocalGroup
from l16processor.dslr.raw_isp import LinearSensorFrame
from l16processor.hdr.cli import main as hdr_cli_main
from l16processor.hdr.extreme import (
    ExtremeBracketFrame,
    ExtremeHDRConfig,
    build_ultrahdr_gainmap_jpeg,
    fuse_extreme_hdr_linear,
    resolve_hdr_input_paths,
    tonemap_extreme_hdr_local_agx,
)
from l16processor.lri.calibration import CalibrationDB

REPO_ROOT = Path(__file__).resolve().parents[2]
LRI_025 = REPO_ROOT / "l16-processor" / "samples" / "L16_00025.lri"


def _make_synthetic_hdr_scene(h: int = 240, w: int = 320) -> np.ndarray:
    """Create a deterministic scene spanning deep shadows (0.003) to specular sun (12.0) (~12 EV scene)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # Textured midtone gradient (0.08 .. 0.35) so optical flow has rich landmarks everywhere
    base = 0.14 + 0.08 * np.sin(xx / 11.0) * np.cos(yy / 13.0) + 0.04 * np.sin((xx + yy) / 7.0)
    scene = np.stack([base * 1.05, base, base * 0.92], axis=-1).astype(np.float32)

    # Deep shadow box on left with fine textured stripes (true radiance ~0.0035 .. 0.0065)
    stripe = 0.0045 + 0.0018 * np.sin(xx[40:200, 20:110] / 3.0)
    scene[40:200, 20:110, 0] = stripe * 0.95
    scene[40:200, 20:110, 1] = stripe
    scene[40:200, 20:110, 2] = stripe * 1.10

    # Specular highlight disk on right (true radiance 10.0 .. 12.0, completely clipped in 0 EV!)
    dist2 = (xx - 250.0) ** 2 + (yy - 110.0) ** 2
    sun = dist2 < (34.0 ** 2)
    ring = (dist2 >= (20.0 ** 2)) & sun
    scene[sun] = np.array([12.0, 11.2, 9.8], dtype=np.float32)
    scene[ring] = np.array([6.5, 5.8, 4.9], dtype=np.float32)

    return np.maximum(scene, 1e-4).astype(np.float32)


def test_synthetic_5_bracket_extreme_hdr_dr_and_antighosting() -> None:
    """Verify 5-bracket +/-4 EV radiance recovery, shadow SNR gain, anti-ghosting, and Ultra HDR JPEG."""
    rng = np.random.default_rng(42)
    h, w = 240, 320
    gt = _make_synthetic_hdr_scene(h, w)

    ev_offsets = [0, -2, -4, +2, +4]
    base_exp_ns = 10_000_000  # 10 ms at 0 EV
    read_sigma = 0.0035
    shot_k = 0.0020

    brackets: list[ExtremeBracketFrame] = []
    anchor_raw_0ev: np.ndarray | None = None

    for idx, ev in enumerate(ev_offsets):
        mult = float(2.0 ** ev)  # brightness scale relative to 0 EV
        raw_ideal = gt * np.float32(mult)

        # Inject a moving foreground ghost object ONLY in the +2 EV bracket (box at y=160..210, x=140..195)
        if ev == 2:
            raw_ideal = raw_ideal.copy()
            raw_ideal[160:210, 140:195] = np.array([0.85, 0.12, 0.12], dtype=np.float32)

        # Add physical shot + read noise and 10-bit saturation ceiling
        noise_std = np.sqrt(read_sigma * read_sigma + shot_k * np.maximum(raw_ideal, 0.0))
        noisy = raw_ideal + rng.normal(0.0, noise_std).astype(np.float32)
        sat_mask = np.any(noisy >= 0.94, axis=2)
        clipped = np.clip(noisy, 0.0, 1.0).astype(np.float32)

        if ev == 0:
            anchor_raw_0ev = clipped.copy()

        exp_ns = int(round(base_exp_ns * mult))
        fr = LinearSensorFrame(
            camera_id=idx,
            focal_group=FocalGroup.WIDE,
            linear_rgb=clipped,
            valid_mask=np.ones((h, w), dtype=bool),
            sat_mask=sat_mask,
            is_monochrome=False,
            exposure_ns=exp_ns,
            total_gain=1.0,
            relative_brightness=1.0,
            exposure_scale_to_ref=1.0 / mult,
            sharpness_score=1.0,
        )
        brackets.append(ExtremeBracketFrame(frame=fr, bracket_index=idx, abs_ev=float(exp_ns)))

    assert anchor_raw_0ev is not None
    cfg = ExtremeHDRConfig(
        read_noise_sigma=read_sigma,
        shot_noise_gain=shot_k,
        crop_valid_bounds=False,
    )
    fused_hdr, stats = fuse_extreme_hdr_linear(brackets, CalibrationDB(), config=cfg, input_lri_count=5)

    # 1. Exposure span & measured DR
    assert stats.input_lri_count == 5
    assert stats.fused_color_frames == 5
    assert stats.exposure_span_ev == pytest.approx(8.0, abs=0.05)
    assert stats.measured_dr_ev >= 11.5
    assert stats.highlight_recovered_pct > 1.0
    assert stats.shadow_lifted_pct > 5.0

    # 2. Specular sun highlight accuracy (anchor clipped at 1.0; fused recovers ~12.0!)
    sun_core = np.zeros((h, w), dtype=bool)
    yy, xx = np.mgrid[0:h, 0:w]
    sun_core[(xx - 250) ** 2 + (yy - 110) ** 2 < 14 ** 2] = True
    fused_sun_med = float(np.median(fused_hdr[:, :, 0][sun_core]))
    assert abs(fused_sun_med - 12.0) / 12.0 < 0.12

    # 3. Shadow noise suppression (fused shadow RMSE must beat noisy 0 EV anchor by >= 4x)
    shdw_gt = gt[50:190, 30:100]
    rmse_anchor = float(np.sqrt(np.mean((anchor_raw_0ev[50:190, 30:100] - shdw_gt) ** 2)))
    rmse_fused = float(np.sqrt(np.mean((fused_hdr[50:190, 30:100] - shdw_gt) ** 2)))
    assert rmse_fused < rmse_anchor / 4.0

    # 4. Moving-object anti-ghosting (red ghost box in +2 EV must NOT bleed into fused midtones)
    ghost_roi_gt = gt[168:202, 148:188]
    ghost_roi_fused = fused_hdr[168:202, 148:188]
    mean_err = float(np.mean(np.abs(ghost_roi_fused - ghost_roi_gt)))
    assert mean_err < 0.025
    assert stats.ghost_rejected_pct > 0.5

    # 5. Halo-free local AgX tone mapping & Ultra HDR Gain-Map JPEG container integrity
    hdr_master, sdr_f, sdr_u8 = tonemap_extreme_hdr_local_agx(fused_hdr, cfg)
    assert sdr_f.shape == (h, w, 3) and sdr_u8.dtype == np.uint8
    assert float(sdr_u8.max()) > 180 and float(sdr_u8.min()) < 60

    uhdr_bytes, headroom = build_ultrahdr_gainmap_jpeg(hdr_master, sdr_u8, max_stops=4.0, quality=92)
    assert headroom >= 2.0
    assert uhdr_bytes[:2] == b"\xff\xd8"
    assert b'hdrgm:Version="1.0"' in uhdr_bytes
    assert b'Item:Semantic="GainMap"' in uhdr_bytes
    assert b"MPF\x00" in uhdr_bytes

    # Primary & secondary gain-map JPEGs must both decode cleanly via PIL
    second_soi = uhdr_bytes.find(b"\xff\xd8", 10)
    assert second_soi > 100
    pri_img = Image.open(io.BytesIO(uhdr_bytes[:second_soi]))
    gm_img = Image.open(io.BytesIO(uhdr_bytes[second_soi:]))
    assert pri_img.size == (w, h)
    assert gm_img.mode == "L"
    assert gm_img.size == (w // 2, h // 2)


def test_resolve_hdr_manifest_and_directory(tmp_path: Path) -> None:
    """Verify Android hdr_set_*.json manifest and directory resolution."""
    f0 = tmp_path / "L16_HDR_28mm_20261126_ev_m3.lri"
    f1 = tmp_path / "L16_HDR_28mm_20261126_ev_p0.lri"
    f2 = tmp_path / "L16_HDR_28mm_20261126_ev_p3.lri"
    for f in (f0, f1, f2):
        f.write_bytes(b"stub")

    manifest = tmp_path / "hdr_set_20261126.json"
    manifest.write_text(
        json.dumps(
            {
                "timestamp": "20261126",
                "focal": "28mm",
                "profile": "3-Shot +-3 EV",
                "shots": [
                    {"filename": f0.name, "ev_offset": -3},
                    {"filename": f1.name, "ev_offset": 0},
                    {"filename": f2.name, "ev_offset": 3},
                ],
            }
        ),
        encoding="utf-8",
    )

    from_manifest = resolve_hdr_input_paths(manifest)
    assert [p.name for p in from_manifest] == [f0.name, f1.name, f2.name]

    from_dir = resolve_hdr_input_paths(tmp_path)
    assert len(from_dir) == 3


@pytest.mark.skipif(not LRI_025.exists(), reason="Real L16_00025.lri sample not present")
def test_real_lri_extreme_hdr_cli_and_outputs(tmp_path: Path) -> None:
    """Run l16-hdr CLI end-to-end on real L16_00025.lri split-exposure capture."""
    out_dir = tmp_path / "hdr_out"
    rc = hdr_cli_main([str(LRI_025), "-o", str(out_dir), "--stem", "L16_00025_test"])
    assert rc == 0

    sdr_jpg = out_dir / "L16_00025_test_extreme_hdr_sdr.jpg"
    uhdr_jpg = out_dir / "L16_00025_test_extreme_hdr_ultrahdr.jpg"
    exr = out_dir / "L16_00025_test_extreme_hdr.exr"
    tiff32 = out_dir / "L16_00025_test_extreme_hdr_32f.tiff"
    report = out_dir / "L16_00025_test_extreme_hdr_report.json"

    for p in (sdr_jpg, uhdr_jpg, exr, tiff32, report):
        assert p.exists() and p.stat().st_size > 1024

    rep = json.loads(report.read_text(encoding="utf-8"))
    # L16_00025 has real firmware split exposure: cam0 (24.1ms) vs cam2/3/4 (41.7ms) -> ~0.95 EV span
    assert rep["stats"]["exposure_span_ev"] >= 0.8
    assert rep["stats"]["fused_color_frames"] >= 3

    exr_img = cv2.imread(str(exr), cv2.IMREAD_UNCHANGED)
    assert exr_img is not None and exr_img.dtype == np.float32 and exr_img.ndim == 3

    t32 = tifffile.imread(str(tiff32))
    assert t32.dtype == np.float32 and t32.ndim == 3
    assert b'hdrgm:Version="1.0"' in uhdr_jpg.read_bytes()
