"""End-to-end tests for L16 stereoscopic video rectification, container, C++ interop, and encoding."""

from __future__ import annotations

import json
import struct
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from l16processor.core.types import BayerPattern
from l16processor.lri.calibration import CalibrationDB
from l16processor.stereo import (
    L16StereoContainerReader,
    L16StereoContainerWriter,
    StereoContainerHeader,
    StereoPairConfig,
    StereoRectifier,
    StereoVideoConfig,
    build_mpo_bytes,
    encode_sbs_mp4,
    encode_spatial_mvhevc,
    export_lightfield_quilt,
    export_stereo_3d_photo,
    interpolate_stereo_frames,
    match_radiometry,
    process_stereo_video,
)
from l16processor.stereo.cli import main as stereo_cli_main
from l16processor.stereo.rectify import LUT_HEADER_SIZE, LUT_MAGIC
from l16processor.stereo.video import (
    extract_stereo_pair_from_lri,
    extract_stereo_pair_from_raw_bytes,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
LRI_025 = REPO_ROOT / "l16-processor" / "samples" / "L16_00025.lri"
LRI_078 = REPO_ROOT / "samples" / "L16_00078.lri"
LIGHTCAL_LRI = REPO_ROOT / "l16-processor" / "lightcal" / "calibration.lri"
HOST_TEST_BIN = REPO_ROOT / "l16-stereo-camera" / "build" / "test_stereo_core_host"
ASSET_LUT_04 = (
    REPO_ROOT
    / "l16-stereo-camera"
    / "app"
    / "src"
    / "main"
    / "assets"
    / "stereo_lut_cam0_cam4_720p.lut"
)


def _ffprobe_json(path: Path) -> dict:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_format",
            "-show_streams",
            "-of",
            "json",
            str(path),
        ],
        text=True,
    )
    return json.loads(out)


@pytest.mark.parametrize(
    ("lri_path", "pair", "expected_baseline"),
    [
        (LRI_025, (0, 4), 43.2),
        (LRI_025, (3, 4), 71.2),
        (LRI_078, (0, 4), 43.2),
        (LRI_078, (3, 4), 71.2),
    ],
)
def test_real_lri_stereo_rectification_epipolar(
    lri_path: Path, pair: tuple[int, int], expected_baseline: float
) -> None:
    """Verify sub-2.5px vertical epipolar alignment and orthoscopic polarity on real L16 captures."""
    if not lri_path.exists():
        pytest.skip(f"Sample LRI missing: {lri_path}")

    db = CalibrationDB.load_from_lri(lri_path)
    rect = StereoRectifier.from_calibration(
        db,
        StereoPairConfig(
            left_cam_id=pair[0],
            right_cam_id=pair[1],
            eye_width=1280,
            eye_height=720,
        ),
    )
    assert rect.T_rel[0] < 0.0
    assert abs(rect.baseline_mm - expected_baseline) < 0.4

    l_rgb, r_rgb = extract_stereo_pair_from_lri(
        lri_path, rect.left_cam_id, rect.right_cam_id, calib_db=db
    )
    rect_l, rect_r = rect.rectify_pair(l_rgb, r_rgb)
    assert rect_l.shape == (720, 1280, 3)
    assert rect_r.shape == (720, 1280, 3)

    g_l = cv2.cvtColor((rect_l * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    g_r = cv2.cvtColor((rect_r * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    sift = cv2.SIFT_create(1200)
    kl, dl = sift.detectAndCompute(g_l, None)
    kr, dr = sift.detectAndCompute(g_r, None)
    assert dl is not None and dr is not None

    matches = cv2.BFMatcher().knnMatch(dl, dr, k=2)
    good = [m for m, n in matches if m.distance < 0.7 * n.distance]
    assert len(good) >= 50

    pts_l = np.array([kl[m.queryIdx].pt for m in good], dtype=np.float64)
    pts_r = np.array([kr[m.trainIdx].pt for m in good], dtype=np.float64)
    _F, mask = cv2.findFundamentalMat(pts_l, pts_r, cv2.FM_RANSAC, 2.0)
    assert mask is not None
    inl = mask.ravel().astype(bool)
    assert int(inl.sum()) >= 40

    dy = np.abs(pts_l[inl, 1] - pts_r[inl, 1])
    assert float(np.median(dy)) < 2.5

    # L16_00025 is a close studio scene with strong positive orthoscopic disparity
    if lri_path == LRI_025:
        dx = pts_l[inl, 0] - pts_r[inl, 0]
        assert float(np.median(dx)) > 10.0


def test_radiometry_match_and_optical_flow_interpolation() -> None:
    """Verify exposure/WB matching and DIS optical-flow midpoint frame synthesis."""
    h, w = 128, 192
    yy, xx = np.meshgrid(np.linspace(0, 1, h), np.linspace(0, 1, w), indexing="ij")
    base = np.stack(
        [
            0.5 + 0.35 * np.sin(xx * 18.0) * np.cos(yy * 12.0),
            0.4 + 0.30 * np.cos(xx * 14.0),
            0.45 + 0.25 * np.sin(yy * 16.0),
        ],
        axis=-1,
    ).astype(np.float32)

    mismatched_r = np.clip(base * np.array([0.65, 0.80, 0.72], dtype=np.float32), 0.0, 1.0)
    matched_r, gains = match_radiometry(base, mismatched_r)
    assert abs(float(gains[0]) - 1.0 / 0.65) < 0.08
    assert float(np.mean(np.abs(matched_r[16:-16, 16:-16] - base[16:-16, 16:-16]))) < 0.03

    # Rigid horizontal shift by +8px between t=0 and t=1 -> t=0.5 should align at +4px shift
    M_full = np.float32([[1, 0, 8.0], [0, 1, 0.0]])
    M_half = np.float32([[1, 0, 4.0], [0, 1, 0.0]])
    next_img = cv2.warpAffine(base, M_full, (w, h), borderMode=cv2.BORDER_REPLICATE)
    gt_mid = cv2.warpAffine(base, M_half, (w, h), borderMode=cv2.BORDER_REPLICATE)

    mids = interpolate_stereo_frames(base, base, next_img, next_img, factor=2)
    assert len(mids) == 1
    mid_l, _mid_r = mids[0]
    err_mid = float(np.mean(np.abs(mid_l[16:-16, 20:-20] - gt_mid[16:-16, 20:-20])))
    err_naive = float(np.mean(np.abs(0.5 * (base + next_img)[16:-16, 20:-20] - gt_mid[16:-16, 20:-20])))
    assert err_mid < err_naive * 0.6


def test_l16s_container_roundtrip(tmp_path: Path) -> None:
    """Verify .l16s binary container write/read header and frame preservation."""
    out = tmp_path / "roundtrip.l16s"
    hdr = StereoContainerHeader(
        left_cam_id=4,
        right_cam_id=0,
        raw_width=16,
        raw_height=8,
        left_bayer=BayerPattern.GBRG,
        right_bayer=BayerPattern.GRBG,
        fps_num=10,
        fps_den=1,
    )
    payload_l = bytes(range(160))
    payload_r = bytes((x ^ 0x55) for x in range(160))

    with L16StereoContainerWriter(out, hdr) as writer:
        writer.write_frame(
            payload_l,
            payload_r,
            timestamp_ns=1_234_567,
            left_exp_ns=10_000_000,
            right_exp_ns=20_000_000,
            left_gain=1.25,
            right_gain=2.5,
        )

    with L16StereoContainerReader(out) as reader:
        assert reader.header is not None
        assert reader.header.frame_count == 1
        assert reader.header.left_cam_id == 4
        assert reader.header.right_cam_id == 0
        assert reader.header.left_bayer == BayerPattern.GBRG
        assert reader.header.right_bayer == BayerPattern.GRBG
        frames = list(reader.iter_frames())
        assert len(frames) == 1
        fh, rl, rr = frames[0]
        assert fh.timestamp_ns == 1_234_567
        assert fh.left_exp_ns == 10_000_000
        assert abs(fh.left_gain - 1.25) < 1e-6
        assert rl == payload_l
        assert rr == payload_r


def test_cpp_host_and_python_l16s_interop(tmp_path: Path) -> None:
    """Compile check + run C++ core on real L16_00025.lri and decode resulting .l16s in Python."""
    if not HOST_TEST_BIN.exists() or not LRI_025.exists() or not ASSET_LUT_04.exists():
        pytest.skip("C++ host binary, L16_00025.lri, or LUT asset unavailable")

    l16s_path = tmp_path / "cpp_out.l16s"
    res = subprocess.run(
        [str(HOST_TEST_BIN), str(LRI_025), str(ASSET_LUT_04), str(l16s_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Host C++ test PASSED" in res.stdout

    db = CalibrationDB.load_from_lri(LIGHTCAL_LRI)
    with L16StereoContainerReader(l16s_path) as reader:
        hdr = reader.header
        assert hdr is not None
        assert hdr.frame_count == 2
        assert (hdr.left_cam_id, hdr.right_cam_id) == (4, 0)
        assert (hdr.raw_width, hdr.raw_height) == (4160, 3120)
        frames = list(reader.iter_frames())
        assert len(frames) == 2
        fh, raw_l, raw_r = frames[0]
        img_l, img_r = extract_stereo_pair_from_raw_bytes(
            raw_l,
            raw_r,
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
            calib_db=db,
        )
        assert img_l.shape == (3120, 4160, 3)
        assert img_r.shape == (3120, 4160, 3)
        assert float(img_l.mean()) > 0.05


def test_sbs_mp4_and_spatial_mvhevc_encoding(tmp_path: Path) -> None:
    """Verify SBS MP4 and dual-track HEVC Spatial encoding metadata with ffprobe."""
    w, h = 320, 180
    frames = []
    for i in range(6):
        grad = np.linspace(0.1, 0.9, w, dtype=np.float32)[None, :]
        eye_l = np.zeros((h, w, 3), dtype=np.float32)
        eye_l[:, :, 0] = grad
        eye_l[:, :, 1] = 0.2 + 0.1 * i
        eye_r = eye_l.copy()
        eye_r[:, :, 2] = 0.6
        frames.append((eye_l, eye_r))

    sbs_out = tmp_path / "stereo_sbs.mp4"
    encode_sbs_mp4(frames, sbs_out, w, h, fps=12.0, codec="h264", crf=22, baseline_mm=43.2, hfov_deg=62.0)
    probe_sbs = _ffprobe_json(sbs_out)
    vstream = next(s for s in probe_sbs["streams"] if s["codec_type"] == "video")
    assert vstream["codec_name"] == "h264"
    assert (int(vstream["width"]), int(vstream["height"])) == (w * 2, h)
    comment = probe_sbs.get("format", {}).get("tags", {}).get("comment", "")
    assert "full-sbs-left-right" in comment
    assert "baseline_mm=43.20" in comment

    spatial_out = tmp_path / "stereo_spatial.mov"
    info = encode_spatial_mvhevc(frames, spatial_out, w, h, fps=12.0, crf=24, baseline_mm=43.2, hfov_deg=62.0)
    probe_sp = _ffprobe_json(info.output_path)
    vstreams = [s for s in probe_sp["streams"] if s["codec_type"] == "video"]
    assert all(s["codec_name"] == "hevc" for s in vstreams)
    if not info.is_native_mvhevc:
        assert len(vstreams) == 2
        assert info.manifest_path is not None and info.manifest_path.exists()
        assert info.converter_script_path is not None and info.converter_script_path.exists()
        manifest = json.loads(info.manifest_path.read_text())
        assert manifest["camera_baseline_mm"] == 43.2
        assert manifest["horizontal_fov_deg"] == 62.0


def test_stereo_cli_export_lut_and_process_lri(tmp_path: Path) -> None:
    """Verify CLI LUT export format and end-to-end single-LRI stereo encode."""
    lut_out = tmp_path / "test.lut"
    rc = stereo_cli_main(
        [
            "export-lut",
            str(lut_out),
            "--pair",
            "0,4",
            "--dst-width",
            "320",
            "--dst-height",
            "180",
            "--calib",
            str(LIGHTCAL_LRI),
        ]
    )
    assert rc == 0
    raw = lut_out.read_bytes()
    assert raw[:4] == LUT_MAGIC
    assert len(raw) == LUT_HEADER_SIZE + 4 * 320 * 180 * 2

    if not LRI_078.exists():
        pytest.skip("L16_00078.lri missing")

    mp4_out = tmp_path / "l078_stereo.mp4"
    res = process_stereo_video(
        LRI_078,
        mp4_out,
        StereoVideoConfig(
            eye_width=640,
            eye_height=360,
            fps=10.0,
            still_duration_s=0.5,
            output_format="sbs",
        ),
    )
    assert res.sbs_path is not None and res.sbs_path.exists()
    assert res.frame_count == 5
    probe = _ffprobe_json(res.sbs_path)
    vstream = next(s for s in probe["streams"] if s["codec_type"] == "video")
    assert (int(vstream["width"]), int(vstream["height"])) == (1280, 360)


def test_mpo_and_photo_lightfield_export(tmp_path: Path) -> None:
    """Verify CIPA DC-007 MPO binary container roundtrip plus CLI 3D Photo and Lightfield export."""
    import io

    def _mk_jpg(color: tuple[int, int, int]) -> bytes:
        arr = np.full((48, 64, 3), color, dtype=np.uint8)
        b = io.BytesIO()
        Image.fromarray(arr, mode="RGB").save(b, format="JPEG", quality=92)
        return b.getvalue()

    j_l = _mk_jpg((210, 80, 40))
    j_r = _mk_jpg((40, 120, 210))
    mpo = build_mpo_bytes(j_l, j_r)
    assert mpo[:4] == b"\xff\xd8\xff\xe2"
    assert mpo[6:10] == b"MPF\x00"
    assert mpo[10:14] == b"II*\x00"
    # MPEntry 1 starts at TIFF base (10) + 50 + 16 = 76; uint32 offset is at 76 + 8 = 84
    r_off_rel_tiff = struct.unpack_from("<I", mpo, 84)[0]
    r_abs = 10 + r_off_rel_tiff
    assert mpo[r_abs : r_abs + 2] == b"\xff\xd8"
    assert mpo[r_abs:] == j_r

    if not LRI_025.exists():
        pytest.skip("L16_00025.lri missing")

    photo_dir = tmp_path / "photo_3d"
    assert (
        stereo_cli_main(
            [
                "photo",
                str(LRI_025),
                str(photo_dir),
                "--pair",
                "0,4",
                "--width",
                "640",
                "--height",
                "360",
            ]
        )
        == 0
    )
    res_photo = export_stereo_3d_photo(LRI_025, photo_dir, left_cam_id=0, right_cam_id=4, eye_size=(640, 360))
    assert res_photo.sbs_jpg_path.exists()
    assert res_photo.mpo_path.exists()
    assert res_photo.depth_png_path.exists()
    assert Image.open(res_photo.sbs_jpg_path).size == (1280, 360)

    quilt_path = tmp_path / "lf_quilt.jpg"
    assert (
        stereo_cli_main(
            [
                "lightfield",
                str(LRI_025),
                str(quilt_path),
                "--focal",
                "28mm",
                "--tile-width",
                "320",
                "--tile-height",
                "240",
            ]
        )
        == 0
    )
    out_q = export_lightfield_quilt(LRI_025, quilt_path, tile_size=(320, 240))
    assert out_q.exists()
    assert Image.open(out_q).size == (1280, 240)
