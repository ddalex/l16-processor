"""End-to-end pipeline tests for raw-native Gaussian splatting.

These run the *real* CLI (``python -m l16processor.cli``) on real L16 captures and check that the
produced images are sane.  They need a CUDA GPU and the sample LRIs, are slow (minutes), and are
therefore excluded from the default run:

    .venv/bin/pytest -m e2e tests/test_e2e_splat_pipeline.py -q --no-cov -p no:cacheprovider
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "samples" / "L16_00025.lri"
MIXED_EXPOSURE = ROOT / "samples" / "device" / "Camera" / "L16_00002.lri"

pytestmark = pytest.mark.e2e


def _cuda() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:  # pragma: no cover
        return False


requires_gpu = pytest.mark.skipif(not _cuda(), reason="CUDA GPU required")


def _run_cli(lri: Path, out: Path, *extra: str, timeout: int = 3600) -> tuple[str, list[Path]]:
    """Run the CLI for the WIDE focal group and return (combined log, produced files)."""
    if not lri.exists():
        pytest.skip(f"missing sample {lri}")
    cmd = [
        sys.executable, "-m", "l16processor.cli", str(lri), "-o", str(out),
        "--fusion-method", "gaussian_splat", "--by-focal", "-v", *extra,
    ]
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env, cwd=ROOT)
    log = proc.stdout + proc.stderr
    assert proc.returncode == 0, f"CLI failed ({proc.returncode}):\n{log[-3000:]}"
    files = sorted(out.parent.glob(f"{out.stem}*"))
    return log, files


def _wide_image(files: list[Path]) -> np.ndarray:
    import cv2

    cand = [f for f in files if "28mm" in f.name.lower() and f.suffix.lower() in (".png", ".tif", ".tiff", ".jpg")]
    assert cand, f"no WIDE image produced: {[f.name for f in files]}"
    img = cv2.imread(str(cand[0]), cv2.IMREAD_UNCHANGED)
    assert img is not None
    return img


def _run_cli_single(input_path: Path, out: Path, *extra: str, timeout: int = 3600) -> tuple[str, Path]:
    """Run the CLI in single-image mode (no ``--by-focal`` / no forced fusion method).

    The output is written exactly to ``out`` for a single input file, or into ``out``
    (a directory) when ``input_path`` is a directory batch. Returns ``(log, out)``.
    """
    if not input_path.exists():
        pytest.skip(f"missing sample {input_path}")
    cmd = [
        sys.executable, "-m", "l16processor.cli", str(input_path), "-o", str(out),
        "-v", *extra,
    ]
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env, cwd=ROOT)
    log = proc.stdout + proc.stderr
    assert proc.returncode == 0, f"CLI failed ({proc.returncode}):\n{log[-3000:]}"
    return log, out


def _load_image(path: Path) -> np.ndarray:
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    assert img is not None, f"could not decode image {path}"
    return img


def _assert_sane(img: np.ndarray) -> None:
    f = img.astype(np.float32) / (65535.0 if img.dtype == np.uint16 else 255.0)
    assert np.isfinite(f).all()
    assert f.mean() > 0.02, "image is (nearly) black"
    assert f.std() > 0.02, "image is flat"
    assert (f > 0.995).mean() < 0.5, "image is mostly clipped"


@requires_gpu
def test_raw_native_fast_preset_wide(tmp_path: Path) -> None:
    out = tmp_path / "raw_fast.png"
    exr = tmp_path / "raw_fast.exr"
    log, files = _run_cli(SAMPLE, out, "--splat-input", "raw", "--splat-preset", "fast", "--splat-iters", "250",
                          "--splat-exr", str(exr))
    assert "input=raw" in log
    img = _wide_image(files)
    _assert_sane(img)
    assert any(f.suffix == ".exr" for f in files) or "EXR write unavailable" in log


@requires_gpu
def test_srgb_legacy_path_still_works(tmp_path: Path) -> None:
    out = tmp_path / "srgb.png"
    log, files = _run_cli(SAMPLE, out, "--splat-input", "srgb", "--splat-iters", "120")
    assert "input=srgb" in log
    _assert_sane(_wide_image(files))


@requires_gpu
def test_raw_native_sr_factor_dimensions(tmp_path: Path) -> None:
    base_out = tmp_path / "sr1.png"
    sr_out = tmp_path / "sr15.png"
    _, f1 = _run_cli(SAMPLE, base_out, "--splat-input", "raw", "--splat-iters", "60")
    _, f2 = _run_cli(SAMPLE, sr_out, "--splat-input", "raw", "--splat-iters", "60", "--splat-sr-factor", "1.5")
    a, b = _wide_image(f1), _wide_image(f2)
    assert abs(b.shape[0] - round(a.shape[0] * 1.5)) <= 2
    assert abs(b.shape[1] - round(a.shape[1] * 1.5)) <= 2


@requires_gpu
def test_raw_native_mixed_exposure_capture_with_mono(tmp_path: Path) -> None:
    out = tmp_path / "mixed.png"
    log, files = _run_cli(MIXED_EXPOSURE, out, "--splat-input", "raw", "--splat-preset", "fast", "--splat-iters", "250")
    assert re.search(r"\bnan\b", log, re.IGNORECASE) is None
    assert "mono=True" in log, "mono sensor (cam 1) should be part of the raw WIDE group"
    _assert_sane(_wide_image(files))


@requires_gpu
def test_default_single_image_ultrahdr_jpeg(tmp_path: Path) -> None:
    out = tmp_path / "out.jpg"
    log, _ = _run_cli_single(SAMPLE, out, "--splat-preset", "fast", "--splat-iters", "120")
    assert out.exists(), f"output {out} not produced"
    data = out.read_bytes()
    assert data.startswith(b"\xff\xd8"), "output is not a JPEG"
    assert b"hdrgm" in data, "Ultra HDR gain-map (hdrgm XMP) missing"
    _assert_sane(_load_image(out))


@requires_gpu
def test_linear_dng_primary_output(tmp_path: Path) -> None:
    import tifffile

    out = tmp_path / "out.dng"
    _run_cli_single(SAMPLE, out, "-f", "dng", "--splat-preset", "fast", "--splat-iters", "120")
    assert out.exists(), f"output {out} not produced"
    tags = tifffile.TiffFile(out).pages[0].tags
    assert 50706 in tags, "DNGVersion tag missing"
    assert 262 in tags, "PhotometricInterpretation tag missing"
    assert tags[262].value == 34892, "PhotometricInterpretation is not LINEAR_RAW (34892)"


@requires_gpu
def test_linear_synthetic_aperture_autofocus(tmp_path: Path) -> None:
    out = tmp_path / "out.jpg"
    _run_cli_single(
        SAMPLE, out,
        "--aperture", "2.0", "--synthetic-aperture", "--aperture-samples", "4",
        "--splat-preset", "fast", "--splat-iters", "120",
    )
    assert out.exists(), f"output {out} not produced"
    _assert_sane(_load_image(out))


@requires_gpu
def test_web_develop_bundle_with_scene(tmp_path: Path) -> None:
    import json

    out = tmp_path / "out.jpg"
    bdir = tmp_path / "bundle"
    _run_cli_single(
        SAMPLE, out,
        "--export-bundle", str(bdir), "--bundle-scene",
        "--splat-preset", "fast", "--splat-iters", "120",
    )
    assert out.exists(), f"output {out} not produced"
    for name in ("linear.dng", "depth_mm.npy", "preview_uhdr.jpg", "meta.json", "scene.pt", "rig.json"):
        p = bdir / name
        assert p.exists(), f"bundle file missing: {p}"
    meta = json.loads((bdir / "meta.json").read_text(encoding="utf-8"))
    assert isinstance(meta, dict) and meta, "meta.json is empty or not an object"


@requires_gpu
def test_batch_directory_cli(tmp_path: Path) -> None:
    in_dir = tmp_path / "in"
    in_dir.mkdir()
    (in_dir / "L16_00025.lri").symlink_to(SAMPLE)
    out_dir = tmp_path / "out"
    _run_cli_single(in_dir, out_dir, "--splat-preset", "fast", "--splat-iters", "60")
    assert (out_dir / "L16_00025.jpg").exists(), "batch output L16_00025.jpg not produced"
