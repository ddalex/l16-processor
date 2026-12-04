"""FFmpeg and Apple Spatial Video (MV-HEVC) encoders for L16 stereo output."""

from __future__ import annotations

import contextlib
import json
import shlex
import shutil
import subprocess
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from l16processor.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class SpatialPackageInfo:
    """Result paths and metadata produced by encode_spatial_mvhevc."""

    output_path: Path
    is_native_mvhevc: bool
    manifest_path: Path | None = None
    converter_script_path: Path | None = None


def _ensure_ffmpeg() -> str:
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise RuntimeError("ffmpeg binary not found on PATH")
    return ffmpeg_bin


def _finish_ffmpeg_pipe(proc: subprocess.Popen[bytes], label: str) -> None:
    """Close ffmpeg stdin, wait for completion, and raise on non-zero exit."""
    if proc.stdin is not None and not proc.stdin.closed:
        with contextlib.suppress(BrokenPipeError):
            proc.stdin.close()
    stderr = proc.stderr.read() if proc.stderr is not None else b""
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"{label} failed ({rc}): {stderr.decode('utf-8', 'ignore')}")


def _to_rgb24_bytes(frame: NDArray[np.float32 | np.uint8]) -> bytes:
    if frame.dtype == np.uint8:
        return np.ascontiguousarray(frame).tobytes()
    u8 = np.clip(np.rint(frame * 255.0), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(u8).tobytes()


def encode_sbs_mp4(
    frame_pairs: Iterable[tuple[NDArray[np.float32 | np.uint8], NDArray[np.float32 | np.uint8]]],
    output_path: Path | str,
    eye_width: int,
    eye_height: int,
    fps: float = 24.0,
    codec: str = "h264",
    crf: int = 18,
    baseline_mm: float = 43.2,
    hfov_deg: float = 60.0,
    audio_path: Path | str | None = None,
) -> Path:
    """Encode synchronized stereo frames directly into a Full Side-by-Side MP4."""
    ffmpeg = _ensure_ffmpeg()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sbs_w = int(eye_width) * 2
    sbs_h = int(eye_height)

    cmd = [
        ffmpeg,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{sbs_w}x{sbs_h}",
        "-r",
        f"{fps:.6f}",
        "-i",
        "-",
    ]
    if audio_path is not None:
        cmd.extend(["-i", str(audio_path), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac"])

    codec_norm = codec.lower()
    if codec_norm in ("hevc", "h265", "libx265"):
        cmd.extend(["-c:v", "libx265", "-tag:v", "hvc1", "-crf", str(crf), "-preset", "medium"])
    else:
        cmd.extend(
            [
                "-c:v",
                "libx264",
                "-crf",
                str(crf),
                "-preset",
                "medium",
                "-x264-params",
                "frame-packing=3",
            ]
        )

    comment = (
        f"Light L16 Stereoscopic SBS | baseline_mm={baseline_mm:.2f} | "
        f"hfov_deg={hfov_deg:.2f} | layout=full-sbs-left-right"
    )
    cmd.extend(
        [
            "-pix_fmt",
            "yuv420p",
            "-metadata:s:v:0",
            "stereo_mode=left_right",
            "-metadata",
            f"comment={comment}",
            "-movflags",
            "+faststart",
            str(out),
        ]
    )

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    frames = 0
    try:
        for left, right in frame_pairs:
            sbs = np.concatenate([left, right], axis=1)
            proc.stdin.write(_to_rgb24_bytes(sbs))
            frames += 1
    except BrokenPipeError:
        pass
    _finish_ffmpeg_pipe(proc, "ffmpeg SBS encode")
    if frames == 0:
        raise ValueError("No frames written to SBS MP4")

    logger.info("Encoded SBS MP4", output=str(out), frames=frames, resolution=f"{sbs_w}x{sbs_h}", codec=codec)
    return out


def encode_spatial_mvhevc(
    frame_pairs: Iterable[tuple[NDArray[np.float32 | np.uint8], NDArray[np.float32 | np.uint8]]],
    output_path: Path | str,
    eye_width: int,
    eye_height: int,
    fps: float = 24.0,
    crf: int = 18,
    baseline_mm: float = 43.2,
    hfov_deg: float = 60.0,
    audio_path: Path | str | None = None,
) -> SpatialPackageInfo:
    """Encode Apple Spatial Video MV-HEVC (.mov) if `spatial` CLI is installed,
    or produce a dual-track HEVC QuickTime `.mov` + Spatial Video conversion recipe on Linux.
    """
    ffmpeg = _ensure_ffmpeg()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix.lower() not in (".mov", ".mp4"):
        out = out.with_suffix(".mov")

    spatial_cli = shutil.which("spatial")
    w = int(eye_width)
    h = int(eye_height)

    def _spawn_eye_pipe(path: Path) -> subprocess.Popen[bytes]:
        return subprocess.Popen(
            [
                ffmpeg,
                "-y",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{w}x{h}",
                "-r",
                f"{fps:.6f}",
                "-i",
                "-",
                "-c:v",
                "libx265",
                "-tag:v",
                "hvc1",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                str(crf),
                "-preset",
                "medium",
                str(path),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    with tempfile.TemporaryDirectory(prefix="l16_spatial_") as tmpdir:
        tmp = Path(tmpdir)
        left_mov = tmp / "left_eye.mov"
        right_mov = tmp / "right_eye.mov"

        p_left = _spawn_eye_pipe(left_mov)
        p_right = _spawn_eye_pipe(right_mov)
        assert p_left.stdin is not None and p_right.stdin is not None

        frames = 0
        try:
            for left, right in frame_pairs:
                p_left.stdin.write(_to_rgb24_bytes(left))
                p_right.stdin.write(_to_rgb24_bytes(right))
                frames += 1
        except BrokenPipeError:
            pass

        _finish_ffmpeg_pipe(p_left, "Left eye HEVC encode")
        _finish_ffmpeg_pipe(p_right, "Right eye HEVC encode")
        if frames == 0:
            raise ValueError("No frames written to Spatial Video encoder")

        if spatial_cli is not None:
            cmd = [
                spatial_cli,
                "make",
                "-i",
                str(left_mov),
                "-i",
                str(right_mov),
                "--cdist",
                f"{baseline_mm:.2f}",
                "--hfov",
                f"{hfov_deg:.2f}",
                "--hadjust",
                "0.0",
                "--primary",
                "left",
                "--hero",
                "left",
                "-o",
                str(out),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(f"spatial make failed: {res.stderr}")
            return SpatialPackageInfo(output_path=out, is_native_mvhevc=True)

        # Linux fallback: mux dual-track HEVC QuickTime container + Spatial metadata JSON & script
        mux_cmd = [
            ffmpeg,
            "-y",
            "-i",
            str(left_mov),
            "-i",
            str(right_mov),
        ]
        maps = ["-map", "0:v:0", "-map", "1:v:0"]
        extra_audio: list[str] = []
        if audio_path is not None:
            mux_cmd.extend(["-i", str(audio_path)])
            maps.extend(["-map", "2:a:0"])
            extra_audio = ["-c:a", "aac"]

        mux_cmd.extend(maps)
        mux_cmd.extend(
            [
                "-c:v",
                "copy",
                "-tag:v",
                "hvc1",
                *extra_audio,
                "-metadata:s:v:0",
                "title=left",
                "-metadata:s:v:1",
                "title=right",
                "-metadata",
                f"comment=L16 Dual-Track HEVC Stereo | baseline_mm={baseline_mm:.2f} | hfov_deg={hfov_deg:.2f}",
                "-movflags",
                "+faststart",
                str(out),
            ]
        )
        res = subprocess.run(mux_cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Dual-track HEVC mux failed: {res.stderr}")

    manifest_path = out.with_suffix(".spatial.json")
    manifest = {
        "format": "L16 Dual-Track HEVC Stereo Container",
        "video_mov": out.name,
        "left_stream_index": 0,
        "right_stream_index": 1,
        "eye_width": w,
        "eye_height": h,
        "fps": fps,
        "camera_baseline_mm": round(baseline_mm, 3),
        "horizontal_fov_deg": round(hfov_deg, 3),
        "disparity_adjustment": 0.0,
        "hero_eye": "left",
        "primary_eye": "left",
        "mvhevc_command": (
            f"spatial make -i {shlex.quote(out.name)} --cdist {baseline_mm:.2f} "
            f"--hfov {hfov_deg:.2f} --hadjust 0.0 --primary left --hero left "
            f"-o {shlex.quote(out.stem + '_mvhevc.mov')}"
        ),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    script_path = out.with_name(f"{out.stem}_to_mvhevc.sh")
    script_path.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "# Run on macOS with `spatial` CLI (https://blog.mikeswanson.com/spatial) installed:\n"
        f"IN_MOV={shlex.quote(str(out.name))}\n"
        f"OUT_MOV={shlex.quote(out.stem + '_mvhevc.mov')}\n"
        'ffmpeg -y -i "$IN_MOV" -map 0:v:0 -c copy left_eye.mov -map 0:v:1 -c copy right_eye.mov\n'
        f"spatial make -i left_eye.mov -i right_eye.mov --cdist {baseline_mm:.2f} "
        f"--hfov {hfov_deg:.2f} --hadjust 0.0 --primary left --hero left -o \"$OUT_MOV\"\n"
        'rm -f left_eye.mov right_eye.mov\n'
        'echo "Wrote Apple Spatial Video MV-HEVC: $OUT_MOV"\n'
    )
    script_path.chmod(0o755)
    return SpatialPackageInfo(
        output_path=out,
        is_native_mvhevc=False,
        manifest_path=manifest_path,
        converter_script_path=script_path,
    )
