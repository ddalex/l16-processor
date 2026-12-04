"""Command-line interface for Light L16 stereoscopic video tools (`l16-stereo`)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from l16processor.core.logging import setup_logging
from l16processor.core.types import FocalGroup
from l16processor.lri.calibration import CalibrationDB
from l16processor.stereo.container import L16StereoContainerReader
from l16processor.stereo.photo import export_lightfield_quilt, export_stereo_3d_photo
from l16processor.stereo.rectify import StereoPairConfig, StereoRectifier
from l16processor.stereo.video import StereoVideoConfig, process_stereo_video

DEFAULT_CALIB_PATH = Path(__file__).resolve().parents[3] / "lightcal" / "calibration.lri"


def _parse_pair(pair_str: str) -> tuple[int, int]:
    parts = [p.strip() for p in pair_str.split(",")]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"Expected 'left_id,right_id', got {pair_str!r}")
    return int(parts[0]), int(parts[1])


def create_parser() -> argparse.ArgumentParser:
    """Create argument parser for `l16-stereo` CLI."""
    parser = argparse.ArgumentParser(
        prog="l16-stereo",
        description="Light L16 stereoscopic video calibration, rectification, and encoding.",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose logging")
    sub = parser.add_subparsers(dest="command", required=True)

    # encode
    enc = sub.add_parser("encode", help="Encode LRI(s), .l16s, or SBS MP4 into stereo video")
    enc.add_argument("input", type=Path, help="Input .l16s file, .lri file, LRI dir, or SBS .mp4")
    enc.add_argument("output", type=Path, help="Output video path (.mp4 or .mov)")
    enc.add_argument("--pair", type=_parse_pair, default=(0, 4), help="Camera IDs 'L,R' (default: 0,4)")
    enc.add_argument("--width", type=int, default=1920, help="Per-eye width (default: 1920)")
    enc.add_argument("--height", type=int, default=1080, help="Per-eye height (default: 1080)")
    enc.add_argument("--fps", type=float, default=24.0, help="Target frame rate (default: 24.0)")
    enc.add_argument("--interpolate", type=int, default=1, help="Optical-flow frame multiplier (default: 1)")
    enc.add_argument("--format", choices=["sbs", "spatial", "both"], default="sbs", help="Output stereo format")
    enc.add_argument("--codec", choices=["h264", "hevc"], default="h264", help="Video codec for SBS MP4")
    enc.add_argument("--crf", type=int, default=18, help="Constant rate factor (default: 18)")
    enc.add_argument("--still-duration", type=float, default=2.0, help="Clip seconds for single LRI (default: 2.0)")
    enc.add_argument("--no-exposure-match", action="store_true", help="Disable L/R radiometry matching")
    enc.add_argument("--calib", type=Path, default=None, help="Calibration LRI path (auto-detected from .lri if omitted)")
    enc.add_argument("--audio", type=Path, default=None, help="Optional AAC/WAV audio track")

    # export-lut
    lut = sub.add_parser("export-lut", help="Export Android binary stereo rectification .lut")
    lut.add_argument("output", type=Path, help="Output .lut path")
    lut.add_argument("--pair", type=_parse_pair, default=(0, 4), help="Camera IDs 'L,R' (default: 0,4)")
    lut.add_argument("--src-width", type=int, default=2080, help="Demosaiced source width (default: 2080)")
    lut.add_argument("--src-height", type=int, default=1560, help="Demosaiced source height (default: 1560)")
    lut.add_argument("--dst-width", type=int, default=1280, help="Rectified per-eye width (default: 1280)")
    lut.add_argument("--dst-height", type=int, default=720, help="Rectified per-eye height (default: 720)")
    lut.add_argument("--calib", type=Path, default=DEFAULT_CALIB_PATH, help="Calibration LRI path")

    # inspect
    ins = sub.add_parser("inspect", help="Inspect a .l16s raw stereo video container")
    ins.add_argument("input", type=Path, help="Path to .l16s file")

    # photo
    ph = sub.add_parser("photo", help="Export Full-SBS JPEG, CIPA .mpo stereogram, and depth PNG from .lri")
    ph.add_argument("input", type=Path, help="Input .lri capture file")
    ph.add_argument("output_dir", type=Path, help="Output directory")
    ph.add_argument("--pair", type=_parse_pair, default=(0, 4), help="Camera IDs 'L,R' (default: 0,4)")
    ph.add_argument("--width", type=int, default=1920, help="Per-eye width (default: 1920)")
    ph.add_argument("--height", type=int, default=1080, help="Per-eye height (default: 1080)")
    ph.add_argument("--calib", type=Path, default=None, help="Optional calibration .lri override")

    # lightfield
    lf = sub.add_parser("lightfield", help="Export multi-view Lightfield quilt across a focal group")
    lf.add_argument("input", type=Path, help="Input .lri capture file")
    lf.add_argument("output", type=Path, help="Output quilt image path (.jpg or .png)")
    lf.add_argument("--focal", choices=["28mm", "70mm", "150mm"], default="28mm", help="Focal group (default: 28mm)")
    lf.add_argument("--tile-width", type=int, default=960, help="Per-tile width (default: 960)")
    lf.add_argument("--tile-height", type=int, default=720, help="Per-tile height (default: 720)")
    lf.add_argument("--calib", type=Path, default=None, help="Optional calibration .lri override")

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = create_parser()
    args = parser.parse_args(argv)
    setup_logging("DEBUG" if args.verbose else "INFO")

    if args.command == "export-lut":
        calib_db = CalibrationDB.load_from_lri(args.calib)
        left_id, right_id = args.pair
        rect = StereoRectifier.from_calibration(
            calib_db,
            StereoPairConfig(
                left_cam_id=left_id,
                right_cam_id=right_id,
                eye_width=args.dst_width,
                eye_height=args.dst_height,
            ),
            src_size=(args.src_width, args.src_height),
        )
        out = rect.export_android_lut(args.output)
        print(
            f"Exported stereo LUT {out} | pair=cam{rect.left_cam_id}+cam{rect.right_cam_id} | "
            f"baseline={rect.baseline_mm:.2f}mm | hfov={rect.hfov_deg:.2f}deg | "
            f"src={rect.src_size} -> eye={rect.eye_size}"
        )
        return 0

    if args.command == "inspect":
        with L16StereoContainerReader(args.input) as reader:
            hdr = reader.header
            assert hdr is not None
            count = sum(1 for _ in reader.iter_frames())
            print(
                f"File: {args.input}\n"
                f"  Pair: cam{hdr.left_cam_id} ({hdr.left_bayer.name}) + "
                f"cam{hdr.right_cam_id} ({hdr.right_bayer.name})\n"
                f"  Raw Size: {hdr.raw_width}x{hdr.raw_height} format={hdr.raw_format}\n"
                f"  FPS: {hdr.fps:.3f} ({hdr.fps_num}/{hdr.fps_den})\n"
                f"  Header Frame Count: {hdr.frame_count} (verified records: {count})"
            )
        return 0

    if args.command == "encode":
        left_id, right_id = args.pair
        cfg = StereoVideoConfig(
            left_cam_id=left_id,
            right_cam_id=right_id,
            eye_width=args.width,
            eye_height=args.height,
            fps=args.fps,
            interpolate_factor=args.interpolate,
            output_format=args.format,
            codec=args.codec,
            crf=args.crf,
            match_exposure=not args.no_exposure_match,
            still_duration_s=args.still_duration,
            calib_path=args.calib,
            audio_path=args.audio,
        )
        res = process_stereo_video(args.input, args.output, cfg)
        print(
            f"Encoded {res.frame_count} frames @ {res.fps:.2f}fps | "
            f"cam{res.left_cam_id}+cam{res.right_cam_id} ({res.baseline_mm:.2f}mm, "
            f"hfov={res.hfov_deg:.1f}deg) | eye={res.eye_size}"
        )
        if res.sbs_path:
            print(f"  SBS MP4: {res.sbs_path}")
        if res.spatial_path:
            print(f"  Spatial Video: {res.spatial_path}")
        if res.spatial_manifest_path:
            print(f"  Spatial Manifest: {res.spatial_manifest_path}")
        return 0

    if args.command == "photo":
        left_id, right_id = args.pair
        res = export_stereo_3d_photo(
            args.input,
            args.output_dir,
            left_cam_id=left_id,
            right_cam_id=right_id,
            eye_size=(args.width, args.height),
            calib_path=args.calib,
        )
        print(
            f"Exported 3D Photo cam{res.left_cam_id}+cam{res.right_cam_id} ({res.baseline_mm:.2f}mm):\n"
            f"  SBS JPEG: {res.sbs_jpg_path}\n"
            f"  MPO:      {res.mpo_path}\n"
            f"  Depth:    {res.depth_png_path}"
        )
        return 0

    if args.command == "lightfield":
        focal_map = {
            "28mm": FocalGroup.WIDE,
            "70mm": FocalGroup.TELEPHOTO,
            "150mm": FocalGroup.ULTRA_TELEPHOTO,
        }
        out = export_lightfield_quilt(
            args.input,
            args.output,
            focal_group=focal_map[args.focal],
            tile_size=(args.tile_width, args.tile_height),
            calib_path=args.calib,
        )
        print(f"Exported Lightfield quilt: {out}")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
