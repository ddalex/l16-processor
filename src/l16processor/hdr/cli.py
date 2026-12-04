"""Command-line interface for Light L16 Extreme HDR multi-sensor / multi-bracket fusion."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from l16processor.core.logging import setup_logging
from l16processor.core.types import FocalGroup
from l16processor.hdr.extreme import ExtremeHDRConfig, process_extreme_hdr

_FOCAL_MAP: dict[str, FocalGroup] = {
    "28mm": FocalGroup.WIDE,
    "70mm": FocalGroup.TELEPHOTO,
    "150mm": FocalGroup.ULTRA_TELEPHOTO,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="l16-hdr",
        description="Light L16 Extreme HDR multi-sensor & multi-bracket radiance fusion (EXR + Ultra HDR Gain-Map JPEG + SDR).",
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        type=Path,
        help="Input .lri file(s), directory of bracketed .lri files, or hdr_set_*.json manifest",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        required=True,
        help="Directory to write EXR, 32-bit TIFF, SDR JPEG, Ultra HDR Gain-Map JPEG, and report JSON",
    )
    parser.add_argument("--stem", type=str, default=None, help="Output filename stem override")
    parser.add_argument(
        "--focal",
        choices=["28mm", "70mm", "150mm"],
        default="28mm",
        help="Focal group (default: 28mm)",
    )
    parser.add_argument("--calib", type=Path, default=None, help="Optional calibration .lri override")
    parser.add_argument(
        "--local-strength",
        type=float,
        default=0.65,
        help="Halo-free local tone-mapping strength [0.0..1.0] (default: 0.65)",
    )
    parser.add_argument(
        "--exposure-ev",
        type=float,
        default=0.0,
        help="Post-fusion global exposure trim in EV (default: 0.0)",
    )
    parser.add_argument(
        "--max-headroom",
        type=float,
        default=4.0,
        help="Max Ultra HDR gain-map headroom in stops (default: 4.0)",
    )
    parser.add_argument("--no-exr", action="store_true", help="Skip 32-bit float OpenEXR output")
    parser.add_argument("--no-tiff32", action="store_true", help="Skip 32-bit float TIFF output")
    parser.add_argument("--no-gainmap", action="store_true", help="Skip Ultra HDR Gain-Map JPEG output")
    parser.add_argument("--no-mono", action="store_true", help="Disable monochrome cam1 fusion")
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose logging")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    setup_logging(level="DEBUG" if args.verbose else "INFO")

    cfg = ExtremeHDRConfig(
        focal_group=_FOCAL_MAP[args.focal],
        calib_path=args.calib,
        local_tonemap_strength=args.local_strength,
        exposure_ev=args.exposure_ev,
        max_gainmap_stops=args.max_headroom,
        export_exr=not args.no_exr,
        export_tiff32=not args.no_tiff32,
        export_gainmap_jpeg=not args.no_gainmap,
        enable_mono_fusion=not args.no_mono,
    )
    res = process_extreme_hdr(args.inputs, args.output_dir, stem=args.stem, config=cfg)
    st = res.stats
    print(
        f"Extreme HDR complete: {st.fused_color_frames} color + {st.fused_mono_frames} mono frames "
        f"(ref=cam{st.ref_cam_id} b{st.ref_bracket_index}) | span={st.exposure_span_ev:.2f} EV | "
        f"DR={st.measured_dr_ev:.2f} EV | hl_rec={st.highlight_recovered_pct:.2f}% | "
        f"shdw_lift={st.shadow_lifted_pct:.2f}% | ghost_rej={st.ghost_rejected_pct:.2f}%"
    )
    print(f"  SDR JPEG:      {res.sdr_jpg_path}")
    if res.ultrahdr_jpg_path:
        print(f"  Ultra HDR JPG: {res.ultrahdr_jpg_path} (+{st.gainmap_headroom_stops:.2f} EV headroom)")
    if res.exr_path:
        print(f"  OpenEXR 32f:   {res.exr_path}")
    if res.tiff32_path:
        print(f"  TIFF 32f:      {res.tiff32_path}")
    print(f"  Report JSON:   {res.report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
