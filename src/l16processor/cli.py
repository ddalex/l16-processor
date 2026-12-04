"""Command-line interface for the L16 Processor.

This module provides the CLI for processing LRI files from the command line.

Usage:
    l16-process input.lri output.tiff --aperture 2.8 --focus 2.0
    l16-process input.lri --preview  # Quick preview mode
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from numpy.typing import NDArray

from l16processor import __version__
from l16processor.core.logging import get_logger, setup_logging
from l16processor.pipeline import Pipeline, PipelineConfig

logger = get_logger(__name__)

# Output format -> file extension (used to derive output paths when not given explicitly)
_FORMAT_EXTENSIONS: dict[str, str] = {
    "ultrahdr": ".jpg",
    "dng": ".dng",
    "tiff": ".tiff",
    "jpeg": ".jpg",
    "png": ".png",
    "exr": ".exr",
}

# File extension -> output format (inference when the user did not pass -f explicitly;
# .jpg/.jpeg map to the default 'ultrahdr' unless -f jpeg was passed explicitly)
_EXT_TO_FORMAT: dict[str, str] = {
    ".dng": "dng",
    ".exr": "exr",
    ".tiff": "tiff",
    ".tif": "tiff",
    ".png": "png",
    ".jpg": "ultrahdr",
    ".jpeg": "ultrahdr",
}


def create_parser() -> argparse.ArgumentParser:
    """Create the argument parser.

    Returns:
        Configured argument parser
    """
    parser = argparse.ArgumentParser(
        prog="l16-process",
        description="Process Light L16 camera images with neural depth and computational bokeh.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  l16-process photo.lri photo.tiff
      Process with default settings

  l16-process photo.lri photo.jpg --aperture 2.0 --focus 3.0
      Custom aperture and focus distance

  l16-process photo.lri --preview
      Quick preview (1/4 resolution)

  l16-process photo.lri photo.tiff --no-hdr --no-bokeh
      Disable HDR and bokeh processing

For more information, see the documentation.
        """,
    )

    # Version
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    # Input/output
    parser.add_argument(
        "input",
        type=Path,
        help="Input LRI file path",
    )
    parser.add_argument(
        "output",
        type=Path,
        nargs="?",
        help="Output file path (optional, defaults to input name with new extension)",
    )
    parser.add_argument(
        "-o",
        "--output",
        dest="output_opt",
        type=Path,
        default=None,
        help="Output file path (alternative to positional output)",
    )

    # Output format
    parser.add_argument(
        "-f", "--format",
        choices=["ultrahdr", "dng", "tiff", "jpeg", "png", "exr"],
        default="ultrahdr",
        help="Output format (default: ultrahdr)",
    )
    parser.add_argument(
        "-q", "--quality",
        type=int,
        default=95,
        help="JPEG quality (1-100, default: 95)",
    )
    parser.add_argument(
        "--16bit",
        dest="bits16",
        action="store_true",
        help="Export 16-bit TIFF for raw editor post-processing (preserves full dynamic range)",
    )
    parser.add_argument(
        "--linear-master",
        type=Path,
        default=None,
        help="Write a linear scene-referred master (EXR) to this path",
    )
    parser.add_argument(
        "--export-bundle",
        type=Path,
        default=None,
        help="Export a web bundle directory (linear.dng + depth + preview)",
    )
    parser.add_argument(
        "--bundle-scene",
        action="store_true",
        help="Include the 3DGS scene.pt + rig.json in the exported bundle",
    )

    # Bokeh controls
    bokeh_group = parser.add_argument_group("Bokeh Settings")
    bokeh_group.add_argument(
        "-a", "--aperture",
        type=float,
        default=None,
        help="Aperture f-stop (default: None = bokeh disabled unless --synthetic-aperture)",
    )
    bokeh_group.add_argument(
        "--focus",
        type=float,
        default=None,
        help="Focus distance in meters (default: None = auto-focus on center 3DGS median depth)",
    )
    bokeh_group.add_argument(
        "--shape",
        choices=["circular", "hexagonal", "octagonal", "star"],
        default="circular",
        help="Aperture shape for bokeh (default: circular)",
    )
    bokeh_group.add_argument(
        "--no-bokeh",
        action="store_true",
        help="Disable bokeh rendering",
    )

    # Fusion controls
    fusion_group = parser.add_argument_group("Fusion Settings")
    fusion_group.add_argument(
        "--fusion",
        action="store_true",
        help="Enable multi-sensor fusion (reduces noise by averaging aligned views)",
    )
    fusion_group.add_argument(
        "--no-fusion",
        action="store_true",
        help="Disable multi-sensor fusion",
    )
    fusion_group.add_argument(
        "--fusion-method",
        choices=["auto", "gaussian_splat", "dslr", "flow", "depth"],
        default="auto",
        help="Fusion backend: auto (CUDA+raw -> gaussian_splat, CPU+raw -> dslr, else flow), "
             "gaussian_splat (BA+MVS+3DGS), dslr (linear HDR++mono+AgX), flow (DIS+Oklab), or depth",
    )
    fusion_group.add_argument(
        "--focal-group",
        choices=["wide", "telephoto", "ultra_telephoto"],
        default="wide",
        help="Focal group to process in single-image mode (default: wide)",
    )
    fusion_group.add_argument(
        "--calib",
        type=Path,
        default=None,
        help="Path to calibration .lri (auto-detects lightcal/calibration.lri if present)",
    )
    fusion_group.add_argument(
        "--bundle-adjust",
        action="store_true",
        help="Run multi-view bundle adjustment on calibration poses before flow fusion",
    )
    fusion_group.add_argument(
        "--epipolar-filter",
        action="store_true",
        help="Filter dense optical flow vectors onto calibrated epipolar lines",
    )
    fusion_group.add_argument(
        "--splat-iters",
        type=int,
        default=None,
        help="3D Gaussian Splatting optimization iterations (default: 250; raw input quality preset: 3000)",
    )
    fusion_group.add_argument(
        "--splat-input",
        choices=["raw", "srgb"],
        default="raw",
        help="3DGS training data: raw (linear Bayer/mono photosites, native grid) or srgb (post-ISP preview images) (default: raw)",
    )
    fusion_group.add_argument(
        "--splat-preset",
        choices=["quality", "fast"],
        default="quality",
        help="Raw-native 3DGS preset: quality (~3000 iters) or fast (~250 iters)",
    )
    fusion_group.add_argument(
        "--splat-exr",
        type=Path,
        default=None,
        help="Write the linear scene-referred raw-native 3DGS render as 32-bit EXR",
    )
    fusion_group.add_argument(
        "--splat-scale",
        "--splat-sr-factor",
        type=float,
        default=1.0,
        help="Output render resolution scale for fusion/3DGS (e.g. 2.0 for 2x SR)",
    )
    fusion_group.add_argument(
        "--export-ply",
        type=Path,
        default=None,
        help="Export optimized 3D Gaussian Splatting scene to .ply",
    )
    fusion_group.add_argument(
        "--synthetic-aperture",
        "--no-synthetic-aperture",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Render physically-based synthetic aperture refocusing/bokeh via 3DGS "
             "(default: None = auto)",
    )
    fusion_group.add_argument(
        "--aperture-samples",
        type=int,
        default=16,
        help="Number of virtual aperture samples for synthetic-aperture 3DGS (default: 16)",
    )
    fusion_group.add_argument(
        "--by-focal",
        action="store_true",
        help="Output separate files per focal group (28mm, 70mm, 150mm). "
             "Implies --fusion --no-hdr --no-bokeh. "
             "Outputs: {name}_28mm.jpg, {name}_70mm.jpg, {name}_150mm.jpg",
    )

    # Depth controls
    depth_group = parser.add_argument_group("Depth Settings")
    depth_group.add_argument(
        "--depth-model",
        choices=["depth-anything-v2-small", "depth-anything-v2-base", "depth-anything-v2-large", "midas"],
        default="depth-anything-v2-base",
        help="Depth estimation model (default: depth-anything-v2-base)",
    )
    depth_group.add_argument(
        "--no-stereo",
        action="store_true",
        help="Disable stereo depth estimation",
    )
    depth_group.add_argument(
        "--export-depth",
        type=Path,
        help="Export depth map to file",
    )

    # HDR controls
    hdr_group = parser.add_argument_group("HDR Settings")
    hdr_group.add_argument(
        "--no-hdr",
        action="store_true",
        help="Disable HDR processing",
    )
    hdr_group.add_argument(
        "--tonemap",
        choices=["agx", "aces", "reinhard", "filmic", "linear"],
        default="agx",
        help="Tone mapping operator (default: agx)",
    )
    hdr_group.add_argument(
        "--exposure",
        type=float,
        default=0.0,
        help="Exposure compensation in stops (default: 0.0)",
    )

    # Enhancement
    enhance_group = parser.add_argument_group("Enhancement")
    enhance_group.add_argument(
        "--superres",
        type=int,
        choices=[2, 4],
        help="Super-resolution scale factor (2x or 4x)",
    )

    # Processing options
    proc_group = parser.add_argument_group("Processing")
    proc_group.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Processing device (default: auto)",
    )
    proc_group.add_argument(
        "--preview",
        action="store_true",
        help="Quick preview mode (1/4 resolution)",
    )
    proc_group.add_argument(
        "--config",
        type=Path,
        help="YAML configuration file",
    )

    # Verbosity
    parser.add_argument(
        "-v", "--verbose",
        action="count",
        default=0,
        help="Increase verbosity (-v for info, -vv for debug)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress output except errors",
    )

    return parser


def main(args: list[str] | None = None) -> int:
    """Main entry point.

    Args:
        args: Command-line arguments (defaults to sys.argv)

    Returns:
        Exit code (0 for success)
    """
    parser = create_parser()
    parsed = parser.parse_args(args)
    raw_args = args if args is not None else sys.argv[1:]

    # Setup logging
    if parsed.quiet:
        log_level = "ERROR"
    elif parsed.verbose >= 2:
        log_level = "DEBUG"
    elif parsed.verbose >= 1:
        log_level = "INFO"
    else:
        log_level = "WARNING"

    setup_logging(level=log_level)

    # Validate input
    if not parsed.input.exists():
        print(f"Error: Input file not found: {parsed.input}", file=sys.stderr)
        return 1

    # Infer output format from an explicit output path suffix when -f was not passed
    output_path = parsed.output_opt or parsed.output
    format_explicit = any(a in ("-f", "--format") for a in raw_args)
    if output_path is not None and not format_explicit:
        inferred = _EXT_TO_FORMAT.get(output_path.suffix.lower())
        if inferred is not None:
            parsed.format = inferred

    # Batch directory support
    if parsed.input.is_dir():
        lri_files = sorted(parsed.input.glob("*.lri"))
        if not lri_files:
            print(f"Error: No .lri files found in directory: {parsed.input}", file=sys.stderr)
            return 1
        out_dir = output_path if output_path is not None else Path(".")
        out_dir.mkdir(parents=True, exist_ok=True)

        failures = 0
        for lri_file in lri_files:
            file_output = out_dir / (lri_file.stem + _FORMAT_EXTENSIONS[parsed.format])
            print(f"Processing: {lri_file}")
            print(f"  Output: {file_output}")
            print()
            if _process_single(lri_file, parsed, file_output) != 0:
                failures += 1

        print(f"\nBatch summary: {len(lri_files) - failures}/{len(lri_files)} succeeded")
        return 1 if failures else 0

    if parsed.input.suffix.lower() != ".lri":
        print("Warning: Input file does not have .lri extension", file=sys.stderr)

    # Determine output path (default to current directory, not input directory)
    if output_path is None:
        ext = _FORMAT_EXTENSIONS[parsed.format]
        output_path = Path(parsed.input.stem + ext)  # Current directory

    return _process_single(parsed.input, parsed, output_path)


def _process_single(input_path: Path, parsed: argparse.Namespace, output_path: Path) -> int:
    """Run the pipeline for a single LRI file and return the exit code."""
    # Handle --by-focal mode: implies no HDR, no bokeh
    enable_fusion = not parsed.no_fusion
    enable_hdr = not parsed.no_hdr and not parsed.by_focal and parsed.fusion_method != "dslr"
    # Bokeh is enabled only when --aperture < 16.0 or --synthetic-aperture is passed
    enable_bokeh = (
        not parsed.by_focal
        and (
            (parsed.aperture is not None and parsed.aperture < 16.0)
            or parsed.synthetic_aperture is True
        )
    )
    if parsed.no_bokeh:
        enable_bokeh = False

    aperture = parsed.aperture if parsed.aperture is not None else 2.8

    # Create configuration
    config = PipelineConfig(
        input_path=input_path,
        output_path=output_path,
        output_format=parsed.format,
        output_quality=parsed.quality,
        output_bits=16 if parsed.bits16 else 8,
        linear_master_path=parsed.linear_master,
        export_bundle_dir=parsed.export_bundle,
        bundle_include_scene=parsed.bundle_scene,
        # Depth
        depth_model=parsed.depth_model,
        use_stereo_depth=not parsed.no_stereo,
        # Fusion
        enable_fusion=enable_fusion,
        fusion_method=parsed.fusion_method,
        by_focal_group=parsed.by_focal,
        focal_group=parsed.focal_group,
        fusion_scale=parsed.splat_scale,
        enable_bundle_adjustment=parsed.bundle_adjust,
        epipolar_flow_filter=parsed.epipolar_filter,
        splat_iterations=parsed.splat_iters if parsed.splat_iters is not None else 250,
        splat_input=parsed.splat_input,
        splat_preset=parsed.splat_preset,
        splat_export_exr=parsed.splat_exr,
        splat_export_ply=parsed.export_ply,
        splat_synthetic_aperture=parsed.synthetic_aperture,
        splat_aperture_samples=parsed.aperture_samples,
        calib_lri_path=parsed.calib,
        # HDR
        enable_hdr=enable_hdr,
        tonemap_operator=parsed.tonemap,
        exposure_compensation=parsed.exposure,
        # Bokeh
        enable_bokeh=enable_bokeh,
        aperture=aperture,
        focus_distance=parsed.focus,
        aperture_shape=parsed.shape,
        # Super-resolution
        enable_superres=parsed.superres is not None,
        superres_scale=parsed.superres or 2,
        # Processing
        device=parsed.device,
        preview_mode=parsed.preview,
        preview_divisor=4 if parsed.preview else 1,
    )

    # Progress display
    def progress_callback(stage: str, progress: float) -> None:
        if not parsed.quiet:
            bar_width = 30
            filled = int(bar_width * progress)
            bar = "█" * filled + "░" * (bar_width - filled)
            print(f"\r{stage:20s} [{bar}] {progress*100:5.1f}%", end="", flush=True)
            if progress >= 1.0:
                print()

    # Run pipeline
    pipeline = Pipeline(config)
    pipeline.set_progress_callback(progress_callback)

    if not parsed.quiet:
        print(f"Processing: {input_path}")
        if parsed.by_focal:
            print("Mode: by-focal-group (separate output per focal length)")
        else:
            print(f"Output: {output_path}")
        print()

    result = pipeline.run()

    if result.success:
        if not parsed.quiet:
            print()
            print(f"✓ Complete in {result.total_time_seconds:.1f}s")

            # Handle multi-output mode
            if result.output_paths:
                print("  Outputs:")
                for group_name, path in sorted(result.output_paths.items()):
                    print(f"    {group_name}: {path}")
            elif result.output_path:
                print(f"  Output: {result.output_path}")

            # Print stage times
            if parsed.verbose >= 1:
                print()
                print("Stage timing:")
                for stage, time_val in result.stage_times.items():
                    print(f"  {stage:15s}: {time_val:.2f}s")

        # Export depth map if requested
        if parsed.export_depth and result.depth_map is not None:
            _export_depth_map(result.depth_map, parsed.export_depth)
            if not parsed.quiet:
                print(f"  Depth map: {parsed.export_depth}")

        return 0
    else:
        print(f"✗ Error: {result.error}", file=sys.stderr)
        return 1


def _export_depth_map(depth: "NDArray", path: Path) -> None:
    """Export depth map to file.

    Args:
        depth: Depth map array
        path: Output path
    """
    import numpy as np
    from PIL import Image

    # Normalize to 0-255
    d_min, d_max = depth.min(), depth.max()
    normalized = (
        (depth - d_min) / (d_max - d_min)
        if d_max > d_min
        else np.zeros_like(depth)
    )

    # Convert to 16-bit
    depth_16bit = (normalized * 65535).astype(np.uint16)

    # Save
    Image.fromarray(depth_16bit).save(path)


if __name__ == "__main__":
    sys.exit(main())
