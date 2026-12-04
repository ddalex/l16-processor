"""Main processing pipeline for the L16 Processor.

This module provides the complete processing pipeline that coordinates
all stages from LRI file to final output image.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from l16processor.core.logging import get_logger
from l16processor.core.types import FocalGroup

if TYPE_CHECKING:
    from numpy.typing import NDArray

logger = get_logger(__name__)


def _cuda_available() -> bool:
    """Return True if PyTorch is installed and a CUDA device is available."""
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


@dataclass
class PipelineConfig:
    """Configuration for the processing pipeline."""

    # Input
    input_path: Path = field(default_factory=lambda: Path("."))

    # Output
    output_path: Path | None = None
    output_format: str = "ultrahdr"  # ultrahdr, tiff, jpeg, png, dng, exr
    output_quality: int = 95  # for JPEG
    output_bits: int = 8  # 8 or 16 (16-bit only for TIFF)
    linear_master_path: Path | None = None  # linear scene-referred master (EXR)
    export_bundle_dir: Path | None = None  # web bundle directory (linear.dng + depth + preview)
    bundle_include_scene: bool = False  # include 3DGS scene.pt + rig.json in the bundle

    # Depth
    depth_model: str = "depth-anything-v2-base"
    use_stereo_depth: bool = True
    depth_quality: str = "balanced"

    # Fusion
    enable_fusion: bool = True
    fusion_method: str = "auto"  # auto, gaussian_splat, dslr, flow, depth
    by_focal_group: bool = False  # Output separate files per focal group
    focal_group: str = "wide"  # wide, telephoto, ultra_telephoto (single-image mode)

    # Bundle adjustment & epipolar constraints
    enable_bundle_adjustment: bool = False  # Auto-enabled for gaussian_splat; opt-in for flow
    epipolar_flow_filter: bool = False
    epipolar_max_err_px: float = 2.5

    # 3D Gaussian Splatting postprocessing (used when fusion_method == "gaussian_splat")
    splat_iterations: int = 250
    splat_init_stride: int = 2
    splat_sh_degree: int = 0
    splat_export_ply: Path | None = None
    splat_synthetic_aperture: bool | None = None  # None = auto: True in quality mode when bokeh active & aperture < 16, False in preview/fast
    splat_aperture_samples: int = 16
    # Raw-native splatting: fit Gaussians to linear Bayer/mono photosites instead of post-ISP sRGB
    splat_input: str = "raw"  # raw | srgb
    splat_preset: str = "quality"  # quality | fast (raw input only)
    splat_export_exr: Path | None = None  # linear scene-referred EXR of the raw-native render

    # HDR
    enable_hdr: bool = True
    tonemap_operator: str = "agx"  # agx, aces, reinhard, filmic, linear
    exposure_compensation: float = 0.0

    # Bokeh
    enable_bokeh: bool = False
    aperture: float = 2.8
    focus_distance: float | None = None  # None = auto-focus on center 3DGS median depth
    aperture_shape: str = "circular"

    # Super-resolution
    enable_superres: bool = False
    superres_scale: int = 2

    # DPED Enhancement (neural network-based quality enhancement)
    enable_dped: bool = False  # Apply DPED model for DSLR-quality enhancement
    dped_model: str = "iphone"  # Model variant: "iphone", "sony", "blackberry"

    # Fusion resolution scale (2.0 = recover sub-pixel detail from sensor shifts)
    fusion_scale: float = 1.0

    # AutoResearcher experiment axes (see research/experiment_config.json)
    fusion_alpha: float = 1.0       # 1.0=sharpness only, 0.0=noise-model only
    brightness_norm: bool = False   # Apply relative_brightness equalization
    noise_model: str = "flat"       # "flat" or "poisson"
    camera_ids_filter: list[int] | None = None  # None=all; [0,1,2]=only these cam IDs

    # Ghosting suppression
    # None = disabled; 0.05 suppresses cameras differing >5% brightness from reference
    fusion_consistency_sigma: float | None = None
    # 0 = disabled; 8 zeros secondary cameras within 8px of reference-detected edges
    fusion_edge_mask_radius: int = 0
    # Sobel gradient threshold for edge detection (in sRGB [0,1] units)
    fusion_edge_mask_threshold: float = 0.05

    # Geometry / flow refinement
    # Dense per-pixel flow to correct residual parallax after the rotation homography.
    # "none" | "dis" | "ufm" | "ufm+dis"
    fusion_flow_refinement: str = "none"
    # Max DIS flow magnitude (px) above which vectors are discarded as invalid
    # 300px allows DIS pyramid to converge for near-field keyboard parallax (cam3/cam4: 264-302px)
    fusion_dis_max_flow: float = 300.0
    # Depth-adaptive parallax masking: suppress secondary cameras at pixels where
    # predicted parallax exceeds this threshold. Uses Depth Anything V2 on cam2.
    # None = disabled. Suggested value: 350px (slightly above dis_max_flow=300).
    fusion_depth_mask_max_parallax: float | None = None

    # Calibration
    calib_lri_path: Path | None = None  # Path to calibration LRI (e.g. lightcal/calibration.lri)

    # Processing
    device: str = "auto"  # auto, cpu, cuda
    preview_mode: bool = False
    preview_divisor: int = 4

    def __post_init__(self) -> None:
        """Validate configuration."""
        if isinstance(self.input_path, str):
            self.input_path = Path(self.input_path)
        if isinstance(self.output_path, str):
            self.output_path = Path(self.output_path)
        if isinstance(self.splat_export_ply, str):
            self.splat_export_ply = Path(self.splat_export_ply)
        if isinstance(self.splat_export_exr, str):
            self.splat_export_exr = Path(self.splat_export_exr)
        if isinstance(self.linear_master_path, str):
            self.linear_master_path = Path(self.linear_master_path)
        if isinstance(self.export_bundle_dir, str):
            self.export_bundle_dir = Path(self.export_bundle_dir)
        if self.splat_input not in ("raw", "srgb"):
            raise ValueError(f"splat_input must be 'raw' or 'srgb', got {self.splat_input!r}")
        if self.splat_preset not in ("quality", "fast"):
            raise ValueError(f"splat_preset must be 'quality' or 'fast', got {self.splat_preset!r}")


@dataclass
class PipelineResult:
    """Result of pipeline processing."""

    # Output image
    image: NDArray[np.uint8] | None = None
    depth_map: NDArray[np.float32] | None = None

    # Timing
    total_time_seconds: float = 0.0
    stage_times: dict[str, float] = field(default_factory=dict)

    # Status
    success: bool = True
    error: str | None = None
    warnings: list[str] = field(default_factory=list)

    # Output path (single file mode)
    output_path: Path | None = None

    # Output paths (by-focal-group mode)
    output_paths: dict[str, Path] = field(default_factory=dict)

    # Raw-native splatting outputs
    linear_hdr: NDArray[np.float32] | None = None
    linear_master_path: Path | None = None
    bundle_dir: Path | None = None
    gainmap_headroom_stops: float | None = None


ProgressCallback = Callable[[str, float], None]


class Pipeline:
    """Main processing pipeline.

    Coordinates all processing stages:
    1. LRI loading and sensor extraction
    2. Depth estimation
    3. Multi-view fusion
    4. HDR processing
    5. Bokeh rendering
    6. Super-resolution (optional)
    7. Output encoding

    Example:
        config = PipelineConfig(
            input_path=Path("photo.lri"),
            output_path=Path("photo.tiff"),
            aperture=2.8,
            focus_distance=2.0,
        )
        pipeline = Pipeline(config)
        result = pipeline.run()
    """

    def __init__(self, config: PipelineConfig) -> None:
        """Initialize the pipeline.

        Args:
            config: Pipeline configuration
        """
        self.config = config
        self._progress_callback: ProgressCallback | None = None
        self._cancelled = False
        self._calib_db: object | None = None  # CalibrationDB, loaded lazily

    def set_progress_callback(self, callback: ProgressCallback | None) -> None:
        """Set the progress callback.

        Args:
            callback: Function to call with (stage, progress) updates
        """
        self._progress_callback = callback

    def cancel(self) -> None:
        """Cancel the pipeline processing."""
        self._cancelled = True

    def run(self) -> PipelineResult:
        """Run the complete processing pipeline.

        Returns:
            PipelineResult with output image and timing info
        """
        # Branch to focal-group mode if requested
        if self.config.by_focal_group:
            return self._run_by_focal_group()

        if self.config.fusion_method == "dslr":
            return self._run_dslr()

        result = PipelineResult()
        start_time = time.perf_counter()
        stage_times: dict[str, float] = {}

        try:
            # Reset cancellation flag
            self._cancelled = False

            # Stage 1: Load LRI
            self._update_progress("Loading LRI", 0.0)
            stage_start = time.perf_counter()
            lri, sensors = self._load_lri()
            stage_times["load_lri"] = time.perf_counter() - stage_start

            if self._cancelled:
                return self._cancelled_result()

            # Resolve the effective device and fusion method for this input
            device = (
                "cuda"
                if self.config.device == "auto" and _cuda_available()
                else ("cpu" if self.config.device == "auto" else self.config.device)
            )
            effective_fusion = (
                self._resolve_fusion_method(sensors, device)
                if self.config.enable_fusion and len(sensors) > 1
                else "none"
            )
            logger.info(f"Resolved device={device}, effective_fusion={effective_fusion}")

            # DSLR linear multi-view fusion (default for >=2 raw sensors):
            # crisp 13 MP pixels from DSLR fusion + optional 3DGS metric depth for refocusing/bundle.
            if effective_fusion == "dslr":
                return self._run_dslr(sensors=sensors, device=device)

            # Raw-native 3DGS splatting (explicit --fusion-method gaussian_splat):
            if effective_fusion == "gaussian_splat":
                return self._run_gaussian_splat(lri, sensors, device)

            # Stage 2: Depth estimation (only if bokeh is enabled; the 3DGS scene
            # computes its own metric depth during optimization)
            depth_map = None
            if self.config.enable_bokeh and effective_fusion != "gaussian_splat":
                self._update_progress("Estimating depth", 0.15)
                stage_start = time.perf_counter()
                depth_map = self._estimate_depth(sensors)
                stage_times["depth"] = time.perf_counter() - stage_start

            if self._cancelled:
                return self._cancelled_result()

            # Stage 3: Multi-view fusion
            if self.config.enable_fusion and len(sensors) > 1:
                self._update_progress("Fusing views", 0.35)
                stage_start = time.perf_counter()
                fused = self._fuse_views(sensors, depth_map)
                stage_times["fusion"] = time.perf_counter() - stage_start
            else:
                # No fusion - use first sensor's RGB image
                fused = sensors[0].rgb_image if sensors else None

            if self._cancelled:
                return self._cancelled_result()

            # Stage 4: HDR processing
            if self.config.enable_hdr:
                self._update_progress("HDR processing", 0.50)
                stage_start = time.perf_counter()
                hdr_result = self._process_hdr(fused, sensors)
                stage_times["hdr"] = time.perf_counter() - stage_start
            else:
                hdr_result = fused

            if self._cancelled:
                return self._cancelled_result()

            # Stage 5: Bokeh rendering
            if self.config.enable_bokeh:
                self._update_progress("Rendering bokeh", 0.65)
                stage_start = time.perf_counter()
                bokeh_result = self._render_bokeh(hdr_result, depth_map)
                stage_times["bokeh"] = time.perf_counter() - stage_start
            else:
                bokeh_result = hdr_result

            if self._cancelled:
                return self._cancelled_result()

            # Stage 6: Super-resolution
            if self.config.enable_superres:
                self._update_progress("Super-resolution", 0.80)
                stage_start = time.perf_counter()
                enhanced = self._super_resolve(bokeh_result)
                stage_times["superres"] = time.perf_counter() - stage_start
            else:
                enhanced = bokeh_result

            if self._cancelled:
                return self._cancelled_result()

            # Stage 7: Output encoding
            self._update_progress("Encoding output", 0.90)
            stage_start = time.perf_counter()
            # Save from float32 for maximum precision (especially 16-bit)
            output_path, _ = self._save_output(enhanced, lri)
            # Also create 8-bit version for display/result
            output_image = self._encode_output(enhanced)
            stage_times["output"] = time.perf_counter() - stage_start

            # Complete
            self._update_progress("Complete", 1.0)

            result.image = output_image
            result.depth_map = depth_map
            result.output_path = output_path
            result.stage_times = stage_times
            result.total_time_seconds = time.perf_counter() - start_time
            result.success = True

            logger.info(
                f"Pipeline complete in {result.total_time_seconds:.2f}s",
                extra={"stage_times": stage_times},
            )

        except Exception as e:
            logger.error(f"Pipeline failed: {e}")
            result.success = False
            result.error = str(e)
            result.total_time_seconds = time.perf_counter() - start_time

        return result

    def _run_dslr(
        self,
        sensors: list | None = None,
        device: str | None = None,
    ) -> PipelineResult:
        """Run linear raw HDR+ + monochrome + AgX DSLR processing pipeline.

        When refocusing/bokeh (aperture < f/16) or ``export_bundle_dir`` is requested,
        runs raw-native 3DGS to derive the bundle-adjusted metric depth map (and optional
        3D scene checkpoint) and applies bokeh to the crisp 13 MP DSLR linear HDR image
        before AgX develop and Ultra HDR JPEG / Linear DNG encoding.
        """
        import json

        import cv2

        from l16processor.dslr import (
            DSLRDevelopConfig,
            DSLRFusionConfig,
            develop_dslr_look,
            extract_linear_sensors,
            fuse_linear_multiview_dslr,
        )
        from l16processor.output import ColorSpace, ImageEncoder

        result = PipelineResult()
        start_time = time.perf_counter()
        stage_times: dict[str, float] = {}

        if device is None:
            device = (
                "cuda"
                if self.config.device == "auto" and _cuda_available()
                else ("cpu" if self.config.device == "auto" else self.config.device)
            )

        try:
            self._cancelled = False

            focal_map = {
                "wide": FocalGroup.WIDE,
                "telephoto": FocalGroup.TELEPHOTO,
                "ultra_telephoto": FocalGroup.ULTRA_TELEPHOTO,
            }
            fg = focal_map.get(self.config.focal_group, FocalGroup.WIDE)

            self._update_progress("Loading linear raw sensors", 0.05)
            stage_start = time.perf_counter()
            frames, calib_db = extract_linear_sensors(
                self.config.input_path,
                focal_group=fg,
                calib_path=self.config.calib_lri_path,
                camera_ids_filter=self.config.camera_ids_filter,
            )
            self._calib_db = calib_db
            stage_times["load_linear"] = time.perf_counter() - stage_start

            if self._cancelled:
                return self._cancelled_result()

            self._update_progress("DSLR multi-view HDR+ fusion", 0.25)
            stage_start = time.perf_counter()
            fusion_cfg = DSLRFusionConfig(dis_max_flow=max(self.config.fusion_dis_max_flow, 320.0))
            aux_frames = None
            if fg == FocalGroup.WIDE and self.config.camera_ids_filter is None:
                try:
                    tele_frames, _ = extract_linear_sensors(
                        self.config.input_path,
                        focal_group=FocalGroup.TELEPHOTO,
                        calib_path=self.config.calib_lri_path,
                    )
                    color_tele = [f for f in tele_frames if not f.is_monochrome]
                    color_tele.sort(key=lambda f: f.sharpness_score, reverse=True)
                    aux_frames = color_tele[:2] if color_tele else None
                except Exception:
                    aux_frames = None
            linear_hdr, fusion_stats = fuse_linear_multiview_dslr(
                frames, calib_db, config=fusion_cfg, aux_frames=aux_frames
            )
            stage_times["dslr_fusion"] = time.perf_counter() - stage_start
            logger.info("DSLR fusion stats", **fusion_stats.__dict__)

            if self._cancelled:
                return self._cancelled_result()

            # Optional 3DGS geometry pass for refocusing (bokeh) and/or web develop bundle
            bokeh_active = self.config.enable_bokeh and self.config.aperture < 16.0
            need_3d = (
                bokeh_active
                or self.config.export_bundle_dir is not None
                or self.config.splat_export_ply is not None
            )
            depth_mm: NDArray[np.float32] | None = None
            scene: dict | None = None
            if need_3d:
                self._update_progress("3DGS depth & geometry", 0.45)
                stage_start = time.perf_counter()
                if sensors is None:
                    _, sensors = self._load_lri()
                fg_sensors = [s for s in sensors if getattr(s, "focal_group", fg) == fg]
                if len(fg_sensors) < 2:
                    fg_sensors = sensors
                scene = self._run_raw_splat_scene(fg_sensors, device)
                depth_mm = scene.get("depth_mm")
                stage_times["splat_3d_depth"] = time.perf_counter() - stage_start

                if bokeh_active and depth_mm is not None:
                    self._update_progress("Refocusing (3DGS depth bokeh)", 0.62)
                    stage_start = time.perf_counter()
                    h_lin, w_lin = linear_hdr.shape[:2]
                    d_mm = depth_mm
                    if d_mm.shape[:2] != (h_lin, w_lin):
                        d_mm = cv2.resize(d_mm, (w_lin, h_lin), interpolation=cv2.INTER_LINEAR)
                    if self.config.focus_distance is None:
                        y0, x0 = h_lin // 4, w_lin // 4
                        crop = d_mm[y0 : 3 * h_lin // 4, x0 : 3 * w_lin // 4]
                        valid = crop[crop > 100.0]
                        focus_m = float(np.median(valid)) / 1000.0 if valid.size > 0 else 2.0
                    else:
                        focus_m = float(self.config.focus_distance)
                    from l16processor.bokeh import BokehCompositor, BokehConfig, parse_aperture_shape

                    bcfg = BokehConfig(aperture_shape=parse_aperture_shape(self.config.aperture_shape))
                    linear_hdr = BokehCompositor(bcfg).composite(
                        linear_hdr,
                        d_mm / 1000.0,
                        aperture=self.config.aperture,
                        focus_distance=focus_m,
                    )
                    stage_times["bokeh"] = time.perf_counter() - stage_start

            if self._cancelled:
                return self._cancelled_result()

            # Optional linear editable master (.dng / .exr / .tiff)
            master_path = self.config.linear_master_path or self.config.splat_export_exr
            if master_path is not None:
                self._update_progress("Exporting linear master", 0.70)
                stage_start = time.perf_counter()
                ImageEncoder().save(linear_hdr, master_path, source_color_space=ColorSpace.LINEAR)
                result.linear_master_path = master_path
                stage_times["linear_master"] = time.perf_counter() - stage_start

            self._update_progress("Developing DSLR look", 0.78)
            stage_start = time.perf_counter()
            develop_cfg = DSLRDevelopConfig(exposure_ev=self.config.exposure_compensation)
            srgb_f32, srgb_u8 = develop_dslr_look(linear_hdr, config=develop_cfg)
            stage_times["dslr_develop"] = time.perf_counter() - stage_start

            # Optional web develop bundle
            if self.config.export_bundle_dir is not None:
                bdir = Path(self.config.export_bundle_dir)
                bdir.mkdir(parents=True, exist_ok=True)
                enc = ImageEncoder()
                enc.save_linear_dng(linear_hdr, bdir / "linear.dng")
                if depth_mm is not None:
                    np.save(bdir / "depth_mm.npy", depth_mm)
                enc.save_ultrahdr_jpeg(linear_hdr, srgb_f32, bdir / "preview_uhdr.jpg", quality=self.config.output_quality)
                valid_d = depth_mm[depth_mm > 0] if depth_mm is not None else np.array([], dtype=np.float32)
                meta = {
                    "capture": self.config.input_path.name,
                    "focal_group": self.config.focal_group,
                    "depth_min_mm": float(valid_d.min()) if valid_d.size else 0.0,
                    "depth_median_mm": float(np.median(valid_d)) if valid_d.size else 0.0,
                    "depth_max_mm": float(valid_d.max()) if valid_d.size else 0.0,
                    "aperture": self.config.aperture,
                    "focus_distance": self.config.focus_distance,
                    "exposure_ev": self.config.exposure_compensation,
                }
                (bdir / "meta.json").write_text(json.dumps(meta, indent=2))
                if self.config.bundle_include_scene and scene is not None and scene.get("model") is not None and scene.get("rig") is not None:
                    scene["model"].save_checkpoint(bdir / "scene.pt")
                    ref = scene["rig"].reference_view
                    (bdir / "rig.json").write_text(
                        json.dumps(
                            {
                                "K": ref.K.tolist(),
                                "R_w2c": ref.R_w2c.tolist(),
                                "t_w2c": ref.t_w2c.tolist(),
                                "width": ref.width,
                                "height": ref.height,
                                "focal_group": ref.focal_group.name,
                            },
                            indent=2,
                        )
                    )
                result.bundle_dir = bdir

            self._update_progress("Encoding output", 0.90)
            stage_start = time.perf_counter()
            output_path, headroom = self._save_output(srgb_f32, None, linear_hdr=linear_hdr)
            stage_times["output"] = time.perf_counter() - stage_start

            self._update_progress("Complete", 1.0)
            result.image = srgb_u8
            result.linear_hdr = linear_hdr
            result.depth_map = depth_mm / 1000.0 if depth_mm is not None else None
            result.output_path = output_path
            result.gainmap_headroom_stops = headroom
            result.stage_times = stage_times
            result.total_time_seconds = time.perf_counter() - start_time
            result.success = True
            logger.info(
                f"DSLR pipeline complete in {result.total_time_seconds:.2f}s",
                extra={"stage_times": stage_times},
            )
        except Exception as e:
            logger.error(f"DSLR pipeline failed: {e}")
            result.success = False
            result.error = str(e)
            result.total_time_seconds = time.perf_counter() - start_time

        return result

    def _run_gaussian_splat(self, lri, sensors: list, device: str) -> PipelineResult:
        """Run the raw-native 3DGS splatting pipeline (single-image mode).

        Depth estimation is skipped: the optimized scene itself provides metric
        depth. Exports a linear scene-referred master and (optionally) a web
        bundle, then saves the primary output.
        """
        result = PipelineResult()
        start_time = time.perf_counter()
        stage_times: dict[str, float] = {}

        try:
            self._cancelled = False

            # Stage 2: 3DGS scene build + optimization (no depth estimation;
            # the scene render provides metric depth)
            self._update_progress("Building 3DGS scene", 0.15)
            stage_start = time.perf_counter()
            scene = self._run_raw_splat_scene(sensors, device)
            stage_times["fusion"] = time.perf_counter() - stage_start
            linear_hdr = scene["linear_hdr"]
            depth_mm = scene["depth_mm"]
            model = scene["model"]
            rig = scene["rig"]
            is_raw = scene["is_raw"]

            if self._cancelled:
                return self._cancelled_result()

            # Export linear scene-referred master (EXR) if requested
            if self.config.linear_master_path is not None or self.config.splat_export_exr is not None:
                self._update_progress("Exporting linear master", 0.40)
                stage_start = time.perf_counter()
                master_path = self._export_linear_master(linear_hdr)
                stage_times["linear_master"] = time.perf_counter() - stage_start
                if master_path is not None:
                    result.linear_master_path = master_path

            if self._cancelled:
                return self._cancelled_result()

            # Single-pass develop: linear -> sRGB
            self._update_progress("Developing look", 0.55)
            stage_start = time.perf_counter()
            if self.config.enable_hdr and self.config.tonemap_operator == "agx":
                from l16processor.dslr import DSLRDevelopConfig, develop_dslr_look

                developed_srgb, _ = develop_dslr_look(
                    linear_hdr,
                    config=DSLRDevelopConfig(exposure_ev=self.config.exposure_compensation),
                )
            elif self.config.enable_hdr:
                developed_srgb = self._process_hdr(linear_hdr, sensors)
            else:
                developed_srgb = self._linear_to_srgb(linear_hdr)
            stage_times["hdr"] = time.perf_counter() - stage_start

            if self._cancelled:
                return self._cancelled_result()

            # Super-resolution: 2x neural upscale on top of the 2x optical SR
            # already applied inside the scene render
            if self.config.enable_superres and self.config.superres_scale == 4:
                self._update_progress("Super-resolution", 0.70)
                stage_start = time.perf_counter()
                developed_srgb = self._super_resolve(developed_srgb)
                stage_times["superres"] = time.perf_counter() - stage_start

            if self._cancelled:
                return self._cancelled_result()

            # Export web bundle if requested
            bundle_dir: Path | None = None
            if self.config.export_bundle_dir is not None:
                self._update_progress("Exporting web bundle", 0.80)
                stage_start = time.perf_counter()
                bundle_dir = self._export_web_bundle(
                    linear_hdr, developed_srgb, depth_mm, model, rig
                )
                stage_times["bundle"] = time.perf_counter() - stage_start

            if self._cancelled:
                return self._cancelled_result()

            # Stage 7: Output encoding
            self._update_progress("Encoding output", 0.90)
            stage_start = time.perf_counter()
            output_path, headroom_stops = self._save_output(
                developed_srgb, lri, linear_hdr=linear_hdr if is_raw else None
            )
            output_image = self._encode_output(developed_srgb)
            stage_times["output"] = time.perf_counter() - stage_start

            # Complete
            self._update_progress("Complete", 1.0)

            result.image = output_image
            result.depth_map = depth_mm / 1000.0 if depth_mm is not None else None
            result.output_path = output_path
            result.linear_hdr = linear_hdr if is_raw else None
            result.gainmap_headroom_stops = headroom_stops
            result.bundle_dir = bundle_dir
            result.stage_times = stage_times
            result.total_time_seconds = time.perf_counter() - start_time
            result.success = True

            logger.info(
                f"3DGS pipeline complete in {result.total_time_seconds:.2f}s",
                extra={"stage_times": stage_times},
            )

        except Exception as e:
            logger.error(f"3DGS pipeline failed: {e}")
            result.success = False
            result.error = str(e)
            result.total_time_seconds = time.perf_counter() - start_time

        return result

    def _export_linear_master(self, linear_hdr: NDArray[np.float32]) -> Path | None:
        """Export the linear scene-referred master (EXR or DNG).

        Prefers ``linear_master_path``; falls back to ``splat_export_exr``.
        """
        master_path = self.config.linear_master_path or self.config.splat_export_exr
        if master_path is None:
            return None

        from l16processor.output import ColorSpace, ImageEncoder, OutputConfig

        config = OutputConfig(
            default_jpeg_quality=self.config.output_quality,
            default_tiff_bits=self.config.output_bits,
            color_space=ColorSpace.LINEAR,
        )
        encoder = ImageEncoder(config)
        encoder.save(linear_hdr, master_path, source_color_space=ColorSpace.LINEAR)
        logger.info(f"Saved linear master to {master_path}")
        return master_path

    def _linear_to_srgb(self, linear_hdr: NDArray[np.float32]) -> NDArray[np.float32]:
        """Convert a linear image to sRGB (clamped to [0, 1])."""
        import torch

        from l16processor.fusion.cuda_fusion import linear_to_srgb_gamma

        tensor = torch.from_numpy(np.clip(linear_hdr, 0.0, 1.0)).unsqueeze(0).permute(0, 3, 1, 2)
        srgb = linear_to_srgb_gamma(tensor).permute(0, 2, 3, 1).numpy()
        return srgb[0]

    def _export_web_bundle(
        self,
        linear_hdr: NDArray[np.float32],
        developed_srgb: NDArray[np.float32],
        depth_mm: NDArray[np.float32] | None,
        model,
        rig,
    ) -> Path:
        """Export the web bundle: linear master, depth, preview UHR JPEG and metadata.

        Optionally includes the 3DGS scene checkpoint and rig JSON when
        ``bundle_include_scene`` is set.
        """
        import json

        from l16processor.output import ColorSpace, ImageEncoder, OutputConfig

        bundle_dir = self.config.export_bundle_dir
        bundle_dir.mkdir(parents=True, exist_ok=True)

        config = OutputConfig(
            default_jpeg_quality=self.config.output_quality,
            default_tiff_bits=self.config.output_bits,
            color_space=ColorSpace.SRGB,
        )
        encoder = ImageEncoder(config)

        # linear.dng: linear scene-referred master
        encoder.save_linear_dng(linear_hdr, bundle_dir / "linear.dng")

        # depth_mm.npy: metric depth in millimeters
        if depth_mm is not None:
            np.save(bundle_dir / "depth_mm.npy", depth_mm.astype(np.float32))

        # preview_uhdr.jpg: Ultra HDR preview (SDR base + gain map)
        encoder.save_ultrahdr_jpeg(
            linear_hdr,
            developed_srgb,
            bundle_dir / "preview_uhdr.jpg",
            quality=self.config.output_quality,
        )

        # meta.json: capture metadata
        meta = self._build_bundle_meta(depth_mm)
        with open(bundle_dir / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        # Optional scene export
        if self.config.bundle_include_scene:
            model.save_checkpoint(bundle_dir / "scene.pt")
            rig_ref = rig.reference_view
            rig_json = {
                "K": rig_ref.K.tolist(),
                "R_w2c": rig_ref.R_w2c.tolist(),
                "t_w2c": rig_ref.t_w2c.tolist(),
                "width": rig_ref.width,
                "height": rig_ref.height,
                "focal_group": self.config.focal_group,
            }
            with open(bundle_dir / "rig.json", "w", encoding="utf-8") as f:
                json.dump(rig_json, f, indent=2)

        logger.info(f"Exported web bundle to {bundle_dir}")
        return bundle_dir

    def _build_bundle_meta(self, depth_mm: NDArray[np.float32] | None) -> dict:
        """Build the metadata dict for the web bundle's meta.json."""
        # Capture timestamp from LRI LightHeader (if available)
        capture = None
        try:
            from l16processor.lri.proto import parse_lri_metadata

            with open(self.config.input_path, "rb") as f:
                lri_data = f.read()
            header = parse_lri_metadata(lri_data)
            if header is not None and header.timestamp is not None:
                dt = header.timestamp.to_datetime()
                if dt is not None:
                    capture = dt.isoformat()
        except Exception as exc:
            logger.debug(f"Could not parse LRI capture metadata: {exc}")

        depth_min_mm = float(np.min(depth_mm)) if depth_mm is not None else None
        depth_med_mm = float(np.median(depth_mm)) if depth_mm is not None else None
        depth_max_mm = float(np.max(depth_mm)) if depth_mm is not None else None

        return {
            "capture": capture,
            "focal_group": self.config.focal_group,
            "depth_min_mm": depth_min_mm,
            "depth_med_mm": depth_med_mm,
            "depth_max_mm": depth_max_mm,
            "aperture": self.config.aperture,
            "focus_distance": self.config.focus_distance,
            "exposure_ev": self.config.exposure_compensation,
        }

    def _run_by_focal_group(self) -> PipelineResult:
        """Run pipeline with separate output per focal group.

        Groups sensors by focal length and fuses each group separately.
        Outputs: {name}_28mm.jpg, {name}_70mm.jpg, {name}_150mm.jpg

        Returns:
            PipelineResult with output_paths dict
        """
        result = PipelineResult()
        start_time = time.perf_counter()
        stage_times: dict[str, float] = {}

        try:
            self._cancelled = False

            # Stage 1: Load LRI
            self._update_progress("Loading LRI", 0.0)
            stage_start = time.perf_counter()
            lri, sensors = self._load_lri()
            stage_times["load_lri"] = time.perf_counter() - stage_start

            if self._cancelled:
                return self._cancelled_result()

            # Group sensors by focal group
            focal_groups: dict[FocalGroup, list] = {
                FocalGroup.WIDE: [],
                FocalGroup.TELEPHOTO: [],
                FocalGroup.ULTRA_TELEPHOTO: [],
            }

            for sensor in sensors:
                if sensor.rgb_image is not None:
                    focal_groups[sensor.focal_group].append(sensor)

            # Map focal groups to output names
            group_names = {
                FocalGroup.WIDE: "28mm",
                FocalGroup.TELEPHOTO: "70mm",
                FocalGroup.ULTRA_TELEPHOTO: "150mm",
            }

            output_paths: dict[str, Path] = {}
            total_groups = sum(1 for g in focal_groups.values() if g)
            processed = 0

            # Process each focal group
            for focal_group, group_sensors in focal_groups.items():
                if not group_sensors:
                    logger.info(f"No sensors for {group_names[focal_group]}")
                    continue

                group_name = group_names[focal_group]
                progress_base = 0.1 + (processed / max(total_groups, 1)) * 0.8

                self._update_progress(f"Fusing {group_name}", progress_base)
                stage_start = time.perf_counter()

                logger.info(
                    f"Processing focal group {group_name}",
                    sensor_count=len(group_sensors),
                )

                # Fuse sensors in this group
                if len(group_sensors) > 1:
                    fused = self._fuse_sensor_group(group_sensors)
                else:
                    fused = group_sensors[0].rgb_image

                stage_times[f"fusion_{group_name}"] = time.perf_counter() - stage_start

                if self._cancelled:
                    return self._cancelled_result()

                # Apply DPED enhancement if enabled
                if self.config.enable_dped:
                    stage_start = time.perf_counter()
                    self._update_progress(f"Enhancing {group_name} with DPED", progress_base + 0.05)
                    fused = self._apply_dped_enhancement(fused)
                    stage_times[f"dped_{group_name}"] = time.perf_counter() - stage_start

                # Save output for this group
                if self.config.output_path is not None:
                    stem = self.config.output_path.stem
                    suffix = self.config.output_path.suffix
                    output_path = self.config.output_path.parent / f"{stem}_{group_name}{suffix}"

                    self._save_output_to_path(fused, output_path)
                    output_paths[group_name] = output_path
                    logger.info(f"Saved {group_name} to {output_path}")

                processed += 1

            # Complete
            self._update_progress("Complete", 1.0)

            result.output_paths = output_paths
            result.stage_times = stage_times
            result.total_time_seconds = time.perf_counter() - start_time
            result.success = True

            logger.info(
                f"Focal group pipeline complete in {result.total_time_seconds:.2f}s",
                groups_processed=len(output_paths),
            )

        except Exception as e:
            logger.error(f"Focal group pipeline failed: {e}")
            result.success = False
            result.error = str(e)
            result.total_time_seconds = time.perf_counter() - start_time

        return result

    @staticmethod
    def _has_extrinsics(geo) -> bool:
        """Check if a GeometricCalibrationEntry has populated extrinsics."""
        if geo is None:
            return False
        # Check rotation matrix is not empty/identity-only
        if geo.rotation is None or not geo.rotation.data:
            return False
        R = geo.rotation.to_numpy()
        # Check it's not the identity (which means "not calibrated")
        if np.allclose(R, np.eye(3), atol=1e-6):
            return False
        # Check translation is non-zero
        t = np.array(geo.translation)
        return not np.allclose(t, 0.0, atol=1e-6)

    def _fuse_sensor_group(self, sensors: list) -> np.ndarray:
        """Fuse a group of sensors with the same focal length.

        Uses factory calibration for per-sensor undistortion and focal length
        normalization, then either calibration-based homography (for sensors
        with known extrinsics) or feature-based alignment.

        Pipeline:
        1. Look up per-sensor calibration geometry
        2. Per-sensor lens undistortion (native L16 polynomial)
        3. For sensors with extrinsics: compute H = K_ref * R_i * K_i^{-1}
        4. For sensors without extrinsics: orientation trial + feature matching
        5. Union canvas fusion: Laplacian pyramid blending on GPU

        Args:
            sensors: List of ExtractedSensor with rgb_image populated

        Returns:
            Fused RGB image as float32 in [0, 1] (sRGB gamma)
        """
        from l16processor.fusion.cuda_fusion import (
            FusionConfig,
            compute_homography_alignment,
            fuse_images_union_cuda,
            refine_homography_with_features,
        )
        from l16processor.fusion.lens_correction import (
            L16LensProfiles,
            undistort_batch,
            undistort_image,
        )

        valid_sensors = [s for s in sensors if s.rgb_image is not None]
        if not valid_sensors:
            raise ValueError("No images to fuse")

        # Optional camera filter (experiment axis: drop high-baseline cameras)
        if self.config.camera_ids_filter is not None:
            allowed = set(self.config.camera_ids_filter)
            valid_sensors = [s for s in valid_sensors if s.camera_id in allowed]
            if not valid_sensors:
                raise ValueError(f"No sensors remain after camera_ids_filter={allowed}")
            logger.info(f"Camera filter applied: using cam IDs {[s.camera_id for s in valid_sensors]}")

        if len(valid_sensors) == 1:
            return valid_sensors[0].rgb_image.copy()

        if self.config.fusion_method == "gaussian_splat":
            return self._fuse_with_gaussian_splatting(valid_sensors)

        # Reorder so preferred reference camera is first
        PREFERRED_REFERENCE = {
            FocalGroup.WIDE: 2,              # A3
            FocalGroup.TELEPHOTO: 8,         # B4 (central)
            FocalGroup.ULTRA_TELEPHOTO: 12,  # C3
        }
        focal_group = valid_sensors[0].focal_group
        preferred_cam = PREFERRED_REFERENCE.get(focal_group)
        if preferred_cam is not None:
            for i, s in enumerate(valid_sensors):
                if s.camera_id == preferred_cam:
                    if i != 0:
                        valid_sensors[0], valid_sensors[i] = valid_sensors[i], valid_sensors[0]
                        logger.info(f"Reference sensor: cam{preferred_cam} (preferred for {focal_group.name})")
                    break

        device = "cuda" if _cuda_available() else "cpu"

        # --- Step 1: Per-sensor calibration lookup ---
        calib_db = self._calib_db
        sensor_geos = []  # GeometricCalibrationEntry | None per sensor

        if calib_db is not None:
            for s in valid_sensors:
                cal_data = calib_db.get_sensor(s.camera_id)
                if cal_data:
                    geo = cal_data.get_geometry_for_capture(s.lens_position)
                    sensor_geos.append(geo)
                else:
                    sensor_geos.append(None)
        else:
            sensor_geos = [None] * len(valid_sensors)

        has_calibration = any(g is not None for g in sensor_geos)

        # --- Step 2: Per-sensor undistortion (native L16 polynomial) ---
        images = []
        if has_calibration:
            # Compute target fx for focal length normalization
            valid_fx = [g.fx for g in sensor_geos if g is not None and g.fx > 0]
            target_fx = float(np.median(valid_fx)) if valid_fx else None

            logger.info(
                f"Using factory calibration for {len(valid_sensors)} sensors"
                + (f" (target_fx={target_fx:.1f})" if target_fx else "")
            )

            for s, geo in zip(valid_sensors, sensor_geos):
                img = s.rgb_image
                if geo is not None and geo.distortion is not None:
                    img = undistort_image(
                        img, geo.distortion,
                        target_fx=target_fx, source_fx=geo.fx,
                    )
                    coeffs = getattr(geo.distortion, "coeffs", None)
                    c0_str = (
                        f" c0={coeffs[0]:.4f}"
                        if coeffs and isinstance(coeffs[0], float)
                        else ""
                    )
                    logger.debug(f"Undistorted sensor {s.camera_id}{c0_str}")
                images.append(img)
        else:
            # Fallback: use hardcoded lens profiles
            focal_group = valid_sensors[0].focal_group
            lens_profile = L16LensProfiles.get_profile(focal_group)
            logger.info(
                f"No calibration available, using hardcoded profile"
                f" (k1={lens_profile.k1:.3f})"
            )
            images = undistort_batch(
                [s.rgb_image for s in valid_sensors], lens_profile
            )

        # --- Step 3: Collect principal points, brightness, and gains ---
        principal_points: list[tuple[float, float]] | None = None
        camera_brightness: list[float] = []
        camera_gains: list[float] = []

        for i, (s, geo) in enumerate(zip(valid_sensors, sensor_geos)):
            if has_calibration:
                if i == 0:
                    principal_points = []
                cal_data = calib_db.get_sensor(s.camera_id) if calib_db else None
                if principal_points is not None:
                    if geo is not None:
                        principal_points.append((geo.cx, geo.cy))
                    else:
                        principal_points.append((2080.0, 1560.0))
                # Relative brightness for exposure equalization
                rb = 1.0
                if cal_data and cal_data.vignetting:
                    rb = cal_data.vignetting.relative_brightness
                camera_brightness.append(rb)
            else:
                camera_brightness.append(1.0)
            # Total sensor gain for noise model
            camera_gains.append(float(s.analog_gain) * float(s.digital_gain))

        # Use LoFTR for telephoto (narrow FOV, fewer SIFT features at 0.25x)
        focal_group = valid_sensors[0].focal_group
        detector = "loftr" if focal_group != FocalGroup.WIDE else "sift"

        # Compute per-camera baselines from reference (cam2) for depth masking.
        # Translation vectors are in calibration frame (origin = cam0); baseline = |T_i - T_ref|.
        ref_geo_for_baseline = sensor_geos[0]
        t_ref = np.array(ref_geo_for_baseline.translation) if ref_geo_for_baseline else np.zeros(3)
        camera_baselines_mm: list[float] = []
        for geo in sensor_geos[1:]:
            if geo is not None:
                t_i = np.array(geo.translation)
                baseline = float(np.linalg.norm(t_i - t_ref))
            else:
                baseline = 0.0
            camera_baselines_mm.append(baseline)

        ref_focal_px = float(ref_geo_for_baseline.fx) if ref_geo_for_baseline and ref_geo_for_baseline.fx > 0 else 3376.0

        fusion_config = FusionConfig(
            alignment_method="homography",
            feature_detector=detector,
            max_features=10000,
            match_ratio=0.75,
            ransac_threshold=5.0,
            use_laplacian_pyramid=True,
            pyramid_levels=6,
            use_sharpness_weights=True,
            fusion_scale=self.config.fusion_scale,
            device=device,
            num_workers=4,
            sensor_principal_points=principal_points,
            alpha=self.config.fusion_alpha,
            brightness_norm=self.config.brightness_norm,
            noise_model=self.config.noise_model,
            camera_gains=camera_gains,
            camera_brightness=camera_brightness,
            consistency_sigma=self.config.fusion_consistency_sigma,
            edge_mask_radius=self.config.fusion_edge_mask_radius,
            edge_mask_threshold=self.config.fusion_edge_mask_threshold,
            flow_refinement=self.config.fusion_flow_refinement,
            dis_max_flow=self.config.fusion_dis_max_flow,
            depth_mask_max_parallax=self.config.fusion_depth_mask_max_parallax,
            camera_baselines_mm=camera_baselines_mm if any(b > 0 for b in camera_baselines_mm) else None,
            focal_px=ref_focal_px,
        )

        # --- Step 4: Determine placement per sensor ---
        # For sensors with full extrinsics (R, t): compute homography directly
        # from H = K_ref * R_i * K_i^{-1} (rotation-only, exact for distant scenes).
        # For sensors without extrinsics: fall back to orientation trial + feature matching.
        reference = images[0]
        ref_geo = sensor_geos[0]

        # Check which sensors have non-identity rotation or valid periscope mirror model
        from l16processor.fusion.mirror import get_camera_extrinsics, has_valid_mirror_model

        has_ext = [
            self._has_extrinsics(g) or has_valid_mirror_model(g)
            for g in sensor_geos
        ]
        # Valid calibration = has usable intrinsics (fx > 0); R may be identity for calib origin
        has_calib = [g is not None and g.fx > 0 for g in sensor_geos]

        # Optionally refine rig extrinsics jointly via multi-view bundle adjustment
        refined_rig = None
        if self.config.enable_bundle_adjustment and has_calibration:
            from l16processor.geometry.bundle_adjust import bundle_adjust_rig
            from l16processor.geometry.rig import build_camera_rig

            raw_rig = build_camera_rig(
                valid_sensors,
                calib_db=calib_db,
                undistort=True,
                normalize_focal=True,
                use_cuda=False,
            )
            refined_rig, ba_res = bundle_adjust_rig(raw_rig)
            logger.info(
                f"Rig bundle adjustment: converged={ba_res.converged}, "
                f"RMSE {ba_res.initial_reproj_rmse_px:.2f} -> {ba_res.final_reproj_rmse_px:.2f}px"
            )
            # Keep undistorted images aligned with rig
            images = [v.image for v in refined_rig.views]
            reference = images[0]

        # Use calibration path if the reference sensor has known extrinsics to define the frame
        use_calib_homography = has_ext[0] if has_ext else False

        oriented_images = [reference]
        calib_homographies = [np.eye(3, dtype=np.float32)]  # Reference = identity
        epipolar_geometries: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

        if use_calib_homography:
            if refined_rig is not None:
                K_ref = refined_rig.reference_view.K.astype(np.float64)
                R_ref = refined_rig.reference_view.R_c2w.astype(np.float64)
                t_ref_w = refined_rig.reference_view.t_c2w.astype(np.float64)
            else:
                K_ref = ref_geo.intrinsic_matrix.astype(np.float64)
                R_ref, t_ref_w = get_camera_extrinsics(
                    ref_geo, int(getattr(valid_sensors[0], "mirror_position", 0))
                )
            R_ref_inv = np.linalg.inv(R_ref)
            logger.info("Computing calibration-based homographies for sensors with calibration data")

        for i in range(1, len(images)):
            geo_i = sensor_geos[i]
            cam_id = valid_sensors[i].camera_id

            if use_calib_homography and has_calib[i]:
                if refined_rig is not None:
                    H_calib = refined_rig.homography_at_infinity(i, 0).astype(np.float32)
                    K_i = refined_rig.views[i].K.astype(np.float64)
                    R_rel_c, t_rel_c = refined_rig.relative_pose(0, i)
                else:
                    # Calibration-based homography: H_i = K_ref * R_ref^{-1} * R_i * K_i^{-1}
                    # R_i = identity for the calibration-frame origin camera (e.g. cam0).
                    K_i = geo_i.intrinsic_matrix.astype(np.float64)
                    if has_ext[i]:
                        R_i, t_i_w = get_camera_extrinsics(
                            geo_i, int(getattr(valid_sensors[i], "mirror_position", 0))
                        )
                    else:
                        R_i = np.eye(3, dtype=np.float64)
                        t_i_w = np.zeros(3, dtype=np.float64)
                    K_i_inv = np.linalg.inv(K_i)

                    H_calib = K_ref @ R_ref_inv @ R_i @ K_i_inv
                    H_calib = (H_calib / H_calib[2, 2]).astype(np.float32)
                    R_rel_c = R_i.T @ R_ref
                    t_rel_c = R_i.T @ (t_ref_w - t_i_w)

                # In H-warped canvas coordinates, residual rotation is identity and
                # effective baseline translation in reference frame is -(t_sec_c2w - t_ref_c2w)
                t_eff_ref = -(R_rel_c.T @ (-t_rel_c)) if refined_rig is None else (
                    refined_rig.reference_view.t_c2w - refined_rig.views[i].t_c2w
                )
                epipolar_geometries.append((K_ref, K_ref, np.eye(3, dtype=np.float64), -t_eff_ref))

                # Refine calibration H with feature matching
                H_i, refine_inliers = refine_homography_with_features(
                    images[i], reference, H_calib, fusion_config
                )

                oriented_images.append(images[i])
                calib_homographies.append(H_i)
                origin_note = " (calib-origin, R=I)" if not has_ext[i] else ""
                logger.info(
                    f"Sensor {cam_id}: calibration H refined with {refine_inliers} feature inliers{origin_note}"
                )
            else:
                # Try normal and 180° — some L16 sensors are physically mounted rotated
                src_normal = images[i]
                src_180 = np.rot90(images[i], 2)

                H_n, _, inliers_n = compute_homography_alignment(
                    src_normal, reference, fusion_config, target_idx=i
                )
                H_180, _, inliers_180 = compute_homography_alignment(
                    src_180, reference, fusion_config, target_idx=i
                )

                # Pick 180° only if it clearly dominates (2x or normal failed)
                use_180 = (inliers_180 > inliers_n * 2) or (inliers_n < 20 and inliers_180 > 20)
                if use_180:
                    best_src, best_H, best_inliers = src_180, H_180, inliers_180
                    orient_desc = "180°"
                else:
                    best_src, best_H, best_inliers = src_normal, H_n, inliers_n
                    orient_desc = "normal"

                if best_H is not None and best_inliers > 20:
                    oriented_images.append(best_src)
                    calib_homographies.append(best_H.astype(np.float32))
                    logger.info(
                        f"Sensor {cam_id}: feature-matched ({best_inliers} inliers, {orient_desc})"
                    )
                else:
                    logger.warning(
                        f"Failed to align sensor {cam_id}"
                        f" (0°={inliers_n}, 180°={inliers_180} inliers), skipping"
                    )

        if len(oriented_images) < 2:
            logger.warning("Only 1 image oriented, returning single sensor result")
            return oriented_images[0].copy()

        # --- Step 5: Union canvas fusion ---
        # If we have calibration-based homographies for all sensors, pass them
        # directly to skip redundant feature matching in the fusion step.
        all_have_calib_H = all(h is not None for h in calib_homographies)

        # Track which oriented images are monochrome
        mono_flags = [valid_sensors[0].is_monochrome]  # reference
        for i in range(1, len(images)):
            if i < len(valid_sensors):
                mono_flags.append(valid_sensors[i].is_monochrome)
        # Trim to match oriented_images length (some may have been skipped)
        mono_flags = mono_flags[:len(oriented_images)]

        if all_have_calib_H:
            # All homographies known — use them directly for union fusion
            fusion_config.epipolar_flow_filter = self.config.epipolar_flow_filter
            fusion_config.epipolar_max_err_px = self.config.epipolar_max_err_px
            if len(epipolar_geometries) == len(oriented_images) - 1:
                fusion_config.epipolar_geometries = epipolar_geometries
            logger.info(
                f"Union-fusing {len(oriented_images)} sensors with calibration homographies"
            )
            fused = self._fuse_with_known_homographies(
                oriented_images, calib_homographies, fusion_config, mono_flags
            )
        else:
            # Mixed: some have calib H, some need feature matching
            # Fall back to full feature-matching fusion
            logger.info(f"Union-fusing {len(oriented_images)} oriented sensors (feature matching)")
            fused = fuse_images_union_cuda(oriented_images, config=fusion_config)

        return fused

    @staticmethod
    def _fuse_with_known_homographies(
        images: list[np.ndarray],
        homographies: list[np.ndarray],
        config,
        mono_flags: list[bool] | None = None,
    ) -> np.ndarray:
        """Fuse images using pre-computed homographies (skip feature matching).

        When mono_flags is provided, monochrome sensors contribute only
        lightness (L channel in Oklab) while color sensors contribute L, a, b.

        Args:
            images: List of undistorted images
            homographies: List of 3x3 homography matrices (first is identity)
            config: FusionConfig
            mono_flags: Per-image boolean indicating monochrome sensors

        Returns:
            Fused image on union canvas
        """
        from l16processor.fusion.cuda_fusion import (
            _to_numpy,
            _to_tensor,
            build_laplacian_pyramid_cuda,
            collapse_laplacian_pyramid_cuda,
            compute_fusion_weights_cuda,
            compute_global_canvas,
            fuse_laplacian_pyramids_cuda,
            linear_srgb_to_oklab_cuda,
            linear_to_srgb_gamma,
            oklab_to_linear_srgb_cuda,
            srgb_gamma_to_linear,
            warp_perspective_cuda,
        )

        import torch

        device = config.device if torch.cuda.is_available() else "cpu"
        has_mono = mono_flags is not None and any(mono_flags)

        # Compute global canvas size (with optional scale for super-resolution)
        scale = config.fusion_scale if hasattr(config, 'fusion_scale') else 1.0
        (canvas_w, canvas_h), adjusted_Hs = compute_global_canvas(images, homographies, scale=scale)

        # Transfer images to GPU and warp
        logger.info(f"Warping {len(images)} images to {canvas_w}x{canvas_h} canvas")
        warped_tensors = []
        for img, H in zip(images, adjusted_Hs):
            img_tensor = _to_tensor(img, device)
            H_tensor = torch.from_numpy(H).to(device).unsqueeze(0)
            warped = warp_perspective_cuda(
                img_tensor, H_tensor, (canvas_h, canvas_w),
                flags='bilinear', border_mode='zeros'
            )
            warped_tensors.append(warped)

        # Dense flow refinement: correct residual per-pixel parallax after homography.
        # Applied to secondary cameras only (warped_tensors[0] is reference cam2).
        flow_refinement = getattr(config, "flow_refinement", "none")
        dis_max_flow = getattr(config, "dis_max_flow", 300.0)
        depth_mask_max_parallax = getattr(config, "depth_mask_max_parallax", None)
        camera_baselines_mm = getattr(config, "camera_baselines_mm", None)
        dis_raw_flows: list | None = None  # saved for depth-mask scale calibration

        if flow_refinement != "none" and len(warped_tensors) > 1:
            from l16processor.fusion.cuda_fusion import compute_dis_refinement_cuda

            ref_canvas = warped_tensors[0]
            epi_filter_on = bool(getattr(config, "epipolar_flow_filter", False))
            epi_geoms = getattr(config, "epipolar_geometries", None)
            epi_max_err = float(getattr(config, "epipolar_max_err_px", 2.5))
            H_ref_canvas = adjusted_Hs[0].astype(np.float64)

            if flow_refinement in ("dis", "ufm+dis"):
                logger.info(f"Applying DIS flow refinement to {len(warped_tensors)-1} secondary cameras")
                save_flow = depth_mask_max_parallax is not None and camera_baselines_mm is not None
                if save_flow:
                    dis_raw_flows = []
                for i in range(1, len(warped_tensors)):
                    epi_arg = None
                    if epi_filter_on and epi_geoms is not None and (i - 1) < len(epi_geoms):
                        K_ref_0, K_sec_0, R_rel_0, t_rel_0 = epi_geoms[i - 1]
                        K_ref_canv = H_ref_canvas @ K_ref_0
                        K_sec_canv = H_ref_canvas @ K_sec_0
                        epi_arg = (K_ref_canv, K_sec_canv, R_rel_0, t_rel_0)

                    if save_flow:
                        warped_tensors[i], raw_flow = compute_dis_refinement_cuda(
                            warped_tensors[i], ref_canvas, max_flow=dis_max_flow,
                            return_raw_flow=True,
                            epipolar_geometry=epi_arg,
                            epipolar_max_err_px=epi_max_err,
                        )
                        dis_raw_flows.append(raw_flow)
                    else:
                        warped_tensors[i] = compute_dis_refinement_cuda(
                            warped_tensors[i], ref_canvas, max_flow=dis_max_flow,
                            epipolar_geometry=epi_arg,
                            epipolar_max_err_px=epi_max_err,
                        )
            if flow_refinement in ("ufm", "ufm+dis"):
                from l16processor.fusion.cuda_fusion import align_with_calibration_and_ufm
                logger.info(f"Applying UFM flow refinement to {len(warped_tensors)-1} secondary cameras")
                identity_H = np.eye(3, dtype=np.float32)
                for i in range(1, len(warped_tensors)):
                    # Already warped to canvas; pass identity H so UFM refines residual
                    warped_tensors[i], _ = align_with_calibration_and_ufm(
                        warped_tensors[i], ref_canvas, identity_H,
                        canvas_size=(canvas_h, canvas_w), device=device, use_ufm=True,
                    )

        # Optional brightness normalization: divide each warped image by its
        # relative_brightness so all cameras appear at equal exposure before fusion.
        # Applied in sRGB gamma space (approximate but avoids linearize-regamma round-trip).
        brightness = getattr(config, "camera_brightness", None)
        if getattr(config, "brightness_norm", False) and brightness:
            for i, rb in enumerate(brightness[: len(warped_tensors)]):
                if rb > 0 and rb != 1.0:
                    warped_tensors[i] = warped_tensors[i] / rb
                    warped_tensors[i] = torch.clamp(warped_tensors[i], 0.0, 1.0)

        # Hybrid sharpness × noise-model weights
        alpha = getattr(config, "alpha", 1.0)
        noise_model = getattr(config, "noise_model", "flat")
        camera_gains = getattr(config, "camera_gains", None)
        # Trim gains to the number of images actually warped (some sensors may be skipped)
        if camera_gains is not None:
            camera_gains = camera_gains[: len(warped_tensors)]
        consistency_sigma = getattr(config, "consistency_sigma", None)
        edge_mask_radius = getattr(config, "edge_mask_radius", 0)
        edge_mask_threshold = getattr(config, "edge_mask_threshold", 0.05)
        logger.info(
            f"Computing fusion weights (alpha={alpha}, noise={noise_model}, "
            f"brightness_norm={getattr(config, 'brightness_norm', False)}, "
            f"consistency_sigma={consistency_sigma}, edge_mask_radius={edge_mask_radius})"
        )
        weights = compute_fusion_weights_cuda(
            warped_tensors,
            alpha=alpha,
            noise_model=noise_model,
            camera_gains=camera_gains,
            consistency_sigma=consistency_sigma,
            edge_mask_radius=edge_mask_radius,
            edge_mask_threshold=edge_mask_threshold,
        )

        # Depth-adaptive parallax masking: suppress secondary cameras at pixels
        # where DIS-calibrated predicted parallax exceeds max_parallax threshold.
        if (
            depth_mask_max_parallax is not None
            and camera_baselines_mm is not None
            and dis_raw_flows is not None
            and len(dis_raw_flows) == len(warped_tensors) - 1
        ):
            from l16processor.fusion.cuda_fusion import compute_depth_parallax_masks

            logger.info(f"Running DA depth for parallax mask (max_parallax={depth_mask_max_parallax}px)")
            try:
                from pathlib import Path as _Path

                import torch as _torch
                from depth_anything_v2.dpt import DepthAnythingV2 as _DAV2

                ref_np = _to_numpy(warped_tensors[0])  # float32 [0,1]
                ref_u8 = (np.clip(ref_np, 0, 1) * 255).astype(np.uint8)
                ref_bgr = ref_u8[:, :, ::-1].copy()

                _ckpt = _Path.home() / ".cache" / "l16processor" / "models" / "depth_anything_v2_vitb.pth"
                _da_model = _DAV2(encoder="vitb", features=128, out_channels=[96, 192, 384, 768])
                _da_model.load_state_dict(_torch.load(str(_ckpt), map_location="cpu", weights_only=True))
                _da_model = _da_model.to(device).eval()
                with _torch.no_grad():
                    depth_disp = _da_model.infer_image(ref_bgr, input_size=518)
                del _da_model
                _torch.cuda.empty_cache()

                depth_disp = np.asarray(depth_disp, dtype=np.float32)
                d_min, d_max = depth_disp.min(), depth_disp.max()
                if d_max > d_min:
                    depth_disp = (depth_disp - d_min) / (d_max - d_min)
                if depth_disp.shape != (canvas_h, canvas_w):
                    import cv2 as _cv2
                    depth_disp = _cv2.resize(depth_disp, (canvas_w, canvas_h), _cv2.INTER_LINEAR)

                # Focal length from config intrinsics or default
                focal_px = float(getattr(config, "focal_px", 3376.0))
                baselines_trimmed = camera_baselines_mm[: len(dis_raw_flows)]

                depth_masks = compute_depth_parallax_masks(
                    depth_disp, dis_raw_flows, focal_px, baselines_trimmed,
                    depth_mask_max_parallax, device=device,
                )
                # Apply masks: reference weight unchanged; secondary weights clamped by mask
                for i, mask in enumerate(depth_masks, start=1):
                    if i < len(weights):
                        weights[i] = weights[i] * mask
                # Re-normalise so weights still sum to 1 per pixel
                total_w = sum(weights)
                total_w = torch.clamp(total_w, min=1e-8)
                weights = [w / total_w for w in weights]
                logger.info(f"  depth mask applied: {len(depth_masks)} secondary cameras masked")
            except Exception as e:
                logger.warning(f"Depth parallax mask failed, skipping: {e}")

        if has_mono:
            # Oklab-based fusion: mono sensors contribute L only
            logger.info("Using Oklab fusion (mono sensors contribute lightness only)")

            # Convert warped images to Oklab
            oklab_tensors = []
            for i, wt in enumerate(warped_tensors):
                linear = srgb_gamma_to_linear(wt)
                lab = linear_srgb_to_oklab_cuda(linear)
                if mono_flags[i]:
                    # Zero out chroma (a, b) so mono contributes L only
                    lab[:, 1:3, :, :] = 0.0
                oklab_tensors.append(lab)

            # Build chroma weights: mono sensors get 0 weight for a,b channels
            chroma_weights = []
            for i, w in enumerate(weights):
                if mono_flags[i]:
                    # L weight normal, a/b weight zero
                    cw = torch.cat([w, torch.zeros_like(w), torch.zeros_like(w)], dim=1)
                else:
                    cw = w.expand(-1, 3, -1, -1)
                chroma_weights.append(cw)

            if config.use_laplacian_pyramid:
                logger.info(f"Building Oklab Laplacian pyramids ({config.pyramid_levels} levels)")

                # Fuse L channel with all weights
                L_tensors = [t[:, 0:1] for t in oklab_tensors]
                L_pyramids = [build_laplacian_pyramid_cuda(t, config.pyramid_levels) for t in L_tensors]
                fused_L_pyr = fuse_laplacian_pyramids_cuda(L_pyramids, weights)
                fused_L = collapse_laplacian_pyramid_cuda(fused_L_pyr)

                # Fuse a,b channels with color-only weights
                color_weights = []
                color_sum = None
                for i, w in enumerate(weights):
                    cw = torch.zeros_like(w) if mono_flags[i] else w
                    color_weights.append(cw)
                    color_sum = cw if color_sum is None else color_sum + cw
                # Renormalize color weights to sum to 1 where color sensors overlap
                color_sum = torch.clamp(color_sum, min=1e-6)
                color_weights = [cw / color_sum for cw in color_weights]

                ab_tensors = [t[:, 1:3] for t in oklab_tensors]
                ab_pyramids = [build_laplacian_pyramid_cuda(t, config.pyramid_levels) for t in ab_tensors]
                fused_ab_pyr = fuse_laplacian_pyramids_cuda(ab_pyramids, color_weights)
                fused_ab = collapse_laplacian_pyramid_cuda(fused_ab_pyr)

                fused_oklab = torch.cat([fused_L, fused_ab], dim=1)
            else:
                fused_oklab = sum(t * w.expand(-1, 3, -1, -1) for t, w in zip(oklab_tensors, chroma_weights))

            # Convert back to sRGB
            fused_linear = oklab_to_linear_srgb_cuda(fused_oklab)
            fused = linear_to_srgb_gamma(fused_linear)
            fused = torch.clamp(fused, 0.0, 1.0)

            del oklab_tensors, chroma_weights
            if config.use_laplacian_pyramid:
                del L_pyramids, fused_L_pyr, ab_pyramids, fused_ab_pyr
        else:
            # Standard RGB fusion (no mono sensors)
            if config.use_laplacian_pyramid:
                logger.info(f"Building Laplacian pyramids ({config.pyramid_levels} levels)")
                pyramids = [build_laplacian_pyramid_cuda(t, config.pyramid_levels) for t in warped_tensors]
                logger.info("Fusing pyramids")
                fused_pyramid = fuse_laplacian_pyramids_cuda(pyramids, weights)
                fused = collapse_laplacian_pyramid_cuda(fused_pyramid)
            else:
                fused = sum(t * w for t, w in zip(warped_tensors, weights))

            fused = torch.clamp(fused, 0.0, 1.0)

        result = _to_numpy(fused)

        # Clear VRAM
        del warped_tensors, weights, fused
        torch.cuda.empty_cache()

        logger.info(f"Calibration-based fusion complete: {canvas_w}x{canvas_h}")
        return result

    def _resolve_fusion_method(self, sensors: list, device: str) -> str:
        """Resolve the effective fusion method for a set of sensors.

        'auto' is resolved as:
        - 'dslr' when at least 2 raw sensors exist (full 13 MP linear fusion; 3DGS is used for 3D depth/refocusing)
        - 'flow' otherwise

        A non-'auto' fusion_method is returned unchanged.
        """
        if self.config.fusion_method != "auto":
            return self.config.fusion_method

        raw_sensors = [s for s in sensors if getattr(s, "raw_data", None) is not None]
        if len(raw_sensors) >= 2:
            return "dslr"
        return "flow"

    def _run_raw_splat_scene(self, valid_sensors: list, device: str) -> dict:
        """Build, optimize, and render a 3DGS scene from (raw-native) sensors.

        Returns a dict with:
            - linear_hdr: scene-linear float32 RGB (H, W, 3)
            - depth_mm: metric depth in mm (H, W) or None
            - model: the optimized L16GaussianModel
            - rig: the bundle-adjusted CameraRig
            - used_synthetic_aperture: bool
            - optical_sr_applied: bool (2x optical SR was applied to the render)
            - is_raw: bool (raw-native input was used)
        """
        from l16processor.depth.mvs_fusion import MetricDepthConfig, estimate_fused_metric_depth
        from l16processor.geometry.bundle_adjust import bundle_adjust_rig
        from l16processor.geometry.rig import build_camera_rig
        from l16processor.splatting import (
            GaussianOptimizer,
            GaussianSceneConfig,
            L16GaussianModel,
            render_synthetic_aperture,
        )

        rig = build_camera_rig(
            valid_sensors,
            calib_db=self._calib_db,  # type: ignore[arg-type]
            undistort=True,
            normalize_focal=True,
            use_cuda=False,
        )
        rig, ba_res = bundle_adjust_rig(rig)
        logger.info(
            f"3DGS BA: {ba_res.n_tracks} tracks, "
            f"RMSE {ba_res.initial_reproj_rmse_px:.2f} -> {ba_res.final_reproj_rmse_px:.2f}px"
        )

        depth_res = estimate_fused_metric_depth(rig, MetricDepthConfig(), device=device)

        use_raw = (
            self.config.splat_input == "raw"
            and all(getattr(s, "raw_data", None) is not None for s in valid_sensors)
        )
        if self.config.splat_input == "raw" and not use_raw:
            logger.warning("3DGS raw input requested, but sensors lack raw_data; falling back to srgb")

        n_iters = self.config.splat_iterations
        splat_kwargs: dict = {}
        if not (self.config.preview_mode or self.config.splat_preset == "fast") and use_raw and n_iters == 250:
            n_iters = 3000  # raw-native quality preset (default iteration count was tuned for sRGB)
            splat_kwargs = {"densify_until_iter": 1500, "densify_interval": 100}
        splat_cfg = GaussianSceneConfig(
            init_stride=self.config.splat_init_stride,
            sh_degree=self.config.splat_sh_degree,
            num_iterations=n_iters,
            **splat_kwargs,
        )
        model = L16GaussianModel.from_rig_and_depth(rig, depth_res, splat_cfg, device=device)
        if use_raw:
            from l16processor.splatting.raw_optimizer import RawGaussianOptimizer
            from l16processor.splatting.raw_views import build_raw_splat_views

            raw_views = build_raw_splat_views(valid_sensors, rig, self._calib_db)
            logger.info(
                f"3DGS input=raw preset={self.config.splat_preset} iters={n_iters} views={len(raw_views)}"
            )
            RawGaussianOptimizer(model, device=device).optimize_raw(
                rig,
                raw_views,
                progress_callback=lambda it, n, _loss: self._update_progress(
                    f"3DGS raw optimization {it}/{n}", it / max(n, 1)
                ),
                cancel_check=lambda: self._cancelled,
            )
        else:
            logger.info("3DGS input=srgb")
            optimizer = GaussianOptimizer(model, device=device)
            optimizer.optimize(rig, depth_result=depth_res)

        if self.config.splat_export_ply is not None:
            ply_path = self.config.splat_export_ply
            if self.config.by_focal_group:
                fg_name = valid_sensors[0].focal_group.name.lower()
                ply_path = ply_path.with_name(f"{ply_path.stem}_{fg_name}{ply_path.suffix or '.ply'}")
            model.export_ply(ply_path)

        scale = float(self.config.fusion_scale) if self.config.fusion_scale > 0 else 1.0
        optical_sr_applied = False
        if use_raw and self.config.enable_superres and scale == 1.0:
            scale = 2.0
            optical_sr_applied = True

        bokeh_active = self.config.enable_bokeh and self.config.aperture < 16.0
        use_sa = (
            self.config.splat_synthetic_aperture
            if self.config.splat_synthetic_aperture is not None
            else (bokeh_active and not self.config.preview_mode and self.config.splat_preset != "fast")
        )

        linear_hdr: np.ndarray
        depth_mm: np.ndarray | None = None
        if use_raw:
            if use_sa and bokeh_active:
                from l16processor.splatting.renderer import render_synthetic_aperture_linear

                aperture_shape = self.config.aperture_shape
                if aperture_shape not in ("circular", "hexagonal", "octagonal"):
                    aperture_shape = "circular"
                linear_hdr, depth_mm = render_synthetic_aperture_linear(
                    model,
                    rig,
                    focus_distance_mm=(
                        None
                        if self.config.focus_distance is None
                        else self.config.focus_distance * 1000.0
                    ),
                    f_number=self.config.aperture,
                    n_samples=self.config.splat_aperture_samples,
                    aperture_shape=aperture_shape,  # type: ignore[arg-type]
                    scale=scale,
                )
            else:
                from l16processor.splatting.raw_optimizer import render_reference_linear_with_depth

                linear_hdr, depth_mm = render_reference_linear_with_depth(model, rig, scale=scale)
                if bokeh_active:
                    linear_hdr = self._render_bokeh(linear_hdr, depth_mm / 1000.0)
        else:
            if self.config.splat_synthetic_aperture:
                aperture_shape = self.config.aperture_shape
                if aperture_shape not in ("circular", "hexagonal", "octagonal"):
                    aperture_shape = "circular"
                linear_hdr = render_synthetic_aperture(
                    model,
                    rig,
                    focus_distance_mm=self.config.focus_distance * 1000.0,
                    f_number=self.config.aperture,
                    n_samples=self.config.splat_aperture_samples,
                    aperture_shape=aperture_shape,  # type: ignore[arg-type]
                    scale=scale,
                )
            else:
                from l16processor.splatting.raw_optimizer import render_reference_linear

                linear_hdr = render_reference_linear(model, rig, scale=scale)

        return {
            "linear_hdr": linear_hdr,
            "depth_mm": depth_mm,
            "model": model,
            "rig": rig,
            "used_synthetic_aperture": bool(use_sa),
            "optical_sr_applied": optical_sr_applied,
            "is_raw": use_raw,
        }

    def _fuse_with_gaussian_splatting(self, valid_sensors: list) -> np.ndarray:
        """Fuse a focal group via Bundle Adjustment + Metric MVS/DA Depth + 3DGS."""
        device = self.config.device
        if device == "auto":
            device = "cuda" if _cuda_available() else "cpu"

        scene = self._run_raw_splat_scene(valid_sensors, device)
        linear_hdr = scene["linear_hdr"]

        from l16processor.dslr import DSLRDevelopConfig, develop_dslr_look

        rendered, _ = develop_dslr_look(
            linear_hdr, config=DSLRDevelopConfig(exposure_ev=self.config.exposure_compensation)
        )
        return rendered

    def _align_image_phase_correlation(
        self,
        source: np.ndarray,
        reference: np.ndarray,
    ) -> tuple[np.ndarray, float]:
        """Align source image to reference using phase correlation.

        Uses FFT-based phase correlation to find the translation offset,
        then shifts the source image to align with reference.

        Note: L16 sensors have parallax (depth-dependent shifts), so pure
        translation alignment is approximate. For best results with depth
        variation, optical flow would be needed.

        Args:
            source: Source image to align (H, W, 3)
            reference: Reference image (H, W, 3)

        Returns:
            Tuple of (aligned source image, shift magnitude in pixels)
        """
        from scipy.ndimage import shift as ndimage_shift
        from skimage.registration import phase_cross_correlation
        from skimage.transform import resize

        # Convert to grayscale for correlation
        src_gray = np.mean(source, axis=2)
        ref_gray = np.mean(reference, axis=2)

        # Work on downsampled images for robustness (less affected by local parallax)
        h, w = src_gray.shape
        scale = 4  # Downsample 4x
        src_small = resize(src_gray, (h // scale, w // scale), anti_aliasing=True)
        ref_small = resize(ref_gray, (h // scale, w // scale), anti_aliasing=True)

        # Use scikit-image's phase_cross_correlation for subpixel accuracy
        # Returns the shift of src relative to ref (how much src is shifted from ref)
        shift, error, diffphase = phase_cross_correlation(ref_small, src_small, upsample_factor=10)
        # Scale shift back to original resolution
        # Note: shift is (row, col) = (y, x)
        dy, dx = shift[0] * scale, shift[1] * scale

        shift_magnitude = np.sqrt(dy**2 + dx**2)

        if abs(dy) > 2 or abs(dx) > 2:
            logger.debug(
                f"Detected shift: dy={dy:.1f}, dx={dx:.1f} (magnitude={shift_magnitude:.1f})"
            )

        # Apply NEGATIVE shift to move source to align with reference
        # ndimage_shift shifts the image by the given amount, so we negate
        # to move the source in the opposite direction of its detected offset
        aligned = np.zeros_like(source)
        for c in range(3):
            aligned[:, :, c] = ndimage_shift(
                source[:, :, c],
                (-dy, -dx),
                mode="constant",
                cval=0,
                order=3,  # cubic interpolation
            )

        return aligned, shift_magnitude

    def _apply_dped_enhancement(self, image: np.ndarray) -> np.ndarray:
        """Apply DPED neural network enhancement.

        Args:
            image: Float32 image in [0, 1] range (sRGB gamma)

        Returns:
            Enhanced image in [0, 1] range
        """
        from l16processor.enhance.dped import DPEDConfig, DPEDEnhancer

        device = self.config.device
        if device == "auto":
            device = "cuda" if _cuda_available() else "cpu"

        config = DPEDConfig(
            model=self.config.dped_model,
            device=device,
        )

        enhancer = DPEDEnhancer(config)
        logger.info(f"Applying DPED {self.config.dped_model} enhancement")

        enhanced = enhancer.enhance(image)
        return enhanced

    def _save_output_to_path(self, image: np.ndarray, output_path: Path) -> None:
        """Save output image to a specific path.

        Args:
            image: Float32 image in [0, 1] range (sRGB gamma)
            output_path: Path to save to
        """
        from l16processor.output import ColorSpace, ImageEncoder, OutputConfig

        config = OutputConfig(
            default_jpeg_quality=self.config.output_quality,
            default_tiff_bits=self.config.output_bits,
            color_space=ColorSpace.SRGB,
        )

        encoder = ImageEncoder(config)
        # Image is already gamma-corrected (sRGB): source=SRGB, target=SRGB
        # (no conversion) to avoid a double-gamma map.
        encoder.save(
            image,
            output_path,
            color_space=ColorSpace.SRGB,
            source_color_space=ColorSpace.SRGB,
            bits=self.config.output_bits,
        )

    def _update_progress(self, stage: str, progress: float) -> None:
        """Update progress if callback is set.

        Args:
            stage: Current stage name
            progress: Progress value (0.0 to 1.0)
        """
        if self._progress_callback:
            self._progress_callback(stage, progress)

    def _cancelled_result(self) -> PipelineResult:
        """Return a cancelled result."""
        return PipelineResult(
            success=False,
            error="Processing cancelled by user",
        )

    def _load_lri(self):
        """Load and extract LRI file."""
        from l16processor.dslr.raw_isp import load_calibration_db
        from l16processor.lri import LRISensorExtractor, SensorExtractionConfig, parse_lri

        # Open LRI file
        lri = parse_lri(self.config.input_path)
        logger.info(f"Loaded LRI with {len(lri.blocks)} blocks")

        # Load calibration: prefer per-unit factory calibration embedded in the
        # LRI file, falling back to the calibration LRI path if provided.
        try:
            self._calib_db = load_calibration_db(self.config.input_path, self.config.calib_lri_path)
        except Exception as exc:
            logger.warning(f"Calibration load failed: {exc}; using default calibration")
            self._calib_db = None
        if self._calib_db is not None:
            logger.info(
                f"Loaded calibration with {len(self._calib_db.sensors)} sensors"
            )

        # Configure extraction: keep radiance linear when the HDR tonemapping
        # stage runs (it applies gamma once at the end of ToneMapper.tonemap()).
        # The raw-native 3DGS path consumes raw sensor data directly, so the
        # extracted RGB gamma is irrelevant to it; by_focal_group mode skips the
        # HDR stage entirely, so it needs gamma applied at extraction.
        config = SensorExtractionConfig(
            apply_color_correction=True,  # Use saturation enhancement matrix
            apply_gamma=(not self.config.enable_hdr) or self.config.by_focal_group,
            calib_db=self._calib_db,  # Per-sensor factory color calibration
        )

        # Extract sensors. Single-image mode filters by focal group here so the
        # downstream pipeline only sees the requested lens's sensors; by_focal_group
        # mode extracts everything and groups them downstream.
        extractor = LRISensorExtractor(self.config.input_path, config)
        extractor.open()
        if (
            not self.config.by_focal_group
            and self.config.focal_group in ("wide", "telephoto", "ultra_telephoto")
        ):
            target_group = {
                "wide": FocalGroup.WIDE,
                "telephoto": FocalGroup.TELEPHOTO,
                "ultra_telephoto": FocalGroup.ULTRA_TELEPHOTO,
            }[self.config.focal_group]
            locations = None
            if hasattr(extractor, "get_sensor_locations"):
                try:
                    locations = extractor.get_sensor_locations()
                except Exception as exc:
                    logger.warning(
                        f"Sensor location scan failed: {exc}; extracting all sensors"
                    )
                    locations = None
            if locations:
                sensors = []
                for loc in locations:
                    if loc.focal_group != target_group:
                        continue
                    try:
                        sensors.append(extractor.extract_sensor_rgb(loc.sensor_id, config))
                    except Exception as exc:
                        logger.warning(
                            "Failed to extract sensor",
                            sensor_id=loc.sensor_id,
                            error=str(exc),
                        )
                logger.info(
                    f"Filtered to {target_group.name.lower()} focal group: {len(sensors)} sensors"
                )
            else:
                logger.warning("No sensor locations found; extracting all sensors")
                sensors = extractor.extract_all_sensors_rgb()
        else:
            sensors = extractor.extract_all_sensors_rgb()
        extractor.close()

        # Downsample for preview mode
        if self.config.preview_mode and self.config.preview_divisor > 1:
            sensors = self._downsample_sensors(sensors, self.config.preview_divisor)

        return lri, sensors

    def _downsample_sensors(self, sensors, divisor: int):
        """Downsample sensors for preview mode."""
        from PIL import Image

        downsampled = []
        for sensor in sensors:
            if sensor.rgb_image is not None:
                h, w = sensor.rgb_image.shape[:2]
                new_h, new_w = h // divisor, w // divisor

                # Use PIL for quality downsampling
                img_uint8 = (np.clip(sensor.rgb_image, 0, 1) * 255).astype(np.uint8)
                pil_img = Image.fromarray(img_uint8)
                resized = pil_img.resize((new_w, new_h), Image.Resampling.LANCZOS)
                sensor.rgb_image = np.array(resized).astype(np.float32) / 255.0

            downsampled.append(sensor)

        return downsampled

    def _estimate_depth(self, sensors) -> NDArray[np.float32]:
        """Estimate depth from sensor images."""
        from l16processor.depth import DepthEstimator, DepthEstimatorConfig

        # Get reference image
        ref_image = sensors[0].rgb_image if sensors else None
        if ref_image is None:
            raise ValueError("No sensor images available for depth estimation")

        # Configure estimator
        config = DepthEstimatorConfig(
            mono_model=self.config.depth_model,
            use_stereo=self.config.use_stereo_depth and len(sensors) > 1,
        )

        estimator = DepthEstimator(config)
        depth = estimator.estimate(ref_image)

        return depth

    def _fuse_views(self, sensors, depth_map) -> NDArray[np.float32]:
        """Fuse multiple sensor views."""
        from l16processor.fusion import FusionEngine, FusionEngineConfig

        if len(sensors) < 2:
            return sensors[0].rgb_image

        # Get reference and other images
        images = [s.rgb_image for s in sensors if s.rgb_image is not None]
        reference = images[0]
        others = images[1:]

        config = FusionEngineConfig()

        engine = FusionEngine(config)
        fused = engine.fuse(reference, others, depth_map)

        return fused

    def _process_hdr(self, image, sensors) -> NDArray[np.float32]:  # noqa: ARG002
        """Apply HDR tone mapping to the Stage 3 image."""
        from l16processor.hdr import ToneMapConfig, ToneMapper

        if image is None:
            raise ValueError("No image provided for HDR processing")

        hdr = np.asarray(image, dtype=np.float32)
        if self.config.exposure_compensation != 0.0:
            hdr = (hdr * np.float32(2.0 ** self.config.exposure_compensation)).astype(
                np.float32
            )

        # Apply tone mapping using ToneMapConfig's default key=0.18
        config = ToneMapConfig(
            method=self.config.tonemap_operator,  # type: ignore[arg-type]
        )
        tonemapper = ToneMapper(config)
        result = tonemapper.tonemap(hdr)

        return result

    def _render_bokeh(
        self, image: NDArray[np.float32], depth: NDArray[np.float32]
    ) -> NDArray[np.float32]:
        """Apply bokeh blur effect."""
        from l16processor.bokeh import BokehCompositor, BokehConfig, parse_aperture_shape

        config = BokehConfig(
            aperture_shape=parse_aperture_shape(self.config.aperture_shape),
        )

        compositor = BokehCompositor(config)
        result = compositor.composite(
            image,
            depth,
            aperture=self.config.aperture,
            focus_distance=self.config.focus_distance,
        )

        return result

    def _super_resolve(self, image: NDArray[np.float32]) -> NDArray[np.float32]:
        """Apply super-resolution enhancement."""
        from l16processor.superres import NeuralUpscaler

        upscaler = NeuralUpscaler(scale=self.config.superres_scale)
        result = upscaler.upscale(image)

        return result

    def _encode_output(self, image: NDArray[np.float32]) -> NDArray[np.uint8]:
        """Encode output image to final format."""
        # Convert to 8-bit for display
        return (np.clip(image, 0, 1) * 255).astype(np.uint8)

    def _save_output(
        self,
        image: NDArray[np.float32],
        lri,  # noqa: ARG002  (kept in signature per P2-C spec; unused after format dispatch)
        linear_hdr: NDArray[np.float32] | None = None,
    ) -> tuple[Path | None, float | None]:
        """Save output image to file.

        Args:
            image: Float32 image in [0, 1] range (sRGB gamma)
            lri: LRI file for metadata extraction
            linear_hdr: Optional linear scene-referred HDR image. When present it
                is used to build an Ultra HDR gain-map JPEG or a linear (DNG/EXR)
                master; otherwise the sRGB image is saved directly.

        Returns:
            (output path or None, headroom in stops for Ultra HDR, else None)
        """
        if self.config.output_path is None:
            return None, None

        from l16processor.output import ColorSpace, ImageEncoder, OutputConfig

        encoder = ImageEncoder(
            OutputConfig(
                default_jpeg_quality=self.config.output_quality,
                default_tiff_bits=self.config.output_bits,
                color_space=ColorSpace.SRGB,
            )
        )
        fmt = self.config.output_format.lower()
        suffix = self.config.output_path.suffix.lower()

        if fmt == "ultrahdr" and linear_hdr is not None and suffix in (".jpg", ".jpeg", ""):
            # Ultra HDR gain-map JPEG (ISO 21496-1); needs a linear master.
            headroom_stops = encoder.save_ultrahdr_jpeg(
                linear_hdr, image, self.config.output_path, quality=self.config.output_quality
            )
            return self.config.output_path, headroom_stops

        if (fmt in ("dng", "exr") or suffix in (".dng", ".exr")) and linear_hdr is not None:
            # Linear scene-referred master (DNG / EXR) when we have the linear HDR.
            encoder.save(linear_hdr, self.config.output_path, source_color_space=ColorSpace.LINEAR)
            return self.config.output_path, None

        # Image is already gamma-corrected (sRGB), so source=SRGB, target=SRGB
        # (no conversion) — passing source explicitly avoids a double-gamma map.
        encoder.save(
            image,
            self.config.output_path,
            color_space=ColorSpace.SRGB,
            source_color_space=ColorSpace.SRGB,
            bits=self.config.output_bits,
        )
        return self.config.output_path, None


def process_lri(
    input_path: Path | str,
    output_path: Path | str | None = None,
    **kwargs,
) -> PipelineResult:
    """Convenience function to process an LRI file.

    Args:
        input_path: Path to input LRI file
        output_path: Path for output file (optional)
        **kwargs: Additional configuration options

    Returns:
        PipelineResult with output image

    Example:
        result = process_lri(
            "photo.lri",
            "photo.tiff",
            aperture=2.8,
            focus_distance=2.0,
        )
    """
    config = PipelineConfig(
        input_path=Path(input_path),
        output_path=Path(output_path) if output_path else None,
        **kwargs,
    )

    pipeline = Pipeline(config)
    return pipeline.run()
