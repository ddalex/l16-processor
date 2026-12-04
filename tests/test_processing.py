"""Smoke tests for all processing modules.

These tests verify that modules can be imported and basic functions work.
"""

from __future__ import annotations

import numpy as np
import pytest


class TestModuleImports:
    """Test that all modules can be imported."""

    def test_import_depth(self) -> None:
        """Test depth module imports."""
        from l16processor.depth import (
            DepthEstimator,
            DepthEstimatorConfig,
            MonocularDepthEstimator,
            StereoDepthEstimator,
            DepthFusion,
        )
        assert DepthEstimator is not None

    def test_import_fusion(self) -> None:
        """Test fusion module imports."""
        from l16processor.fusion import (
            FusionEngine,
            OpticalFlowEstimator,
            FlowField,
            ImageBlender,
            NeuralInpainter,
        )
        assert FusionEngine is not None

    def test_import_hdr(self) -> None:
        """Test HDR module imports."""
        from l16processor.hdr import (
            HDRMerge,
            ToneMapper,
            ToneMapConfig,
        )
        assert HDRMerge is not None

    def test_import_bokeh(self) -> None:
        """Test bokeh module imports."""
        from l16processor.bokeh import (
            BokehRenderer,
            BokehCompositor,
            BokehConfig,
            ApertureShape,
        )
        assert BokehRenderer is not None

    def test_import_superres(self) -> None:
        """Test superres module imports."""
        from l16processor.superres import (
            NeuralUpscaler,
            MultiframeSR,
        )
        assert NeuralUpscaler is not None

    def test_import_output(self) -> None:
        """Test output module imports."""
        from l16processor.output import (
            ImageEncoder,
            ExifWriter,
            ImageMetadata,
        )
        assert ImageEncoder is not None

    def test_import_lri_extractor(self) -> None:
        """Test LRI extractor imports."""
        from l16processor.lri import (
            LRISensorExtractor,
            SensorExtractionConfig,
            ExtractedSensor,
            SensorLocation,
        )
        assert LRISensorExtractor is not None

    def test_import_pipeline(self) -> None:
        """Test pipeline imports."""
        from l16processor import (
            Pipeline,
            PipelineConfig,
            PipelineResult,
            process_lri,
        )
        assert Pipeline is not None


class TestToneMappingBasic:
    """Basic tone mapping tests."""

    def test_reinhard_global(self) -> None:
        """Test global Reinhard tone mapping."""
        from l16processor.hdr.tonemap import reinhard_global

        hdr = np.random.rand(50, 50, 3).astype(np.float32) * 10
        ldr = reinhard_global(hdr)

        assert ldr.shape == hdr.shape
        assert np.all(np.isfinite(ldr))

    def test_aces_tonemap(self) -> None:
        """Test ACES tone mapping."""
        from l16processor.hdr.tonemap import aces_tonemap

        hdr = np.random.rand(50, 50, 3).astype(np.float32) * 10
        ldr = aces_tonemap(hdr)

        assert ldr.shape == hdr.shape
        assert np.all(ldr >= 0)

    def test_filmic_tonemap(self) -> None:
        """Test filmic tone mapping."""
        from l16processor.hdr.tonemap import filmic_tonemap

        hdr = np.random.rand(50, 50, 3).astype(np.float32) * 10
        ldr = filmic_tonemap(hdr)

        assert ldr.shape == hdr.shape


class TestBokehBasic:
    """Basic bokeh tests."""

    def test_aperture_shape_enum(self) -> None:
        """Test ApertureShape enum."""
        from l16processor.bokeh.blur import ApertureShape

        # ApertureShape uses int values
        assert ApertureShape.CIRCLE is not None
        assert ApertureShape.HEXAGON is not None

    def test_generate_aperture_kernel(self) -> None:
        """Test aperture kernel generation."""
        from l16processor.bokeh.blur import generate_aperture_kernel, ApertureShape

        kernel = generate_aperture_kernel(radius=15, shape=ApertureShape.CIRCLE)

        assert kernel.shape[0] > 0
        assert kernel.sum() > 0

    def test_compute_coc(self) -> None:
        """Test circle of confusion calculation."""
        from l16processor.bokeh.blur import compute_circle_of_confusion

        depth = np.ones((50, 50), dtype=np.float32) * 5.0
        coc = compute_circle_of_confusion(
            depth,
            aperture=2.8,
            focus_distance=5.0,
            focal_length_mm=50.0,
        )

        assert coc.shape == depth.shape


class TestDepthBasic:
    """Basic depth estimation tests."""

    def test_depth_estimator_config(self) -> None:
        """Test depth estimator config."""
        from l16processor.depth.estimator import DepthEstimatorConfig

        config = DepthEstimatorConfig()
        assert config is not None


class TestFusionBasic:
    """Basic fusion tests."""

    def test_flow_field_dataclass(self) -> None:
        """Test FlowField dataclass."""
        from l16processor.fusion.alignment import FlowField

        flow = FlowField(
            flow=np.zeros((50, 50, 2), dtype=np.float32),
            confidence=np.ones((50, 50), dtype=np.float32),
        )
        assert flow.flow.shape == (50, 50, 2)


class TestOutputBasic:
    """Basic output tests."""

    def test_color_space_conversion(self) -> None:
        """Test sRGB/linear conversion."""
        from l16processor.output.encoder import srgb_to_linear, linear_to_srgb

        srgb = np.array([0.5], dtype=np.float32)
        linear = srgb_to_linear(srgb)
        back = linear_to_srgb(linear)

        assert np.allclose(srgb, back, atol=1e-5)


class TestPipelineBasic:
    """Basic pipeline tests."""

    def test_pipeline_config_defaults(self) -> None:
        """Test pipeline config defaults."""
        from l16processor.pipeline import PipelineConfig

        config = PipelineConfig()

        assert config.output_format == "ultrahdr"
        assert config.aperture == 2.8
        assert config.focus_distance is None

    def test_pipeline_result(self) -> None:
        """Test pipeline result."""
        from l16processor.pipeline import PipelineResult

        result = PipelineResult()

        assert result.success is True
        assert result.error is None
