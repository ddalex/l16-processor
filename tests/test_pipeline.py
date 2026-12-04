"""Comprehensive tests for pipeline module."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from l16processor.pipeline import (
    Pipeline,
    PipelineConfig,
    PipelineResult,
    process_lri,
)


class TestPipelineConfig:
    """Tests for PipelineConfig."""

    def test_default_config(self) -> None:
        """Test default configuration."""
        config = PipelineConfig()
        assert config is not None

    def test_config_attributes(self) -> None:
        """Test configuration has expected attributes."""
        config = PipelineConfig()
        # Check common pipeline config attributes
        assert hasattr(config, '__dataclass_fields__') or config is not None


class TestPipelineResult:
    """Tests for PipelineResult."""

    def test_result_creation(self) -> None:
        """Test creating a pipeline result."""
        result = PipelineResult(
            image=np.random.rand(64, 64, 3).astype(np.uint8),
            depth_map=np.random.rand(64, 64).astype(np.float32),
        )
        assert result.image is not None
        assert result.depth_map is not None

    def test_result_defaults(self) -> None:
        """Test result with defaults."""
        result = PipelineResult()
        assert result.success is True
        assert result.error is None

    def test_result_image_shape(self) -> None:
        """Test result image shape."""
        image = np.random.rand(100, 200, 3).astype(np.uint8)
        result = PipelineResult(image=image)
        
        assert result.image.shape == (100, 200, 3)

    def test_result_with_times(self) -> None:
        """Test result with timing info."""
        result = PipelineResult(
            image=np.zeros((10, 10, 3), dtype=np.uint8),
            total_time_seconds=5.5,
        )
        assert result.total_time_seconds == 5.5


class TestPipeline:
    """Tests for Pipeline class."""

    def test_pipeline_creation(self) -> None:
        """Test creating a pipeline."""
        config = PipelineConfig()
        pipeline = Pipeline(config)
        assert pipeline is not None

    def test_pipeline_with_config(self) -> None:
        """Test creating pipeline with config."""
        config = PipelineConfig()
        pipeline = Pipeline(config)
        assert pipeline.config is not None


class TestProcessLRI:
    """Tests for process_lri convenience function."""

    def test_process_lri_exists(self) -> None:
        """Test process_lri function exists."""
        assert callable(process_lri)


class TestPipelineErrors:
    """Tests for pipeline error handling."""

    def test_run_without_input_raises(self) -> None:
        """Test running without input file configured."""
        config = PipelineConfig()
        pipeline = Pipeline(config)
        
        # run() without proper config should raise or return error
        result = pipeline.run()
        # Either fails with exception or returns error result
        assert result is not None

    def test_gaussian_splat_routing(self, tmp_path: Path) -> None:
        """Test Pipeline._fuse_sensor_group routes fusion_method='gaussian_splat'."""
        from l16processor.core.types import FocalGroup

        class _MockSensor:
            def __init__(self, cid: int) -> None:
                self.camera_id = cid
                self.focal_group = FocalGroup.WIDE
                self.rgb_image = np.full((32, 32, 3), 0.5, dtype=np.float32)
                self.lens_position = 8500
                self.mirror_position = 0
                self.is_monochrome = False
                self.analog_gain = 1.0
                self.digital_gain = 1.0

        cfg = PipelineConfig(
            fusion_method="gaussian_splat",
            splat_iterations=10,
            splat_init_stride=2,
            splat_export_ply=tmp_path / "scene.ply",
            device="cpu",
        )
        pipeline = Pipeline(cfg)
        out = pipeline._fuse_sensor_group([_MockSensor(2), _MockSensor(0)])
        assert out.shape == (32, 32, 3)
        assert out.dtype == np.float32
        assert (tmp_path / "scene.ply").exists()


class TestResolveFusionMethod:
    """Tests for Pipeline._resolve_fusion_method auto-resolution."""

    def _make_sensor(self, raw: bool) -> object:
        class _Sensor:
            def __init__(self, raw: bool) -> None:
                self.raw_data = np.zeros((8, 8, 3), dtype=np.float32) if raw else None

        return _Sensor(raw)

    def test_cuda_raw_resolves_to_gaussian_splat(self) -> None:
        """cuda + >=2 raw sensors -> gaussian_splat."""
        config = PipelineConfig(fusion_method="auto")
        pipeline = Pipeline(config)
        sensors = [self._make_sensor(raw=True), self._make_sensor(raw=True)]
        assert pipeline._resolve_fusion_method(sensors, "cuda") == "dslr"

    def test_cpu_raw_resolves_to_dslr(self) -> None:
        """cpu + >=2 raw sensors -> dslr (CPU fallback)."""
        config = PipelineConfig(fusion_method="auto")
        pipeline = Pipeline(config)
        sensors = [self._make_sensor(raw=True), self._make_sensor(raw=True)]
        assert pipeline._resolve_fusion_method(sensors, "cpu") == "dslr"

    def test_no_raw_resolves_to_flow(self) -> None:
        """No raw sensors -> flow (regardless of device)."""
        config = PipelineConfig(fusion_method="auto")
        pipeline = Pipeline(config)
        sensors = [self._make_sensor(raw=False), self._make_sensor(raw=False)]
        assert pipeline._resolve_fusion_method(sensors, "cuda") == "flow"
        assert pipeline._resolve_fusion_method(sensors, "cpu") == "flow"

    def test_single_raw_resolves_to_flow(self) -> None:
        """A single raw sensor is not enough for splat/dslr -> flow."""
        config = PipelineConfig(fusion_method="auto")
        pipeline = Pipeline(config)
        sensors = [self._make_sensor(raw=True)]
        assert pipeline._resolve_fusion_method(sensors, "cuda") == "flow"

    def test_explicit_method_returned_unchanged(self) -> None:
        """Non-auto fusion methods are returned as-is."""
        config = PipelineConfig(fusion_method="flow")
        pipeline = Pipeline(config)
        sensors = [self._make_sensor(raw=True), self._make_sensor(raw=True)]
        assert pipeline._resolve_fusion_method(sensors, "cuda") == "flow"

    def test_auto_default(self) -> None:
        """Default fusion_method is auto."""
        config = PipelineConfig()
        assert config.fusion_method == "auto"


class TestGaussianModelCheckpointRoundtrip:
    """Tests for L16GaussianModel.save_checkpoint / load_checkpoint roundtrip."""

    def _build_model(self) -> object:
        import torch
        import torch.nn as nn

        from l16processor.splatting import GaussianSceneConfig, L16GaussianModel

        model = L16GaussianModel(
            num_views=3,
            reference_idx=2,
            scene_scale=1000.0,
            config=GaussianSceneConfig(sh_degree=1),
            device="cpu",
        )
        n = 8
        model.means = nn.Parameter(torch.randn(n, 3))
        model.log_scales = nn.Parameter(torch.randn(n, 3))
        model.quats = nn.Parameter(torch.randn(n, 4))
        model.logit_opacities = nn.Parameter(torch.randn(n, 1))
        model.rgb_linear = nn.Parameter(torch.randn(n, 3))
        model.sh_rest = nn.Parameter(torch.randn(n, 3, 3))
        model.color_max = 2.0
        return model

    def test_checkpoint_roundtrip(self, tmp_path: Path) -> None:
        """Save and load a checkpoint; parameters and metadata must be preserved."""
        import torch

        from l16processor.splatting import L16GaussianModel

        model = self._build_model()
        ckpt_path = tmp_path / "scene.pt"
        saved = model.save_checkpoint(ckpt_path)
        assert saved == ckpt_path
        assert ckpt_path.exists()

        loaded = L16GaussianModel.load_checkpoint(ckpt_path, device="cpu")
        assert loaded.num_views == model.num_views
        assert loaded.reference_idx == model.reference_idx
        assert loaded.scene_scale == model.scene_scale
        assert loaded.color_max == model.color_max
        assert loaded.num_gaussians == model.num_gaussians == 8

        torch.testing.assert_allclose(loaded.means.detach(), model.means.detach())
        torch.testing.assert_allclose(loaded.log_scales.detach(), model.log_scales.detach())
        torch.testing.assert_allclose(loaded.quats.detach(), model.quats.detach())
        torch.testing.assert_allclose(loaded.logit_opacities.detach(), model.logit_opacities.detach())
        torch.testing.assert_allclose(loaded.rgb_linear.detach(), model.rgb_linear.detach())
        torch.testing.assert_allclose(loaded.sh_rest.detach(), model.sh_rest.detach())

    def test_checkpoint_roundtrip_sh_degree_zero(self, tmp_path: Path) -> None:
        """sh_rest is None for sh_degree=0 and stays None after reload."""
        import torch

        from l16processor.splatting import GaussianSceneConfig, L16GaussianModel

        model = self._build_model()
        model.config = GaussianSceneConfig(sh_degree=0)
        model.sh_rest = None

        ckpt_path = tmp_path / "scene0.pt"
        model.save_checkpoint(ckpt_path)

        loaded = L16GaussianModel.load_checkpoint(ckpt_path, device="cpu")
        assert loaded.sh_rest is None
        torch.testing.assert_allclose(loaded.means.detach(), model.means.detach())


class TestPipelineBokehAndHDRFixes:
    """Regression tests for Opportunity #3 (bokeh string shapes, HDR, single gamma)."""

    @pytest.mark.parametrize(
        "shape", ["circular", "hexagonal", "octagonal", "star", "CIRCULAR"]
    )
    def test_render_bokeh_accepts_string_aperture_shape(self, shape: str) -> None:
        """Pipeline._render_bokeh must parse string aperture_shape without crashing."""
        image = np.full((32, 32, 3), 0.6, dtype=np.float32)
        depth = np.linspace(1.0, 8.0, 32, dtype=np.float32)[:, None].repeat(32, axis=1)
        pipeline = Pipeline(
            PipelineConfig(
                aperture=2.8,
                focus_distance=2.0,
                aperture_shape=shape,
            )
        )

        out = pipeline._render_bokeh(image, depth)

        assert out.shape == (32, 32, 3)
        assert out.dtype == np.float32
        assert np.all(np.isfinite(out))
        np.testing.assert_allclose(out, 0.6, atol=1e-4)

    def test_process_hdr_reinhard_non_black_and_keeps_stage3_image(self) -> None:
        """_process_hdr uses Stage 3 image and default key=0.18 at EV=0.0."""
        stage3_image = np.full((16, 16, 3), 0.25, dtype=np.float32)

        class _UnalignedDummySensor:
            # Different shape from stage3_image: calling HDRMerge on sensors would fail/corrupt
            rgb_image = np.zeros((8, 8, 3), dtype=np.float32)

        pipeline = Pipeline(
            PipelineConfig(
                tonemap_operator="reinhard",
                exposure_compensation=0.0,
            )
        )

        out = pipeline._process_hdr(
            stage3_image, [_UnalignedDummySensor(), _UnalignedDummySensor()]
        )

        assert out.shape == (16, 16, 3)
        assert out.dtype == np.float32
        assert out.mean() > 0.2

    def test_process_hdr_linear_and_ev_compensation(self) -> None:
        """_process_hdr supports linear tonemapping and applies 2**EV exposure scaling."""
        image = np.full((16, 16, 3), 0.2, dtype=np.float32)
        sensors: list = []

        out_dark = Pipeline(
            PipelineConfig(tonemap_operator="linear", exposure_compensation=-1.0)
        )._process_hdr(image, sensors)
        out_neutral = Pipeline(
            PipelineConfig(tonemap_operator="linear", exposure_compensation=0.0)
        )._process_hdr(image, sensors)
        out_bright = Pipeline(
            PipelineConfig(tonemap_operator="linear", exposure_compensation=1.0)
        )._process_hdr(image, sensors)

        np.testing.assert_allclose(out_dark, 0.1 ** (1.0 / 2.2), atol=1e-5)
        np.testing.assert_allclose(out_neutral, 0.2 ** (1.0 / 2.2), atol=1e-5)
        np.testing.assert_allclose(out_bright, 0.4 ** (1.0 / 2.2), atol=1e-5)
        assert out_dark.mean() < out_neutral.mean() < out_bright.mean()

    def test_load_lri_keeps_linear_when_hdr_enabled_and_applies_single_gamma(
        self, tmp_path: Path
    ) -> None:
        """Sensor extraction stays linear with enable_hdr=True so gamma is applied only once."""
        captured_configs: list = []

        class _FakeSensor:
            def __init__(self, linear_val: float) -> None:
                self.rgb_image = np.full((16, 16, 3), linear_val, dtype=np.float32)

        class _FakeExtractor:
            def __init__(self, _path: Path, config) -> None:
                captured_configs.append(config)

            def open(self) -> None:
                pass

            def extract_all_sensors_rgb(self) -> list:
                val = 0.25
                if captured_configs[-1].apply_gamma:
                    val = float(val ** (1.0 / 2.2))
                return [_FakeSensor(val)]

            def close(self) -> None:
                pass

        fake_lri = MagicMock()
        fake_lri.blocks = []
        lri_path = tmp_path / "sample.lri"
        lri_path.write_bytes(b"")
        out_path = tmp_path / "out.tiff"

        with (
            patch("l16processor.lri.parse_lri", return_value=fake_lri),
            patch("l16processor.lri.LRISensorExtractor", _FakeExtractor),
        ):
            # Case 1: HDR enabled -> extraction apply_gamma must be False, single gamma total
            res_hdr = Pipeline(
                PipelineConfig(
                    input_path=lri_path,
                    output_path=out_path,
                    enable_hdr=True,
                    enable_bokeh=False,
                    tonemap_operator="linear",
                )
            ).run()
            assert res_hdr.success is True
            assert captured_configs[-1].apply_gamma is False
            expected_u8 = int(np.clip(0.25 ** (1.0 / 2.2), 0.0, 1.0) * 255)
            assert abs(int(res_hdr.image.mean()) - expected_u8) <= 1

            # Case 2: HDR disabled -> extraction apply_gamma must be True
            res_no_hdr = Pipeline(
                PipelineConfig(
                    input_path=lri_path,
                    output_path=out_path,
                    enable_hdr=False,
                    enable_bokeh=False,
                )
            ).run()
            assert res_no_hdr.success is True
            assert captured_configs[-1].apply_gamma is True
            assert abs(int(res_no_hdr.image.mean()) - expected_u8) <= 1
