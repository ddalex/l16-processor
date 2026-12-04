"""Comprehensive tests for CLI module."""

from __future__ import annotations

import argparse
from pathlib import Path
from unittest.mock import patch

import pytest

from l16processor.cli import create_parser, main


class TestArgumentParser:
    """Tests for CLI argument parser."""

    def test_parser_creation(self) -> None:
        """Test creating the argument parser."""
        parser = create_parser()
        assert isinstance(parser, argparse.ArgumentParser)

    def test_parser_input_required(self) -> None:
        """Input file is required."""
        parser = create_parser()
        with pytest.raises(SystemExit):
            parser.parse_args([])

    def test_parser_input_only(self) -> None:
        """Test parsing with just input file."""
        parser = create_parser()
        args = parser.parse_args(["test.lri"])
        assert hasattr(args, 'input')

    def test_parser_config(self) -> None:
        """Test config file argument."""
        parser = create_parser()
        args = parser.parse_args(["test.lri", "--config", "fast.yaml"])
        assert str(args.config) == "fast.yaml"

    def test_parser_verbose(self) -> None:
        """Test verbose flag."""
        parser = create_parser()
        args = parser.parse_args(["test.lri", "-v"])
        assert args.verbose >= 1  # Verbose is a counter

    def test_parser_quiet(self) -> None:
        """Test quiet flag."""
        parser = create_parser()
        args = parser.parse_args(["test.lri", "--quiet"])
        assert args.quiet is True

    def test_parser_format(self) -> None:
        """Test format argument."""
        parser = create_parser()
        args = parser.parse_args(["test.lri", "-f", "jpeg"])
        assert args.format == "jpeg"

    def test_parser_defaults(self) -> None:
        """Test new parser defaults."""
        parser = create_parser()
        args = parser.parse_args(["test.lri"])
        assert args.format == "ultrahdr"
        assert args.fusion_method == "auto"
        assert args.focal_group == "wide"
        assert args.aperture is None
        assert args.focus is None
        assert args.synthetic_aperture is None
        assert args.tonemap == "agx"
        assert args.no_fusion is False
        assert args.no_bokeh is False
        assert args.linear_master is None
        assert args.export_bundle is None
        assert args.bundle_scene is False

    def test_parser_format_choices(self) -> None:
        """Test all output format choices are accepted."""
        parser = create_parser()
        for fmt in ["ultrahdr", "dng", "tiff", "jpeg", "png", "exr"]:
            args = parser.parse_args(["test.lri", "-f", fmt])
            assert args.format == fmt

    def test_parser_invalid_format_rejected(self) -> None:
        """Test invalid format is rejected."""
        parser = create_parser()
        with pytest.raises(SystemExit):
            parser.parse_args(["test.lri", "-f", "invalid"])

    def test_parser_fusion_method_choices(self) -> None:
        """Test fusion method choices are accepted."""
        parser = create_parser()
        for method in ["auto", "gaussian_splat", "dslr", "flow", "depth"]:
            args = parser.parse_args(["test.lri", "--fusion-method", method])
            assert args.fusion_method == method

    def test_parser_focal_group_choices(self) -> None:
        """Test focal group choices are accepted."""
        parser = create_parser()
        for group in ["wide", "telephoto", "ultra_telephoto"]:
            args = parser.parse_args(["test.lri", "--focal-group", group])
            assert args.focal_group == group

    def test_parser_aperture(self) -> None:
        """Test aperture argument."""
        parser = create_parser()
        args = parser.parse_args(["test.lri", "-a", "2.8"])
        assert args.aperture == 2.8
        assert parser.parse_args(["test.lri"]).aperture is None

    def test_parser_focus(self) -> None:
        """Test focus argument."""
        parser = create_parser()
        args = parser.parse_args(["test.lri", "--focus", "5.0"])
        assert args.focus == 5.0
        assert parser.parse_args(["test.lri"]).focus is None

    def test_parser_no_fusion(self) -> None:
        """Test --no-fusion flag."""
        parser = create_parser()
        args = parser.parse_args(["test.lri", "--no-fusion"])
        assert args.no_fusion is True
        # --fusion still accepted for backward compatibility
        args = parser.parse_args(["test.lri", "--fusion"])
        assert args.fusion is True

    def test_parser_synthetic_aperture_optional(self) -> None:
        """Test --synthetic-aperture / --no-synthetic-aperture BooleanOptionalAction."""
        parser = create_parser()
        assert parser.parse_args(["test.lri"]).synthetic_aperture is None
        assert parser.parse_args(["test.lri", "--synthetic-aperture"]).synthetic_aperture is True
        assert parser.parse_args(["test.lri", "--no-synthetic-aperture"]).synthetic_aperture is False

    def test_parser_tonemap(self) -> None:
        """Test tonemap choices."""
        parser = create_parser()
        for op in ["agx", "aces", "reinhard", "filmic", "linear"]:
            args = parser.parse_args(["test.lri", "--tonemap", op])
            assert args.tonemap == op


class TestCLIIntegration:
    """Tests for CLI integration."""

    def test_main_exists(self) -> None:
        """Test main function exists."""
        assert callable(main)

    def test_help_does_not_crash(self) -> None:
        """Test that help flag works."""
        parser = create_parser()
        with pytest.raises(SystemExit) as exc_info:
            parser.parse_args(["--help"])
        assert exc_info.value.code == 0


class TestOutputFormatInference:
    """Tests for output format inference from the output path suffix."""

    def _run_main(self, args: list[str]) -> None:
        """Run main() with a mocked Pipeline and return the captured config."""
        from l16processor.cli import main

        captured: dict = {}

        class _FakePipeline:
            def __init__(self, config):
                captured["config"] = config

            def set_progress_callback(self, cb):
                pass

            def run(self):
                from l16processor.pipeline import PipelineResult

                return PipelineResult(success=True, output_path=None)

        with patch("l16processor.cli.Pipeline", _FakePipeline):
            assert main(args) == 0
        return captured["config"]

    def _make_lri(self, tmp_path: Path) -> Path:
        lri = tmp_path / "photo.lri"
        lri.write_bytes(b"")
        return lri

    def test_infer_dng_from_path(self, tmp_path: Path) -> None:
        """Explicit .dng output path infers format='dng' without -f."""
        config = self._run_main([str(self._make_lri(tmp_path)), "out.dng"])
        assert config.output_format == "dng"
        assert config.output_path == Path("out.dng")

    def test_infer_exr_from_path(self, tmp_path: Path) -> None:
        config = self._run_main([str(self._make_lri(tmp_path)), "out.exr"])
        assert config.output_format == "exr"

    def test_infer_tiff_from_path(self, tmp_path: Path) -> None:
        config = self._run_main([str(self._make_lri(tmp_path)), "out.tiff"])
        assert config.output_format == "tiff"

    def test_infer_tif_from_path(self, tmp_path: Path) -> None:
        config = self._run_main([str(self._make_lri(tmp_path)), "out.tif"])
        assert config.output_format == "tiff"

    def test_infer_png_from_path(self, tmp_path: Path) -> None:
        config = self._run_main([str(self._make_lri(tmp_path)), "out.png"])
        assert config.output_format == "png"

    def test_jpg_path_keeps_ultrahdr(self, tmp_path: Path) -> None:
        """A .jpg output path keeps the default 'ultrahdr' format."""
        config = self._run_main([str(self._make_lri(tmp_path)), "out.jpg"])
        assert config.output_format == "ultrahdr"

    def test_jpeg_path_keeps_ultrahdr(self, tmp_path: Path) -> None:
        config = self._run_main([str(self._make_lri(tmp_path)), "out.jpeg"])
        assert config.output_format == "ultrahdr"

    def test_explicit_f_override_inference(self, tmp_path: Path) -> None:
        """Explicit -f jpeg wins over the .jpg suffix inference."""
        config = self._run_main([str(self._make_lri(tmp_path)), "out.jpg", "-f", "jpeg"])
        assert config.output_format == "jpeg"

    def test_explicit_f_override_inference_dng(self, tmp_path: Path) -> None:
        config = self._run_main([str(self._make_lri(tmp_path)), "out.jpg", "-f", "dng"])
        assert config.output_format == "dng"

    def test_default_output_path_from_format(self, tmp_path: Path) -> None:
        """Without an output path, the default is the input stem + format extension."""
        lri = tmp_path / "photo.lri"
        lri.write_bytes(b"")
        config = self._run_main([str(lri)])
        assert config.output_format == "ultrahdr"
        assert config.output_path == Path("photo.jpg")

    def test_batch_directory_processing(self, tmp_path: Path) -> None:
        """A directory input processes every .lri into the output directory."""
        in_dir = tmp_path / "inputs"
        in_dir.mkdir()
        (in_dir / "a.lri").write_bytes(b"")
        (in_dir / "b.lri").write_bytes(b"")
        (in_dir / "notes.txt").write_bytes(b"")
        out_dir = tmp_path / "outputs"

        captured: list = []

        class _FakePipeline:
            def __init__(self, config):
                captured.append(config)

            def set_progress_callback(self, cb):
                pass

            def run(self):
                from l16processor.pipeline import PipelineResult

                return PipelineResult(success=True, output_path=None)

        with patch("l16processor.cli.Pipeline", _FakePipeline):
            assert main([str(in_dir), str(out_dir)]) == 0

        assert len(captured) == 2
        assert captured[0].output_path == out_dir / "a.jpg"
        assert captured[1].output_path == out_dir / "b.jpg"
        assert captured[0].input_path == in_dir / "a.lri"
        assert captured[1].input_path == in_dir / "b.lri"

    def test_batch_directory_no_lri_files(self, tmp_path: Path) -> None:
        """A directory without .lri files returns error 1."""
        in_dir = tmp_path / "empty"
        in_dir.mkdir()
        with patch("l16processor.cli.Pipeline"):
            assert main([str(in_dir)]) == 1

    def test_batch_directory_failure_returns_1(self, tmp_path: Path) -> None:
        """A failed file in the batch makes main return 1."""
        in_dir = tmp_path / "inputs"
        in_dir.mkdir()
        (in_dir / "a.lri").write_bytes(b"")
        (in_dir / "b.lri").write_bytes(b"")

        state = {"n": 0}

        class _FakePipeline:
            def __init__(self, config):
                pass

            def set_progress_callback(self, cb):
                pass

            def run(self):
                from l16processor.pipeline import PipelineResult

                # First file succeeds, second fails
                state["n"] += 1
                n = state["n"]
                return PipelineResult(success=n == 1, error=None if n == 1 else "boom")

        with patch("l16processor.cli.Pipeline", _FakePipeline):
            assert main([str(in_dir)]) == 1

    def test_missing_input_returns_1(self) -> None:
        """Missing input file returns 1."""
        from l16processor.cli import main

        assert main(["nonexistent.lri"]) == 1


class TestCLIOptions:
    """Tests for various CLI options."""

    def test_no_bokeh(self) -> None:
        """Test no-bokeh flag."""
        parser = create_parser()
        args = parser.parse_args(["test.lri", "--no-bokeh"])
        assert args.no_bokeh is True

    def test_no_hdr(self) -> None:
        """Test no-hdr flag."""
        parser = create_parser()
        args = parser.parse_args(["test.lri", "--no-hdr"])
        assert args.no_hdr is True

    def test_export_depth(self) -> None:
        """Test export-depth argument."""
        parser = create_parser()
        args = parser.parse_args(["test.lri", "--export-depth", "depth.png"])
        assert str(args.export_depth) == "depth.png"

    def test_device(self) -> None:
        """Test device argument."""
        parser = create_parser()
        args = parser.parse_args(["test.lri", "--device", "cuda"])
        assert args.device == "cuda"

    def test_preview(self) -> None:
        """Test preview flag."""
        parser = create_parser()
        args = parser.parse_args(["test.lri", "--preview"])
        assert args.preview is True

    def test_splatting_and_geometry_flags(self) -> None:
        """Test new fusion, calibration, bundle adjustment, and 3DGS CLI flags."""
        parser = create_parser()
        args = parser.parse_args(
            [
                "test.lri",
                "--calib",
                "cal.lri",
                "--fusion-method",
                "gaussian_splat",
                "--bundle-adjust",
                "--epipolar-filter",
                "--splat-iters",
                "120",
                "--splat-scale",
                "2.0",
                "--export-ply",
                "out.ply",
                "--synthetic-aperture",
                "--aperture-samples",
                "12",
            ]
        )
        assert str(args.calib) == "cal.lri"
        assert args.fusion_method == "gaussian_splat"
        assert args.bundle_adjust is True
        assert args.epipolar_filter is True
        assert args.splat_iters == 120
        assert args.splat_scale == 2.0
        assert str(args.export_ply) == "out.ply"
        assert args.synthetic_aperture is True
        assert args.aperture_samples == 12

    def test_output_option_flag(self) -> None:
        """Test -o / --output flag alongside positional output."""
        parser = create_parser()
        args_short = parser.parse_args(["test.lri", "-o", "/tmp/out.jpg"])
        assert args_short.output_opt == Path("/tmp/out.jpg")
        assert args_short.output is None

        args_long = parser.parse_args(["test.lri", "--output", "/tmp/out2.tiff"])
        assert args_long.output_opt == Path("/tmp/out2.tiff")

        args_pos = parser.parse_args(["test.lri", "/tmp/pos.png"])
        assert args_pos.output == Path("/tmp/pos.png")
        assert args_pos.output_opt is None
