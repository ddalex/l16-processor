"""Comprehensive tests for HDR processing module."""

from __future__ import annotations

import numpy as np
import pytest

from l16processor.hdr.merge import (
    HDRConfig,
    HDRMerge,
    compute_hdr_weight,
    detect_ghost_pixels,
    estimate_exposure_times,
)
from l16processor.hdr.tonemap import (
    ToneMapConfig,
    ToneMapper,
    aces_tonemap,
    adjust_saturation,
    apply_gamma,
    filmic_tonemap,
    reinhard_global,
    reinhard_local,
)


class TestHDRWeight:
    """Tests for HDR weight computation."""

    def test_weight_shape(self) -> None:
        """Weight should match input shape."""
        image = np.random.rand(32, 32).astype(np.float32)
        
        weight = compute_hdr_weight(image)
        
        assert weight.shape == image.shape

    def test_weight_midtone_high(self) -> None:
        """Midtones should have higher weight than extremes."""
        # Create images at different values
        dark = np.full(100, 0.05, dtype=np.float32)
        mid = np.full(100, 0.5, dtype=np.float32)
        bright = np.full(100, 0.95, dtype=np.float32)
        
        w_dark = compute_hdr_weight(dark)
        w_mid = compute_hdr_weight(mid)
        w_bright = compute_hdr_weight(bright)
        
        # Midtones should have highest average weight
        assert w_mid.mean() >= w_dark.mean()
        assert w_mid.mean() >= w_bright.mean()


class TestGhostDetection:
    """Tests for ghost pixel detection."""

    def test_detect_returns_list(self) -> None:
        """Ghost detection should return list of masks."""
        images = [
            np.random.rand(32, 32, 3).astype(np.float32),
            np.random.rand(32, 32, 3).astype(np.float32),
            np.random.rand(32, 32, 3).astype(np.float32),
        ]
        exposure_times = [0.25, 0.5, 1.0]
        
        ghosts = detect_ghost_pixels(images, exposure_times)
        
        assert isinstance(ghosts, list)
        assert len(ghosts) == 3


class TestExposureEstimation:
    """Tests for exposure time estimation."""

    def test_estimate_from_brightness(self) -> None:
        """Estimate exposure times from image brightness."""
        images = [
            np.full((32, 32, 3), 0.25, dtype=np.float32),  # Dark
            np.full((32, 32, 3), 0.5, dtype=np.float32),   # Medium
            np.full((32, 32, 3), 1.0, dtype=np.float32),   # Bright
        ]
        
        exposures = estimate_exposure_times(images)
        
        assert len(exposures) == 3


class TestHDRConfig:
    """Tests for HDRConfig."""

    def test_default_config(self) -> None:
        """Test default configuration."""
        config = HDRConfig()
        assert config is not None


class TestHDRMerge:
    """Tests for HDRMerge class."""

    def test_merge_creation(self) -> None:
        """Test creating an HDR merger."""
        merger = HDRMerge()
        assert merger is not None

    def test_merge_with_config(self) -> None:
        """Test creating merger with config."""
        config = HDRConfig()
        merger = HDRMerge(config)
        assert merger.config is not None


class TestReinhardGlobal:
    """Tests for Reinhard global tonemapping."""

    def test_tonemap_range(self) -> None:
        """Output should be in displayable range."""
        hdr = np.random.rand(32, 32, 3).astype(np.float32) * 100  # HDR values
        
        ldr = reinhard_global(hdr)
        
        assert ldr.min() >= 0.0
        assert ldr.max() <= 1.0

    def test_tonemap_shape_preserved(self) -> None:
        """Tonemapping should preserve shape."""
        hdr = np.random.rand(64, 64, 3).astype(np.float32) * 50
        
        ldr = reinhard_global(hdr)
        
        assert ldr.shape == hdr.shape


class TestReinhardLocal:
    """Tests for Reinhard local tonemapping."""

    def test_local_tonemap(self) -> None:
        """Test local tonemapping."""
        hdr = np.random.rand(32, 32, 3).astype(np.float32) * 100
        
        ldr = reinhard_local(hdr)
        
        assert ldr.min() >= 0.0
        assert ldr.max() <= 1.0


class TestFilmicTonemap:
    """Tests for filmic tonemapping."""

    def test_filmic_range(self) -> None:
        """Filmic output should be in displayable range."""
        hdr = np.random.rand(32, 32, 3).astype(np.float32) * 100
        
        ldr = filmic_tonemap(hdr)
        
        assert ldr.min() >= 0.0
        assert ldr.max() <= 1.0

    def test_filmic_monotonic(self) -> None:
        """Filmic should be monotonically increasing."""
        hdr = np.linspace(0, 10, 100).astype(np.float32)
        
        ldr = filmic_tonemap(hdr)
        
        # Monotonically increasing
        assert np.all(np.diff(ldr) >= -1e-6)


class TestACESTonemap:
    """Tests for ACES tonemapping."""

    def test_aces_range(self) -> None:
        """ACES output should be in displayable range."""
        hdr = np.random.rand(32, 32, 3).astype(np.float32) * 100
        
        ldr = aces_tonemap(hdr)
        
        assert ldr.min() >= 0.0
        assert ldr.max() <= 1.1  # ACES may slightly exceed 1.0


class TestGammaCorrection:
    """Tests for gamma correction."""

    def test_apply_gamma(self) -> None:
        """Test applying gamma."""
        linear = np.linspace(0, 1, 100).astype(np.float32)
        
        gamma = apply_gamma(linear, 2.2)
        
        # Gamma-corrected midtones should be brighter
        assert gamma[50] > linear[50]

    def test_gamma_identity(self) -> None:
        """Gamma 1.0 should be identity."""
        linear = np.linspace(0, 1, 100).astype(np.float32)
        
        result = apply_gamma(linear, 1.0)
        
        np.testing.assert_array_almost_equal(result, linear)


class TestSaturationAdjustment:
    """Tests for saturation adjustment."""

    def test_increase_saturation(self) -> None:
        """Increasing saturation should preserve shape."""
        image = np.random.rand(32, 32, 3).astype(np.float32)
        
        saturated = adjust_saturation(image, 1.5)
        
        assert saturated.shape == image.shape

    def test_zero_saturation(self) -> None:
        """Zero saturation should make grayscale."""
        image = np.array([[[1.0, 0.5, 0.0]]], dtype=np.float32)
        
        gray = adjust_saturation(image, 0.0)
        
        # All channels should be equal (grayscale)
        assert gray[0, 0, 0] == gray[0, 0, 1] == gray[0, 0, 2]


class TestToneMapConfig:
    """Tests for ToneMapConfig."""

    def test_default_config(self) -> None:
        """Test default configuration."""
        config = ToneMapConfig()
        assert config is not None


class TestToneMapper:
    """Tests for ToneMapper class."""

    def test_tonemapper_creation(self) -> None:
        """Test creating a tonemapper."""
        tonemapper = ToneMapper()
        assert tonemapper is not None

    def test_tonemapper_with_config(self) -> None:
        """Test creating tonemapper with config."""
        config = ToneMapConfig()
        tonemapper = ToneMapper(config)
        assert tonemapper.config is not None

    def test_tonemap_linear_clips_with_gamma_identity(self) -> None:
        """Linear method clips to [0, 1] and preserves values at gamma=1.0."""
        hdr = np.array([[[-0.25, 0.25, 0.5], [1.0, 1.75, 0.0]]], dtype=np.float32)
        tonemapper = ToneMapper(ToneMapConfig(method="linear", gamma=1.0))

        ldr = tonemapper.tonemap(hdr)

        expected = np.array([[[0.0, 0.25, 0.5], [1.0, 1.0, 0.0]]], dtype=np.float32)
        np.testing.assert_allclose(ldr, expected, atol=1e-6)

    def test_tonemap_linear_applies_output_gamma(self) -> None:
        """Linear method applies configured output gamma once."""
        hdr = np.full((8, 8, 3), 0.25, dtype=np.float32)
        tonemapper = ToneMapper(ToneMapConfig(method="linear"))

        ldr = tonemapper.tonemap(hdr)

        expected = np.float32(0.25 ** (1.0 / 2.2))
        np.testing.assert_allclose(ldr, expected, atol=1e-5)

    def test_tonemap_reinhard_default_key_non_black(self) -> None:
        """Default Reinhard config (key=0.18) maps linear midtones to non-black output."""
        hdr = np.full((16, 16, 3), 0.25, dtype=np.float32)
        tonemapper = ToneMapper(ToneMapConfig(method="reinhard"))

        ldr = tonemapper.tonemap(hdr)

        assert ldr.dtype == np.float32
        assert np.all(np.isfinite(ldr))
        assert ldr.mean() > 0.2
        assert ldr.max() <= 1.0
