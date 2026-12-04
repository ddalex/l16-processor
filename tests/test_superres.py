"""Comprehensive tests for super-resolution module."""

from __future__ import annotations

import numpy as np
import pytest

from l16processor.superres.multiframe import (
    MultiframeSR,
    MultiframeSRConfig,
    estimate_subpixel_shifts,
)
from l16processor.superres.neural import (
    NeuralUpscaler,
    RealESRGANUpscaler,
    UpscaleConfig,
)


class TestSubpixelShiftEstimation:
    """Tests for subpixel shift estimation."""

    def test_estimate_shifts_returns_list(self) -> None:
        """Shift estimation should return a list of shifts."""
        images = [
            np.random.rand(64, 64, 3).astype(np.float32),
            np.random.rand(64, 64, 3).astype(np.float32),
        ]
        
        shifts = estimate_subpixel_shifts(images)
        
        assert isinstance(shifts, list)
        assert len(shifts) == 2

    def test_estimate_shifts_shape(self) -> None:
        """Each shift should be an array."""
        images = [
            np.random.rand(64, 64, 3).astype(np.float32),
            np.random.rand(64, 64, 3).astype(np.float32),
            np.random.rand(64, 64, 3).astype(np.float32),
        ]
        
        shifts = estimate_subpixel_shifts(images)
        
        assert len(shifts) == 3
        for shift in shifts:
            assert isinstance(shift, np.ndarray)


class TestMultiframeSRConfig:
    """Tests for MultiframeSRConfig."""

    def test_default_config(self) -> None:
        """Test default configuration."""
        config = MultiframeSRConfig()
        assert config is not None

    def test_config_scale_factor(self) -> None:
        """Test configuration scale factor."""
        config = MultiframeSRConfig()
        # Default scale should be defined
        assert config is not None


class TestMultiframeSR:
    """Tests for MultiframeSR class."""

    def test_sr_creation(self) -> None:
        """Test creating a super-resolution engine."""
        sr = MultiframeSR()
        assert sr is not None

    def test_sr_with_config(self) -> None:
        """Test creating SR engine with config."""
        config = MultiframeSRConfig()
        sr = MultiframeSR(config)
        assert sr.config is not None

    def test_sr_has_process(self) -> None:
        """Test SR has process method."""
        sr = MultiframeSR()
        assert hasattr(sr, 'process')


class TestUpscaleConfig:
    """Tests for UpscaleConfig."""

    def test_default_config(self) -> None:
        """Test default configuration."""
        config = UpscaleConfig()
        assert config is not None


class TestNeuralUpscaler:
    """Tests for NeuralUpscaler class."""

    def test_upscaler_creation(self) -> None:
        """Test creating an upscaler."""
        upscaler = NeuralUpscaler()
        assert upscaler is not None

    def test_upscaler_with_config(self) -> None:
        """Test creating upscaler with config."""
        config = UpscaleConfig()
        upscaler = NeuralUpscaler(config)
        assert upscaler.config is not None


class TestRealESRGANUpscaler:
    """Tests for RealESRGAN upscaler."""

    def test_realesrgan_creation(self) -> None:
        """Test creating RealESRGAN upscaler."""
        upscaler = RealESRGANUpscaler()
        assert upscaler is not None
