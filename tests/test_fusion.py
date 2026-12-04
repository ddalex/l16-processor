"""Comprehensive tests for fusion module."""

from __future__ import annotations

import numpy as np
import pytest

from l16processor.fusion.alignment import (
    FlowAligner,
    FlowConfig,
    FlowField,
    warp_with_flow,
)
from l16processor.fusion.blending import (
    BlendConfig,
    BlendMode,
    ImageBlender,
    blend_median,
    blend_weighted,
    compensate_exposure,
    compute_exposure_weight,
    reject_outliers,
)
from l16processor.fusion.inpainting import (
    InpaintConfig,
    NeuralInpainter,
    blend_inpainted_region,
    dilate_mask,
    erode_mask,
    feather_mask,
    generate_disocclusion_mask,
)
from l16processor.fusion.engine import (
    FusionEngine,
    FusionEngineConfig,
)


class TestFlowWarping:
    """Tests for optical flow warping."""

    def test_warp_identity_flow(self) -> None:
        """Zero flow should return original image."""
        image = np.random.rand(32, 32, 3).astype(np.float32)
        flow = np.zeros((32, 32, 2), dtype=np.float32)
        
        warped = warp_with_flow(image, flow)
        
        np.testing.assert_array_almost_equal(warped, image, decimal=4)

    def test_warp_shape_preserved(self) -> None:
        """Warping should preserve image shape."""
        image = np.random.rand(64, 64, 3).astype(np.float32)
        flow = np.random.rand(64, 64, 2).astype(np.float32) * 2 - 1
        
        warped = warp_with_flow(image, flow)
        
        assert warped.shape == image.shape


class TestFlowField:
    """Tests for FlowField dataclass."""

    def test_flow_field_creation(self) -> None:
        """Test creating a flow field."""
        flow = np.random.rand(32, 32, 2).astype(np.float32)
        field = FlowField(flow=flow)
        
        assert field.flow.shape == (32, 32, 2)

    def test_flow_field_with_confidence(self) -> None:
        """Test flow field with confidence."""
        flow = np.random.rand(32, 32, 2).astype(np.float32)
        conf = np.ones((32, 32), dtype=np.float32)
        field = FlowField(flow=flow, confidence=conf)
        
        assert field.confidence is not None


class TestFlowConfig:
    """Tests for FlowConfig."""

    def test_default_config(self) -> None:
        """Test default configuration."""
        config = FlowConfig()
        assert config is not None


class TestFlowAligner:
    """Tests for FlowAligner class."""

    def test_aligner_creation(self) -> None:
        """Test creating an aligner."""
        aligner = FlowAligner()
        assert aligner is not None

    def test_aligner_with_config(self) -> None:
        """Test creating aligner with config."""
        config = FlowConfig()
        aligner = FlowAligner(config)
        assert aligner.config is not None


class TestBlendWeighted:
    """Tests for weighted blending."""

    def test_blend_two_images(self) -> None:
        """Test blending two images with equal weights."""
        img1 = np.full((32, 32, 3), 0.0, dtype=np.float32)
        img2 = np.full((32, 32, 3), 1.0, dtype=np.float32)
        w1 = np.ones((32, 32), dtype=np.float32)
        w2 = np.ones((32, 32), dtype=np.float32)
        
        blended = blend_weighted([img1, img2], [w1, w2])
        
        # Should be average
        np.testing.assert_array_almost_equal(blended, 0.5, decimal=4)

    def test_blend_with_zero_weight(self) -> None:
        """Image with zero weight should not contribute."""
        img1 = np.full((32, 32, 3), 1.0, dtype=np.float32)
        img2 = np.full((32, 32, 3), 0.0, dtype=np.float32)
        w1 = np.ones((32, 32), dtype=np.float32)
        w2 = np.zeros((32, 32), dtype=np.float32)
        
        blended = blend_weighted([img1, img2], [w1, w2])
        
        np.testing.assert_array_almost_equal(blended, 1.0, decimal=4)


class TestBlendMedian:
    """Tests for median blending."""

    def test_median_three_images(self) -> None:
        """Median of three images should pick middle."""
        img1 = np.full((32, 32, 3), 0.0, dtype=np.float32)
        img2 = np.full((32, 32, 3), 0.5, dtype=np.float32)
        img3 = np.full((32, 32, 3), 1.0, dtype=np.float32)
        
        blended = blend_median([img1, img2, img3])
        
        np.testing.assert_array_almost_equal(blended, 0.5, decimal=4)

    def test_median_outlier_rejection(self) -> None:
        """Outlier should be rejected by median."""
        img1 = np.full((32, 32, 3), 0.5, dtype=np.float32)
        img2 = np.full((32, 32, 3), 0.5, dtype=np.float32)
        img3 = np.full((32, 32, 3), 10.0, dtype=np.float32)  # Outlier
        
        blended = blend_median([img1, img2, img3])
        
        np.testing.assert_array_almost_equal(blended, 0.5, decimal=4)


class TestExposureCompensation:
    """Tests for exposure compensation."""

    def test_compensate_exposure(self) -> None:
        """Test exposure compensation."""
        image = np.full((32, 32, 3), 0.5, dtype=np.float32)
        
        brighter = compensate_exposure(image, 2.0)
        
        assert brighter.mean() > image.mean()

    def test_compute_exposure_weight(self) -> None:
        """Test exposure weight computation."""
        image = np.random.rand(32, 32, 3).astype(np.float32)
        
        weight = compute_exposure_weight(image)
        
        assert weight.shape == (32, 32)
        assert weight.min() >= 0
        assert weight.max() <= 1


class TestOutlierRejection:
    """Tests for outlier rejection."""

    def test_reject_outliers(self) -> None:
        """Test outlier rejection."""
        images = [
            np.full((32, 32, 3), 0.5, dtype=np.float32),
            np.full((32, 32, 3), 0.5, dtype=np.float32),
            np.full((32, 32, 3), 10.0, dtype=np.float32),  # Outlier
        ]
        
        weights = reject_outliers(images)
        
        assert len(weights) == 3


class TestBlendConfig:
    """Tests for BlendConfig."""

    def test_default_config(self) -> None:
        """Test default configuration."""
        config = BlendConfig()
        assert config.mode is not None

    def test_blend_modes(self) -> None:
        """Test blend mode enum."""
        assert BlendMode.WEIGHTED is not None


class TestImageBlender:
    """Tests for ImageBlender class."""

    def test_blender_creation(self) -> None:
        """Test creating a blender."""
        blender = ImageBlender()
        assert blender is not None

    def test_blender_with_config(self) -> None:
        """Test creating blender with config."""
        config = BlendConfig()
        blender = ImageBlender(config)
        assert blender.config is not None


class TestMaskOperations:
    """Tests for mask morphology operations."""

    def test_dilate_mask(self) -> None:
        """Test mask dilation."""
        mask = np.zeros((32, 32), dtype=np.uint8)
        mask[15:17, 15:17] = 1  # Small square
        
        dilated = dilate_mask(mask, iterations=2)
        
        assert dilated.sum() > mask.sum()

    def test_erode_mask(self) -> None:
        """Test mask erosion."""
        mask = np.ones((32, 32), dtype=np.uint8)
        mask[0:2, :] = 0  # Top edge
        
        eroded = erode_mask(mask, iterations=1)
        
        assert eroded.sum() < mask.sum()

    def test_feather_mask(self) -> None:
        """Test mask feathering."""
        mask = np.zeros((32, 32), dtype=np.uint8)
        mask[10:22, 10:22] = 1
        
        feathered = feather_mask(mask, feather_radius=3)
        
        # Edges should be soft
        assert feathered.dtype == np.float32


class TestBlendInpainted:
    """Tests for blending inpainted regions."""

    def test_blend_inpainted_region(self) -> None:
        """Test blending inpainted content."""
        original = np.random.rand(32, 32, 3).astype(np.float32)
        inpainted = np.random.rand(32, 32, 3).astype(np.float32)
        mask = np.zeros((32, 32), dtype=np.float32)
        mask[10:20, 10:20] = 1.0  # Region to inpaint
        
        result = blend_inpainted_region(original, inpainted, mask)
        
        assert result.shape == original.shape


class TestInpaintConfig:
    """Tests for InpaintConfig."""

    def test_default_config(self) -> None:
        """Test default configuration."""
        config = InpaintConfig()
        assert config is not None


class TestNeuralInpainter:
    """Tests for NeuralInpainter class."""

    def test_inpainter_creation(self) -> None:
        """Test creating an inpainter."""
        inpainter = NeuralInpainter()
        assert inpainter is not None


class TestFusionEngineConfig:
    """Tests for FusionEngineConfig."""

    def test_default_config(self) -> None:
        """Test default configuration."""
        config = FusionEngineConfig()
        assert config is not None


class TestFusionEngine:
    """Tests for FusionEngine class."""

    def test_engine_creation(self) -> None:
        """Test creating a fusion engine."""
        engine = FusionEngine()
        assert engine is not None

    def test_engine_with_config(self) -> None:
        """Test creating engine with config."""
        config = FusionEngineConfig()
        engine = FusionEngine(config)
        assert engine.config is not None
