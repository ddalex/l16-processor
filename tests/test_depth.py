"""Comprehensive tests for depth estimation modules."""

from __future__ import annotations

import numpy as np
import pytest

from l16processor.core.types import DepthMap
from l16processor.depth.fusion import (
    DepthFusion,
    DepthFusionConfig,
    bilateral_filter_depth,
    compute_depth_confidence,
    reject_outliers,
    weighted_median_fusion,
)


class TestDepthMap:
    """Tests for DepthMap dataclass."""

    def test_depth_map_creation(self) -> None:
        """Test creating a DepthMap."""
        data = np.random.rand(64, 64).astype(np.float32) * 10
        depth = DepthMap(
            data=data,
            min_depth=0.5,
            max_depth=10.0,
        )
        assert depth.data.shape == (64, 64)
        assert depth.min_depth == 0.5
        assert depth.max_depth == 10.0

    def test_depth_map_with_confidence(self) -> None:
        """Test DepthMap with confidence map."""
        data = np.random.rand(32, 32).astype(np.float32) * 10
        conf = np.random.rand(32, 32).astype(np.float32)
        depth = DepthMap(
            data=data,
            min_depth=0.5,
            max_depth=10.0,
            confidence=conf,
        )
        assert depth.confidence is not None
        assert depth.confidence.shape == (32, 32)


class TestDepthConfidence:
    """Tests for depth confidence computation."""

    def test_confidence_shape(self) -> None:
        """Confidence should match depth shape."""
        depth = np.random.rand(64, 64).astype(np.float32) * 10
        
        confidence = compute_depth_confidence(depth)
        
        assert confidence.shape == depth.shape

    def test_confidence_range(self) -> None:
        """Confidence should be in [0, 1] range."""
        depth = np.random.rand(64, 64).astype(np.float32) * 10
        
        confidence = compute_depth_confidence(depth)
        
        assert confidence.min() >= 0.0
        assert confidence.max() <= 1.0

    def test_confidence_at_edges(self) -> None:
        """Confidence should be lower at depth discontinuities."""
        # Create depth with sharp edge
        depth = np.zeros((64, 64), dtype=np.float32)
        depth[:, :32] = 2.0
        depth[:, 32:] = 10.0
        
        confidence = compute_depth_confidence(depth)
        
        # Edge region should have lower confidence
        edge_conf = confidence[:, 30:34].mean()
        flat_conf = confidence[:, 10:20].mean()
        assert edge_conf <= flat_conf


class TestWeightedMedian:
    """Tests for weighted median fusion."""

    def test_weighted_median_shape(self) -> None:
        """Output should match input shape."""
        depths = [
            np.random.rand(32, 32).astype(np.float32) * 10,
            np.random.rand(32, 32).astype(np.float32) * 10,
        ]
        weights = [
            np.ones((32, 32), dtype=np.float32),
            np.ones((32, 32), dtype=np.float32),
        ]
        
        result = weighted_median_fusion(depths, weights)
        
        assert result.shape == (32, 32)

    def test_weighted_median_single_input(self) -> None:
        """Single input should return that input."""
        depth = np.random.rand(32, 32).astype(np.float32) * 10
        weight = np.ones((32, 32), dtype=np.float32)
        
        result = weighted_median_fusion([depth], [weight])
        
        np.testing.assert_array_almost_equal(result, depth)


class TestBilateralFilter:
    """Tests for bilateral filter depth."""

    def test_bilateral_shape(self) -> None:
        """Bilateral filtered depth should match input shape."""
        depth = np.random.rand(32, 32).astype(np.float32) * 10
        
        filtered = bilateral_filter_depth(depth)
        
        assert filtered.shape == depth.shape

    def test_bilateral_smoothing(self) -> None:
        """Bilateral filter should smooth noise."""
        # Create noisy depth
        depth = np.ones((32, 32), dtype=np.float32) * 5
        depth += np.random.rand(32, 32).astype(np.float32) * 0.5
        
        filtered = bilateral_filter_depth(depth)
        
        # Noise should be reduced
        assert filtered.std() <= depth.std()


class TestOutlierRejection:
    """Tests for outlier rejection."""

    def test_reject_outliers_list(self) -> None:
        """Reject outliers returns a list."""
        depths = [
            np.random.rand(32, 32).astype(np.float32) * 10,
            np.random.rand(32, 32).astype(np.float32) * 10,
            np.random.rand(32, 32).astype(np.float32) * 10,
        ]
        
        result = reject_outliers(depths)
        
        assert isinstance(result, list)
        assert len(result) == 3


class TestDepthFusionConfig:
    """Tests for DepthFusionConfig."""

    def test_default_config(self) -> None:
        """Test default configuration."""
        config = DepthFusionConfig()
        assert config.use_confidence_weighting is True
        assert config.use_edge_aware_fusion is True

    def test_custom_config(self) -> None:
        """Test custom configuration."""
        config = DepthFusionConfig(
            use_confidence_weighting=False,
            outlier_threshold=3.0,
        )
        assert config.use_confidence_weighting is False
        assert config.outlier_threshold == 3.0


class TestDepthFusionClass:
    """Tests for DepthFusion class."""

    def test_engine_creation(self) -> None:
        """Test creating a fusion engine."""
        engine = DepthFusion()
        assert engine.config is not None

    def test_engine_with_config(self) -> None:
        """Test creating engine with config."""
        config = DepthFusionConfig()
        engine = DepthFusion(config)
        assert engine.config is not None


class TestMonocularDepthEstimatorLoading:
    """Tests for MonocularDepthEstimator model loading and invocation."""

    def test_depth_anything_v2_loads_with_model_class_and_runs_callable(self) -> None:
        """Depth Anything V2 checkpoints load via DepthAnythingV2 class and callable LoadedModel."""
        from unittest.mock import MagicMock, patch

        import torch
        from depth_anything_v2.dpt import DepthAnythingV2

        from l16processor.depth.monocular import (
            DepthEstimationConfig,
            MonocularDepthEstimator,
        )

        called_shapes: list[tuple[int, ...]] = []

        class _FakeLoadedModel:
            def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
                called_shapes.append(tuple(tensor.shape))
                return torch.ones(
                    (1, tensor.shape[2], tensor.shape[3]), dtype=torch.float32
                )

        mock_loader = MagicMock()
        mock_loader.load_from_info.return_value = _FakeLoadedModel()

        estimator = MonocularDepthEstimator(
            DepthEstimationConfig(model_name="depth-anything-v2-base", device="cpu")
        )
        with patch("l16processor.depth.monocular.ModelLoader", return_value=mock_loader):
            depth = estimator.estimate(np.full((60, 80, 3), 0.5, dtype=np.float32))

        mock_loader.load_from_info.assert_called_once()
        _, kwargs = mock_loader.load_from_info.call_args
        assert kwargs["model_class"] is DepthAnythingV2
        assert kwargs["encoder"] == "vitb"
        assert kwargs["features"] == 128
        assert kwargs["out_channels"] == [96, 192, 384, 768]
        assert called_shapes
        assert called_shapes[0][2] % 14 == 0 and called_shapes[0][3] % 14 == 0
        assert depth.data.shape == (60, 80)
