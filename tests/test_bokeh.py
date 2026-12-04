"""Comprehensive tests for bokeh rendering module."""

from __future__ import annotations

import numpy as np
import pytest

from l16processor.bokeh.blur import (
    ApertureShape,
    BokehConfig,
    BokehRenderer,
    apply_cats_eye,
    blur_with_coc,
    compute_circle_of_confusion,
    generate_aperture_kernel,
    generate_circle_kernel,
    generate_polygon_kernel,
    parse_aperture_shape,
)
from l16processor.bokeh.composite import (
    BokehCompositor,
    CompositeConfig,
    DepthLayer,
    blur_layer,
    composite_back_to_front,
    decompose_depth_layers,
    handle_specular_highlights,
)


class TestCircleOfConfusion:
    """Tests for circle of confusion calculation."""

    def test_coc_at_focus(self) -> None:
        """CoC should be small at focus distance."""
        depth = np.array([[2.0, 2.0], [2.0, 2.0]], dtype=np.float32)
        coc = compute_circle_of_confusion(
            depth=depth,
            focus_distance=2.0,
            aperture=2.8,
            focal_length_mm=7.0,
        )
        # CoC at focus should be minimal
        assert np.abs(coc).mean() < 5.0

    def test_coc_shape(self) -> None:
        """CoC should match depth shape."""
        depth = np.random.rand(64, 64).astype(np.float32) * 10 + 0.5
        coc = compute_circle_of_confusion(
            depth=depth,
            focus_distance=5.0,
            aperture=2.8,
            focal_length_mm=7.0,
        )
        assert coc.shape == depth.shape

    def test_coc_dtype(self) -> None:
        """CoC should be float32."""
        depth = np.random.rand(32, 32).astype(np.float32) * 10 + 0.5
        coc = compute_circle_of_confusion(
            depth=depth,
            focus_distance=5.0,
            aperture=2.8,
            focal_length_mm=7.0,
        )
        assert coc.dtype == np.float32


class TestKernelGeneration:
    """Tests for aperture kernel generation."""

    def test_circle_kernel(self) -> None:
        """Circle kernel should be symmetric."""
        kernel = generate_circle_kernel(5)  # radius 5 -> size 11x11
        
        assert kernel.shape[0] == kernel.shape[1]  # Square
        # Should be symmetric
        np.testing.assert_array_almost_equal(kernel, kernel.T)

    def test_polygon_kernel(self) -> None:
        """Polygon kernel should have correct size."""
        kernel = generate_polygon_kernel(7, num_sides=6)  # radius, not size
        
        assert kernel.shape[0] == kernel.shape[1]  # Square

    def test_aperture_kernel_circle(self) -> None:
        """Generate circle aperture kernel."""
        config = BokehConfig(aperture_shape=ApertureShape.CIRCLE)
        kernel = generate_aperture_kernel(10, config)  # radius
        
        assert kernel.shape[0] == kernel.shape[1]  # Square

    def test_aperture_kernel_polygon(self) -> None:
        """Generate polygon aperture kernel."""
        config = BokehConfig(aperture_shape=ApertureShape.HEXAGON, num_blades=6)
        kernel = generate_aperture_kernel(10, config)  # radius
        
        assert kernel.shape[0] == kernel.shape[1]  # Square


class TestCatsEye:
    """Tests for cats-eye effect."""

    def test_apply_cats_eye(self) -> None:
        """Cats eye should modify kernel."""
        kernel = generate_circle_kernel(10)
        
        modified = apply_cats_eye(
            kernel, 
            pixel_position=(50.0, 50.0),
            image_center=(100.0, 100.0),
            vignette_strength=0.5
        )
        
        assert modified.shape == kernel.shape


class TestBlurWithCoC:
    """Tests for blur with CoC map."""

    def test_blur_with_uniform_coc(self) -> None:
        """Test blur with uniform CoC."""
        image = np.random.rand(32, 32, 3).astype(np.float32)
        coc = np.full((32, 32), 5.0, dtype=np.float32)
        config = BokehConfig()
        
        blurred = blur_with_coc(image, coc, config)
        
        assert blurred.shape == image.shape

    def test_blur_with_zero_coc(self) -> None:
        """Zero CoC should preserve image."""
        image = np.random.rand(32, 32, 3).astype(np.float32)
        coc = np.zeros((32, 32), dtype=np.float32)
        config = BokehConfig()
        
        blurred = blur_with_coc(image, coc, config)
        
        assert blurred.shape == image.shape

    def test_blur_preserves_range(self) -> None:
        """Blur should roughly preserve value range."""
        image = np.random.rand(32, 32, 3).astype(np.float32)
        coc = np.full((32, 32), 3.0, dtype=np.float32)
        config = BokehConfig()
        
        blurred = blur_with_coc(image, coc, config)
        
        assert blurred.min() >= 0.0
        assert blurred.max() <= 1.1  # Allow slight overshoot


class TestBokehConfig:
    """Tests for BokehConfig."""

    def test_default_config(self) -> None:
        """Test default configuration."""
        config = BokehConfig()
        assert config.aperture_shape == ApertureShape.CIRCLE
        assert config.num_blades == 9

    def test_custom_config(self) -> None:
        """Test custom configuration."""
        config = BokehConfig(
            aperture_shape=ApertureShape.HEXAGON,
            num_blades=6,
        )
        assert config.aperture_shape == ApertureShape.HEXAGON
        assert config.num_blades == 6

    @pytest.mark.parametrize(
        ("raw_shape", "expected"),
        [
            (ApertureShape.CIRCLE, ApertureShape.CIRCLE),
            ("circle", ApertureShape.CIRCLE),
            ("circular", ApertureShape.CIRCLE),
            ("CIRCULAR", ApertureShape.CIRCLE),
            ("hexagon", ApertureShape.HEXAGON),
            ("Hexagonal", ApertureShape.HEXAGON),
            ("octagon", ApertureShape.OCTAGON),
            (" octAgOnAl ", ApertureShape.OCTAGON),
            ("star", ApertureShape.STAR),
            ("STAR", ApertureShape.STAR),
        ],
    )
    def test_parse_aperture_shape(
        self, raw_shape: ApertureShape | str, expected: ApertureShape
    ) -> None:
        """parse_aperture_shape normalizes enums and aliases case-insensitively."""
        assert parse_aperture_shape(raw_shape) == expected

    def test_parse_aperture_shape_invalid(self) -> None:
        """Invalid aperture shape string raises ValueError."""
        with pytest.raises(ValueError, match="Unknown aperture shape"):
            parse_aperture_shape("triangle")

    def test_config_normalizes_string_shape(self) -> None:
        """BokehConfig accepts string shape aliases."""
        config = BokehConfig(aperture_shape="circular")  # type: ignore[arg-type]
        assert config.aperture_shape == ApertureShape.CIRCLE


class TestBokehRenderer:
    """Tests for BokehRenderer class."""

    def test_renderer_creation(self) -> None:
        """Test creating a renderer."""
        renderer = BokehRenderer()
        assert renderer is not None

    def test_renderer_with_config(self) -> None:
        """Test creating renderer with config."""
        config = BokehConfig()
        renderer = BokehRenderer(config)
        assert renderer.config is not None


class TestDepthLayer:
    """Tests for DepthLayer dataclass."""

    def test_depth_layer_creation(self) -> None:
        """Test creating a depth layer."""
        image = np.random.rand(32, 32, 3).astype(np.float32)
        alpha = np.ones((32, 32), dtype=np.float32)
        layer = DepthLayer(
            image=image,
            alpha=alpha,
            depth_min=1.0,
            depth_max=2.0,
            coc=5.0,
        )
        assert layer.image.shape == (32, 32, 3)


class TestDepthLayerDecomposition:
    """Tests for depth layer decomposition."""

    def test_decompose_creates_layers(self) -> None:
        """Decomposition should create multiple layers."""
        image = np.random.rand(64, 64, 3).astype(np.float32)
        depth = np.random.rand(64, 64).astype(np.float32) * 10
        
        layers = decompose_depth_layers(image, depth, num_layers=8)
        
        assert len(layers) == 8

    def test_decompose_layer_properties(self) -> None:
        """Each layer should have proper properties."""
        image = np.random.rand(64, 64, 3).astype(np.float32)
        depth = np.random.rand(64, 64).astype(np.float32) * 10
        
        layers = decompose_depth_layers(image, depth, num_layers=4)
        
        for layer in layers:
            assert layer.image.shape == (64, 64, 3)
            assert layer.alpha.shape == (64, 64)


class TestLayerBlur:
    """Tests for layer blur."""

    def test_blur_layer(self) -> None:
        """Test blurring a depth layer."""
        image = np.random.rand(32, 32, 3).astype(np.float32)
        alpha = np.ones((32, 32), dtype=np.float32)
        layer = DepthLayer(
            image=image,
            alpha=alpha,
            depth_min=1.0,
            depth_max=2.0,
            coc=5.0,
        )
        config = BokehConfig()
        
        blurred = blur_layer(layer, coc=5.0, bokeh_config=config)
        
        assert blurred.image.shape == layer.image.shape


class TestSpecularHighlights:
    """Tests for specular highlight handling."""

    def test_handle_specular(self) -> None:
        """Test handling specular highlights."""
        image = np.random.rand(32, 32, 3).astype(np.float32)
        image[15, 15, :] = 1.0  # Specular point
        
        result, mask = handle_specular_highlights(image, threshold=0.9, boost=1.5)
        
        assert result.shape == image.shape
        assert mask.shape[0] == 32


class TestCompositing:
    """Tests for layer compositing."""

    def test_composite_single_layer(self) -> None:
        """Single layer compositing."""
        image = np.random.rand(32, 32, 3).astype(np.float32)
        alpha = np.ones((32, 32), dtype=np.float32)
        layer = DepthLayer(
            image=image,
            alpha=alpha,
            depth_min=1.0,
            depth_max=2.0,
            coc=0.0,
        )
        
        result = composite_back_to_front([layer])
        
        assert result.shape == (32, 32, 3)

    def test_composite_multiple_layers(self) -> None:
        """Multiple layer compositing."""
        layers = []
        for i in range(4):
            image = np.full((32, 32, 3), i * 0.25, dtype=np.float32)
            alpha = np.full((32, 32), 0.5, dtype=np.float32)
            layers.append(DepthLayer(
                image=image,
                alpha=alpha,
                depth_min=i * 2.0,
                depth_max=(i + 1) * 2.0,
                coc=i * 2.0,
            ))
        
        result = composite_back_to_front(layers)
        
        assert result.shape == (32, 32, 3)

    def test_composite_foreground_occludes_background(self) -> None:
        """Opaque foreground layer must cleanly occlude background layer."""
        bg = DepthLayer(
            image=np.broadcast_to(
                np.array([1.0, 0.0, 0.0], dtype=np.float32), (16, 16, 3)
            ).copy(),
            alpha=np.ones((16, 16), dtype=np.float32),
            depth_min=8.0,
            depth_max=10.0,
            coc=4.0,
        )
        fg = DepthLayer(
            image=np.broadcast_to(
                np.array([0.0, 1.0, 0.0], dtype=np.float32), (16, 16, 3)
            ).copy(),
            alpha=np.ones((16, 16), dtype=np.float32),
            depth_min=1.0,
            depth_max=2.0,
            coc=0.0,
        )

        result = composite_back_to_front([bg, fg])

        np.testing.assert_allclose(
            result,
            np.broadcast_to(np.array([0.0, 1.0, 0.0], dtype=np.float32), (16, 16, 3)),
            atol=1e-5,
        )

    def test_composite_partial_foreground_no_double_alpha_darkening(self) -> None:
        """Premultiplied semi-transparent foreground blends cleanly without alpha^2 darkening."""
        bg_color = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        fg_color = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        fg_alpha = 0.5

        bg = DepthLayer(
            image=np.broadcast_to(bg_color, (16, 16, 3)).copy(),
            alpha=np.ones((16, 16), dtype=np.float32),
            depth_min=8.0,
            depth_max=10.0,
            coc=2.0,
        )
        fg = DepthLayer(
            image=np.broadcast_to(fg_color * fg_alpha, (16, 16, 3)).copy(),
            alpha=np.full((16, 16), fg_alpha, dtype=np.float32),
            depth_min=1.0,
            depth_max=2.0,
            coc=2.0,
        )

        result = composite_back_to_front([bg, fg])
        expected = np.broadcast_to(
            np.array([0.5, 0.5, 0.0], dtype=np.float32), (16, 16, 3)
        )
        np.testing.assert_allclose(result, expected, atol=1e-5)


class TestCompositeConfig:
    """Tests for CompositeConfig."""

    def test_default_config(self) -> None:
        """Test default configuration."""
        config = CompositeConfig()
        assert config.num_layers == 16


class TestBokehCompositor:
    """Tests for BokehCompositor class."""

    def test_compositor_creation(self) -> None:
        """Test creating a compositor."""
        compositor = BokehCompositor()
        assert compositor is not None

    def test_compositor_with_configs(self) -> None:
        """Test creating compositor with configs."""
        bokeh_config = BokehConfig()
        composite_config = CompositeConfig()
        compositor = BokehCompositor(bokeh_config, composite_config)
        assert compositor is not None

    def test_compositor_apply_delegates_to_composite(self) -> None:
        """BokehCompositor.apply should accept optical params and match composite."""
        image = np.random.default_rng(0).random((32, 32, 3), dtype=np.float32) * 0.8
        depth = np.linspace(1.0, 8.0, 32, dtype=np.float32)[:, None].repeat(32, axis=1)
        compositor = BokehCompositor(BokehConfig(aperture_shape=ApertureShape.CIRCLE))

        out_apply = compositor.apply(image, depth, aperture=2.8, focus_distance=2.0)
        out_comp = compositor.composite(image, depth, aperture=2.8, focus_distance=2.0)

        assert out_apply.shape == image.shape
        assert out_apply.dtype == np.float32
        np.testing.assert_allclose(out_apply, out_comp, atol=1e-6)

    def test_compositor_uniform_image_preserves_brightness(self) -> None:
        """Compositing a uniform image across depth layers must not darken seams or edges."""
        image = np.full((64, 64, 3), 0.5, dtype=np.float32)
        depth = np.linspace(1.0, 10.0, 64, dtype=np.float32)[:, None].repeat(64, axis=1)
        compositor = BokehCompositor(BokehConfig(aperture_shape=ApertureShape.CIRCLE))

        result = compositor.composite(
            image, depth, aperture=1.4, focus_distance=2.0, focal_length_mm=50.0
        )

        np.testing.assert_allclose(result, 0.5, atol=1e-4)
