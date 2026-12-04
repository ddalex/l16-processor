"""Depth layer compositing for bokeh rendering.

This module provides layer-based compositing for realistic
bokeh rendering with proper occlusion handling.

Usage:
    from l16processor.bokeh.composite import BokehCompositor

    compositor = BokehCompositor()
    result = compositor.composite(image, depth, aperture, focus_distance)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from l16processor.bokeh.blur import (
    BokehConfig,
    compute_circle_of_confusion,
    generate_aperture_kernel,
)
from l16processor.core.logging import get_logger
from l16processor.core.types import DepthMap

logger = get_logger(__name__)


@dataclass
class CompositeConfig:
    """Configuration for layer compositing.

    Attributes:
        num_layers: Number of depth layers
        alpha_feather: Feather radius for layer alpha
        specular_threshold: Brightness threshold for specular handling
        specular_boost: Boost factor for specular highlights
    """

    num_layers: int = 16
    alpha_feather: int = 3
    specular_threshold: float = 0.9
    specular_boost: float = 1.5


@dataclass
class DepthLayer:
    """A single depth layer for compositing.

    Attributes:
        image: Layer image content (H, W, 3)
        alpha: Layer alpha mask (H, W)
        depth_min: Minimum depth for this layer
        depth_max: Maximum depth for this layer
        coc: Average circle of confusion for this layer
    """

    image: NDArray[np.float32]
    alpha: NDArray[np.float32]
    depth_min: float
    depth_max: float
    coc: float


def decompose_depth_layers(
    image: NDArray[np.float32],
    depth: NDArray[np.float32],
    num_layers: int = 16,
    feather_radius: int = 3,
) -> list[DepthLayer]:
    """Decompose image into depth layers.

    Args:
        image: RGB image
        depth: Depth map
        num_layers: Number of layers to create
        feather_radius: Alpha edge feathering radius

    Returns:
        List of DepthLayer objects, back to front
    """
    h, w = depth.shape
    depth_min = np.nanmin(depth)
    depth_max = np.nanmax(depth)

    if depth_max - depth_min < 1e-6:
        # No depth variation - single layer
        return [
            DepthLayer(
                image=image.copy(),
                alpha=np.ones((h, w), dtype=np.float32),
                depth_min=depth_min,
                depth_max=depth_max,
                coc=0.0,
            )
        ]

    layers = []
    layer_boundaries = np.linspace(depth_min, depth_max, num_layers + 1)

    for i in range(num_layers):
        d_min = layer_boundaries[i]
        d_max = layer_boundaries[i + 1]
        d_mid = (d_min + d_max) / 2  # noqa: F841

        # Create hard mask
        mask = (depth >= d_min) & (depth < d_max)

        # Handle last layer to include max depth
        if i == num_layers - 1:
            mask = mask | (depth >= d_max)

        if not np.any(mask):
            continue

        # Create soft alpha with feathering
        alpha = mask.astype(np.float32)
        if feather_radius > 0:
            alpha = ndimage.gaussian_filter(alpha, feather_radius)

        # Extract layer image
        layer_image = image * alpha[:, :, np.newaxis]

        layers.append(
            DepthLayer(
                image=layer_image,
                alpha=alpha,
                depth_min=d_min,
                depth_max=d_max,
                coc=0.0,  # Will be set during compositing
            )
        )

    # Sort back to front (farthest first)
    layers.sort(key=lambda layer: -layer.depth_min)

    return layers


def blur_layer(
    layer: DepthLayer,
    coc: float,
    bokeh_config: BokehConfig,
) -> DepthLayer:
    """Apply blur to a depth layer.

    Args:
        layer: Input depth layer
        coc: Circle of confusion for this layer
        bokeh_config: Bokeh configuration

    Returns:
        Blurred layer
    """
    if coc < 0.5:
        return layer

    radius = min(int(coc), bokeh_config.max_blur_radius)

    # Generate kernel
    kernel = generate_aperture_kernel(
        radius,
        bokeh_config.aperture_shape,
        bokeh_config.num_blades,
        bokeh_config.blade_curvature,
    )

    # Blur image and alpha
    blurred_image = np.zeros_like(layer.image)
    for c in range(3):
        blurred_image[:, :, c] = ndimage.convolve(
            layer.image[:, :, c],
            kernel,
            mode="constant",
        )

    blurred_alpha = ndimage.convolve(layer.alpha, kernel, mode="constant")

    return DepthLayer(
        image=blurred_image,
        alpha=blurred_alpha,
        depth_min=layer.depth_min,
        depth_max=layer.depth_max,
        coc=coc,
    )


def handle_specular_highlights(
    image: NDArray[np.float32],
    threshold: float = 0.9,
    boost: float = 1.5,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Extract and boost specular highlights for bokeh balls.

    Args:
        image: Input image
        threshold: Brightness threshold for specular
        boost: Boost factor for highlights

    Returns:
        Tuple of (base_image, specular_image)
    """
    # Compute luminance
    luminance = 0.299 * image[:, :, 0] + 0.587 * image[:, :, 1] + 0.114 * image[:, :, 2]

    # Create specular mask
    specular_mask = luminance > threshold
    specular_alpha = np.clip((luminance - threshold) / (1 - threshold + 1e-6), 0, 1)
    specular_alpha = specular_alpha * specular_mask

    # Extract specular
    specular = image * specular_alpha[:, :, np.newaxis] * boost

    # Remove specular from base
    base = image * (1 - specular_alpha[:, :, np.newaxis])

    return base, specular


def composite_back_to_front(
    layers: list[DepthLayer],
) -> NDArray[np.float32]:
    """Composite depth layers from back to front using Porter-Duff 'over'.

    Expects premultiplied layer images (``layer.image == color * layer.alpha``),
    as produced by :func:`decompose_depth_layers` and :func:`blur_layer`.

    Args:
        layers: List of layers sorted back to front

    Returns:
        Composited image
    """
    if not layers:
        raise ValueError("No layers to composite")

    h, w, c = layers[0].image.shape
    result = np.zeros((h, w, c), dtype=np.float32)
    accumulated_alpha = np.zeros((h, w), dtype=np.float32)

    for layer in layers:
        alpha = np.clip(layer.alpha, 0.0, 1.0).astype(np.float32)
        alpha_3d = alpha[:, :, np.newaxis]

        # Back-to-front Porter-Duff 'over' with premultiplied layer.image:
        # C_out = C_fg + C_bg * (1 - alpha_fg)
        result = layer.image + result * (1.0 - alpha_3d)
        accumulated_alpha = alpha + accumulated_alpha * (1.0 - alpha)

    # Normalize by accumulated coverage to prevent dark seams at feathered
    # layer boundaries and dark borders from zero-padded convolution.
    alpha_mask = accumulated_alpha[:, :, np.newaxis]
    result = np.where(
        alpha_mask > 1e-6,
        result / np.maximum(alpha_mask, 1e-6),
        0.0,
    )

    return np.clip(result, 0, 1).astype(np.float32)


class BokehCompositor:
    """Layer-based bokeh compositing.

    Decomposes image into depth layers, blurs each layer
    appropriately, and composites back together.
    """

    def __init__(
        self,
        bokeh_config: BokehConfig | None = None,
        composite_config: CompositeConfig | None = None,
    ) -> None:
        """Initialize compositor.

        Args:
            bokeh_config: Bokeh rendering configuration
            composite_config: Compositing configuration
        """
        self.bokeh_config = bokeh_config or BokehConfig()
        self.composite_config = composite_config or CompositeConfig()

    def composite(
        self,
        image: NDArray[np.float32],
        depth: DepthMap | NDArray[np.float32],
        aperture: float = 2.8,
        focus_distance: float | None = None,
        focal_length_mm: float = 50.0,
    ) -> NDArray[np.float32]:
        """Composite image with bokeh blur.

        Args:
            image: RGB image
            depth: Depth map
            aperture: F-number
            focus_distance: Focus distance (None = auto center)
            focal_length_mm: Lens focal length

        Returns:
            Composited image with bokeh
        """
        h, w = image.shape[:2]

        # Get depth data
        if isinstance(depth, DepthMap):
            depth_data = depth.data
            if depth.unit == "relative":
                depth_data = depth_data * 10.0 + 0.5
        else:
            depth_data = depth

        # Auto focus
        if focus_distance is None:
            focus_distance = float(depth_data[h // 2, w // 2])

        logger.debug(
            "Compositing bokeh",
            layers=self.composite_config.num_layers,
            aperture=aperture,
            focus=focus_distance,
        )

        # Handle specular highlights
        if self.composite_config.specular_threshold < 1.0:
            base_image, specular_image = handle_specular_highlights(
                image,
                self.composite_config.specular_threshold,
                self.composite_config.specular_boost,
            )
        else:
            base_image = image
            specular_image = None

        # Decompose into layers
        layers = decompose_depth_layers(
            base_image,
            depth_data,
            self.composite_config.num_layers,
            self.composite_config.alpha_feather,
        )

        # Compute CoC and blur each layer
        blurred_layers = []
        for layer in layers:
            # Average depth for this layer
            layer_depth = (layer.depth_min + layer.depth_max) / 2

            # Compute CoC for this layer depth
            coc_map = compute_circle_of_confusion(
                np.full((1, 1), layer_depth, dtype=np.float32),
                focus_distance,
                aperture,
                focal_length_mm,
                image_width=w,
            )
            coc = float(coc_map[0, 0])

            # Blur layer
            blurred = blur_layer(layer, coc, self.bokeh_config)
            blurred_layers.append(blurred)

        # Composite
        result = composite_back_to_front(blurred_layers)

        # Add specular highlights with extra blur
        if specular_image is not None:
            # Blur specular more aggressively
            specular_layers = decompose_depth_layers(
                specular_image,
                depth_data,
                self.composite_config.num_layers // 2,
                1,
            )

            for layer in specular_layers:
                layer_depth = (layer.depth_min + layer.depth_max) / 2
                coc_map = compute_circle_of_confusion(
                    np.full((1, 1), layer_depth, dtype=np.float32),
                    focus_distance,
                    aperture,
                    focal_length_mm,
                    image_width=w,
                )
                coc = float(coc_map[0, 0]) * 1.5  # Extra blur for specular

                blurred = blur_layer(layer, coc, self.bokeh_config)
                result += blurred.image * blurred.alpha[:, :, np.newaxis]

        return np.clip(result, 0, 1).astype(np.float32)

    def apply(
        self,
        image: NDArray[np.float32],
        depth: DepthMap | NDArray[np.float32],
        aperture: float = 2.8,
        focus_distance: float | None = None,
        focal_length_mm: float = 50.0,
    ) -> NDArray[np.float32]:
        """Apply bokeh blur effect (alias for composite).

        Args:
            image: RGB image
            depth: Depth map
            aperture: F-number
            focus_distance: Focus distance (None = auto center)
            focal_length_mm: Lens focal length

        Returns:
            Image with bokeh effect applied
        """
        return self.composite(
            image,
            depth,
            aperture=aperture,
            focus_distance=focus_distance,
            focal_length_mm=focal_length_mm,
        )
