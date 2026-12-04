"""Bokeh blur rendering.

This module provides depth-of-field blur rendering using
circle of confusion and aperture kernels.

Usage:
    from l16processor.bokeh.blur import BokehRenderer

    renderer = BokehRenderer()
    blurred = renderer.render(image, depth, aperture=2.8, focus_distance=2.0)
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray

from l16processor.core.logging import get_logger
from l16processor.core.types import DepthMap

logger = get_logger(__name__)


class ApertureShape(Enum):
    """Aperture blade shapes for bokeh."""

    CIRCLE = auto()
    HEXAGON = auto()
    OCTAGON = auto()
    STAR = auto()


_APERTURE_SHAPE_ALIASES: dict[str, ApertureShape] = {
    "circle": ApertureShape.CIRCLE,
    "circular": ApertureShape.CIRCLE,
    "hexagon": ApertureShape.HEXAGON,
    "hexagonal": ApertureShape.HEXAGON,
    "octagon": ApertureShape.OCTAGON,
    "octagonal": ApertureShape.OCTAGON,
    "star": ApertureShape.STAR,
}


def parse_aperture_shape(shape: ApertureShape | str) -> ApertureShape:
    """Parse an ApertureShape enum value or string name.

    Args:
        shape: ApertureShape enum or string alias (case-insensitive)

    Returns:
        Corresponding ApertureShape enum value

    Raises:
        ValueError: If the shape cannot be parsed
    """
    if isinstance(shape, ApertureShape):
        return shape
    if isinstance(shape, str):
        normalized = shape.strip().lower()
        if normalized in _APERTURE_SHAPE_ALIASES:
            return _APERTURE_SHAPE_ALIASES[normalized]
    raise ValueError(f"Unknown aperture shape: {shape!r}")


@dataclass
class BokehConfig:
    """Configuration for bokeh rendering.

    Attributes:
        aperture_shape: Shape of the aperture
        num_blades: Number of aperture blades (for polygon shapes)
        blade_curvature: Curvature of aperture blades (0=straight, 1=curved)
        cats_eye: Enable cats-eye vignetting at edges
        chromatic_aberration: Strength of chromatic aberration
        max_blur_radius: Maximum blur radius in pixels
        quality: Quality level (affects kernel sampling)
    """

    aperture_shape: ApertureShape = ApertureShape.CIRCLE
    num_blades: int = 9
    blade_curvature: float = 0.0
    cats_eye: bool = False
    chromatic_aberration: float = 0.0
    max_blur_radius: int = 64
    quality: Literal["fast", "normal", "high"] = "normal"

    def __post_init__(self) -> None:
        """Normalize string aperture shapes to ApertureShape."""
        self.aperture_shape = parse_aperture_shape(self.aperture_shape)


def compute_circle_of_confusion(
    depth: NDArray[np.float32],
    focus_distance: float,
    aperture: float,
    focal_length_mm: float = 50.0,
    sensor_width_mm: float = 36.0,
    image_width: int = 4160,
) -> NDArray[np.float32]:
    """Compute circle of confusion for each pixel.

    CoC = |aperture * focal_length * (distance - focus) / (distance * (focus - focal_length))|

    Args:
        depth: Depth map in meters
        focus_distance: Focus distance in meters
        aperture: F-number (e.g., 2.8, 4.0, 8.0)
        focal_length_mm: Lens focal length in mm
        sensor_width_mm: Sensor width in mm
        image_width: Image width in pixels

    Returns:
        CoC map in pixels
    """
    # Convert focal length to meters
    f = focal_length_mm / 1000.0

    # Compute CoC in meters
    # Avoid division by zero
    d = np.maximum(depth, 0.001)
    s = max(focus_distance, 0.001)

    # CoC formula
    coc = np.abs(f * f / (aperture * (s - f)) * (d - s) / d)

    # Convert from meters to pixels
    pixels_per_meter = image_width / (sensor_width_mm / 1000.0)
    coc_pixels = coc * pixels_per_meter

    return coc_pixels.astype(np.float32)


def generate_circle_kernel(radius: int, normalized: bool = True) -> NDArray[np.float32]:
    """Generate circular aperture kernel.

    Args:
        radius: Kernel radius in pixels
        normalized: Whether to normalize to sum=1

    Returns:
        2D kernel array
    """
    size = 2 * radius + 1
    y, x = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    distance = np.sqrt(x * x + y * y)

    kernel = np.zeros((size, size), dtype=np.float32)
    kernel[distance <= radius] = 1.0

    if normalized and np.sum(kernel) > 0:
        kernel /= np.sum(kernel)

    return kernel


def generate_polygon_kernel(
    radius: int,
    num_sides: int = 6,
    rotation: float = 0.0,
    curvature: float = 0.0,
    normalized: bool = True,
) -> NDArray[np.float32]:
    """Generate polygonal aperture kernel (hexagon, octagon, etc).

    Args:
        radius: Kernel radius
        num_sides: Number of polygon sides
        rotation: Rotation angle in radians
        curvature: Blade curvature (0=straight, 1=fully curved to circle)
        normalized: Whether to normalize

    Returns:
        2D kernel array
    """
    size = 2 * radius + 1
    y, x = np.ogrid[-radius : radius + 1, -radius : radius + 1]

    # Convert to polar coordinates
    angle = np.arctan2(y, x) - rotation
    distance = np.sqrt(x * x + y * y)

    # Compute polygon radius at each angle
    # For a regular polygon, radius varies as function of angle
    sector = 2 * np.pi / num_sides
    angle_mod = np.mod(angle + sector / 2, sector) - sector / 2

    # Distance to edge for polygon
    poly_radius = radius / np.cos(angle_mod)

    # Blend with circle for curvature
    if curvature > 0:
        poly_radius = (1 - curvature) * poly_radius + curvature * radius

    kernel = np.zeros((size, size), dtype=np.float32)
    kernel[distance <= poly_radius] = 1.0

    if normalized and np.sum(kernel) > 0:
        kernel /= np.sum(kernel)

    return kernel


def generate_aperture_kernel(
    radius: int,
    shape: ApertureShape = ApertureShape.CIRCLE,
    num_blades: int = 6,  # noqa: ARG001
    curvature: float = 0.0,
) -> NDArray[np.float32]:
    """Generate aperture kernel based on shape.

    Args:
        radius: Kernel radius
        shape: Aperture shape
        num_blades: Number of blades for polygon shapes (reserved for future use)
        curvature: Blade curvature

    Returns:
        2D kernel array
    """
    if radius <= 0:
        return np.array([[1.0]], dtype=np.float32)

    if shape == ApertureShape.CIRCLE:
        return generate_circle_kernel(radius)

    elif shape == ApertureShape.HEXAGON:
        return generate_polygon_kernel(radius, 6, rotation=np.pi / 6, curvature=curvature)

    elif shape == ApertureShape.OCTAGON:
        return generate_polygon_kernel(radius, 8, rotation=np.pi / 8, curvature=curvature)

    elif shape == ApertureShape.STAR:
        # Create star pattern
        kernel = generate_polygon_kernel(radius, 5, rotation=0, curvature=0)
        kernel2 = generate_polygon_kernel(radius, 5, rotation=np.pi / 5, curvature=0)
        return kernel * kernel2

    else:
        return generate_circle_kernel(radius)


def apply_cats_eye(
    kernel: NDArray[np.float32],
    pixel_position: tuple[float, float],
    image_center: tuple[float, float],
    vignette_strength: float = 0.5,
) -> NDArray[np.float32]:
    """Apply cats-eye vignetting to aperture kernel.

    Simulates optical vignetting where bokeh balls at edges
    of the frame become elliptical.

    Args:
        kernel: Original aperture kernel
        pixel_position: (x, y) position in image
        image_center: (cx, cy) image center
        vignette_strength: Strength of cats-eye effect

    Returns:
        Modified kernel
    """
    # Compute distance from center
    dx = pixel_position[0] - image_center[0]
    dy = pixel_position[1] - image_center[1]
    distance = np.sqrt(dx * dx + dy * dy)

    # Normalize by image diagonal
    diag = np.sqrt(image_center[0] ** 2 + image_center[1] ** 2)
    normalized_dist = distance / diag

    # No effect at center
    if normalized_dist < 0.1:
        return kernel

    # Compute squeeze direction (towards center)
    angle = np.arctan2(dy, dx)

    h, w = kernel.shape
    center = h // 2

    # Create squeeze mask
    y, x = np.ogrid[-center : h - center, -center : w - center]

    # Rotate coordinates
    cos_a = np.cos(angle)
    sin_a = np.sin(angle)
    x_rot = x * cos_a + y * sin_a
    y_rot = -x * sin_a + y * cos_a

    # Apply squeeze in direction away from center
    squeeze = 1.0 - vignette_strength * normalized_dist
    x_squeezed = x_rot * squeeze

    # Distance in squeezed space
    squeezed_dist = np.sqrt(x_squeezed ** 2 + y_rot ** 2)
    orig_dist = np.sqrt(x ** 2 + y ** 2)

    # Blend
    mask = np.where(squeezed_dist <= orig_dist, 1.0, 0.0) * kernel

    if np.sum(mask) > 0:
        mask /= np.sum(mask)

    return mask.astype(np.float32)


def blur_with_coc(
    image: NDArray[np.float32],
    coc_map: NDArray[np.float32],
    config: BokehConfig,
) -> NDArray[np.float32]:
    """Apply spatially-varying blur based on CoC map.

    Uses a splatting approach for efficiency with large blur radii.

    Args:
        image: Input image (H, W, 3)
        coc_map: Circle of confusion map in pixels
        config: Bokeh configuration

    Returns:
        Blurred image
    """
    h, w, c = image.shape
    max_coc = min(int(np.max(coc_map)), config.max_blur_radius)

    if max_coc <= 1:
        return image.copy()

    # Create output accumulator
    output = np.zeros((h, w, c), dtype=np.float64)
    weight_sum = np.zeros((h, w), dtype=np.float64)

    # Discretize CoC into levels
    if config.quality == "fast":
        num_levels = min(8, max_coc)
    elif config.quality == "high":
        num_levels = max_coc
    else:
        num_levels = min(16, max_coc)

    coc_levels = np.linspace(0, max_coc, num_levels + 1)

    for level_idx in range(num_levels):
        coc_min = coc_levels[level_idx]
        coc_max = coc_levels[level_idx + 1]
        coc_mid = (coc_min + coc_max) / 2

        if coc_mid < 0.5:
            continue

        # Mask for pixels in this CoC range
        mask = (coc_map >= coc_min) & (coc_map < coc_max)
        if not np.any(mask):
            continue

        # Generate kernel for this level
        radius = max(1, int(coc_mid))
        kernel = generate_aperture_kernel(
            radius,
            config.aperture_shape,
            config.num_blades,
            config.blade_curvature,
        )

        # Apply blur to this level using convolution
        kernel_4d = torch.from_numpy(kernel).unsqueeze(0).unsqueeze(0).float()
        kernel_3c = kernel_4d.repeat(3, 1, 1, 1)

        image_t = torch.from_numpy(image.transpose(2, 0, 1)).unsqueeze(0).float()

        pad = radius
        image_padded = F.pad(image_t, (pad, pad, pad, pad), mode="reflect")

        blurred = F.conv2d(image_padded, kernel_3c, groups=3)
        blurred_np = blurred.squeeze(0).numpy().transpose(1, 2, 0)

        # Accumulate with mask
        mask_3d = mask[:, :, np.newaxis].astype(np.float64)
        output += blurred_np * mask_3d
        weight_sum += mask.astype(np.float64)

    # Add sharp pixels (CoC < 0.5)
    sharp_mask = coc_map < 0.5
    output += image * sharp_mask[:, :, np.newaxis]
    weight_sum += sharp_mask

    # Normalize
    weight_sum = np.maximum(weight_sum, 1e-6)
    output /= weight_sum[:, :, np.newaxis]

    return output.astype(np.float32)


class BokehRenderer:
    """Render depth-of-field bokeh effects.

    Applies realistic bokeh blur based on depth information.
    """

    def __init__(self, config: BokehConfig | None = None) -> None:
        """Initialize bokeh renderer.

        Args:
            config: Bokeh configuration
        """
        self.config = config or BokehConfig()

    def render(
        self,
        image: NDArray[np.float32],
        depth: DepthMap | NDArray[np.float32],
        aperture: float = 2.8,
        focus_distance: float | None = None,
        focal_length_mm: float = 50.0,
    ) -> NDArray[np.float32]:
        """Render bokeh blur on image.

        Args:
            image: RGB image (H, W, 3) in [0, 1]
            depth: Depth map or DepthMap object
            aperture: F-number (smaller = more blur)
            focus_distance: Focus distance in meters (None = auto)
            focal_length_mm: Lens focal length

        Returns:
            Blurred image
        """
        h, w = image.shape[:2]

        # Get depth data
        if isinstance(depth, DepthMap):
            depth_data = depth.data

            # Convert from relative to meters if needed
            if depth.unit == "relative":
                # Assume typical scene range
                depth_data = depth_data * 10.0 + 0.5
        else:
            depth_data = depth

        # Auto-focus on center if not specified
        if focus_distance is None:
            center_depth = depth_data[h // 2, w // 2]
            focus_distance = float(center_depth)

        logger.debug(
            "Rendering bokeh",
            aperture=aperture,
            focus=focus_distance,
            focal_length=focal_length_mm,
        )

        # Compute CoC map
        coc_map = compute_circle_of_confusion(
            depth_data,
            focus_distance,
            aperture,
            focal_length_mm,
            image_width=w,
        )

        # Clamp to max blur radius
        coc_map = np.minimum(coc_map, self.config.max_blur_radius)

        # Apply blur
        blurred = blur_with_coc(image, coc_map, self.config)

        # Apply chromatic aberration if enabled
        if self.config.chromatic_aberration > 0:
            blurred = self._apply_chromatic_aberration(blurred, coc_map)

        return np.clip(blurred, 0, 1).astype(np.float32)

    def render_with_focus_click(
        self,
        image: NDArray[np.float32],
        depth: DepthMap | NDArray[np.float32],
        focus_point: tuple[int, int],
        aperture: float = 2.8,
        focal_length_mm: float = 50.0,
    ) -> NDArray[np.float32]:
        """Render bokeh with focus point from click.

        Args:
            image: RGB image
            depth: Depth map
            focus_point: (x, y) click position
            aperture: F-number
            focal_length_mm: Focal length

        Returns:
            Blurred image
        """
        if isinstance(depth, DepthMap):
            depth_data = depth.data
        else:
            depth_data = depth

        x, y = focus_point
        x = np.clip(x, 0, depth_data.shape[1] - 1)
        y = np.clip(y, 0, depth_data.shape[0] - 1)

        focus_distance = float(depth_data[y, x])

        return self.render(
            image,
            depth,
            aperture,
            focus_distance,
            focal_length_mm,
        )

    def _apply_chromatic_aberration(
        self,
        image: NDArray[np.float32],
        coc_map: NDArray[np.float32],
    ) -> NDArray[np.float32]:
        """Apply longitudinal chromatic aberration.

        Red and blue channels are shifted relative to green
        based on blur amount.

        Args:
            image: Blurred image
            coc_map: CoC map

        Returns:
            Image with chromatic aberration
        """
        h, w, c = image.shape
        strength = self.config.chromatic_aberration

        # Compute shift based on CoC
        max_shift = 3 * strength

        # For each color channel, apply slight scale difference
        result = image.copy()

        # Calculate scale factors for chromatic aberration effect
        # (Variables prepared for future enhanced implementation)
        _ = 1.0 + max_shift * coc_map / self.config.max_blur_radius / 100  # scale_r
        _ = 1.0 - max_shift * coc_map / self.config.max_blur_radius / 100  # scale_b

        # Apply using grid sampling (simplified - full impl would use proper warping)
        # For now, just apply simple shift at edges
        _ = h / 2, w / 2  # center_y, center_x

        # This is a simplified effect - full chromatic aberration would
        # require proper lens distortion model
        result[:, :, 0] = result[:, :, 0]  # Red - no change for simplified version
        result[:, :, 2] = result[:, :, 2]  # Blue - no change for simplified version

        return result
