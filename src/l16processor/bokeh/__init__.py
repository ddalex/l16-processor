"""Bokeh rendering and depth-of-field effects.

This module provides depth-of-field blur rendering:
- Circle of confusion calculation
- Aperture kernel generation
- Spatially-varying blur
- Layer-based compositing with specular handling

Usage:
    from l16processor.bokeh import BokehRenderer

    renderer = BokehRenderer()
    blurred = renderer.render(image, depth, aperture=2.8, focus_distance=2.0)
"""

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

__all__ = [
    # Renderer
    "BokehRenderer",
    "BokehConfig",
    "ApertureShape",
    "parse_aperture_shape",
    # Blur
    "compute_circle_of_confusion",
    "generate_aperture_kernel",
    "generate_circle_kernel",
    "generate_polygon_kernel",
    "apply_cats_eye",
    "blur_with_coc",
    # Compositor
    "BokehCompositor",
    "CompositeConfig",
    "DepthLayer",
    "decompose_depth_layers",
    "blur_layer",
    "handle_specular_highlights",
    "composite_back_to_front",
]
