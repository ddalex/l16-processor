"""Super-resolution enhancement.

This module provides image upscaling:
- Neural super-resolution (Real-ESRGAN)
- Multi-frame super-resolution using sub-pixel shifts
- Iterative back-projection refinement

Usage:
    from l16processor.superres import NeuralUpscaler

    upscaler = NeuralUpscaler()
    hr_image = upscaler.upscale(lr_image, scale=4)
"""

from l16processor.superres.multiframe import (
    MultiframeSR,
    MultiframeSRConfig,
    estimate_subpixel_shifts,
    iterative_back_projection,
    warp_to_hr_grid,
)
from l16processor.superres.neural import (
    NeuralUpscaler,
    RealESRGANUpscaler,
    UpscaleConfig,
)

__all__ = [
    # Neural
    "NeuralUpscaler",
    "RealESRGANUpscaler",
    "UpscaleConfig",
    # Multi-frame
    "MultiframeSR",
    "MultiframeSRConfig",
    "estimate_subpixel_shifts",
    "warp_to_hr_grid",
    "iterative_back_projection",
]
