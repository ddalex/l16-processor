"""Multi-view fusion engine.

This module provides multi-view image fusion for the L16 camera:
- Optical flow alignment (RAFT)
- Depth-based warping
- Exposure-compensated blending
- Neural inpainting (LaMa)
- Pure-CPU lens undistortion (`lens_correction`)

PyTorch-dependent submodules are imported lazily via PEP 562 ``__getattr__``
so CPU-only DSLR installs can import ``l16processor.fusion.lens_correction``
without requiring ``torch``.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

from l16processor.fusion.lens_correction import (
    L16LensProfiles,
    LensDistortionModel,
    create_undistortion_map,
    estimate_distortion_from_lines,
    undistort_batch,
    undistort_image,
    visualize_distortion,
)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # Engine
    "FusionEngine": ("l16processor.fusion.engine", "FusionEngine"),
    "FusionEngineConfig": ("l16processor.fusion.engine", "FusionEngineConfig"),
    # Alignment
    "FlowAligner": ("l16processor.fusion.alignment", "FlowAligner"),
    "FlowConfig": ("l16processor.fusion.alignment", "FlowConfig"),
    "FlowField": ("l16processor.fusion.alignment", "FlowField"),
    "OpticalFlowEstimator": ("l16processor.fusion.alignment", "OpticalFlowEstimator"),
    "warp_with_flow": ("l16processor.fusion.alignment", "warp_with_flow"),
    "warp_with_depth": ("l16processor.fusion.alignment", "warp_with_depth"),
    "compute_occlusion_mask": ("l16processor.fusion.alignment", "compute_occlusion_mask"),
    # Blending
    "ImageBlender": ("l16processor.fusion.blending", "ImageBlender"),
    "BlendConfig": ("l16processor.fusion.blending", "BlendConfig"),
    "BlendMode": ("l16processor.fusion.blending", "BlendMode"),
    "blend_weighted": ("l16processor.fusion.blending", "blend_weighted"),
    "blend_median": ("l16processor.fusion.blending", "blend_median"),
    "blend_laplacian": ("l16processor.fusion.blending", "blend_laplacian"),
    "compute_exposure_weight": ("l16processor.fusion.blending", "compute_exposure_weight"),
    "estimate_exposure_ratio": ("l16processor.fusion.blending", "estimate_exposure_ratio"),
    "compensate_exposure": ("l16processor.fusion.blending", "compensate_exposure"),
    "estimate_color_correction": ("l16processor.fusion.blending", "estimate_color_correction"),
    "apply_color_correction": ("l16processor.fusion.blending", "apply_color_correction"),
    "reject_outliers": ("l16processor.fusion.blending", "reject_outliers"),
    # Inpainting
    "NeuralInpainter": ("l16processor.fusion.inpainting", "NeuralInpainter"),
    "InpaintConfig": ("l16processor.fusion.inpainting", "InpaintConfig"),
    "generate_disocclusion_mask": ("l16processor.fusion.inpainting", "generate_disocclusion_mask"),
    "blend_inpainted_region": ("l16processor.fusion.inpainting", "blend_inpainted_region"),
    "dilate_mask": ("l16processor.fusion.inpainting", "dilate_mask"),
    "erode_mask": ("l16processor.fusion.inpainting", "erode_mask"),
    "feather_mask": ("l16processor.fusion.inpainting", "feather_mask"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        mod_name, attr_name = _LAZY_EXPORTS[name]
        return getattr(import_module(mod_name), attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    # Lens correction
    "L16LensProfiles",
    "LensDistortionModel",
    "create_undistortion_map",
    "estimate_distortion_from_lines",
    "undistort_batch",
    "undistort_image",
    "visualize_distortion",
    *_LAZY_EXPORTS.keys(),
]
