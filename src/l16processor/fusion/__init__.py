"""Multi-view fusion engine.

This module provides multi-view image fusion for the L16 camera:
- Optical flow alignment (RAFT)
- Depth-based warping
- Exposure-compensated blending
- Neural inpainting (LaMa)

Usage:
    from l16processor.fusion import FusionEngine

    engine = FusionEngine()
    result = engine.fuse_from_lri("image.lri")
"""

from l16processor.fusion.alignment import (
    FlowAligner,
    FlowConfig,
    FlowField,
    OpticalFlowEstimator,
    compute_occlusion_mask,
    warp_with_depth,
    warp_with_flow,
)
from l16processor.fusion.blending import (
    BlendConfig,
    BlendMode,
    ImageBlender,
    apply_color_correction,
    blend_laplacian,
    blend_median,
    blend_weighted,
    compensate_exposure,
    compute_exposure_weight,
    estimate_color_correction,
    estimate_exposure_ratio,
    reject_outliers,
)
from l16processor.fusion.engine import FusionEngine, FusionEngineConfig
from l16processor.fusion.inpainting import (
    InpaintConfig,
    NeuralInpainter,
    blend_inpainted_region,
    dilate_mask,
    erode_mask,
    feather_mask,
    generate_disocclusion_mask,
)
from l16processor.fusion.lens_correction import (
    L16LensProfiles,
    LensDistortionModel,
    create_undistortion_map,
    estimate_distortion_from_lines,
    undistort_batch,
    undistort_image,
    visualize_distortion,
)

__all__ = [
    # Engine
    "FusionEngine",
    "FusionEngineConfig",
    # Alignment
    "FlowAligner",
    "FlowConfig",
    "FlowField",
    "OpticalFlowEstimator",
    "warp_with_flow",
    "warp_with_depth",
    "compute_occlusion_mask",
    # Blending
    "ImageBlender",
    "BlendConfig",
    "BlendMode",
    "blend_weighted",
    "blend_median",
    "blend_laplacian",
    "compute_exposure_weight",
    "estimate_exposure_ratio",
    "compensate_exposure",
    "estimate_color_correction",
    "apply_color_correction",
    "reject_outliers",
    # Inpainting
    "NeuralInpainter",
    "InpaintConfig",
    "generate_disocclusion_mask",
    "blend_inpainted_region",
    "dilate_mask",
    "erode_mask",
    "feather_mask",
]
