"""Depth estimation from multiple sensors.

This module provides depth estimation using:
- Monocular depth estimation (Depth Anything V2, MiDaS)
- Stereo depth estimation (CREStereo)
- Multi-source depth fusion

Usage:
    from l16processor.depth import DepthEstimator

    estimator = DepthEstimator()
    depth = estimator.estimate_from_lri("image.lri")
"""

from l16processor.depth.estimator import DepthEstimator, DepthEstimatorConfig
from l16processor.depth.fusion import (
    DepthFusion,
    DepthFusionConfig,
    align_depth_maps,
    bilateral_filter_depth,
    compute_depth_confidence,
    edge_aware_refinement,
    reject_outliers,
    weighted_median_fusion,
)
from l16processor.depth.monocular import (
    DepthAnythingV2Estimator,
    DepthEstimationConfig,
    MiDaSEstimator,
    MonocularDepthEstimator,
    postprocess_depth,
    preprocess_for_depth,
)
from l16processor.depth.stereo import (
    L16_BASELINES,
    StereoDepthConfig,
    StereoDepthEstimator,
    StereoPair,
    disparity_to_depth,
    rectify_stereo_pair,
    select_stereo_pairs,
)
from l16processor.depth.cuda_flow import (
    CUDAFlowConfig,
    compute_depth_from_sensors,
    compute_stereo_disparity_cuda,
    find_best_stereo_pair,
    stereo_depth_cuda,
    warp_image_with_flow,
)
from l16processor.depth.parallax import (
    DisplacementResult,
    block_match_displacement,
    displacement_to_depth as parallax_displacement_to_depth,
    optimize_depth_coarse_to_fine,
)
from l16processor.depth.plane_sweep import plane_sweep_multiscale
from l16processor.depth.depth_align import correct_depth_scales
from l16processor.depth.mvs_fusion import (
    MetricDepthConfig,
    MetricDepthResult,
    align_monocular_to_mvs,
    detect_disoccluded_secondary_points,
    estimate_fused_metric_depth,
    fuse_mvs_and_monocular,
)

__all__ = [
    # Main estimator
    "DepthEstimator",
    "DepthEstimatorConfig",
    # Monocular
    "MonocularDepthEstimator",
    "DepthAnythingV2Estimator",
    "MiDaSEstimator",
    "DepthEstimationConfig",
    "preprocess_for_depth",
    "postprocess_depth",
    # Stereo
    "StereoDepthEstimator",
    "StereoDepthConfig",
    "StereoPair",
    "disparity_to_depth",
    "select_stereo_pairs",
    "rectify_stereo_pair",
    "L16_BASELINES",
    # CUDA stereo (fast, no neural nets)
    "CUDAFlowConfig",
    "compute_depth_from_sensors",
    "compute_stereo_disparity_cuda",
    "find_best_stereo_pair",
    "stereo_depth_cuda",
    "warp_image_with_flow",
    # Parallax stereo depth
    "DisplacementResult",
    "block_match_displacement",
    "parallax_displacement_to_depth",
    "optimize_depth_coarse_to_fine",
    # Plane-sweep multi-view stereo
    "plane_sweep_multiscale",
    # Cross-camera depth scale correction
    "correct_depth_scales",
    # Hybrid MVS + monocular metric depth fusion
    "MetricDepthConfig",
    "MetricDepthResult",
    "align_monocular_to_mvs",
    "detect_disoccluded_secondary_points",
    "estimate_fused_metric_depth",
    "fuse_mvs_and_monocular",
    # Fusion
    "DepthFusion",
    "DepthFusionConfig",
    "align_depth_maps",
    "compute_depth_confidence",
    "weighted_median_fusion",
    "reject_outliers",
    "bilateral_filter_depth",
    "edge_aware_refinement",
]
