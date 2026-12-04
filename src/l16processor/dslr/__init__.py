"""DSLR-grade computational photography pipeline for Light L16."""

from l16processor.dslr.bayer_sr import multiview_ibp_refine_luminance
from l16processor.dslr.denoise import (
    denoise_dslr_post_fusion,
    estimate_flat_noise_sigma,
    guided_filter,
)
from l16processor.dslr.develop import (
    DSLRDevelopConfig,
    agx_filmic_tonemap,
    develop_dslr_look,
    wiener_deconvolve_linear,
)
from l16processor.dslr.fusion import DSLRFusionConfig, DSLRFusionStats, fuse_linear_multiview_dslr
from l16processor.dslr.metrics import DSLRQualityMetrics, evaluate_dslr_quality
from l16processor.dslr.raw_isp import (
    LinearSensorFrame,
    correct_lateral_ca_linear,
    demosaic_linear_ea,
    extract_linear_sensors,
    suppress_raw_hot_dead_pixels,
)

__all__ = [
    "DSLRDevelopConfig",
    "DSLRFusionConfig",
    "DSLRFusionStats",
    "DSLRQualityMetrics",
    "LinearSensorFrame",
    "agx_filmic_tonemap",
    "correct_lateral_ca_linear",
    "demosaic_linear_ea",
    "denoise_dslr_post_fusion",
    "develop_dslr_look",
    "estimate_flat_noise_sigma",
    "evaluate_dslr_quality",
    "extract_linear_sensors",
    "fuse_linear_multiview_dslr",
    "guided_filter",
    "multiview_ibp_refine_luminance",
    "suppress_raw_hot_dead_pixels",
    "wiener_deconvolve_linear",
]
