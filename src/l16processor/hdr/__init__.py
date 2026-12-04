"""HDR merging and tone mapping.

This module provides HDR image processing:
- Multi-exposure HDR merge
- Motion deghosting
- Various tone mapping operators (Reinhard, ACES, Filmic)

Usage:
    from l16processor.hdr import HDRMerge, ToneMapper

    merger = HDRMerge()
    hdr = merger.merge(images, exposure_times)

    mapper = ToneMapper()
    ldr = mapper.tonemap(hdr)
"""

from l16processor.hdr.extreme import (
    ExtremeBracketFrame,
    ExtremeHDRConfig,
    ExtremeHDRResult,
    ExtremeHDRStats,
    build_ultrahdr_gainmap_jpeg,
    fuse_extreme_hdr_linear,
    load_extreme_hdr_frames,
    process_extreme_hdr,
    resolve_hdr_input_paths,
    tonemap_extreme_hdr_local_agx,
)
from l16processor.hdr.merge import (
    HDRConfig,
    HDRMerge,
    apply_camera_response,
    compute_hdr_weight,
    detect_exposure_variation,
    detect_ghost_pixels,
    estimate_camera_response,
    estimate_exposure_times,
)
from l16processor.hdr.tonemap import (
    ToneMapConfig,
    ToneMapper,
    aces_tonemap,
    adjust_saturation,
    apply_gamma,
    filmic_tonemap,
    process_hdr,
    reinhard_global,
    reinhard_local,
)

__all__ = [
    # Merge
    "HDRMerge",
    "HDRConfig",
    "detect_exposure_variation",
    "estimate_exposure_times",
    "estimate_camera_response",
    "apply_camera_response",
    "compute_hdr_weight",
    "detect_ghost_pixels",
    # Tone mapping
    "ToneMapper",
    "ToneMapConfig",
    "reinhard_global",
    "reinhard_local",
    "aces_tonemap",
    "filmic_tonemap",
    "apply_gamma",
    "adjust_saturation",
    "process_hdr",
    # Extreme HDR
    "ExtremeHDRConfig",
    "ExtremeBracketFrame",
    "ExtremeHDRStats",
    "ExtremeHDRResult",
    "resolve_hdr_input_paths",
    "load_extreme_hdr_frames",
    "fuse_extreme_hdr_linear",
    "tonemap_extreme_hdr_local_agx",
    "build_ultrahdr_gainmap_jpeg",
    "process_extreme_hdr",
]
