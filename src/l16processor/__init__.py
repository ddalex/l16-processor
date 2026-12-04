"""L16 Processor - Desktop application for reprocessing Light L16 photos.

This package provides tools for:
- Parsing LRI files from the Light L16 camera
- Neural depth estimation (monocular and stereo)
- Multi-view sensor fusion
- HDR processing and tone mapping
- Computational bokeh rendering
- Super-resolution enhancement
- High-quality image output

Usage:
    from l16processor import process_lri

    result = process_lri(
        "photo.lri",
        "photo.tiff",
        aperture=2.8,
        focus_distance=2.0,
    )

Or run the GUI:
    python -m l16processor.gui
"""

import os as _os

# Enable OpenCV's OpenEXR codec (scene-referred float exports); must be set before cv2 is imported.
_os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

__version__ = "0.1.0"

# Core exports
from l16processor.pipeline import (
    Pipeline,
    PipelineConfig,
    PipelineResult,
    process_lri,
)

__all__ = [
    "__version__",
    "Pipeline",
    "PipelineConfig",
    "PipelineResult",
    "process_lri",
]
