"""Image enhancement modules for L16 Processor.

This package contains neural network-based image enhancement models:
- DPED: Deep Photo Enhancer for DSLR-quality enhancement
- AutoWhite: Automatic white balance correction
"""

from l16processor.enhance.autowhite import (
    AutoWhiteConfig,
    auto_white_balance,
    auto_white_balance_gray_world,
)
from l16processor.enhance.dped import (
    DPEDConfig,
    DPEDEnhancer,
    DPEDGenerator,
    enhance_with_dped,
)

__all__ = [
    "AutoWhiteConfig",
    "auto_white_balance",
    "auto_white_balance_gray_world",
    "DPEDConfig",
    "DPEDEnhancer",
    "DPEDGenerator",
    "enhance_with_dped",
]
