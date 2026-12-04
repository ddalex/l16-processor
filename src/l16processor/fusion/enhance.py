"""Post-processing enhancements for fused images.

This module provides automatic color and contrast improvements,
operating entirely in float32 [0,1] with optional CUDA acceleration:
- Auto levels (stretch histogram to full range)
- Local contrast enhancement (unsharp mask on luminance)
- Saturation boost (lerp-based, no colorspace conversion)
- Shadow/highlight recovery
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray

from l16processor.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class EnhancementConfig:
    """Configuration for image enhancement.

    Attributes:
        auto_levels: Stretch histogram to use full [0,1] range
        auto_levels_clip: Percentile to clip for black/white point (0.1 = 0.1%)
        contrast_enhance: Apply local contrast enhancement
        contrast_strength: Strength of local contrast (0.0-1.0)
        contrast_radius: Gaussian blur radius for local contrast (pixels)
        saturation_boost: Boost color saturation (1.0 = no change, 1.2 = 20% boost)
        shadow_recovery: Lift shadows (0 = no change, 0.2 = moderate lift)
        highlight_recovery: Compress highlights (0 = no change, 0.2 = moderate)
        device: Torch device for GPU operations ("cuda" or "cpu")
    """
    auto_levels: bool = True
    auto_levels_clip: float = 0.1
    contrast_enhance: bool = True
    contrast_strength: float = 0.3
    contrast_radius: int = 64
    saturation_boost: float = 1.15
    shadow_recovery: float = 0.0
    highlight_recovery: float = 0.0
    device: str = "cuda"


def align_channels_ecc(img: NDArray[np.float32]) -> NDArray[np.float32]:
    """Correct Lateral Chromatic Aberration (LCA) by aligning channels.

    Uses ECC (Enhanced Correlation Coefficient) to align Red and Blue channels
    to the Green channel (reference). Restricts alignment to translation and
    scale (Affine Partial) to model radial magnification error.

    Args:
        img: RGB image float32 [0, 1]

    Returns:
        LCA-corrected image
    """
    if img.ndim != 3 or img.shape[2] != 3:
        return img

    h, w = img.shape[:2]

    # Extract channels
    b, g, r = cv2.split(img) # OpenCV split is efficient

    warp_mode = cv2.MOTION_AFFINE
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-5)

    corrected_channels = [b, g, r]

    for i, ch in enumerate([b, r]):
        out_idx = 0 if i == 0 else 2

        try:
            warp_matrix = np.eye(2, 3, dtype=np.float32)

            (_, warp_matrix) = cv2.findTransformECC(
                g, ch, warp_matrix, warp_mode, criteria, None, 5
            )

            aligned_ch = cv2.warpAffine(
                ch, warp_matrix, (w, h),
                flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REPLICATE
            )

            corrected_channels[out_idx] = aligned_ch
            logger.debug(f"Aligned channel {out_idx} (0=B, 2=R) to G")

        except cv2.error:
            logger.warning(f"ECC alignment failed for channel {out_idx}, keeping original")

    return cv2.merge(corrected_channels)


def auto_levels(
    img: NDArray[np.float32],
    clip_percent: float = 0.1,
) -> NDArray[np.float32]:
    """Stretch histogram to use full [0,1] dynamic range.

    Uses luminance-based scaling to preserve color relationships.

    Args:
        img: RGB image float32 [0, 1]
        clip_percent: Percentile to clip at black/white points

    Returns:
        Levels-adjusted image float32 [0, 1]
    """
    lum = 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]

    black = np.percentile(lum, clip_percent)
    white = np.percentile(lum, 100 - clip_percent)

    if white <= black:
        return img

    scale = 1.0 / (white - black)
    result = (img - black) * scale
    return np.clip(result, 0, 1).astype(np.float32)


def enhance_local_contrast(
    img: NDArray[np.float32],
    strength: float = 0.3,
    radius: int = 64,
    device: str = "cuda",
) -> NDArray[np.float32]:
    """Enhance local contrast using unsharp masking on luminance.

    Applies a large-radius Gaussian blur to the luminance channel, then
    boosts the difference between the original and blurred luminance.
    This achieves a similar perceptual effect to CLAHE while staying
    entirely in float32.

    Args:
        img: RGB image float32 [0, 1]
        strength: Enhancement strength (0.0 = none, 1.0 = full)
        radius: Gaussian blur radius in pixels
        device: Torch device

    Returns:
        Contrast-enhanced image float32 [0, 1]
    """
    if strength < 0.01:
        return img

    if not torch.cuda.is_available() and device == "cuda":
        device = "cpu"

    h, w = img.shape[:2]

    t = torch.from_numpy(img).to(device=device, dtype=torch.float32)
    # (H, W, 3) -> luminance (H, W)
    lum = 0.299 * t[:, :, 0] + 0.587 * t[:, :, 1] + 0.114 * t[:, :, 2]

    # Gaussian blur via conv2d: kernel size must be odd
    ksize = radius * 2 + 1
    # Create 1D Gaussian kernel
    sigma = radius / 3.0
    x = torch.arange(ksize, device=device, dtype=torch.float32) - radius
    kernel_1d = torch.exp(-0.5 * (x / sigma) ** 2)
    kernel_1d = kernel_1d / kernel_1d.sum()

    # Separable convolution: blur rows then columns
    lum_4d = lum.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
    # Horizontal pass
    k_h = kernel_1d.view(1, 1, 1, ksize)
    blurred = F.conv2d(lum_4d, k_h, padding=(0, radius))
    # Vertical pass
    k_v = kernel_1d.view(1, 1, ksize, 1)
    blurred = F.conv2d(blurred, k_v, padding=(radius, 0))
    blurred = blurred.squeeze(0).squeeze(0)  # (H, W)

    # Local detail = original luminance - blurred (low-frequency) luminance
    detail = lum - blurred

    # Boost detail and apply back to each channel proportionally
    # Avoid division by zero in dark areas
    lum_safe = lum.clamp(min=1e-6)
    boost = 1.0 + strength * detail / lum_safe

    result = t.clone()
    for c in range(3):
        result[:, :, c] = (t[:, :, c] * boost).clamp(0, 1)

    return result.cpu().numpy()


def boost_saturation(
    img: NDArray[np.float32],
    factor: float = 1.15,
    device: str = "cuda",
) -> NDArray[np.float32]:
    """Boost color saturation using lerp between grayscale and color.

    Args:
        img: RGB image float32 [0, 1]
        factor: Saturation multiplier (1.0 = no change)
        device: Torch device

    Returns:
        Saturation-boosted image float32 [0, 1]
    """
    if abs(factor - 1.0) < 0.01:
        return img

    if not torch.cuda.is_available() and device == "cuda":
        device = "cpu"

    t = torch.from_numpy(img).to(device=device, dtype=torch.float32)
    # Luminance as grayscale reference
    gray = (0.299 * t[:, :, 0] + 0.587 * t[:, :, 1] + 0.114 * t[:, :, 2]).unsqueeze(-1)

    # Lerp: result = gray + factor * (color - gray)
    result = gray + factor * (t - gray)
    result = result.clamp(0, 1)

    return result.cpu().numpy()


def adjust_shadows_highlights(
    img: NDArray[np.float32],
    shadow_amount: float = 0.0,
    highlight_amount: float = 0.0,
) -> NDArray[np.float32]:
    """Adjust shadow and highlight regions.

    Uses luminosity masking to selectively adjust dark and bright areas.

    Args:
        img: RGB image float32 [0, 1]
        shadow_amount: Shadow lift amount (0-1)
        highlight_amount: Highlight compression amount (0-1)

    Returns:
        Adjusted image float32 [0, 1]
    """
    if shadow_amount == 0 and highlight_amount == 0:
        return img

    result = img.copy()
    lum = 0.299 * result[:, :, 0] + 0.587 * result[:, :, 1] + 0.114 * result[:, :, 2]

    if shadow_amount > 0:
        shadow_mask = (1.0 - lum) ** 2
        for c in range(3):
            result[:, :, c] += shadow_amount * shadow_mask * (0.5 - result[:, :, c])

    if highlight_amount > 0:
        highlight_mask = lum ** 2
        for c in range(3):
            result[:, :, c] -= highlight_amount * highlight_mask * (result[:, :, c] - 0.5)

    return np.clip(result, 0, 1).astype(np.float32)


def enhance_image(
    img: NDArray[np.float32],
    config: EnhancementConfig | None = None,
) -> NDArray[np.float32]:
    """Apply full enhancement pipeline to image.

    All operations stay in float32 [0,1] throughout.

    Args:
        img: RGB image float32 [0, 1]
        config: Enhancement configuration

    Returns:
        Enhanced image float32 [0, 1]
    """
    if config is None:
        config = EnhancementConfig()

    result = np.clip(img, 0, 1).astype(np.float32)

    if config.auto_levels:
        logger.debug("Applying auto levels")
        result = auto_levels(result, config.auto_levels_clip)

    if config.shadow_recovery > 0 or config.highlight_recovery > 0:
        logger.debug("Applying shadow/highlight adjustment")
        result = adjust_shadows_highlights(
            result, config.shadow_recovery, config.highlight_recovery
        )

    if config.contrast_enhance:
        logger.debug("Applying local contrast enhancement")
        result = enhance_local_contrast(
            result, config.contrast_strength, config.contrast_radius, config.device
        )

    if config.saturation_boost != 1.0:
        logger.debug(f"Boosting saturation by {config.saturation_boost:.0%}")
        result = boost_saturation(result, config.saturation_boost, config.device)

    return result
