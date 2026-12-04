"""Objective DSLR image quality metrics for evaluating L16 outputs."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np
from numpy.typing import NDArray


@dataclass
class DSLRQualityMetrics:
    """Quantitative quality metrics comparable against APS-C DSLR benchmarks."""

    flat_region_snr_db: float
    shadow_noise_std_u8: float
    chroma_noise_std_u8: float
    sharpness_tenengrad: float
    clip_white_pct: float
    crush_black_pct: float
    dynamic_range_p99_p1: float
    ghosting_edge_mae: float | None = None

    def to_dict(self) -> dict[str, float | None]:
        return asdict(self)


def _to_u8(image: NDArray[np.float32 | np.uint8]) -> NDArray[np.uint8]:
    if image.dtype == np.uint8:
        return image
    return np.clip(np.rint(image * 255.0), 0, 255).astype(np.uint8)


def evaluate_dslr_quality(
    image: NDArray[np.float32 | np.uint8],
    reference_single: NDArray[np.float32 | np.uint8] | None = None,
) -> DSLRQualityMetrics:
    """Measure flat-field luma/chroma noise, SNR, edge sharpness, and dynamic range."""
    u8 = _to_u8(image)
    f32 = u8.astype(np.float32)

    ycrcb = cv2.cvtColor(u8, cv2.COLOR_RGB2YCrCb).astype(np.float32)
    y = ycrcb[:, :, 0]
    cr = ycrcb[:, :, 1]
    cb = ycrcb[:, :, 2]

    # High-pass noise residuals via difference with 3x3 median/bilateral baseline
    # Using Laplacian / Haar HH wavelet subband for unbiased uncorrelated noise sigma
    hh_y = 0.5 * (y[0:-1:2, 0:-1:2] - y[0:-1:2, 1::2] - y[1::2, 0:-1:2] + y[1::2, 1::2])
    hh_cr = 0.5 * (cr[0:-1:2, 0:-1:2] - cr[0:-1:2, 1::2] - cr[1::2, 0:-1:2] + cr[1::2, 1::2])
    hh_cb = 0.5 * (cb[0:-1:2, 0:-1:2] - cb[0:-1:2, 1::2] - cb[1::2, 0:-1:2] + cb[1::2, 1::2])

    gx = cv2.Sobel(y, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(y, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    grad_half = grad[0:-1:2, 0:-1:2]

    # Exclude saturated borders/clipping when selecting genuine flat patches
    y_half = y[0:-1:2, 0:-1:2]
    valid_half = (y_half > 8.0) & (y_half < 248.0)
    if np.count_nonzero(valid_half) < 256:
        valid_half = np.ones_like(y_half, dtype=bool)

    flat_thresh = float(np.percentile(grad_half[valid_half], 15.0))
    flat_mask = valid_half & (grad_half <= flat_thresh)
    if np.count_nonzero(flat_mask) < 64:
        flat_mask = valid_half

    sigma_y = float(np.median(np.abs(hh_y[flat_mask])) / 0.6745)
    sigma_cr = float(np.median(np.abs(hh_cr[flat_mask])) / 0.6745)
    sigma_cb = float(np.median(np.abs(hh_cb[flat_mask])) / 0.6745)
    chroma_noise = 0.5 * (sigma_cr + sigma_cb)

    shadow_mask = valid_half & (y_half < 75.0) & (grad_half <= np.percentile(grad_half[valid_half], 30.0))
    if np.count_nonzero(shadow_mask) >= 64:
        shadow_noise = float(np.median(np.abs(hh_y[shadow_mask])) / 0.6745)
    else:
        shadow_noise = sigma_y

    snr_db = float(20.0 * np.log10(255.0 / max(sigma_y, 0.05)))

    # Tenengrad sharpness over textured top-30% gradient pixels
    tex_thresh = float(np.percentile(grad[2:-2, 2:-2], 70.0))
    tex_mask = np.zeros_like(grad, dtype=bool)
    tex_mask[2:-2, 2:-2] = grad[2:-2, 2:-2] >= tex_thresh
    sharpness = float(np.mean(grad[tex_mask])) if np.any(tex_mask) else 0.0

    clip_white_pct = float(np.mean(np.all(f32 >= 253.0, axis=2)) * 100.0)
    crush_black_pct = float(np.mean(np.all(f32 <= 2.0, axis=2)) * 100.0)
    p1, p99 = np.percentile(y, [1.0, 99.0])

    ghost_mae: float | None = None
    if reference_single is not None and reference_single.shape == u8.shape:
        ref_y = cv2.cvtColor(_to_u8(reference_single), cv2.COLOR_RGB2GRAY).astype(np.float32)
        edge_mask = np.zeros_like(grad, dtype=bool)
        edge_mask[4:-4, 4:-4] = grad[4:-4, 4:-4] > np.percentile(grad[4:-4, 4:-4], 85.0)
        if np.any(edge_mask):
            ghost_mae = float(np.mean(np.abs(y[edge_mask] - ref_y[edge_mask])))

    return DSLRQualityMetrics(
        flat_region_snr_db=round(snr_db, 2),
        shadow_noise_std_u8=round(shadow_noise, 3),
        chroma_noise_std_u8=round(chroma_noise, 3),
        sharpness_tenengrad=round(sharpness, 2),
        clip_white_pct=round(clip_white_pct, 3),
        crush_black_pct=round(crush_black_pct, 3),
        dynamic_range_p99_p1=round(float(p99 - p1), 2),
        ghosting_edge_mae=round(ghost_mae, 2) if ghost_mae is not None else None,
    )
