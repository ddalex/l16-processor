"""Multi-view iterative back-projection luminance refinement for Bayer SR."""

import cv2
import numpy as np
from numpy.typing import NDArray


def multiview_ibp_refine_luminance(
    fused_rgb: NDArray[np.float32],
    obs_y_list: list[NDArray[np.float32]],
    obs_w_list: list[NDArray[np.float32]],
    psf_sigma: float = 0.70,
    iterations: int = 3,
    step_alpha: float = 0.55,
    max_delta_ratio: float = 0.25,
) -> NDArray[np.float32]:
    """Refine fused RGB luminance via multi-view IBP, preserving hue.

    Each IBP step simulates the sensor + resampling blur, accumulates the
    weighted multi-view residual, back-projects it, and updates the
    luminance with a damped step.
    """
    y = (
        0.2126 * fused_rgb[..., 0]
        + 0.7152 * fused_rgb[..., 1]
        + 0.0722 * fused_rgb[..., 2]
    ).astype(np.float32)

    if not obs_y_list or iterations <= 0 or step_alpha <= 0:
        return fused_rgb

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    lo = cv2.erode(y, kernel)
    hi = cv2.dilate(y, kernel)
    w_sum = np.maximum(np.sum(np.stack(obs_w_list), axis=0), 1e-6)

    y_cur = y.copy()
    for _ in range(iterations):
        y_sim = cv2.GaussianBlur(y_cur, (0, 0), sigmaX=psf_sigma, sigmaY=psf_sigma)
        err = np.zeros_like(y_sim)
        for w, obs_y in zip(obs_w_list, obs_y_list):
            err += w * (obs_y - y_sim)
        err /= w_sum
        bp = cv2.GaussianBlur(
            err, (0, 0), sigmaX=psf_sigma * 0.6, sigmaY=psf_sigma * 0.6
        )
        y_cur = y_cur + step_alpha * bp
        y_cur = np.clip(y_cur, lo * 0.95, hi * 1.05)
        max_delta = max_delta_ratio * np.maximum(y, 0.02)
        y_cur = np.clip(y_cur, y - max_delta, y + max_delta)
        y_cur = np.maximum(y_cur, 0.0)

    ratio = y_cur / np.maximum(y, 1e-6)
    ratio = np.where(y < 1e-4, 1.0, ratio)
    out = fused_rgb * ratio[..., None]
    return np.maximum(out, 0.0).astype(np.float32)
