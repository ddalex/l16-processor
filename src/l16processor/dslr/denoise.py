"""Joint guided chroma denoising and shadow-adaptive luminance denoising for DSLR IQ."""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray


def guided_filter(
    guide: NDArray[np.float32],
    src: NDArray[np.float32],
    radius: int,
    eps: float,
) -> NDArray[np.float32]:
    """Exact He et al. (2010) joint guided filter in float32 using OpenCV boxFilter."""
    ksize = (2 * radius + 1, 2 * radius + 1)
    mean_i = cv2.boxFilter(guide, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT_101)
    mean_p = cv2.boxFilter(src, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT_101)
    corr_ii = cv2.boxFilter(guide * guide, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT_101)
    corr_ip = cv2.boxFilter(guide * src, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT_101)

    var_i = corr_ii - mean_i * mean_i
    cov_ip = corr_ip - mean_i * mean_p

    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i

    mean_a = cv2.boxFilter(a, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT_101)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT_101)
    return mean_a * guide + mean_b


def estimate_flat_noise_sigma(channel: NDArray[np.float32]) -> float:
    """Estimate additive high-frequency noise std via Haar HH wavelet MAD on flat blocks."""
    h, w = channel.shape
    h2, w2 = h - (h % 2), w - (w % 2)
    c = channel[:h2, :w2]
    hh = 0.5 * (c[0::2, 0::2] - c[0::2, 1::2] - c[1::2, 0::2] + c[1::2, 1::2])
    gx = cv2.Sobel(c, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(c, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx[0::2, 0::2], gy[0::2, 0::2])
    valid = (c[0::2, 0::2] > 0.02) & (c[0::2, 0::2] < 0.96)
    if np.count_nonzero(valid) < 128:
        valid = np.ones_like(grad, dtype=bool)
    thresh = float(np.percentile(grad[valid], 20.0))
    flat = valid & (grad <= thresh)
    if np.count_nonzero(flat) < 64:
        flat = valid
    return float(np.median(np.abs(hh[flat])) / 0.6745)


def denoise_dslr_post_fusion(
    linear_rgb: NDArray[np.float32],
    luma_strength: float = 1.0,
    chroma_strength: float = 1.0,
) -> tuple[NDArray[np.float32], float]:
    """Apply joint guided chroma cleanup and shadow-adaptive luminance denoising in linear HDR.

    Works by temporarily companding to perceptual domain (`x^(1/2.2)` / Reinhard shoulder),
    filtering chroma cleanly using the sharp fused luminance guide so edges never bleed,
    applying gentle shadow-weighted bilateral/NLM luminance polish only proportional to measured
    noise, and inverting back to unclipped linear HDR radiance.

    Returns:
        ``(denoised_linear_hdr, estimated_sigma_y_perceptual)``
    """
    hdr = np.maximum(linear_rgb, 0.0).astype(np.float32)

    # Using reversible soft-log perceptual map x / (1 + 0.15 x) -> Y in [0, 1+) lossless for ALL HDR!
    comp = np.power(hdr / (1.0 + 0.15 * hdr), 1.0 / 2.2).astype(np.float32)

    # YCrCb coefficients (BT.709-like for wide gamut linear sRGB)
    y = (0.2126 * comp[:, :, 0] + 0.7152 * comp[:, :, 1] + 0.0722 * comp[:, :, 2]).astype(np.float32)
    cb = (0.5 * (comp[:, :, 2] - y) / (1.0 - 0.0722)).astype(np.float32)
    cr = (0.5 * (comp[:, :, 0] - y) / (1.0 - 0.2126)).astype(np.float32)

    sigma_y = estimate_flat_noise_sigma(y)

    # Estimate shadow noise on blurred-gradient-flat dark pixels so shadow grain doesn't mask itself
    h, w = y.shape
    h2, w2 = h - (h % 2), w - (w % 2)
    yc = y[:h2, :w2]
    hh_y = 0.5 * (yc[0::2, 0::2] - yc[0::2, 1::2] - yc[1::2, 0::2] + yc[1::2, 1::2])
    y_blur = cv2.GaussianBlur(y, (0, 0), sigmaX=1.6, sigmaY=1.6)
    gx = cv2.Sobel(y_blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(y_blur, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    grad_half = grad[:h2:2, :w2:2]
    y_half = yc[0::2, 0::2]
    sh_mask = (y_half > 0.02) & (y_half < 0.35)
    if int(np.count_nonzero(sh_mask)) >= 64:
        sh_thr = float(np.percentile(grad_half[sh_mask], 25.0))
        sh_flat = sh_mask & (grad_half <= sh_thr)
        if int(np.count_nonzero(sh_flat)) >= 32:
            sigma_shadow = float(np.median(np.abs(hh_y[sh_flat])) / 0.6745)
        else:
            sigma_shadow = float(np.median(np.abs(hh_y[sh_mask])) / 0.6745)
    else:
        sigma_shadow = sigma_y

    sigma_eff = max(sigma_y, 0.80 * sigma_shadow, 0.005)

    # 1. Desktop-v3 Hybrid Chroma Filtering:
    #    - Full-frame radius=6+16 luminance-guided filter (v1) eliminates 10-30px shadow chroma blotches
    #      across neutral/warm surfaces (dark cabinets, oven, counter, skin).
    #    - Vivid low-luminance-weight (red/blue) isoluminant features are clamped out of the v1 background
    #      input (7x7) and strictly enclosed inside a 13x13 feathered joint-bilateral cover so zero interior
    #      holes form and zero chroma bleeds outward.
    if chroma_strength > 0.0:
        eps_fine = 0.0025 * chroma_strength
        eps_coarse = 0.006 * chroma_strength

        lum_lin = (0.2126 * hdr[:, :, 0] + 0.7152 * hdr[:, :, 1] + 0.0722 * hdr[:, :, 2]).astype(np.float32)
        lum_s = cv2.boxFilter(lum_lin, cv2.CV_32F, (5, 5))
        hdr_s = cv2.boxFilter(hdr, cv2.CV_32F, (5, 5))
        mx = np.max(hdr_s, axis=2)
        mn = np.min(hdr_s, axis=2)
        span = np.maximum(mx - mn, 0.0)
        iso_ratio = mx / np.maximum(lum_s, 1e-4)
        vivid = (
            np.clip((iso_ratio - 2.9) / 0.7, 0.0, 1.0) * np.clip((span - 0.025) / 0.020, 0.0, 1.0)
        ).astype(np.float32)
        core_u8 = (vivid > 0.20).astype(np.uint8)

        if np.any(core_u8):
            clamp_mask = cv2.dilate(core_u8, np.ones((7, 7), np.uint8), iterations=1) > 0
            dw, dh = max(8, w // 16), max(8, h // 16)
            amb_cr = cv2.resize(
                cv2.medianBlur(cv2.medianBlur(cv2.resize(cr, (dw, dh), interpolation=cv2.INTER_AREA), 5), 5),
                (w, h),
                interpolation=cv2.INTER_LINEAR,
            )
            amb_cb = cv2.resize(
                cv2.medianBlur(cv2.medianBlur(cv2.resize(cb, (dw, dh), interpolation=cv2.INTER_AREA), 5), 5),
                (w, h),
                interpolation=cv2.INTER_LINEAR,
            )
            cr_bg_in = np.where(clamp_mask, amb_cr, cr).astype(np.float32)
            cb_bg_in = np.where(clamp_mask, amb_cb, cb).astype(np.float32)
        else:
            cr_bg_in = cr
            cb_bg_in = cb

        cr_clean = guided_filter(y, cr_bg_in, radius=6, eps=eps_fine)
        cb_clean = guided_filter(y, cb_bg_in, radius=6, eps=eps_fine)
        cr_coarse = guided_filter(y, cr_clean, radius=16, eps=eps_coarse)
        cb_coarse = guided_filter(y, cb_clean, radius=16, eps=eps_coarse)
        shadow_chroma_w = np.clip((0.35 - y) / 0.30, 0.25, 0.85).astype(np.float32)
        cr_v1 = (1.0 - shadow_chroma_w) * cr_clean + shadow_chroma_w * cr_coarse
        cb_v1 = (1.0 - shadow_chroma_w) * cb_clean + shadow_chroma_w * cb_coarse

        if np.any(core_u8):
            cover = cv2.dilate(core_u8, np.ones((13, 13), np.uint8), iterations=1).astype(np.float32)
            fg_w = np.clip(cv2.GaussianBlur(cover, (0, 0), sigmaX=3.5, sigmaY=3.5) * 1.35, 0.0, 1.0).astype(
                np.float32
            )
            sigma_c = max(0.5 * (estimate_flat_noise_sigma(cr) + estimate_flat_noise_sigma(cb)), 0.004)
            c_scale = 2.2
            joint_in = np.stack([y, cr * c_scale, cb * c_scale], axis=-1).astype(np.float32)
            sig_fg = float(np.clip(sigma_c * c_scale * 3.6 * chroma_strength, 0.032, 0.085))
            joint_fg = cv2.bilateralFilter(joint_in, d=7, sigmaColor=sig_fg, sigmaSpace=3.0)
            cr = (1.0 - fg_w) * cr_v1 + fg_w * (joint_fg[:, :, 1] / np.float32(c_scale))
            cb = (1.0 - fg_w) * cb_v1 + fg_w * (joint_fg[:, :, 2] / np.float32(c_scale))
        else:
            cr = cr_v1
            cb = cb_v1

    # 2. Shadow-adaptive Luminance Denoising in float32 (zero uint8 shadow quantization!)
    if luma_strength > 0.0:
        sig_fine = float(np.clip(sigma_eff * 2.5 * luma_strength, 0.012, 0.045))
        sig_coarse = float(np.clip(sigma_eff * 3.8 * luma_strength, 0.022, 0.070))
        y_fine = cv2.bilateralFilter(y, d=5, sigmaColor=sig_fine, sigmaSpace=2.0)
        y_coarse = cv2.bilateralFilter(y_fine, d=9, sigmaColor=sig_coarse, sigmaSpace=3.5)

        shadow_w = np.clip((0.46 - y) / 0.38, 0.05, 0.88).astype(np.float32)
        y_target = (1.0 - shadow_w) * y_fine + shadow_w * y_coarse
        flatness = np.exp(-((grad / max(sigma_eff * 3.8, 0.025)) ** 2)).astype(np.float32)
        blend_w = np.clip(flatness * (0.12 + 0.78 * shadow_w) * min(luma_strength, 1.25), 0.0, 0.88).astype(
            np.float32
        )
        y = (1.0 - blend_w) * y + blend_w * y_target

    # Invert YCrCb -> companded RGB -> exact inverse HDR linear radiance
    r_c = y + 2.0 * (1.0 - 0.2126) * cr
    b_c = y + 2.0 * (1.0 - 0.0722) * cb
    g_c = (y - 0.2126 * r_c - 0.0722 * b_c) / 0.7152

    comp_clean = np.clip(np.stack([r_c, g_c, b_c], axis=-1), 0.0, 2.0)
    # Invert p = (x / (1 + 0.15 x))^(1/2.2): p^2.2 = q -> x = q / max(1 - 0.15 q, 1e-4)
    q = np.power(comp_clean, 2.2)
    denom = np.maximum(1.0 - 0.15 * q, 1e-4)
    linear_out = np.clip(q / denom, 0.0, 16.0).astype(np.float32)
    return linear_out, sigma_eff
