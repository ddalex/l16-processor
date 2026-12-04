"""Nikon D90 / Pro DSLR color grading, AgX filmic tone curve, clarity & micro-sharpening."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from l16processor.dslr.denoise import denoise_dslr_post_fusion, guided_filter
from l16processor.dslr.raw_isp import correct_lateral_ca_linear
from l16processor.lri.color_science import linear_to_srgb_gamma

# AgX-inspired subtle inset & outset matrices (pulls saturated highlights smoothly toward white,
# preventing harsh primary/magenta clipping just like DSLR Picture Control / Lightroom Film curves)
_AGX_INSET = np.array(
    [
        [0.85662715, 0.09512124, 0.04825161],
        [0.13731897, 0.76124199, 0.10143904],
        [0.11189821, 0.07679942, 0.81130237],
    ],
    dtype=np.float32,
)
_AGX_OUTSET = np.linalg.inv(_AGX_INSET).astype(np.float32)


@dataclass
class DSLRDevelopConfig:
    """Parameters controlling DSLR final develop & tone finishing."""

    auto_exposure: bool = True
    target_midtone: float = 0.145
    exposure_ev: float = 0.0
    wb_polish: bool = True
    wb_clamp: float = 0.09
    luma_denoise_strength: float = 1.15
    chroma_denoise_strength: float = 1.2
    clarity: float = 0.10
    vibrance: float = 1.08
    sharpen_amount: float = 0.28
    sharpen_sigma: float = 0.75
    enable_psf_deconv: bool = True
    psf_sigma: float = 0.65
    psf_nsr: float = 0.018
    psf_strength: float = 0.40
    enable_lateral_ca: bool = True


def _auto_wb_polish(linear_rgb: NDArray[np.float32], max_shift: float = 0.14) -> NDArray[np.float32]:
    """Conservative Gray-World + bright-neutral residual WB trim without killing scene mood."""
    y = 0.2126 * linear_rgb[:, :, 0] + 0.7152 * linear_rgb[:, :, 1] + 0.0722 * linear_rgb[:, :, 2]
    max_c = np.max(linear_rgb, axis=2)
    min_c = np.min(linear_rgb, axis=2)
    chroma = (max_c - min_c) / np.maximum(max_c, 1e-4)

    # Sample near-neutral well-exposed surfaces (excluding saturated/very dark pixels)
    neutral = (y > 0.08) & (y < 0.90) & (chroma < 0.30)
    if int(np.count_nonzero(neutral)) < 1000:
        neutral = (y > 0.04) & (y < 0.95)
    if int(np.count_nonzero(neutral)) < 100:
        return linear_rgb

    rm = float(np.median(linear_rgb[:, :, 0][neutral]))
    gm = float(np.median(linear_rgb[:, :, 1][neutral]))
    bm = float(np.median(linear_rgb[:, :, 2][neutral]))
    if rm < 1e-4 or gm < 1e-4 or bm < 1e-4:
        return linear_rgb

    gr = float(np.clip(gm / rm, 1.0 - max_shift, 1.0 + max_shift))
    gb = float(np.clip(gm / bm, 1.0 - max_shift, 1.0 + max_shift))
    gains = np.array([gr, 1.0, gb], dtype=np.float32).reshape(1, 1, 3)
    return (linear_rgb * gains).astype(np.float32)


def _auto_exposure_scale(linear_rgb: NDArray[np.float32], target_mid: float = 0.145) -> float:
    """Scene-referred log-average + highlight-preserving matrix exposure normalization."""
    y = 0.2126 * linear_rgb[:, :, 0] + 0.7152 * linear_rgb[:, :, 1] + 0.0722 * linear_rgb[:, :, 2]
    valid = y[y > 1e-4]
    if valid.size == 0:
        return 1.0
    log_avg_all = float(np.exp(np.mean(np.log(np.clip(valid, 1e-4, 4.0)))))
    # When a large sky region is clipped (>= 0.92), anchor metering toward unclipped foreground
    # while keeping high-key daylight scenes naturally bright.
    unclipped = valid[valid < 0.92]
    if unclipped.size >= 0.15 * valid.size and (1.0 - unclipped.size / valid.size) > 0.25:
        log_avg_fg = float(np.exp(np.mean(np.log(np.clip(unclipped, 1e-4, 4.0)))))
        log_avg = 0.50 * log_avg_fg + 0.50 * log_avg_all
    else:
        log_avg = log_avg_all
    p99 = float(np.percentile(valid, 99.0))
    scale = target_mid / max(log_avg, 1e-3)
    # Preserve overcast clouds in SDR daylight while accommodating true HDR highlights
    max_p99 = 1.15 if p99 <= 1.0 else 2.1
    if p99 * scale > max_p99:
        scale = min(scale, max_p99 / max(p99, 1e-3))
    return float(np.clip(scale, 0.35, 1.65))


def agx_filmic_tonemap(linear_rgb: NDArray[np.float32]) -> NDArray[np.float32]:
    """Filmic DSLR tone curve with inset highlight desaturation and smooth S-curve."""
    hdr = np.maximum(linear_rgb, 0.0).astype(np.float32)
    h, w, _ = hdr.shape

    # Inset into working gamut before non-linear curve (gives natural DSLR specular roll-off)
    inset = np.maximum(hdr.reshape(-1, 3) @ _AGX_INSET.T, 1e-6).reshape(h, w, 3)

    # Log2 shaper centered at 18% grey (EV -10 to +4.5 relative to 0.18)
    min_ev = -10.0
    max_ev = 4.5
    ev = np.clip(np.log2(inset / 0.18), min_ev, max_ev)
    x = (ev - min_ev) / (max_ev - min_ev)

    # S-curve in log domain with clean toe & rolled shoulder anchored at 18% grey -> ~0.46 sRGB
    pivot = (0.0 - min_ev) / (max_ev - min_ev)
    k_slope = 2.28
    num = np.power(x, k_slope)
    den = num + np.power(np.maximum(1.0 - x, 0.0) * (pivot / (1.0 - pivot)), k_slope)
    curved = np.where(den > 1e-8, num / den, 0.0).astype(np.float32)

    # Invert display sRGB slightly before outset, blend softly toward neutral highlights
    lin_shaped = np.where(
        curved <= 0.04045,
        curved / 12.92,
        np.power((curved + 0.055) / 1.055, 2.4),
    ).astype(np.float32)

    out_lin = np.clip(lin_shaped.reshape(-1, 3) @ _AGX_OUTSET.T, 0.0, 1.0).reshape(h, w, 3)
    return linear_to_srgb_gamma(out_lin)


def _apply_vibrance_oklab_approx(srgb: NDArray[np.float32], vibrance: float) -> NDArray[np.float32]:
    """Subtle vibrance boost targeting low/medium saturation colors without blowing reds/oranges."""
    if abs(vibrance - 1.0) < 0.01:
        return srgb
    y = (0.2126 * srgb[:, :, 0] + 0.7152 * srgb[:, :, 1] + 0.0722 * srgb[:, :, 2])[:, :, None]
    mx = np.max(srgb, axis=2, keepdims=True)
    mn = np.min(srgb, axis=2, keepdims=True)
    sat = (mx - mn) / np.maximum(mx, 1e-4)
    # Attenuate boost for already saturated hues AND very dark noisy shadows
    luma_gate = np.clip(y / 0.12, 0.25, 1.0)
    gain = 1.0 + (vibrance - 1.0) * (1.0 - sat) * luma_gate
    return np.clip(y + gain * (srgb - y), 0.0, 1.0).astype(np.float32)


def wiener_deconvolve_linear(
    linear_rgb: NDArray[np.float32],
    psf_sigma: float = 0.65,
    nsr: float = 0.018,
    strength: float = 0.40,
) -> NDArray[np.float32]:
    """Noise-gated PSF Wiener deconvolution in linear radiance.

    Deconvolves the Gaussian optical blur of the lens in the frequency domain (2D rfft2/irfft2)
    on the luminance, clamps the result against the local 3x3 min/max of the input (anti-ringing,
    so no halos or negative values are introduced), blends with the original by ``strength`` and
    applies the corrected luminance to every channel via a luminance ratio (hue-preserving).
    """
    h, w, _ = linear_rgb.shape
    y = (
        0.2126 * linear_rgb[:, :, 0]
        + 0.7152 * linear_rgb[:, :, 1]
        + 0.0722 * linear_rgb[:, :, 2]
    ).astype(np.float32)

    # Exact zero-phase Gaussian OTF: H(fy, fx) = exp(-2 * pi^2 * sigma^2 * (fy^2 + fx^2))
    fy = np.fft.fftfreq(h).astype(np.float32)
    fx = np.fft.rfftfreq(w).astype(np.float32)
    freq2 = (fy[:, None] ** 2 + fx[None, :] ** 2).astype(np.float32)
    h_hat = np.exp(-2.0 * (np.pi ** 2) * (psf_sigma ** 2) * freq2).astype(np.float32)

    # Standard Wiener filter: H / (H^2 + nsr)
    y_hat = np.fft.rfft2(y)
    wiener = (y_hat * (h_hat / (h_hat * h_hat + np.float32(nsr)))).astype(np.complex64)
    deconv = np.fft.irfft2(wiener, s=(h, w)).astype(np.float32)

    # Anti-ringing: clamp deconvolved luminance into the local 3x3 min/max of the input
    lo = cv2.erode(y, np.ones((3, 3), dtype=np.uint8))
    hi = cv2.dilate(y, np.ones((3, 3), dtype=np.uint8))
    deconv = np.clip(deconv, lo, hi).astype(np.float32)

    # Blend with original and propagate the luminance gain to all channels (preserves hue)
    y_out = ((1.0 - strength) * y + strength * deconv).astype(np.float32)
    ratio = (y_out / np.maximum(y, 1e-4)).astype(np.float32)
    out = (linear_rgb * ratio[:, :, None]).astype(np.float32)
    return np.maximum(out, 0.0)


def develop_dslr_look(
    linear_hdr: NDArray[np.float32],
    config: DSLRDevelopConfig | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.uint8]]:
    """Run full DSLR develop: denoise -> WB/EV polish -> AgX curve -> clarity -> vibrance -> sharpen."""
    cfg = config or DSLRDevelopConfig()
    hdr = np.maximum(linear_hdr, 0.0).astype(np.float32)

    # 1. Gentle residual WB polish & scene-referred exposure fit before denoising so noise stats reflect output exposure
    if cfg.wb_polish:
        hdr = _auto_wb_polish(hdr, max_shift=cfg.wb_clamp)

    ev_scale = _auto_exposure_scale(hdr, cfg.target_midtone) if cfg.auto_exposure else 1.0
    ev_scale *= 2.0 ** cfg.exposure_ev
    hdr = hdr * np.float32(ev_scale)

    # 2. Guided chroma & shadow-adaptive luma denoising in linear HDR
    hdr, sigma_y = denoise_dslr_post_fusion(
        hdr,
        luma_strength=cfg.luma_denoise_strength,
        chroma_strength=cfg.chroma_denoise_strength,
    )

    # 2b. Lateral CA correction + noise-gated PSF Wiener deconvolution in linear radiance
    if cfg.enable_lateral_ca:
        hdr = correct_lateral_ca_linear(hdr)
    if cfg.enable_psf_deconv:
        hdr = wiener_deconvolve_linear(
            hdr, psf_sigma=cfg.psf_sigma, nsr=cfg.psf_nsr, strength=cfg.psf_strength
        )

    # 3. AgX filmic tone map -> display sRGB float32 [0, 1]
    srgb = agx_filmic_tonemap(hdr)

    # 3b. Subtle black-point anchor for high-key/milky daylight scenes (leaves normal/dark scenes untouched)
    y_agx = (0.2126 * srgb[:, :, 0] + 0.7152 * srgb[:, :, 1] + 0.0722 * srgb[:, :, 2]).astype(np.float32)
    p01, p02, p50 = np.percentile(y_agx, [1.0, 2.0, 50.0])
    if p02 > 0.12 and p50 > 0.55:
        bp = float(min(p01 * 0.75, 0.14))
        srgb = np.clip((srgb - np.float32(bp)) / np.float32(max(1.0 - bp, 0.5)), 0.0, 1.0).astype(np.float32)

    # 4. Halo-free guided micro-contrast ("clarity") on luminance
    y = (0.2126 * srgb[:, :, 0] + 0.7152 * srgb[:, :, 1] + 0.0722 * srgb[:, :, 2]).astype(np.float32)
    if cfg.clarity > 0.005:
        y_base = guided_filter(y, y, radius=48, eps=0.015)
        detail = y - y_base
        shadow_gate = np.clip((y - 0.06) / 0.20, 0.0, 1.0).astype(np.float32)
        y_clarity = np.clip(y + cfg.clarity * shadow_gate * detail, 0.0, 1.0)
        ratio = y_clarity / np.maximum(y, 1e-4)
        srgb = np.clip(srgb * ratio[:, :, None], 0.0, 1.0).astype(np.float32)
        y = y_clarity

    # 5. Perceptual vibrance
    srgb = _apply_vibrance_oklab_approx(srgb, cfg.vibrance)

    # 6. Noise- and shadow-gated prime-lens luminance micro-sharpening without white-text halos
    if cfg.sharpen_amount > 0.005:
        y_now = (0.2126 * srgb[:, :, 0] + 0.7152 * srgb[:, :, 1] + 0.0722 * srgb[:, :, 2]).astype(np.float32)
        y_blur = cv2.GaussianBlur(y_now, (0, 0), sigmaX=cfg.sharpen_sigma, sigmaY=cfg.sharpen_sigma)
        hp = y_now - y_blur
        thresh = max(sigma_y * 3.5, 0.016)
        abs_hp = np.abs(hp)
        noise_gate = np.clip((abs_hp - thresh) / thresh, 0.0, 1.0).astype(np.float32)
        shadow_gate = np.clip((y_now - 0.08) / 0.18, 0.0, 1.0).astype(np.float32)
        hp_clamped = np.clip(hp, -0.055, 0.055)
        y_sharp = np.clip(y_now + cfg.sharpen_amount * noise_gate * shadow_gate * hp_clamped, 0.0, 1.0)
        ratio = y_sharp / np.maximum(y_now, 1e-4)
        srgb = np.clip(srgb * ratio[:, :, None], 0.0, 1.0).astype(np.float32)

    srgb_u8 = np.clip(np.rint(srgb * 255.0), 0, 255).astype(np.uint8)
    return srgb, srgb_u8
