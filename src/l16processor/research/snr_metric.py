"""SNR measurement for multi-camera fusion evaluation.

Measures noise reduction achieved by multi-sensor fusion vs. a single
reference sensor, using flat (uniform) image patches where noise dominates.

SNR ratio > 1.0 means the fused image has less noise than the single sensor.
Target: SNR ratio >= 1.3.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import NamedTuple


class Patch(NamedTuple):
    y: int
    x: int
    size: int


@dataclass
class SNRResult:
    """Result of one SNR measurement."""
    snr_ratio: float           # σ_single / σ_fused — want >= 1.3
    single_noise_std: float    # Median per-patch std in reference sensor
    fused_noise_std: float     # Median per-patch std in fused output
    n_patches: int             # Number of flat patches used
    patches: list[Patch] = field(default_factory=list)
    per_channel: dict[str, float] = field(default_factory=dict)  # R/G/B breakdown

    def __str__(self) -> str:
        goal = "✓" if self.snr_ratio >= 1.3 else "✗"
        return (
            f"SNR {self.snr_ratio:.3f}x {goal} "
            f"(σ_single={self.single_noise_std:.4f}, σ_fused={self.fused_noise_std:.4f}, "
            f"n={self.n_patches})"
        )


def find_flat_patches(
    image: np.ndarray,
    patch_size: int = 64,
    n_patches: int = 20,
    stride: int = 32,
    min_mean: float = 0.05,  # skip near-black regions (warping border = 0)
    max_mean: float = 0.92,  # skip blown-out highlights
) -> list[Patch]:
    """Find uniform flat patches ranked by lowest local standard deviation.

    Flat patches are the best place to measure noise: the signal is constant,
    so all variation is noise. We skip dark patches (warping fill-zeros) and
    bright patches (clipped highlights).

    Args:
        image: Float32 H×W×C image in [0, 1]
        patch_size: Side length of square patches in pixels
        n_patches: How many patches to return
        stride: Sliding window step
        min_mean: Minimum mean brightness to accept
        max_mean: Maximum mean brightness to accept

    Returns:
        List of Patch(y, x, size) sorted by ascending local std
    """
    h, w = image.shape[:2]
    gray = image.mean(axis=2) if image.ndim == 3 else image

    candidates: list[tuple[float, int, int]] = []

    for y in range(0, h - patch_size, stride):
        for x in range(0, w - patch_size, stride):
            patch = gray[y : y + patch_size, x : x + patch_size]
            mean_val = float(patch.mean())
            if mean_val < min_mean or mean_val > max_mean:
                continue
            std_val = float(patch.std())
            candidates.append((std_val, y, x))

    candidates.sort()
    return [Patch(y=y, x=x, size=patch_size) for _, y, x in candidates[:n_patches]]


def measure_snr(
    single_image: np.ndarray,
    fused_image: np.ndarray,
    patch_size: int = 64,
    n_patches: int = 20,
) -> SNRResult:
    """Measure SNR improvement from fusion vs. single sensor.

    Finds flat patches in the single-sensor image (trusted reference for
    "which regions are uniform"), then compares noise std in those same
    patches between single and fused images.

    Both images must be in the same pixel coordinate frame (i.e. the
    single image is the reference camera's output undistorted to the same
    resolution as the fused result, or cropped to overlap).

    Args:
        single_image: Reference camera output, float32 H×W×C in [0, 1]
        fused_image: Multi-sensor fused output, same shape as single_image
        patch_size: Patch side length in pixels
        n_patches: How many flat patches to use

    Returns:
        SNRResult with snr_ratio and diagnostic fields
    """
    # Fused image may be a union canvas larger than single; crop to single's shape
    sh, sw = single_image.shape[:2]
    fh, fw = fused_image.shape[:2]

    if fh != sh or fw != sw:
        # Align top-left (reference camera identity homography maps to top-left
        # of union canvas when it is the first camera)
        crop_h = min(sh, fh)
        crop_w = min(sw, fw)
        single_crop = single_image[:crop_h, :crop_w]
        fused_crop = fused_image[:crop_h, :crop_w]
    else:
        single_crop = single_image
        fused_crop = fused_image

    patches = find_flat_patches(single_crop, patch_size=patch_size, n_patches=n_patches)

    if not patches:
        return SNRResult(
            snr_ratio=1.0,
            single_noise_std=0.0,
            fused_noise_std=0.0,
            n_patches=0,
        )

    single_stds: list[float] = []
    fused_stds: list[float] = []
    channel_single: dict[str, list[float]] = {"R": [], "G": [], "B": []}
    channel_fused: dict[str, list[float]] = {"R": [], "G": [], "B": []}

    for p in patches:
        s_patch = single_crop[p.y : p.y + p.size, p.x : p.x + p.size]
        f_patch = fused_crop[p.y : p.y + p.size, p.x : p.x + p.size]

        # Skip if fused patch is zero (uncovered union canvas region)
        if f_patch.mean() < 0.02:
            continue

        single_stds.append(float(s_patch.std()))
        fused_stds.append(float(f_patch.std()))

        if single_crop.ndim == 3 and single_crop.shape[2] >= 3:
            for ci, ch in enumerate("RGB"):
                channel_single[ch].append(float(s_patch[:, :, ci].std()))
                channel_fused[ch].append(float(f_patch[:, :, ci].std()))

    if not single_stds:
        return SNRResult(snr_ratio=1.0, single_noise_std=0.0, fused_noise_std=0.0, n_patches=0)

    σ_single = float(np.median(single_stds))
    σ_fused = float(np.median(fused_stds))
    snr_ratio = σ_single / max(σ_fused, 1e-10)

    per_channel = {}
    for ch in "RGB":
        if channel_single[ch]:
            per_channel[ch] = float(np.median(channel_single[ch])) / max(
                float(np.median(channel_fused[ch])), 1e-10
            )

    return SNRResult(
        snr_ratio=snr_ratio,
        single_noise_std=σ_single,
        fused_noise_std=σ_fused,
        n_patches=len(single_stds),
        patches=patches[: len(single_stds)],
        per_channel=per_channel,
    )
