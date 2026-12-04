"""Fit OpenCV-style radial distortion coefficients to the L16 CRA lookup distortion model.

The L16 CRA model maps an *undistorted* pixel radius ``r_u`` (from the distortion center) to a
*distorted* sensor radius ``r_d = r_u + delta_px(r_u * pixel_size)``.  gsplat's 3DGUT rasterizer only
accepts OpenCV pinhole coefficients (rational model, 6 radial + 2 tangential), so we fit the radial
rational model ``r_d / r_u = (1 + k1 r^2 + k2 r^4 + k3 r^6) / (1 + k4 r^2 + k5 r^4 + k6 r^6)``
with ``r = r_u / fx`` (normalized camera coordinates).  CRA is purely radial about
``(center_x, center_y)`` so tangential terms are zero.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares


@dataclass
class CRAFitResult:
    """OpenCV-compatible fit of a CRA distortion table."""

    radial: NDArray[np.float64]       # (6,) k1..k6 (OpenCV rational)
    tangential: NDArray[np.float64]   # (2,) p1, p2 (zeros)
    rms_px: float
    max_px: float
    r_max_px: float

    @property
    def accepted(self) -> bool:
        return self.max_px < 0.25


def cra_distorted_radius(cra: Any, r_u_px: NDArray[np.float64]) -> NDArray[np.float64]:
    """Exact CRA forward model: undistorted pixel radius -> distorted pixel radius."""
    cra_x = np.array([p[0] for p in cra.cra_table], dtype=np.float64)
    cra_y = np.array([p[1] for p in cra.cra_table], dtype=np.float64)
    r_mm = r_u_px * float(cra.pixel_size)
    delta = np.interp(r_mm, cra_x, cra_y, left=cra_y[0], right=cra_y[-1])
    return r_u_px + delta


def _rational_ratio(k: NDArray[np.float64], r: NDArray[np.float64]) -> NDArray[np.float64]:
    r2 = r * r
    num = 1.0 + k[0] * r2 + k[1] * r2**2 + k[2] * r2**3
    den = 1.0 + k[3] * r2 + k[4] * r2**2 + k[5] * r2**3
    return num / den


def fit_opencv_from_cra(
    cra: Any,
    fx: float,
    size: tuple[int, int],
    n_samples: int = 256,
) -> CRAFitResult:
    """Fit OpenCV rational radial coefficients to a CRA table.

    Args:
        cra: ``DistortionCRA`` (center_x/y, pixel_size, cra_table).
        fx: Focal length in pixels used for normalization (native, un-normalized fx).
        size: ``(height, width)`` of the sensor image.
    """
    h, w = size
    cx, cy = float(cra.center_x), float(cra.center_y)
    # Largest undistorted radius that can matter: farthest image corner (distorted ~ undistorted).
    r_max = float(max(np.hypot(cx, cy), np.hypot(w - cx, cy), np.hypot(cx, h - cy), np.hypot(w - cx, h - cy)))
    r_max *= 1.05

    r_u = np.linspace(1.0, r_max, n_samples)
    r_d = cra_distorted_radius(cra, r_u)
    target_ratio = r_d / r_u
    rn = r_u / float(fx)

    def residual(k: NDArray[np.float64]) -> NDArray[np.float64]:
        return (_rational_ratio(k, rn) - target_ratio) * r_u  # residual in pixels

    # Well-conditioned polynomial-only model (k4..k6 = 0). An unconstrained rational fit reaches
    # ~0.2 px but only with |k| ~ 1e5..1e8 (num/den cancellation) which is unusable in fp32
    # rasterizers; with |k| bounded to <=100 the best rational error is still >1.5 px. The L16 CRA
    # table is non-monotonic (peaks ~31 px at r~2.1 mm) so it is not representable by OpenCV's
    # radial model. Such views are rejected -> render-then-distort fallback is used.
    k = np.zeros(6)
    s1 = least_squares(lambda p: residual(np.concatenate([p, np.zeros(3)])), np.zeros(3), method="lm")
    k[:3] = s1.x

    err = np.abs(residual(k))
    return CRAFitResult(
        radial=np.asarray(k, dtype=np.float64),
        tangential=np.zeros(2, dtype=np.float64),
        rms_px=float(np.sqrt(np.mean(err**2))),
        max_px=float(err.max()),
        r_max_px=r_max,
    )
