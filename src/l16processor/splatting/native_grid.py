"""Native-sensor-grid sampling for raw-native Gaussian splatting.

Raw photosites live on the sensor's *distorted* pixel grid.  Gaussians are rendered with an ideal
pinhole camera (undistorted), so for every native photosite we need the undistorted pixel position
it corresponds to.  The L16 CRA model is radial about ``(center_x, center_y)``:

    r_d = r_u + delta_px(r_u * pixel_size)          (undistorted -> distorted)

We invert it with a dense monotone lookup table and then differentiably ``grid_sample`` the
*rendered* pinhole image at those positions.  The measured raw data is never resampled.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from l16processor.geometry.cra_fit import cra_distorted_radius


def _interp1d(x: torch.Tensor, xp: torch.Tensor, fp: torch.Tensor) -> torch.Tensor:
    """Piecewise-linear interpolation (xp ascending), clamped at the ends."""
    idx = torch.searchsorted(xp, x.contiguous()).clamp(1, xp.numel() - 1)
    x0, x1 = xp[idx - 1], xp[idx]
    f0, f1 = fp[idx - 1], fp[idx]
    t = ((x - x0) / (x1 - x0).clamp(min=1e-9)).clamp(0.0, 1.0)
    return f0 + t * (f1 - f0)


class NativeGridMapper:
    """Maps native (distorted) pixel coordinates to undistorted pinhole pixel coordinates."""

    def __init__(self, cra: Any | None, device: torch.device | str = "cpu", r_max_px: float = 3200.0) -> None:
        self.device = torch.device(device)
        self.identity = cra is None or not getattr(cra, "cra_table", None)
        self.cx = 0.0
        self.cy = 0.0
        if self.identity:
            return
        self.cx = float(cra.center_x)
        self.cy = float(cra.center_y)
        r_u = np.linspace(0.0, r_max_px, 8192, dtype=np.float64)
        r_d = cra_distorted_radius(cra, r_u)
        if np.any(np.diff(r_d) <= 0):  # enforce strict monotonicity for the inverse table
            r_d = np.maximum.accumulate(r_d + np.arange(r_d.size) * 1e-9)
        self.r_d = torch.from_numpy(r_d.astype(np.float32)).to(self.device)
        self.r_u = torch.from_numpy(r_u.astype(np.float32)).to(self.device)

    def native_to_undist(self, xs: torch.Tensor, ys: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``xs`` (w,), ``ys`` (h,) native coordinates -> ``u, v`` of shape (h, w) in undistorted px."""
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        if self.identity:
            return xx, yy
        dx = xx - self.cx
        dy = yy - self.cy
        rd = torch.sqrt(dx * dx + dy * dy)
        ru = _interp1d(rd, self.r_d, self.r_u)
        factor = torch.where(rd > 1e-3, ru / rd.clamp(min=1e-3), torch.ones_like(rd))
        return self.cx + dx * factor, self.cy + dy * factor


def window_for_coords(
    u: torch.Tensor,
    v: torch.Tensor,
    render_scale: float,
    margin_px: float = 3.0,
    max_dim: int = 4096,
) -> tuple[float, float, int, int, float]:
    """Pinhole render window covering all ``(u, v)`` samples.

    Returns ``(u0, v0, width, height, render_scale)`` where render pixel ``k`` sits at undistorted
    coordinate ``u0 + k / render_scale``.  The scale is reduced if the window would exceed ``max_dim``.
    """
    umin = float(u.min()) - margin_px
    umax = float(u.max()) + margin_px
    vmin = float(v.min()) - margin_px
    vmax = float(v.max()) + margin_px
    u0 = math.floor(umin)
    v0 = math.floor(vmin)
    span = max(umax - u0, vmax - v0)
    s = min(render_scale, (max_dim - 2) / max(span, 1.0))
    width = int(math.ceil((umax - u0) * s)) + 2
    height = int(math.ceil((vmax - v0) * s)) + 2
    return float(u0), float(v0), width, height, float(s)


def sample_render_at(
    render_hwc: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    u0: float,
    v0: float,
    scale: float,
) -> torch.Tensor:
    """Bilinearly sample a ``(Hr, Wr, C)`` render at undistorted coordinates ``(u, v)`` -> ``(h, w, C)``."""
    hr, wr = render_hwc.shape[:2]
    gx = (u - u0) * scale
    gy = (v - v0) * scale
    gxn = 2.0 * gx / max(wr - 1, 1) - 1.0
    gyn = 2.0 * gy / max(hr - 1, 1) - 1.0
    grid = torch.stack([gxn, gyn], dim=-1).unsqueeze(0)
    img = render_hwc.permute(2, 0, 1).unsqueeze(0)
    out = F.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=True)
    return out.squeeze(0).permute(1, 2, 0)
