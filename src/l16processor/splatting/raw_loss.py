"""Raw-domain forward model and noise-weighted loss for raw-native Gaussian splatting.

The scene (Gaussians) is scene-linear sRGB.  For each sensor ``v`` the model predicts the
*raw photosite value* it would have measured:

    Bayer:  pred(x) = expo_v * S_v(x) * [ M_v (I + dM_v) c(x) ]_{cfa(x)} + bias_v
    Mono :  pred(x) = expo_v * S_v(x) * gain_v * (w_v . c(x)) + bias_v

where ``S_v`` is the calibrated shading (1/vignetting-gain) map.  The loss is a Gaussian negative
log-likelihood with the physical raw noise model ``var = a + b * pred`` (variance evaluated at the
detached prediction, which avoids the low-signal bias of data-dependent weights).
"""

from __future__ import annotations

import numpy as np
import torch
from numpy.typing import NDArray

from l16processor.splatting.raw_views import RawSplatView


def predict_native_bayer(
    c_lin: torch.Tensor,        # (h, w, 3) scene-linear render sampled on native photosite centres
    A: torch.Tensor,            # (3, 3) = M_v @ (I + dM_v)
    cfa_idx: torch.Tensor,      # (h, w) long in {0,1,2}
    shading: torch.Tensor,      # (h, w)
    expo: float,
    bias: torch.Tensor,
) -> torch.Tensor:
    cam = c_lin @ A.T
    y = cam.gather(-1, cfa_idx.unsqueeze(-1)).squeeze(-1)
    return expo * shading * y + bias


def predict_native_mono(
    c_lin: torch.Tensor,
    w: torch.Tensor,            # (3,) normalized spectral weights
    log_gain: torch.Tensor,
    shading: torch.Tensor,
    expo: float,
    bias: torch.Tensor,
) -> torch.Tensor:
    y = (c_lin * w).sum(-1) * torch.exp(log_gain)
    return expo * shading * y + bias


def predict_binned(
    c_lin: torch.Tensor,        # (h, w, 3)
    shading: torch.Tensor,      # (h, w)
    expo: float,
    bias: torch.Tensor,
    A: torch.Tensor | None = None,
    w: torch.Tensor | None = None,
    log_gain: torch.Tensor | None = None,
) -> torch.Tensor:
    """Binned prediction: ``(h, w, 3)`` camera RGB for Bayer views, ``(h, w, 1)`` for mono views."""
    if A is not None:
        return expo * shading.unsqueeze(-1) * (c_lin @ A.T) + bias
    assert w is not None and log_gain is not None
    y = (c_lin * w).sum(-1, keepdim=True) * torch.exp(log_gain)
    return expo * shading.unsqueeze(-1) * y + bias


def raw_nll(
    pred: torch.Tensor,
    target: torch.Tensor,
    count: torch.Tensor,
    noise_a: float,
    noise_b: float,
) -> torch.Tensor:
    """Inverse-variance (Gaussian NLL) loss; ``count`` is the number of valid raw samples averaged
    into each target element (0 = masked, 1 = native photosite)."""
    valid = (count > 0).to(pred.dtype)
    var = (noise_a + noise_b * pred.detach().clamp(min=0.0)) / count.clamp(min=1.0)
    r2 = (pred - target) ** 2
    return (r2 / var * valid).sum() / valid.sum().clamp(min=1.0)


def bin_raw_view(view: RawSplatView, b: int) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Bin a raw view by ``b`` into per-channel planes.

    Returns ``(target, count)`` with shape ``(H/b, W/b, 3)`` for Bayer views (R, G, B planes) and
    ``(H/b, W/b, 1)`` for mono.  ``count`` is the number of valid photosites per cell and channel.
    """
    h, w = view.raw.shape
    hb, wb = h // b, w // b
    raw = view.raw[: hb * b, : wb * b]
    ok = view.valid[: hb * b, : wb * b]
    cfa = view.cfa_index[: hb * b, : wb * b]
    chans = [0] if view.is_monochrome else [0, 1, 2]
    tgt = np.zeros((hb, wb, len(chans)), dtype=np.float32)
    cnt = np.zeros((hb, wb, len(chans)), dtype=np.float32)
    for k, ch in enumerate(chans):
        m = ok if view.is_monochrome else (ok & (cfa == ch))
        mf = m.astype(np.float32)
        s = (raw * mf).reshape(hb, b, wb, b).sum(axis=(1, 3))
        n = mf.reshape(hb, b, wb, b).sum(axis=(1, 3))
        tgt[..., k] = np.where(n > 0, s / np.maximum(n, 1.0), 0.0)
        cnt[..., k] = n
    return tgt, cnt
