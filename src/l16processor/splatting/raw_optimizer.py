"""Raw-native 3DGS optimizer: fits Gaussians directly to Bayer / monochrome photosites.

Training is coarse-to-fine on *binned raw planes* (b=4, b=2) and finishes on native-resolution
photosite crops (b=1).  For every training sample:

1. native photosite centres -> undistorted pinhole coordinates (CRA inverse table),
2. a pinhole window (oversampled by ``render_oversample``) is rendered with the Gaussians,
3. the render is bilinearly sampled at those coordinates (the data is never resampled),
4. the raw forward model (shading, exposure, color matrix / CFA or mono projection) gives the
   predicted raw values, compared to the measurement with an inverse-variance NLL.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray

from l16processor.core.logging import get_logger
from l16processor.splatting.model import L16GaussianModel
from l16processor.splatting.native_grid import (
    NativeGridMapper,
    sample_render_at,
    window_for_coords,
)
from l16processor.splatting.optimizer import GaussianOptimizer, OptimizationStats, ssim_loss
from l16processor.splatting.rasterizer import rasterize_gaussians, resolve_backend
from l16processor.splatting.raw_loss import (
    bin_raw_view,
    predict_binned,
    predict_native_bayer,
    predict_native_mono,
    raw_nll,
)
from l16processor.splatting.raw_views import RawSplatView

logger = get_logger(__name__)


@dataclass
class RawTrainConfig:
    """Hyper-parameters of raw-native training (the scene config lives in GaussianSceneConfig)."""

    render_oversample: float = 1.5   # pinhole render pixels per (binned) sample pixel
    crop_native: int = 512           # native photosite crop edge in the fine phase (even)
    crop_binned: int = 512           # binned-sample crop edge in the b=2 phase
    phase1_frac: float = 0.30        # b=4 full frames
    phase2_frac: float = 0.65        # b=2 crops, then b=1 native crops
    ref_prob: float = 0.30
    max_window: int = 2304
    lambda_ssim: float = 0.10
    lambda_dM: float = 50.0
    lambda_intr: float = 1e-3
    color_max: float = 8.0
    lr_decay_final: float = 0.1  # exponential LR decay factor from start to end of training
    # The NLL gradient is ~1/sigma (~50-100x) larger than an L1 photometric loss; rescale the
    # screen-space gradient statistic so GaussianSceneConfig.densify_grad_thresh keeps its meaning.
    densify_grad_scale: float = 0.002
    densify_top_frac: float = 0.01   # fraction of Gaussians cloned/split per densification event
    log_every: int = 250


class RawGaussianOptimizer(GaussianOptimizer):
    """Fits ``L16GaussianModel`` to raw views (:class:`RawSplatView`)."""

    def __init__(
        self,
        model: L16GaussianModel,
        device: str = "cuda",
        train: RawTrainConfig | None = None,
    ) -> None:
        super().__init__(model, device=device)
        self.train = train or RawTrainConfig()

    # ------------------------------------------------------------------ setup
    def _build_raw_optimizer(self) -> torch.optim.Adam:
        opt = self._build_optimizer()
        m = self.model
        groups = [
            ([m.delta_M], 5.0e-4, "delta_M"),
            ([m.mono_w_logits], 1.0e-2, "mono_w"),
            ([m.mono_log_gain], 5.0e-3, "mono_gain"),
            ([m.raw_bias], 5.0e-5, "raw_bias"),
            ([m.cam_dlogf], 5.0e-5, "dlogf"),
            ([m.cam_dpp], 2.0e-2, "dpp"),
        ]
        for params, lr, name in groups:
            opt.add_param_group({"params": params, "lr": lr, "name": name})
        # Proper 3DGS learning rates for raw-native NLL training (the NLL gradient is larger, so the
        # Gaussian groups sit below the photometric defaults); the base lr is stored per group so the
        # decay schedule can be re-applied after the optimizer is rebuilt post densify_and_prune.
        gaussian_lrs = {
            "means": 1.6e-4,
            "log_scales": 2.5e-3,
            "quats": 1.0e-3,
            "opacities": 1.5e-2,
            "rgb": 2.5e-3,
        }
        for pg in opt.param_groups:
            if pg["name"] in gaussian_lrs:
                pg["lr"] = gaussian_lrs[pg["name"]]
            pg["base_lr"] = pg["lr"]
        return opt

    def _prepare_views(self, views: list[RawSplatView]) -> list[dict]:
        dev = self.device
        prepared: list[dict] = []
        for v in views:
            h, w = v.height, v.width
            b2_t, b2_n = bin_raw_view(v, 2)
            b4_t, b4_n = bin_raw_view(v, 4)
            mapper_dev = dev
            prepared.append(
                {
                    "view": v,
                    "raw": torch.from_numpy(v.raw),
                    "valid": torch.from_numpy(v.valid),
                    "cfa": torch.from_numpy(v.cfa_index),
                    "shade1": torch.from_numpy(v.shading_map(w, h)),
                    "shade2": torch.from_numpy(v.shading_map(w // 2, h // 2)),
                    "shade4": torch.from_numpy(v.shading_map(w // 4, h // 4)),
                    "bin": {
                        2: (torch.from_numpy(b2_t), torch.from_numpy(b2_n)),
                        4: (torch.from_numpy(b4_t), torch.from_numpy(b4_n)),
                    },
                    "mapper": NativeGridMapper(v.cra, device=mapper_dev),
                    "K": v.K_native.astype(np.float64),
                    "M": torch.from_numpy(v.M_cam_from_scene).to(dev),
                    "R": torch.from_numpy(v.R_w2c.astype(np.float32)).to(dev),
                    "t": torch.from_numpy((v.t_w2c / self.model.scene_scale).astype(np.float32)).to(dev),
                }
            )
        return prepared

    # ------------------------------------------------------------------ rendering / prediction
    def _render_sampled(
        self,
        pv: dict,
        xs: torch.Tensor,
        ys: torch.Tensor,
        b: int,
        colors: torch.Tensor,
        backend: str,
    ) -> tuple[torch.Tensor, object]:
        """Render the scene and sample it at the native-photosite coordinates ``(xs, ys)``."""
        m = self.model
        v: RawSplatView = pv["view"]
        i = v.rig_index
        u_c, v_c = pv["mapper"].native_to_undist(xs, ys)

        # Intrinsic residuals are applied on the *sampling coordinates* so they work with every
        # rasterizer backend (gsplat does not backpropagate to K).
        K = pv["K"]
        fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
        e = torch.exp(-m.cam_dlogf[i])
        u_nom = cx + (u_c - cx - m.cam_dpp[i, 0]) * e
        v_nom = cy + (v_c - cy - m.cam_dpp[i, 1]) * e

        scale = self.train.render_oversample / float(b)
        u0, v0, wr, hr, s = window_for_coords(
            u_nom.detach(), v_nom.detach(), scale, max_dim=self.train.max_window
        )
        off = 0.5 if backend == "gsplat" else 0.0  # gsplat pixel centres sit at +0.5
        K_win = torch.tensor(
            [
                [fx * s, 0.0, (cx - u0) * s + off],
                [0.0, fy * s, (cy - v0) * s + off],
                [0.0, 0.0, 1.0],
            ],
            dtype=torch.float32,
            device=self.device,
        )
        R, t = m.get_view_pose_w2c(i, pv["R"], pv["t"])
        render = rasterize_gaussians(
            means=m.means,
            scales=m.scales,
            quats=m.quats,
            opacities=m.opacities,
            colors=colors,
            K=K_win,
            R_w2c=R,
            t_w2c=t,
            width=wr,
            height=hr,
            bg_color=(0.0, 0.0, 0.0),
            backend=m.config.backend,
        )
        c_lin = sample_render_at(render.rgb, u_nom, v_nom, u0, v0, s)
        return c_lin, render

    def _predict_and_loss(
        self,
        pv: dict,
        c_lin: torch.Tensor,
        b: int,
        crop: tuple[int, int, int, int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(nll, ssim_term)`` for a sampled render against the raw crop ``(y0, x0, h, w)``."""
        m = self.model
        v: RawSplatView = pv["view"]
        i = v.rig_index
        dev = self.device
        y0, x0, h, w = crop
        eye = torch.eye(3, device=dev)
        bias = m.raw_bias[i]

        if b == 1:
            raw = pv["raw"][y0 : y0 + h, x0 : x0 + w].to(dev, non_blocking=True)
            ok = pv["valid"][y0 : y0 + h, x0 : x0 + w].to(dev, non_blocking=True)
            shade = pv["shade1"][y0 : y0 + h, x0 : x0 + w].to(dev, non_blocking=True)
            if v.is_monochrome:
                pred = predict_native_mono(c_lin, m.mono_weights(i), m.mono_log_gain[i], shade, v.expo, bias)
            else:
                cfa = pv["cfa"][y0 : y0 + h, x0 : x0 + w].to(dev).long()
                A = pv["M"] @ (eye + m.delta_M[i])
                pred = predict_native_bayer(c_lin, A, cfa, shade, v.expo, bias)
            cnt = ok.to(pred.dtype)
            nll = raw_nll(pred, raw, cnt, v.noise_a, v.noise_b)
            return nll, pred.new_zeros(())

        tgt, cnt = pv["bin"][b]
        tgt = tgt[y0 : y0 + h, x0 : x0 + w].to(dev, non_blocking=True)
        cnt = cnt[y0 : y0 + h, x0 : x0 + w].to(dev, non_blocking=True)
        shade = pv[f"shade{b}"][y0 : y0 + h, x0 : x0 + w].to(dev, non_blocking=True)
        if v.is_monochrome:
            pred = predict_binned(
                c_lin, shade, v.expo, bias, w=m.mono_weights(i), log_gain=m.mono_log_gain[i]
            )
        else:
            A = pv["M"] @ (eye + m.delta_M[i])
            pred = predict_binned(c_lin, shade, v.expo, bias, A=A)
        nll = raw_nll(pred, tgt, cnt, v.noise_a, v.noise_b)
        tgt_f = torch.where(cnt > 0, tgt, pred.detach())
        ssim_t = ssim_loss(pred.clamp(0.0, 1.5), tgt_f.clamp(0.0, 1.5))
        return nll, ssim_t

    # ------------------------------------------------------------------ mono refit
    @torch.no_grad()
    def _refit_mono(self, prepared: list[dict], backend: str) -> None:
        """Least-squares fit of mono spectral weights + gain against the current scene render."""
        m = self.model
        dev = self.device
        colors = m.get_colors(None)
        for pv in prepared:
            v: RawSplatView = pv["view"]
            if not v.is_monochrome:
                continue
            tgt, cnt = pv["bin"][4]
            hb, wb = tgt.shape[:2]
            xs = (torch.arange(wb, device=dev, dtype=torch.float32) * 4.0) + 1.5
            ys = (torch.arange(hb, device=dev, dtype=torch.float32) * 4.0) + 1.5
            c_lin, _ = self._render_sampled(pv, xs, ys, 4, colors, backend)
            shade = pv["shade4"].to(dev)
            X = (c_lin * (v.expo * shade).unsqueeze(-1)).reshape(-1, 3)
            y = tgt.to(dev).reshape(-1)
            ok = (cnt.to(dev).reshape(-1) > 0) & (X.sum(-1) > 1e-4)
            if int(ok.sum()) < 1000:
                continue
            Xo, yo = X[ok].double(), y[ok].double()
            sol = torch.linalg.lstsq(Xo, yo.unsqueeze(-1)).solution.squeeze(-1).float()
            sol = sol.clamp(min=1e-3)
            gain = float(sol.sum())
            w = sol / sol.sum()
            i = v.rig_index
            m.mono_w_logits.data[i] = torch.log(torch.expm1(w.clamp(min=1e-3)))
            m.mono_log_gain.data[i] = float(np.log(max(gain, 1e-3)))
            logger.info(f"Mono refit cam{v.camera_id}: w={w.cpu().numpy().round(3)} gain={gain:.3f}")

    # ------------------------------------------------------------------ main loop
    def optimize_raw(
        self,
        rig,
        views: list[RawSplatView],
        num_iterations: int | None = None,
        seed: int = 42,
        exclude: set[int] | None = None,
        progress_callback: Callable[[int, int, float], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> OptimizationStats:
        """Fit the scene to ``views``.  ``exclude`` (rig indices, never the reference) are held out of
        training (used by the hold-out evaluation protocol)."""
        t0 = time.perf_counter()
        m = self.model
        cfg = m.config
        tc = self.train
        n_iters = int(num_iterations if num_iterations is not None else cfg.num_iterations)
        backend = resolve_backend(cfg.backend, self.device)
        n_views = len(views)
        n_init = m.num_gaussians

        m.init_raw_params()
        m.to(self.device)
        m.color_max = tc.color_max
        prepared = self._prepare_views(views)
        optimizer = self._build_raw_optimizer()
        grad_accum = torch.zeros((m.num_gaussians,), device=self.device)
        grad_count = torch.zeros((m.num_gaussians,), device=self.device)
        rng = np.random.default_rng(seed)
        ref_idx = rig.reference_idx
        exclude = set(exclude or ())
        if ref_idx in exclude:
            raise ValueError("The reference view cannot be held out")
        train_ids = [k for k in range(n_views) if k not in exclude]
        p1_end = int(tc.phase1_frac * n_iters)
        p2_end = int(tc.phase2_frac * n_iters)
        loss_history: list[float] = []
        dev = self.device

        logger.info(
            f"Raw-native 3DGS: {n_views} views, {n_init} Gaussians, {n_iters} iters, backend={backend}, "
            f"oversample={tc.render_oversample}"
        )

        for it in range(n_iters):
            if cancel_check is not None and cancel_check():
                break
            if it in (p1_end, p2_end) and it > 0:
                self._refit_mono(prepared, backend)

            # Exponential LR decay on the Gaussian param groups (base_lr is preserved by
            # _build_raw_optimizer, so decay continues seamlessly after a rebuild).
            decay = tc.lr_decay_final ** (it / max(n_iters - 1, 1))
            for pg in optimizer.param_groups:
                if pg["name"] in ("means", "log_scales", "quats", "opacities", "rgb"):
                    pg["lr"] = pg["base_lr"] * decay
            optimizer.zero_grad(set_to_none=True)
            v_idx = ref_idx if (len(train_ids) == 1 or rng.random() < tc.ref_prob) else train_ids[int(rng.integers(0, len(train_ids)))]
            pv = prepared[v_idx]
            v: RawSplatView = pv["view"]
            H, W = v.height, v.width

            if it < p1_end:
                b = 4
                y0 = x0 = 0
                h, w = H // 4, W // 4
            elif it < p2_end:
                b = 2
                hb, wb = H // 2, W // 2
                h, w = min(tc.crop_binned, hb), min(tc.crop_binned, wb)
                y0 = int(rng.integers(0, hb - h + 1))
                x0 = int(rng.integers(0, wb - w + 1))
            else:
                b = 1
                h, w = min(tc.crop_native, H), min(tc.crop_native, W)
                y0 = int(rng.integers(0, (H - h) // 2 + 1)) * 2  # even offsets keep the CFA phase
                x0 = int(rng.integers(0, (W - w) // 2 + 1)) * 2

            xs = (torch.arange(x0, x0 + w, device=dev, dtype=torch.float32) * b) + (b - 1) / 2.0
            ys = (torch.arange(y0, y0 + h, device=dev, dtype=torch.float32) * b) + (b - 1) / 2.0

            view_dirs = None
            if m.sh_rest is not None and cfg.sh_degree >= 1:
                R_v, t_v = m.get_view_pose_w2c(v.rig_index, pv["R"], pv["t"])
                view_dirs = m.means - (-R_v.T @ t_v).unsqueeze(0)
            colors = m.get_colors(view_dirs)

            c_lin, render = self._render_sampled(pv, xs, ys, b, colors, backend)
            nll, ssim_t = self._predict_and_loss(pv, c_lin, b, (y0, x0, h, w))
            loss = nll + tc.lambda_ssim * ssim_t

            if cfg.lambda_flat > 0.0 and m.num_gaussians > 0:
                sc = m.scales
                loss = loss + cfg.lambda_flat * (sc.min(dim=-1).values / sc.max(dim=-1).values.clamp(min=1e-6)).mean()
            if n_views > 1:
                if cfg.optimize_poses:
                    loss = loss + cfg.lambda_pose * ((m.cam_drot**2).mean() + (m.cam_dtrans**2).mean())
                # Democratic color gauge: no view's calibration is trusted over the others (a single
                # miscalibrated reference sensor would otherwise tint the whole scene), the L2 prior
                # over *all* views (reference included) selects the consensus.
                loss = loss + tc.lambda_dM * (m.delta_M**2).mean()
                loss = loss + tc.lambda_intr * (
                    ((m.cam_dlogf / 0.003) ** 2).mean() + ((m.cam_dpp / 3.0) ** 2).mean()
                )

            loss.backward()

            if (
                it < cfg.densify_until_iter
                and render.screen_grad() is not None
                and render.visible_indices.numel() > 0
            ):
                with torch.no_grad():
                    gnorm = render.screen_grad().norm(dim=-1)
                    gnorm = gnorm * tc.densify_grad_scale * (max(render.rgb.shape[0], render.rgb.shape[1]) * 0.5)
                    grad_accum[render.visible_indices] += gnorm
                    grad_count[render.visible_indices] += 1.0

            optimizer.step()
            with torch.no_grad():
                r = ref_idx
                m.cam_drot[r] = 0.0
                m.cam_dtrans[r] = 0.0
                m.cam_dlogf[r] = 0.0
                m.cam_dpp[r] = 0.0
                m.delta_M[r] = 0.0
                m.raw_bias[r] = 0.0
                m.rgb_linear.clamp_(0.0, tc.color_max)
                m.raw_bias.clamp_(-0.01, 0.01)

            lv = float(nll.detach().item())
            if not np.isfinite(lv):
                raise FloatingPointError(f"Raw-native 3DGS diverged (NaN loss) at iter {it}")
            loss_history.append(lv)
            if progress_callback is not None and (it % 25 == 0 or it == n_iters - 1):
                progress_callback(it + 1, n_iters, lv)
            if tc.log_every and it % tc.log_every == 0:
                logger.info(f"raw3dgs it={it}/{n_iters} b={b} cam={v.camera_id} nll={lv:.3f} N={m.num_gaussians}")

            if (
                it > 0
                and it <= cfg.densify_until_iter
                and it % cfg.densify_interval == 0
                and m.num_gaussians > 0
            ):
                # Loss-scale-invariant densification: rescale so the top ``densify_top_frac`` of the
                # averaged screen-space gradients sit at ``densify_grad_thresh``.
                with torch.no_grad():
                    seen = grad_count > 0
                    if int(seen.sum()) > 100:
                        avg = grad_accum[seen] / grad_count[seen]
                        q = torch.quantile(avg[: min(avg.numel(), 2_000_000)], 1.0 - tc.densify_top_frac)
                        grad_accum.mul_(cfg.densify_grad_thresh / q.clamp(min=1e-12))
                n_add, n_prune = m.densify_and_prune(grad_accum, grad_count)
                if n_add > 0 or n_prune > 0:
                    optimizer = self._build_raw_optimizer()
                    grad_accum = torch.zeros((m.num_gaussians,), device=dev)
                    grad_count = torch.zeros((m.num_gaussians,), device=dev)

        elapsed = time.perf_counter() - t0
        init_l = loss_history[0] if loss_history else 0.0
        final_l = float(np.mean(loss_history[-min(20, len(loss_history)) :])) if loss_history else 0.0
        logger.info(
            f"Raw-native 3DGS ({backend}) done in {elapsed:.1f}s: {n_init} -> {m.num_gaussians} Gaussians, "
            f"nll {init_l:.3f} -> {final_l:.3f}"
        )
        return OptimizationStats(
            initial_loss=init_l,
            final_loss=final_l,
            num_gaussians_init=n_init,
            num_gaussians_final=m.num_gaussians,
            elapsed_seconds=elapsed,
            backend_used=backend,
            loss_history=loss_history,
        )

    # ------------------------------------------------------------------ evaluation helpers
    @torch.no_grad()
    def predict_view_raw(self, pv: dict, tile: int = 1024) -> torch.Tensor:
        """Predict the full native raw frame of prepared view ``pv`` (``(H, W)`` CPU float32)."""
        m = self.model
        dev = self.device
        backend = resolve_backend(m.config.backend, dev)
        view: RawSplatView = pv["view"]
        H, W = view.height, view.width
        out = torch.zeros((H, W), dtype=torch.float32)
        colors = m.get_colors(None)
        eye = torch.eye(3, device=dev)
        i = view.rig_index
        for y0 in range(0, H, tile):
            for x0 in range(0, W, tile):
                h, w = min(tile, H - y0), min(tile, W - x0)
                xs = torch.arange(x0, x0 + w, device=dev, dtype=torch.float32)
                ys = torch.arange(y0, y0 + h, device=dev, dtype=torch.float32)
                c_lin, _ = self._render_sampled(pv, xs, ys, 1, colors, backend)
                shade = pv["shade1"][y0 : y0 + h, x0 : x0 + w].to(dev)
                if view.is_monochrome:
                    pred = predict_native_mono(
                        c_lin, m.mono_weights(i), m.mono_log_gain[i], shade, view.expo, m.raw_bias[i]
                    )
                else:
                    cfa = pv["cfa"][y0 : y0 + h, x0 : x0 + w].to(dev).long()
                    pred = predict_native_bayer(
                        c_lin, pv["M"] @ (eye + m.delta_M[i]), cfa, shade, view.expo, m.raw_bias[i]
                    )
                out[y0 : y0 + h, x0 : x0 + w] = pred.cpu()
        return out


@torch.no_grad()
def render_reference_linear_with_depth(
    model: L16GaussianModel,
    rig,
    scale: float = 1.0,
    tile_size: int = 1024,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Render the reference pinhole view as scene-linear float32 RGB at ``scale`` (SR factor).

    Returns ``(rgb_lin (H, W, 3), depth_mm (H, W))``.
    """
    from l16processor.splatting.renderer import _render_tiled_linear

    device = model.means.device
    view = rig.reference_view
    w_out = max(1, int(round(view.width * scale)))
    h_out = max(1, int(round(view.height * scale)))
    K = view.K.copy()
    K[0, :] *= scale
    K[1, :] *= scale
    # Output pixel k centre <-> source coordinate (k + 0.5) / s - 0.5 (index convention)
    K[0, 2] += (scale - 1.0) / 2.0
    K[1, 2] += (scale - 1.0) / 2.0
    if resolve_backend(model.config.backend, device) == "gsplat":
        K[0, 2] += 0.5
        K[1, 2] += 0.5
    R_base = torch.from_numpy(view.R_w2c.astype(np.float32)).to(device)
    t_base = torch.from_numpy((view.t_w2c / model.scene_scale).astype(np.float32)).to(device)
    R_w2c, t_w2c = model.get_view_pose_w2c(rig.reference_idx, R_base, t_base)
    rgb, depth_mm = _render_tiled_linear(model, K, R_w2c, t_w2c, w_out, h_out, tile_size=tile_size, backend=model.config.backend)
    return F.relu(rgb).numpy().astype(np.float32), depth_mm.numpy().astype(np.float32)


@torch.no_grad()
def render_reference_linear(
    model: L16GaussianModel,
    rig,
    scale: float = 1.0,
    tile_size: int = 1024,
) -> np.ndarray:
    """Render the reference pinhole view as scene-linear float32 RGB at ``scale`` (SR factor)."""
    rgb_lin, _ = render_reference_linear_with_depth(model, rig, scale=scale, tile_size=tile_size)
    return rgb_lin
