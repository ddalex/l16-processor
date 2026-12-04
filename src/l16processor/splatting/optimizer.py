"""Coarse-to-fine differentiable 3DGS optimizer for Light L16 captures."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from l16processor.core.logging import get_logger
from l16processor.fusion.cuda_fusion import linear_srgb_to_oklab_cuda, srgb_gamma_to_linear
from l16processor.splatting.rasterizer import rasterize_gaussians, resolve_backend

if TYPE_CHECKING:
    from l16processor.depth.mvs_fusion import MetricDepthResult
    from l16processor.geometry.rig import CameraRig
    from l16processor.splatting.model import L16GaussianModel

logger = get_logger(__name__)


@dataclass
class OptimizationStats:
    """Summary metrics from 3DGS optimization."""

    initial_loss: float
    final_loss: float
    num_gaussians_init: int
    num_gaussians_final: int
    elapsed_seconds: float
    backend_used: str
    loss_history: list[float] = field(default_factory=list)


def _gaussian_window(window_size: int, channels: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    g1d = torch.exp(-(coords * coords) / (2.0 * 1.5 * 1.5))
    g1d = g1d / g1d.sum()
    g2d = g1d.unsqueeze(1) @ g1d.unsqueeze(0)
    return g2d.unsqueeze(0).unsqueeze(0).expand(channels, 1, window_size, window_size).contiguous()


def ssim_loss(pred: torch.Tensor, target: torch.Tensor, window_size: int = 11) -> torch.Tensor:
    """Compute ``1 - SSIM`` for ``(H, W, C)`` tensors in ``[0, 1]``."""
    p = pred.permute(2, 0, 1).unsqueeze(0)
    t = target.permute(2, 0, 1).unsqueeze(0)
    c = p.shape[1]
    win = _gaussian_window(window_size, c, p.device, p.dtype)
    pad = window_size // 2

    mu1 = F.conv2d(p, win, padding=pad, groups=c)
    mu2 = F.conv2d(t, win, padding=pad, groups=c)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu12 = mu1 * mu2

    sigma1_sq = F.conv2d(p * p, win, padding=pad, groups=c) - mu1_sq
    sigma2_sq = F.conv2d(t * t, win, padding=pad, groups=c) - mu2_sq
    sigma12 = F.conv2d(p * t, win, padding=pad, groups=c) - mu12

    c1 = 0.01 * 0.01
    c2 = 0.03 * 0.03
    ssim_map = ((2.0 * mu12 + c1) * (2.0 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2) + 1e-8
    )
    return 1.0 - ssim_map.mean()


class GaussianOptimizer:
    """Multi-view 3DGS optimizer with monochrome Oklab-L supervision & crop training."""

    def __init__(self, model: L16GaussianModel, device: str = "cuda") -> None:
        self.model = model
        self.device = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
        if self.device.type == "cuda":
            free_b, _ = torch.cuda.mem_get_info()
            if free_b < 512 * 1024 * 1024:
                logger.warning("Low free VRAM (<512 MB); optimizing 3DGS on CPU")
                self.device = torch.device("cpu")
        self.model.to(self.device)
        self.model.init_cam_gain = self.model.init_cam_gain.to(self.device)

    def _build_optimizer(self, lr_scale: float = 1.0) -> torch.optim.Adam:
        cfg = self.model.config
        param_groups: list[dict] = [
            {"params": [self.model.means], "lr": 1.6e-3 * lr_scale, "name": "means"},
            {"params": [self.model.log_scales], "lr": 5.0e-3 * lr_scale, "name": "log_scales"},
            {"params": [self.model.quats], "lr": 2.0e-3 * lr_scale, "name": "quats"},
            {"params": [self.model.logit_opacities], "lr": 2.5e-2 * lr_scale, "name": "opacities"},
            {"params": [self.model.rgb_linear], "lr": 8.0e-3 * lr_scale, "name": "rgb"},
        ]
        if self.model.sh_rest is not None:
            param_groups.append(
                {"params": [self.model.sh_rest], "lr": 2.0e-3 * lr_scale, "name": "sh_rest"}
            )
        if cfg.optimize_exposure:
            param_groups.append(
                {
                    "params": [self.model.cam_gain, self.model.cam_bias],
                    "lr": 2.0e-3 * lr_scale,
                    "name": "exposure",
                }
            )
        if cfg.optimize_poses:
            param_groups.append(
                {
                    "params": [self.model.cam_drot, self.model.cam_dtrans],
                    "lr": 3.0e-4 * lr_scale,
                    "name": "poses",
                }
            )
        return torch.optim.Adam(param_groups, eps=1e-15)

    def optimize(
        self,
        rig: CameraRig,
        depth_result: MetricDepthResult | None = None,
        num_iterations: int | None = None,
        seed: int = 42,
    ) -> OptimizationStats:
        """Optimize ``self.model`` against all views in ``rig``."""
        t0 = time.perf_counter()
        cfg = self.model.config
        n_iters = int(num_iterations if num_iterations is not None else cfg.num_iterations)
        backend_used = resolve_backend(cfg.backend, self.device)
        n_init = self.model.num_gaussians

        # Precompute linear-RGB targets at full resolution (on CPU to save VRAM, move crops to device)
        targets_lin_full: list[torch.Tensor] = []
        targets_lin_quarter: list[torch.Tensor] = []
        targets_lin_half: list[torch.Tensor] = []
        Ks_full: list[torch.Tensor] = []
        Rs_w2c: list[torch.Tensor] = []
        ts_w2c: list[torch.Tensor] = []

        for view in rig.views:
            img_t = torch.from_numpy(view.image.astype(np.float32)).permute(2, 0, 1).unsqueeze(0)
            lin = srgb_gamma_to_linear(img_t).squeeze(0).permute(1, 2, 0).contiguous()  # (H, W, 3)
            targets_lin_full.append(lin)

            h, w = view.height, view.width
            hq, wq = max(16, h // 4), max(16, w // 4)
            hh, wh = max(16, h // 2), max(16, w // 2)
            q_np = cv2.resize(lin.numpy(), (wq, hq), interpolation=cv2.INTER_AREA)
            h_np = cv2.resize(lin.numpy(), (wh, hh), interpolation=cv2.INTER_AREA)
            targets_lin_quarter.append(torch.from_numpy(q_np).to(self.device))
            targets_lin_half.append(torch.from_numpy(h_np).to(self.device))

            Ks_full.append(torch.from_numpy(view.K.astype(np.float32)).to(self.device))
            Rs_w2c.append(torch.from_numpy(view.R_w2c.astype(np.float32)).to(self.device))
            ts_w2c.append(
                torch.from_numpy((view.t_w2c / self.model.scene_scale).astype(np.float32)).to(
                    self.device
                )
            )

        ref_depth_norm_full: torch.Tensor | None = None
        ref_conf_full: torch.Tensor | None = None
        if depth_result is not None:
            ref_depth_norm_full = torch.from_numpy(
                (depth_result.depth_mm / self.model.scene_scale).astype(np.float32)
            )
            ref_conf_full = torch.from_numpy(depth_result.confidence.astype(np.float32))

        optimizer = self._build_optimizer()
        grad_accum = torch.zeros((self.model.num_gaussians,), device=self.device, dtype=torch.float32)
        grad_count = torch.zeros((self.model.num_gaussians,), device=self.device, dtype=torch.float32)

        rng = np.random.default_rng(seed)
        loss_history: list[float] = []
        n_views = len(rig.views)

        p1_end = int(0.30 * n_iters)
        p2_end = int(0.65 * n_iters)

        for it in range(n_iters):
            optimizer.zero_grad(set_to_none=True)

            # Sample view (ensure reference view visited ~30% of steps)
            if n_views == 1 or rng.random() < 0.30:
                v_idx = rig.reference_idx
            else:
                v_idx = int(rng.integers(0, n_views))

            view = rig.views[v_idx]
            h, w = view.height, view.width

            # Resolution / crop schedule
            if it < p1_end:
                target_full = targets_lin_quarter[v_idx]
                th, tw = target_full.shape[:2]
                sx, sy = tw / float(w), th / float(h)
                K_cur = Ks_full[v_idx].clone()
                K_cur[0, :] *= sx
                K_cur[1, :] *= sy
                target_crop = target_full
                x0, y0, scale_cur = 0, 0, sx
            elif it < p2_end:
                target_h = targets_lin_half[v_idx]
                hh, wh = target_h.shape[:2]
                sx, sy = wh / float(w), hh / float(h)
                cw = min(cfg.crop_size, wh)
                ch = min(cfg.crop_size, hh)
                x0 = int(rng.integers(0, max(1, wh - cw + 1))) if wh > cw else 0
                y0 = int(rng.integers(0, max(1, hh - ch + 1))) if hh > ch else 0
                K_cur = Ks_full[v_idx].clone()
                K_cur[0, :] *= sx
                K_cur[1, :] *= sy
                K_cur[0, 2] -= float(x0)
                K_cur[1, 2] -= float(y0)
                target_crop = target_h[y0 : y0 + ch, x0 : x0 + cw]
                th, tw, scale_cur = ch, cw, sx
            else:
                cw = min(cfg.crop_size, w)
                ch = min(cfg.crop_size, h)
                x0 = int(rng.integers(0, max(1, w - cw + 1))) if w > cw else 0
                y0 = int(rng.integers(0, max(1, h - ch + 1))) if h > ch else 0
                K_cur = Ks_full[v_idx].clone()
                K_cur[0, 2] -= float(x0)
                K_cur[1, 2] -= float(y0)
                target_crop = targets_lin_full[v_idx][y0 : y0 + ch, x0 : x0 + cw].to(self.device)
                th, tw, scale_cur = ch, cw, 1.0

            R_w2c_v, t_w2c_v = self.model.get_view_pose_w2c(v_idx, Rs_w2c[v_idx], ts_w2c[v_idx])

            view_dirs = None
            if self.model.sh_rest is not None and cfg.sh_degree >= 1:
                cam_center = -R_w2c_v.T @ t_w2c_v
                view_dirs = self.model.means - cam_center.unsqueeze(0)

            colors = self.model.get_colors(view_dirs)
            render = rasterize_gaussians(
                means=self.model.means,
                scales=self.model.scales,
                quats=self.model.quats,
                opacities=self.model.opacities,
                colors=colors,
                K=K_cur,
                R_w2c=R_w2c_v,
                t_w2c=t_w2c_v,
                width=tw,
                height=th,
                bg_color=(0.0, 0.0, 0.0),
                backend=backend_used,
            )

            # Mask out black undistortion borders on target
            valid_pix = (target_crop.mean(dim=-1, keepdim=True) > 1e-4).float()

            if view.is_monochrome:
                # Monochrome camera: supervise Oklab L channel only (zero chroma gradient)
                pred_bchw = torch.clamp(render.rgb, 0.0, 1.0).permute(2, 0, 1).unsqueeze(0)
                tgt_bchw = torch.clamp(target_crop, 0.0, 1.0).permute(2, 0, 1).unsqueeze(0)
                pred_L = linear_srgb_to_oklab_cuda(pred_bchw)[:, 0:1].squeeze(0).permute(1, 2, 0)
                tgt_L = linear_srgb_to_oklab_cuda(tgt_bchw)[:, 0:1].squeeze(0).permute(1, 2, 0)

                if cfg.optimize_exposure and v_idx != rig.reference_idx:
                    gain_L = self.model.cam_gain[v_idx].mean()
                    bias_L = self.model.cam_bias[v_idx].mean()
                    pred_L = pred_L * gain_L + bias_L

                l1_l = (torch.abs(pred_L - tgt_L) * valid_pix).sum() / valid_pix.sum().clamp(min=1.0)
                ssim_l = ssim_loss(pred_L * valid_pix, tgt_L * valid_pix) if min(th, tw) >= 16 else 0.0
                loss_photo = (1.0 - cfg.lambda_ssim) * l1_l + cfg.lambda_ssim * ssim_l
            else:
                pred_adj = self.model.apply_view_exposure(v_idx, render.rgb)
                l1_c = (torch.abs(pred_adj - target_crop) * valid_pix).sum() / (
                    3.0 * valid_pix.sum().clamp(min=1.0)
                )
                ssim_c = (
                    ssim_loss(
                        torch.clamp(pred_adj, 0.0, 1.0) * valid_pix,
                        torch.clamp(target_crop, 0.0, 1.0) * valid_pix,
                    )
                    if min(th, tw) >= 16
                    else 0.0
                )
                loss_photo = (1.0 - cfg.lambda_ssim) * l1_c + cfg.lambda_ssim * ssim_c

            loss = loss_photo

            # Depth anchor loss on reference view
            if (
                cfg.lambda_depth > 0.0
                and v_idx == rig.reference_idx
                and ref_depth_norm_full is not None
                and ref_conf_full is not None
            ):
                if scale_cur < 0.999:
                    d_rs = F.interpolate(
                        ref_depth_norm_full.unsqueeze(0).unsqueeze(0),
                        size=(th, tw),
                        mode="bilinear",
                        align_corners=False,
                    ).squeeze(0).squeeze(0).to(self.device)
                    c_rs = F.interpolate(
                        ref_conf_full.unsqueeze(0).unsqueeze(0),
                        size=(th, tw),
                        mode="bilinear",
                        align_corners=False,
                    ).squeeze(0).squeeze(0).to(self.device)
                    if it >= p1_end:
                        # Handle phase 2 half-res crop indexing cleanly
                        d_h = F.interpolate(
                            ref_depth_norm_full.unsqueeze(0).unsqueeze(0),
                            size=targets_lin_half[v_idx].shape[:2],
                            mode="bilinear",
                            align_corners=False,
                        ).squeeze(0).squeeze(0)
                        c_h = F.interpolate(
                            ref_conf_full.unsqueeze(0).unsqueeze(0),
                            size=targets_lin_half[v_idx].shape[:2],
                            mode="bilinear",
                            align_corners=False,
                        ).squeeze(0).squeeze(0)
                        d_rs = d_h[y0 : y0 + th, x0 : x0 + tw].to(self.device)
                        c_rs = c_h[y0 : y0 + th, x0 : x0 + tw].to(self.device)
                else:
                    d_rs = ref_depth_norm_full[y0 : y0 + th, x0 : x0 + tw].to(self.device)
                    c_rs = ref_conf_full[y0 : y0 + th, x0 : x0 + tw].to(self.device)

                pred_d = render.depth / render.alpha.clamp(min=1e-4)
                valid_d = (render.alpha > 0.3) & (d_rs > 0.01) & (c_rs > 0.1)
                if valid_d.any():
                    loss = loss + cfg.lambda_depth * (
                        torch.abs(pred_d[valid_d] - d_rs[valid_d]) * c_rs[valid_d]
                    ).mean()

            # Surfel flatness regularizer
            if cfg.lambda_flat > 0.0 and self.model.num_gaussians > 0:
                sc = self.model.scales
                min_s = sc.min(dim=-1).values
                max_s = sc.max(dim=-1).values.clamp(min=1e-6)
                loss = loss + cfg.lambda_flat * (min_s / max_s).mean()

            # Pose & exposure priors
            if cfg.optimize_poses and n_views > 1:
                loss = loss + cfg.lambda_pose * (
                    (self.model.cam_drot ** 2).mean() + (self.model.cam_dtrans ** 2).mean()
                )
            if cfg.optimize_exposure and n_views > 1:
                loss = loss + cfg.lambda_exposure * (
                    ((self.model.cam_gain - self.model.init_cam_gain) ** 2).mean()
                    + (self.model.cam_bias ** 2).mean()
                )

            loss.backward()

            # Track 2D position gradient norm for densification
            if (
                it < cfg.densify_until_iter
                and render.screen_grad() is not None
                and render.visible_indices.numel() > 0
            ):
                with torch.no_grad():
                    gnorm = render.screen_grad().norm(dim=-1)
                    # Normalize screen-space gradient by resolution
                    gnorm_norm = gnorm * (max(th, tw) * 0.5)
                    grad_accum[render.visible_indices] += gnorm_norm
                    grad_count[render.visible_indices] += 1.0

            optimizer.step()
            # Keep reference camera exposure/pose strictly locked
            with torch.no_grad():
                self.model.cam_gain[rig.reference_idx] = 1.0
                self.model.cam_bias[rig.reference_idx] = 0.0
                self.model.cam_drot[rig.reference_idx] = 0.0
                self.model.cam_dtrans[rig.reference_idx] = 0.0
                self.model.rgb_linear.clamp_(0.0, 1.5)

            loss_val = float(loss_photo.detach().item())
            loss_history.append(loss_val)

            # Periodic adaptive densification & pruning
            if (
                it > 0
                and it <= cfg.densify_until_iter
                and it % cfg.densify_interval == 0
                and self.model.num_gaussians > 0
            ):
                n_add, n_prune = self.model.densify_and_prune(grad_accum, grad_count)
                if n_add > 0 or n_prune > 0:
                    optimizer = self._build_optimizer()
                    grad_accum = torch.zeros(
                        (self.model.num_gaussians,), device=self.device, dtype=torch.float32
                    )
                    grad_count = torch.zeros(
                        (self.model.num_gaussians,), device=self.device, dtype=torch.float32
                    )
                    logger.debug(
                        f"Iter {it}: densified +{n_add}, pruned -{n_prune}, total={self.model.num_gaussians}"
                    )

        elapsed = time.perf_counter() - t0
        init_l = loss_history[0] if loss_history else 0.0
        final_l = float(np.mean(loss_history[-min(10, len(loss_history)) :])) if loss_history else 0.0
        logger.info(
            f"3DGS optimization ({backend_used}) complete in {elapsed:.1f}s: "
            f"{n_init} -> {self.model.num_gaussians} Gaussians, "
            f"loss {init_l:.4f} -> {final_l:.4f}"
        )
        return OptimizationStats(
            initial_loss=init_l,
            final_loss=final_l,
            num_gaussians_init=n_init,
            num_gaussians_final=self.model.num_gaussians,
            elapsed_seconds=elapsed,
            backend_used=backend_used,
            loss_history=loss_history,
        )
