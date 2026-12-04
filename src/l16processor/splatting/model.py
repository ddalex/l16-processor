"""3D Gaussian Splatting scene model tailored for Light L16 multi-aperture arrays."""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from l16processor.core.logging import get_logger
from l16processor.fusion.cuda_fusion import srgb_gamma_to_linear

if TYPE_CHECKING:
    from l16processor.depth.mvs_fusion import MetricDepthResult
    from l16processor.geometry.rig import CameraRig

logger = get_logger(__name__)

# SH C0 constant: f_dc * C0 + 0.5 = linear_rgb -> f_dc = (linear_rgb - 0.5) / C0
SH_C0 = 0.28209479177387814


@dataclass
class GaussianSceneConfig:
    """Configuration for L16 3D Gaussian Splatting."""

    init_stride: int = 2
    max_init_gaussians: int = 400_000
    max_gaussians: int = 550_000
    sh_degree: int = 0  # 0 = diffuse (noise-averaging for narrow baseline), 1 = linear SH
    flat_scale_ratio: float = 0.1  # Surfel thickness ratio (sz = flat_scale_ratio * sx)
    init_opacity: float = 0.85
    optimize_exposure: bool = True
    optimize_poses: bool = True
    num_iterations: int = 250
    densify_until_iter: int = 120
    densify_interval: int = 40
    densify_grad_thresh: float = 0.00025
    prune_opacity_thresh: float = 0.02
    crop_size: int = 512
    lambda_ssim: float = 0.2
    lambda_depth: float = 0.1
    lambda_flat: float = 0.05
    lambda_pose: float = 1.0
    lambda_exposure: float = 0.05
    backend: Literal["auto", "gsplat", "triton", "torch"] = "auto"


def _normals_to_quats(normals: torch.Tensor) -> torch.Tensor:
    """Compute unit quaternions (w, x, y, z) rotating +Z=[0,0,1] onto ``normals`` (N, 3)."""
    n = F.normalize(normals, dim=-1)
    z_axis = torch.zeros_like(n)
    z_axis[:, 2] = 1.0

    dot = (n * z_axis).sum(dim=-1, keepdim=True)  # (N, 1)
    cross = torch.linalg.cross(z_axis, n, dim=-1)  # (N, 3)

    # q = [1 + dot, cross] then normalize; handle anti-parallel n = [0, 0, -1]
    quats = torch.cat([1.0 + dot, cross], dim=-1)
    anti = (dot.squeeze(-1) < -0.9999)
    if anti.any():
        quats = quats.clone()
        quats[anti] = torch.tensor([0.0, 1.0, 0.0, 0.0], device=n.device, dtype=n.dtype)

    norm = quats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    # Fallback identity for degenerate zero normals
    deg = (n.norm(dim=-1) < 1e-6)
    if deg.any():
        quats = quats.clone()
        quats[deg] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=n.device, dtype=n.dtype)
        norm = quats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    return quats / norm


def _estimate_surface_normals(points_3d: torch.Tensor) -> torch.Tensor:
    """Estimate smooth surface normals (H, W, 3) from organized (H, W, 3) 3D points."""
    # Finite differences in camera frame (pointing back toward camera center -Z)
    dp_du = torch.zeros_like(points_3d)
    dp_dv = torch.zeros_like(points_3d)
    dp_du[:, 1:-1, :] = points_3d[:, 2:, :] - points_3d[:, :-2, :]
    dp_du[:, 0, :] = points_3d[:, 1, :] - points_3d[:, 0, :]
    dp_du[:, -1, :] = points_3d[:, -1, :] - points_3d[:, -2, :]

    dp_dv[1:-1, :, :] = points_3d[2:, :, :] - points_3d[:-2, :, :]
    dp_dv[0, :, :] = points_3d[1, :, :] - points_3d[0, :, :]
    dp_dv[-1, :, :] = points_3d[-1, :, :] - points_3d[-2, :, :]

    normals = torch.linalg.cross(dp_dv, dp_du, dim=-1)
    # Orient normals toward reference camera origin (dot(normal, -P) > 0)
    flip = (normals * (-points_3d)).sum(dim=-1, keepdim=True) < 0
    normals = torch.where(flip, -normals, normals)
    return F.normalize(normals + 1e-8, dim=-1)


def axis_angle_to_rotmat(rvec: torch.Tensor) -> torch.Tensor:
    """Differentiable Rodrigues formula mapping (..., 3) axis-angle -> (..., 3, 3)."""
    theta2 = (rvec * rvec).sum(dim=-1, keepdim=True)
    theta = torch.sqrt(theta2 + 1e-12)
    half_k = rvec / theta
    # Taylor fallback near zero for clean gradients
    small = theta2 < 1e-6
    sinc = torch.where(small, 1.0 - theta2 / 6.0, torch.sin(theta) / theta)
    one_m_cos_over_t2 = torch.where(
        small, 0.5 - theta2 / 24.0, (1.0 - torch.cos(theta)) / (theta2 + 1e-12)
    )

    rx, ry, rz = rvec[..., 0], rvec[..., 1], rvec[..., 2]
    zero = torch.zeros_like(rx)
    K = torch.stack(
        [
            torch.stack([zero, -rz, ry], dim=-1),
            torch.stack([rz, zero, -rx], dim=-1),
            torch.stack([-ry, rx, zero], dim=-1),
        ],
        dim=-2,
    )
    eye = torch.eye(3, device=rvec.device, dtype=rvec.dtype).expand_as(K)
    _ = half_k  # unused after Taylor-safe formulation
    return eye + sinc.unsqueeze(-1) * K + one_m_cos_over_t2.unsqueeze(-1) * (K @ K)


class L16GaussianModel(nn.Module):
    """Differentiable 3D Gaussian scene for Light L16 captures."""

    def __init__(
        self,
        num_views: int = 1,
        reference_idx: int = 0,
        scene_scale: float = 1000.0,
        config: GaussianSceneConfig | None = None,
        device: str = "cpu",
    ) -> None:
        super().__init__()
        self.config = config or GaussianSceneConfig()
        self.num_views = int(num_views)
        self.reference_idx = int(reference_idx)
        self.scene_scale = float(max(scene_scale, 1.0))
        self._device = torch.device(device)

        # Empty placeholders replaced by init_from_rig_and_depth or load_ply
        self.means = nn.Parameter(torch.empty((0, 3), dtype=torch.float32, device=self._device))
        self.log_scales = nn.Parameter(
            torch.empty((0, 3), dtype=torch.float32, device=self._device)
        )
        self.quats = nn.Parameter(torch.empty((0, 4), dtype=torch.float32, device=self._device))
        self.logit_opacities = nn.Parameter(
            torch.empty((0, 1), dtype=torch.float32, device=self._device)
        )
        self.rgb_linear = nn.Parameter(
            torch.empty((0, 3), dtype=torch.float32, device=self._device)
        )
        self.sh_rest: nn.Parameter | None
        if self.config.sh_degree >= 1:
            self.sh_rest = nn.Parameter(
                torch.empty((0, 3, 3), dtype=torch.float32, device=self._device)
            )
        else:
            self.sh_rest = None

        # Per-camera exposure affine (gain, bias) & fine pose perturbation
        self.cam_gain = nn.Parameter(
            torch.ones((self.num_views, 3), dtype=torch.float32, device=self._device)
        )
        self.cam_bias = nn.Parameter(
            torch.zeros((self.num_views, 3), dtype=torch.float32, device=self._device)
        )
        self.init_cam_gain = torch.ones((self.num_views, 3), dtype=torch.float32, device=self._device)

        self.cam_drot = nn.Parameter(
            torch.zeros((self.num_views, 3), dtype=torch.float32, device=self._device)
        )
        self.cam_dtrans = nn.Parameter(
            torch.zeros((self.num_views, 3), dtype=torch.float32, device=self._device)
        )

        # Upper clamp of Gaussian scene-linear colors (raw-native splatting raises this for HDR headroom)
        self.color_max: float = 1.5

        # Raw-native forward-model parameters (created by init_raw_params)
        self.delta_M: nn.Parameter | None = None
        self.mono_w_logits: nn.Parameter | None = None
        self.mono_log_gain: nn.Parameter | None = None
        self.raw_bias: nn.Parameter | None = None
        self.cam_dlogf: nn.Parameter | None = None
        self.cam_dpp: nn.Parameter | None = None

    def init_raw_params(self) -> None:
        """Create per-view raw-native forward-model parameters (color matrix residual, mono spectral
        weights + gain, additive raw bias, focal-scale and principal-point residuals)."""
        v, dev = self.num_views, self._device
        self.delta_M = nn.Parameter(torch.zeros((v, 3, 3), dtype=torch.float32, device=dev))
        w0 = torch.tensor([0.30, 0.59, 0.11], dtype=torch.float32, device=dev)
        logits0 = torch.log(torch.expm1(w0))  # softplus^-1
        self.mono_w_logits = nn.Parameter(logits0.unsqueeze(0).repeat(v, 1).contiguous())
        self.mono_log_gain = nn.Parameter(torch.zeros((v,), dtype=torch.float32, device=dev))
        self.raw_bias = nn.Parameter(torch.zeros((v,), dtype=torch.float32, device=dev))
        self.cam_dlogf = nn.Parameter(torch.zeros((v,), dtype=torch.float32, device=dev))
        self.cam_dpp = nn.Parameter(torch.zeros((v, 2), dtype=torch.float32, device=dev))

    def mono_weights(self, view_idx: int) -> torch.Tensor:
        """Normalized (sum=1) non-negative spectral weights of a monochrome view."""
        assert self.mono_w_logits is not None
        w = F.softplus(self.mono_w_logits[view_idx])
        return w / w.sum().clamp(min=1e-6)

    @property
    def num_gaussians(self) -> int:
        return int(self.means.shape[0])

    @property
    def scales(self) -> torch.Tensor:
        return torch.exp(self.log_scales.clamp(-12.0, 2.0))

    @property
    def opacities(self) -> torch.Tensor:
        return torch.sigmoid(self.logit_opacities)

    def get_colors(self, view_dirs: torch.Tensor | None = None) -> torch.Tensor:
        """Return clamped linear RGB colors (N, 3) (plus optional degree-1 SH)."""
        base = self.rgb_linear
        if self.sh_rest is not None and view_dirs is not None and self.config.sh_degree >= 1:
            # Degree-1 SH basis: y, z, x weighted by 0.4886025
            c1 = 0.4886025119029199
            dirs = F.normalize(view_dirs, dim=-1)
            # sh_rest: (N, 3, 3) -> dot with [y, z, x]
            basis = torch.stack([dirs[:, 1], dirs[:, 2], dirs[:, 0]], dim=-1) * c1  # (N, 3)
            delta = torch.einsum("nkc,nk->nc", self.sh_rest, basis)
            base = base + delta
        return torch.clamp(base, 0.0, self.color_max)

    def get_view_pose_w2c(
        self,
        view_idx: int,
        base_R_w2c: torch.Tensor,
        base_t_w2c: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply learnable fine pose residual to view ``view_idx`` (ref stays fixed)."""
        if view_idx == self.reference_idx or not self.config.optimize_poses:
            return base_R_w2c, base_t_w2c
        dR = axis_angle_to_rotmat(self.cam_drot[view_idx])
        dt = self.cam_dtrans[view_idx]
        return dR @ base_R_w2c, base_t_w2c + dt

    def apply_view_exposure(self, view_idx: int, linear_rgb: torch.Tensor) -> torch.Tensor:
        """Apply per-view affine gain/bias (reference camera stays identity)."""
        if view_idx == self.reference_idx or not self.config.optimize_exposure:
            return linear_rgb
        gain = self.cam_gain[view_idx].view(1, 1, 3)
        bias = self.cam_bias[view_idx].view(1, 1, 3)
        return linear_rgb * gain + bias

    @classmethod
    def from_rig_and_depth(
        cls,
        rig: CameraRig,
        depth_result: MetricDepthResult,
        config: GaussianSceneConfig | None = None,
        device: str = "cpu",
    ) -> L16GaussianModel:
        """Initialize surface-aligned 3D Gaussians from CameraRig + fused metric depth."""
        cfg = config or GaussianSceneConfig()
        ref = rig.reference_view
        depth_mm = depth_result.depth_mm
        h, w = depth_mm.shape

        # Compute scene scale = median valid metric depth
        valid_d = depth_mm[np.isfinite(depth_mm) & (depth_mm > 50.0)]
        scene_scale = float(np.median(valid_d)) if valid_d.size > 0 else 1000.0

        # Auto-adjust stride so initial Gaussian count fits memory budget
        stride = max(1, int(cfg.init_stride))
        while (h // stride) * (w // stride) > cfg.max_init_gaussians:
            stride += 1

        dev = torch.device(device)
        ys = torch.arange(0, h, stride, device=dev, dtype=torch.float32)
        xs = torch.arange(0, w, stride, device=dev, dtype=torch.float32)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")

        depth_sub = torch.from_numpy(depth_mm[::stride, ::stride]).to(dev, dtype=torch.float32)
        K_inv = torch.from_numpy(np.linalg.inv(ref.K)).to(dev, dtype=torch.float32)

        ones = torch.ones_like(xx)
        pix = torch.stack([xx, yy, ones], dim=-1)  # (Hs, Ws, 3)
        rays = torch.einsum("ij,hwj->hwi", K_inv, pix)
        pts_mm = rays * depth_sub.unsqueeze(-1)  # (Hs, Ws, 3)

        normals = _estimate_surface_normals(pts_mm)  # (Hs, Ws, 3)
        quats_grid = _normals_to_quats(normals.reshape(-1, 3))

        # Tangent footprint in normalized scene units
        fx = float(ref.K[0, 0])
        sx = (0.75 * depth_sub / max(fx, 1.0) * stride) / scene_scale
        sx = sx.clamp(min=1e-5, max=0.5)
        sz = sx * float(cfg.flat_scale_ratio)
        scales_grid = torch.stack([sx, sx, sz], dim=-1).reshape(-1, 3)

        # Colors in linear RGB
        img_sub = ref.image[::stride, ::stride]
        img_t = torch.from_numpy(img_sub).to(dev, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)
        lin_rgb = srgb_gamma_to_linear(img_t).squeeze(0).permute(1, 2, 0).reshape(-1, 3)

        # Mask invalid/border pixels
        valid_mask = (depth_sub.reshape(-1) > 50.0) & torch.isfinite(depth_sub.reshape(-1))
        means_norm = (pts_mm.reshape(-1, 3) / scene_scale)[valid_mask]
        scales_init = scales_grid[valid_mask]
        quats_init = quats_grid[valid_mask]
        cols_init = lin_rgb[valid_mask]

        # Append disoccluded secondary points if available
        if (
            depth_result.disoccluded_points_world is not None
            and len(depth_result.disoccluded_points_world) > 0
        ):
            d_pts = torch.from_numpy(depth_result.disoccluded_points_world).to(dev, dtype=torch.float32)
            d_cols = torch.from_numpy(depth_result.disoccluded_colors_linear).to(dev, dtype=torch.float32)
            d_means = d_pts / scene_scale
            # Slightly larger stride for disocclusion points
            d_z = d_pts[:, 2].clamp(min=100.0)
            d_sx = (0.85 * d_z / max(fx, 1.0) * max(stride, 2)) / scene_scale
            d_sz = d_sx * float(cfg.flat_scale_ratio)
            d_scales = torch.stack([d_sx, d_sx, d_sz], dim=-1)
            d_quats = torch.zeros((len(d_pts), 4), device=dev, dtype=torch.float32)
            d_quats[:, 0] = 1.0

            means_norm = torch.cat([means_norm, d_means], dim=0)
            scales_init = torch.cat([scales_init, d_scales], dim=0)
            quats_init = torch.cat([quats_init, d_quats], dim=0)
            cols_init = torch.cat([cols_init, d_cols], dim=0)

        model = cls(
            num_views=len(rig.views),
            reference_idx=rig.reference_idx,
            scene_scale=scene_scale,
            config=cfg,
            device=str(dev),
        )
        n_gauss = means_norm.shape[0]
        logit_op = math.log(cfg.init_opacity / max(1.0 - cfg.init_opacity, 1e-4))

        model.means = nn.Parameter(means_norm.contiguous())
        model.log_scales = nn.Parameter(torch.log(scales_init.clamp(min=1e-6)).contiguous())
        model.quats = nn.Parameter(quats_init.contiguous())
        model.logit_opacities = nn.Parameter(
            torch.full((n_gauss, 1), logit_op, dtype=torch.float32, device=dev)
        )
        model.rgb_linear = nn.Parameter(cols_init.clamp(0.0, 1.0).contiguous())
        if cfg.sh_degree >= 1:
            model.sh_rest = nn.Parameter(
                torch.zeros((n_gauss, 3, 3), dtype=torch.float32, device=dev)
            )

        # Initialize per-camera brightness gains from factory relative_brightness
        gains = torch.ones((len(rig.views), 3), dtype=torch.float32, device=dev)
        ref_rb = max(float(ref.relative_brightness), 1e-4)
        for i, v in enumerate(rig.views):
            if i != rig.reference_idx and v.relative_brightness > 1e-4:
                gains[i] = ref_rb / float(v.relative_brightness)
        model.cam_gain = nn.Parameter(gains.clone())
        model.init_cam_gain = gains.clone()
        return model

    @torch.no_grad()
    def densify_and_prune(
        self,
        grad_accum: torch.Tensor,
        grad_count: torch.Tensor,
        max_gaussians: int | None = None,
    ) -> tuple[int, int]:
        """Adaptive densification (clone/split high-grad Gaussians) and opacity pruning."""
        max_g = max_gaussians or self.config.max_gaussians
        avg_grad = grad_accum / grad_count.clamp(min=1.0)
        scales = self.scales
        max_scale = scales.max(dim=-1).values

        # Keep mask: prune transparent or NaN Gaussians
        opacities = self.opacities.squeeze(-1)
        valid = (
            torch.isfinite(self.means).all(dim=-1)
            & torch.isfinite(self.log_scales).all(dim=-1)
            & (opacities >= self.config.prune_opacity_thresh)
            & (max_scale < 0.25)
        )
        n_pruned = int((~valid).sum().item())

        means = self.means.data[valid]
        log_scales = self.log_scales.data[valid]
        quats = self.quats.data[valid]
        logit_op = self.logit_opacities.data[valid]
        rgb = self.rgb_linear.data[valid]
        sh_rest = self.sh_rest.data[valid] if self.sh_rest is not None else None
        avg_grad = avg_grad[valid]
        scales_v = scales[valid]
        max_scale_v = scales_v.max(dim=-1).values

        n_added = 0
        room = max(0, max_g - means.shape[0])
        if room > 0:
            high_grad = avg_grad >= self.config.densify_grad_thresh
            scale_split_thresh = 0.015
            clone_mask = high_grad & (max_scale_v <= scale_split_thresh)
            split_mask = high_grad & (max_scale_v > scale_split_thresh)

            new_means = []
            new_log_scales = []
            new_quats = []
            new_logit_op = []
            new_rgb = []
            new_sh_rest = []

            if clone_mask.any():
                idx_c = torch.where(clone_mask)[0][:room]
                new_means.append(means[idx_c])
                new_log_scales.append(log_scales[idx_c])
                new_quats.append(quats[idx_c])
                new_logit_op.append(logit_op[idx_c])
                new_rgb.append(rgb[idx_c])
                if sh_rest is not None:
                    new_sh_rest.append(sh_rest[idx_c])
                room -= len(idx_c)

            if split_mask.any() and room >= 2:
                idx_s = torch.where(split_mask)[0][: room // 2]
                # Split along principal tangent axis with 0.7x scale
                offset = torch.randn_like(means[idx_s]) * (scales_v[idx_s] * 0.35)
                split_ls = log_scales[idx_s] - math.log(1.6)
                for sign in (-1.0, 1.0):
                    new_means.append(means[idx_s] + sign * offset)
                    new_log_scales.append(split_ls)
                    new_quats.append(quats[idx_s])
                    new_logit_op.append(logit_op[idx_s])
                    new_rgb.append(rgb[idx_s])
                    if sh_rest is not None:
                        new_sh_rest.append(sh_rest[idx_s])

            if new_means:
                n_added = sum(m.shape[0] for m in new_means)
                means = torch.cat([means, *new_means], dim=0)
                log_scales = torch.cat([log_scales, *new_log_scales], dim=0)
                quats = torch.cat([quats, *new_quats], dim=0)
                logit_op = torch.cat([logit_op, *new_logit_op], dim=0)
                rgb = torch.cat([rgb, *new_rgb], dim=0)
                if sh_rest is not None:
                    sh_rest = torch.cat([sh_rest, *new_sh_rest], dim=0)

        self.means = nn.Parameter(means.contiguous())
        self.log_scales = nn.Parameter(log_scales.contiguous())
        self.quats = nn.Parameter(quats.contiguous())
        self.logit_opacities = nn.Parameter(logit_op.contiguous())
        self.rgb_linear = nn.Parameter(rgb.contiguous())
        if self.sh_rest is not None and sh_rest is not None:
            self.sh_rest = nn.Parameter(sh_rest.contiguous())
        return n_added, n_pruned

    @torch.no_grad()
    def export_ply(self, path: Path | str) -> None:
        """Export scene as standard 3DGS binary little-endian .ply (millimeter world units)."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        xyz = (self.means.detach().cpu().numpy() * self.scene_scale).astype(np.float32)
        n = xyz.shape[0]
        normals = np.zeros((n, 3), dtype=np.float32)
        f_dc = ((self.rgb_linear.detach().cpu().numpy() - 0.5) / SH_C0).astype(np.float32)
        opacity = self.logit_opacities.detach().cpu().numpy().astype(np.float32)
        scale = (
            self.log_scales.detach().cpu().numpy() + math.log(self.scene_scale)
        ).astype(np.float32)
        rot = F.normalize(self.quats.detach(), dim=-1).cpu().numpy().astype(np.float32)

        attrs = np.hstack([xyz, normals, f_dc, opacity, scale, rot]).astype("<f4")
        prop_names = [
            "x", "y", "z",
            "nx", "ny", "nz",
            "f_dc_0", "f_dc_1", "f_dc_2",
            "opacity",
            "scale_0", "scale_1", "scale_2",
            "rot_0", "rot_1", "rot_2", "rot_3",
        ]
        header = (
            "ply\n"
            "format binary_little_endian 1.0\n"
            f"element vertex {n}\n"
            + "".join(f"property float {p}\n" for p in prop_names)
            + f"comment l16_scene_scale {self.scene_scale:.6f}\n"
            + "end_header\n"
        )
        with open(out_path, "wb") as f:
            f.write(header.encode("ascii"))
            f.write(attrs.tobytes())
        logger.info(f"Exported 3DGS PLY ({n} Gaussians) to {out_path}")

    @torch.no_grad()
    def save_checkpoint(self, path: Path | str) -> Path:
        """Persist the full scene + raw-native parameters as a torch checkpoint (``.pt``)."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        state: dict = {
            "means": self.means.detach().cpu(),
            "log_scales": self.log_scales.detach().cpu(),
            "quats": self.quats.detach().cpu(),
            "logit_opacities": self.logit_opacities.detach().cpu(),
            "rgb_linear": self.rgb_linear.detach().cpu(),
            "sh_rest": self.sh_rest.detach().cpu() if self.sh_rest is not None else None,
            "num_views": self.num_views,
            "reference_idx": self.reference_idx,
            "scene_scale": self.scene_scale,
            "color_max": self.color_max,
            "config": self.config,
        }
        torch.save(state, out_path)
        logger.info(f"Saved 3DGS checkpoint ({self.num_gaussians} Gaussians) to {out_path}")
        return out_path

    @classmethod
    def load_checkpoint(cls, path: Path | str, device: str = "cpu") -> L16GaussianModel:
        """Load a checkpoint exported by ``save_checkpoint``."""
        in_path = Path(path)
        state = torch.load(in_path, map_location=device, weights_only=False)
        dev = torch.device(device)
        model = cls(
            num_views=state["num_views"],
            reference_idx=state["reference_idx"],
            scene_scale=state["scene_scale"],
            config=state["config"],
            device=str(dev),
        )
        model.means = nn.Parameter(state["means"].to(dev))
        model.log_scales = nn.Parameter(state["log_scales"].to(dev))
        model.quats = nn.Parameter(state["quats"].to(dev))
        model.logit_opacities = nn.Parameter(state["logit_opacities"].to(dev))
        model.rgb_linear = nn.Parameter(state["rgb_linear"].to(dev))
        if state["sh_rest"] is not None:
            model.sh_rest = nn.Parameter(state["sh_rest"].to(dev))
        model.color_max = state["color_max"]
        return model

    @classmethod
    def load_ply(cls, path: Path | str, device: str = "cpu") -> L16GaussianModel:
        """Load 3DGS binary little-endian .ply exported by ``export_ply``."""
        in_path = Path(path)
        with open(in_path, "rb") as f:
            header_lines: list[str] = []
            while True:
                line = f.readline().decode("ascii")
                header_lines.append(line.strip())
                if line.strip() == "end_header":
                    break
            raw_bytes = f.read()

        n = 0
        scene_scale = 1000.0
        props: list[str] = []
        for line in header_lines:
            if line.startswith("element vertex "):
                n = int(line.split()[-1])
            elif line.startswith("property float "):
                props.append(line.split()[-1])
            elif line.startswith("comment l16_scene_scale "):
                scene_scale = float(line.split()[-1])

        n_props = len(props)
        expected = n * n_props * 4
        if len(raw_bytes) < expected:
            raise ValueError(f"Truncated PLY file {in_path}: expected {expected} bytes, got {len(raw_bytes)}")

        arr = np.frombuffer(raw_bytes[:expected], dtype="<f4").reshape(n, n_props)
        prop_idx = {name: i for i, name in enumerate(props)}

        xyz_mm = arr[:, [prop_idx["x"], prop_idx["y"], prop_idx["z"]]]
        f_dc = arr[:, [prop_idx["f_dc_0"], prop_idx["f_dc_1"], prop_idx["f_dc_2"]]]
        opacity = arr[:, [prop_idx["opacity"]]]
        scale_mm = arr[:, [prop_idx["scale_0"], prop_idx["scale_1"], prop_idx["scale_2"]]]
        rot = arr[:, [prop_idx["rot_0"], prop_idx["rot_1"], prop_idx["rot_2"], prop_idx["rot_3"]]]

        dev = torch.device(device)
        model = cls(num_views=1, reference_idx=0, scene_scale=scene_scale, device=str(dev))
        model.means = nn.Parameter(torch.from_numpy(xyz_mm / scene_scale).to(dev))
        model.rgb_linear = nn.Parameter(
            torch.from_numpy(np.clip(f_dc * SH_C0 + 0.5, 0.0, 1.5)).to(dev)
        )
        model.logit_opacities = nn.Parameter(torch.from_numpy(opacity.copy()).to(dev))
        model.log_scales = nn.Parameter(
            torch.from_numpy(scale_mm - math.log(scene_scale)).to(dev)
        )
        model.quats = nn.Parameter(torch.from_numpy(rot.copy()).to(dev))
        _ = struct.calcsize("<f")
        return model
