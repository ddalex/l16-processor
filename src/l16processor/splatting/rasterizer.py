"""Differentiable 3D Gaussian Splatting rasterizer with pluggable backends.

Backends:
  - ``gsplat``: optional external CUDA extension if preinstalled.
  - ``triton``: built-in 16x16 tiled GPU forward+backward Triton kernel
    (compatible with PyTorch 2.7 + Triton 3.3 without nvcc compilation).
  - ``torch``: vectorized PyTorch tiled reference rasterizer (works on CPU
    and GPU; used for CPU tests and autograd gradcheck verification).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F

from l16processor.core.logging import get_logger

logger = get_logger(__name__)

TILE_SIZE = 16

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


@dataclass
class RenderOutput:
    """Output of Gaussian rasterization."""

    rgb: torch.Tensor      # (H, W, 3) linear RGB
    depth: torch.Tensor    # (H, W) expected depth (same units as means)
    alpha: torch.Tensor    # (H, W) accumulated opacity in [0, 1]
    means2d: torch.Tensor  # (M, 2) projected 2D centers (grad-enabled for densification)
    radii: torch.Tensor    # (M,) pixel radii
    visible_indices: torch.Tensor  # (M,) indices into input Gaussian arrays
    means2d_full: torch.Tensor | None = None  # gsplat: original means2d (has retain_grad), all N rows

    def screen_grad(self) -> torch.Tensor | None:
        """Screen-space position gradient of the visible Gaussians ``(M, 2)`` (densification signal)."""
        if self.means2d_full is not None:
            g = self.means2d_full.grad  # (C, N, 2) for gsplat
            if g is None:
                return None
            if g.dim() == 3:
                g = g[0]
            return g[self.visible_indices]
        return self.means2d.grad


def _ensure_gsplat_env() -> None:
    """Pin the CUDA arch used by gsplat's JIT build so the compiled extension is cached and reused.

    gsplat JIT-compiles its CUDA extension on first import (about 70-95 s).  Without a pinned
    ``TORCH_CUDA_ARCH_LIST`` the build flags (and thus the cache key) can differ between processes.
    """
    if "TORCH_CUDA_ARCH_LIST" not in os.environ and torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"


def resolve_backend(
    requested: Literal["auto", "gsplat", "triton", "torch"],
    device: torch.device,
) -> Literal["gsplat", "triton", "torch"]:
    """Choose best available rasterizer backend for ``device``."""
    if requested != "auto":
        if requested == "triton" and (device.type != "cuda" or not _HAS_TRITON):
            return "torch"
        if requested == "gsplat" and device.type != "cuda":
            return "torch"
        return requested

    if device.type == "cuda":
        try:
            _ensure_gsplat_env()
            import gsplat  # type: ignore[import-not-found]  # noqa: F401

            return "gsplat"
        except ImportError:
            pass
        if _HAS_TRITON:
            return "triton"
    return "torch"


def _quats_to_rotmats(quats: torch.Tensor) -> torch.Tensor:
    """Normalize quaternions (w, x, y, z) and convert (N, 4) -> (N, 3, 3)."""
    q = F.normalize(quats, dim=-1)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    row0 = torch.stack([1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)], dim=-1)
    row1 = torch.stack([2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)], dim=-1)
    row2 = torch.stack([2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def project_gaussians(
    means: torch.Tensor,      # (N, 3)
    scales: torch.Tensor,     # (N, 3)
    quats: torch.Tensor,      # (N, 4)
    K: torch.Tensor,          # (3, 3)
    R_w2c: torch.Tensor,      # (3, 3)
    t_w2c: torch.Tensor,      # (3,)
    width: int,
    height: int,
    z_near: float = 0.05,
    eps2d: float = 0.3,
) -> tuple[
    torch.Tensor,  # visible_mask (N,)
    torch.Tensor,  # means2d (M, 2)
    torch.Tensor,  # conic (M, 3) [a, b, c]
    torch.Tensor,  # radii (M,) float
    torch.Tensor,  # depths (M,)
]:
    """Differentiable EWA splatting projection from 3D Gaussians to 2D screen conics."""
    p_cam = means @ R_w2c.T + t_w2c.unsqueeze(0)  # (N, 3)
    z = p_cam[:, 2]
    in_front = z > z_near

    fx = K[0, 0]
    fy = K[1, 1]
    cx = K[0, 2]
    cy = K[1, 2]

    safe_z = torch.where(in_front, z, torch.ones_like(z))
    u = fx * (p_cam[:, 0] / safe_z) + cx
    v = fy * (p_cam[:, 1] / safe_z) + cy

    # 3D covariance in camera coordinates
    R_q = _quats_to_rotmats(quats)  # (N, 3, 3)
    M_mat = R_q * scales.unsqueeze(1)  # (N, 3, 3)
    Sigma_world = M_mat @ M_mat.transpose(-1, -2)
    Sigma_cam = R_w2c.unsqueeze(0) @ Sigma_world @ R_w2c.T.unsqueeze(0)

    # EWA Jacobian J with clamped tangent projections
    lim_x = 1.3 * torch.maximum(cx, width - cx) / fx.clamp(min=1e-3)
    lim_y = 1.3 * torch.maximum(cy, height - cy) / fy.clamp(min=1e-3)
    tx = torch.clamp(p_cam[:, 0] / safe_z, -lim_x, lim_x)
    ty = torch.clamp(p_cam[:, 1] / safe_z, -lim_y, lim_y)

    inv_z = 1.0 / safe_z
    zeros = torch.zeros_like(inv_z)
    J_row0 = torch.stack([fx * inv_z, zeros, -fx * tx * inv_z], dim=-1)
    J_row1 = torch.stack([zeros, fy * inv_z, -fy * ty * inv_z], dim=-1)
    J = torch.stack([J_row0, J_row1], dim=-2)  # (N, 2, 3)

    cov2d = J @ Sigma_cam @ J.transpose(-1, -2)  # (N, 2, 2)
    s_xx = cov2d[:, 0, 0] + eps2d
    s_xy = cov2d[:, 0, 1]
    s_yy = cov2d[:, 1, 1] + eps2d

    det = s_xx * s_yy - s_xy * s_xy
    valid_det = det > 1e-6

    # 3-sigma bounding radius from max eigenvalue
    mid = 0.5 * (s_xx + s_yy)
    half_diff = 0.5 * (s_xx - s_yy)
    disc = torch.sqrt(torch.clamp(half_diff * half_diff + s_xy * s_xy, min=1e-8))
    lambda_max = torch.clamp(mid + disc, min=1e-6)
    radii_all = torch.ceil(3.0 * torch.sqrt(lambda_max))

    in_frustum = (
        in_front
        & valid_det
        & (u + radii_all >= 0.0)
        & (u - radii_all < float(width))
        & (v + radii_all >= 0.0)
        & (v - radii_all < float(height))
    )

    idx = torch.where(in_frustum)[0]
    means2d = torch.stack([u[idx], v[idx]], dim=-1)
    det_v = det[idx]
    conic = torch.stack(
        [s_yy[idx] / det_v, -s_xy[idx] / det_v, s_xx[idx] / det_v],
        dim=-1,
    )
    return idx, means2d, conic, radii_all[idx], z[idx]


def _build_tile_bins(
    means2d: torch.Tensor,
    radii: torch.Tensor,
    depths: torch.Tensor,
    width: int,
    height: int,
    tile_size: int = TILE_SIZE,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    """Assign Gaussians to overlapping 16x16 tiles and sort by (tile_id, depth)."""
    device = means2d.device
    n_tiles_x = math.ceil(width / tile_size)
    n_tiles_y = math.ceil(height / tile_size)
    n_tiles = n_tiles_x * n_tiles_y

    if means2d.shape[0] == 0:
        empty = torch.empty((0,), dtype=torch.int32, device=device)
        zeros = torch.zeros((n_tiles,), dtype=torch.int32, device=device)
        return empty, zeros, zeros, n_tiles_x, n_tiles_y

    with torch.no_grad():
        u = means2d[:, 0]
        v = means2d[:, 1]
        tx_min = torch.clamp(torch.floor((u - radii) / tile_size).int(), 0, n_tiles_x - 1)
        tx_max = torch.clamp(torch.floor((u + radii) / tile_size).int(), 0, n_tiles_x - 1)
        ty_min = torch.clamp(torch.floor((v - radii) / tile_size).int(), 0, n_tiles_y - 1)
        ty_max = torch.clamp(torch.floor((v + radii) / tile_size).int(), 0, n_tiles_y - 1)

        nx = tx_max - tx_min + 1
        ny = ty_max - ty_min + 1
        counts = nx * ny
        total_pairs = int(counts.sum().item())
        if total_pairs == 0:
            empty = torch.empty((0,), dtype=torch.int32, device=device)
            zeros = torch.zeros((n_tiles,), dtype=torch.int32, device=device)
            return empty, zeros, zeros, n_tiles_x, n_tiles_y

        # Repeat Gaussian indices according to tile coverage count
        g_ids = torch.repeat_interleave(
            torch.arange(means2d.shape[0], device=device, dtype=torch.int32), counts.long()
        )
        offsets = torch.cumsum(counts, dim=0) - counts
        local_idx = torch.arange(total_pairs, device=device, dtype=torch.int64) - torch.repeat_interleave(
            offsets.long(), counts.long()
        )
        nx_rep = torch.repeat_interleave(nx.long(), counts.long())
        tx_min_rep = torch.repeat_interleave(tx_min.long(), counts.long())
        ty_min_rep = torch.repeat_interleave(ty_min.long(), counts.long())

        dx_t = local_idx % nx_rep
        dy_t = local_idx // nx_rep
        tile_ids = (ty_min_rep + dy_t) * n_tiles_x + (tx_min_rep + dx_t)

        # Depth bit-cast to uint32-compatible positive int64 key (depths > 0)
        depth_bits = depths[g_ids.long()].detach().float().view(torch.int32).to(torch.int64)
        sort_keys = (tile_ids << 32) | (depth_bits & 0xFFFFFFFF)
        perm = torch.argsort(sort_keys)

        sorted_tile_ids = tile_ids[perm]
        sorted_g_ids = g_ids[perm]

        tile_counts = torch.bincount(sorted_tile_ids, minlength=n_tiles).to(torch.int32)
        tile_ends = torch.cumsum(tile_counts, dim=0).to(torch.int32)
        tile_starts = tile_ends - tile_counts

    return sorted_g_ids, tile_starts, tile_ends, n_tiles_x, n_tiles_y


if _HAS_TRITON:

    @triton.jit
    def _splat_fwd_kernel(
        means2d_ptr,
        conic_ptr,
        opacities_ptr,
        colors_ptr,
        depths_ptr,
        sorted_g_ptr,
        tile_starts_ptr,
        tile_ends_ptr,
        out_rgb_ptr,
        out_depth_ptr,
        out_alpha_ptr,
        out_T_ptr,
        out_last_ptr,
        bg_r,
        bg_g,
        bg_b,
        width,
        height,
        n_tiles_x,
        TILE: tl.constexpr,
    ):
        tx = tl.program_id(0)
        ty = tl.program_id(1)
        tile_id = ty * n_tiles_x + tx

        start = tl.load(tile_starts_ptr + tile_id)
        end = tl.load(tile_ends_ptr + tile_id)

        offs_x = tx * TILE + tl.arange(0, TILE)
        offs_y = ty * TILE + tl.arange(0, TILE)
        px = offs_x[None, :].to(tl.float32)
        py = offs_y[:, None].to(tl.float32)
        in_bounds = (offs_y[:, None] < height) & (offs_x[None, :] < width)

        T = tl.full((TILE, TILE), 1.0, dtype=tl.float32)
        acc_r = tl.zeros((TILE, TILE), dtype=tl.float32)
        acc_g = tl.zeros((TILE, TILE), dtype=tl.float32)
        acc_b = tl.zeros((TILE, TILE), dtype=tl.float32)
        acc_d = tl.zeros((TILE, TILE), dtype=tl.float32)
        last_k = tl.full((TILE, TILE), -1, dtype=tl.int32)

        for k in range(start, end):
            g = tl.load(sorted_g_ptr + k)
            u = tl.load(means2d_ptr + g * 2 + 0)
            v = tl.load(means2d_ptr + g * 2 + 1)
            a = tl.load(conic_ptr + g * 3 + 0)
            b = tl.load(conic_ptr + g * 3 + 1)
            c = tl.load(conic_ptr + g * 3 + 2)
            op = tl.load(opacities_ptr + g)
            cr = tl.load(colors_ptr + g * 3 + 0)
            cg = tl.load(colors_ptr + g * 3 + 1)
            cb = tl.load(colors_ptr + g * 3 + 2)
            zg = tl.load(depths_ptr + g)

            dx = px - u
            dy = py - v
            power = -0.5 * (a * dx * dx + 2.0 * b * dx * dy + c * dy * dy)
            gauss = tl.exp(tl.minimum(power, 0.0))
            alpha = tl.minimum(0.99, op * gauss)

            active = in_bounds & (power <= 0.0) & (alpha > 1e-4) & (T >= 1e-4)
            w = tl.where(active, T * alpha, 0.0)
            acc_r += w * cr
            acc_g += w * cg
            acc_b += w * cb
            acc_d += w * zg
            T = tl.where(active, T * (1.0 - alpha), T)
            last_k = tl.where(active, k, last_k)

        out_r = acc_r + T * bg_r
        out_g = acc_g + T * bg_g
        out_b = acc_b + T * bg_b
        out_a = 1.0 - T

        pix_idx = offs_y[:, None] * width + offs_x[None, :]
        tl.store(out_rgb_ptr + pix_idx * 3 + 0, out_r, mask=in_bounds)
        tl.store(out_rgb_ptr + pix_idx * 3 + 1, out_g, mask=in_bounds)
        tl.store(out_rgb_ptr + pix_idx * 3 + 2, out_b, mask=in_bounds)
        tl.store(out_depth_ptr + pix_idx, acc_d, mask=in_bounds)
        tl.store(out_alpha_ptr + pix_idx, out_a, mask=in_bounds)
        tl.store(out_T_ptr + pix_idx, T, mask=in_bounds)
        tl.store(out_last_ptr + pix_idx, last_k, mask=in_bounds)

    @triton.jit
    def _splat_bwd_kernel(
        means2d_ptr,
        conic_ptr,
        opacities_ptr,
        colors_ptr,
        depths_ptr,
        sorted_g_ptr,
        tile_starts_ptr,
        tile_ends_ptr,
        T_final_ptr,
        last_k_ptr,
        dL_drgb_ptr,
        dL_ddepth_ptr,
        dL_dalpha_ptr,
        grad_means2d_ptr,
        grad_conic_ptr,
        grad_opacities_ptr,
        grad_colors_ptr,
        grad_depths_ptr,
        bg_r,
        bg_g,
        bg_b,
        width,
        height,
        n_tiles_x,
        TILE: tl.constexpr,
    ):
        tx = tl.program_id(0)
        ty = tl.program_id(1)
        tile_id = ty * n_tiles_x + tx

        start = tl.load(tile_starts_ptr + tile_id)
        end = tl.load(tile_ends_ptr + tile_id)

        offs_x = tx * TILE + tl.arange(0, TILE)
        offs_y = ty * TILE + tl.arange(0, TILE)
        px = offs_x[None, :].to(tl.float32)
        py = offs_y[:, None].to(tl.float32)
        in_bounds = (offs_y[:, None] < height) & (offs_x[None, :] < width)

        pix_idx = offs_y[:, None] * width + offs_x[None, :]
        T_final = tl.load(T_final_ptr + pix_idx, mask=in_bounds, other=1.0)
        last_k = tl.load(last_k_ptr + pix_idx, mask=in_bounds, other=-1)

        dL_dr = tl.load(dL_drgb_ptr + pix_idx * 3 + 0, mask=in_bounds, other=0.0)
        dL_dg = tl.load(dL_drgb_ptr + pix_idx * 3 + 1, mask=in_bounds, other=0.0)
        dL_db = tl.load(dL_drgb_ptr + pix_idx * 3 + 2, mask=in_bounds, other=0.0)
        dL_dd = tl.load(dL_ddepth_ptr + pix_idx, mask=in_bounds, other=0.0)
        dL_da = tl.load(dL_dalpha_ptr + pix_idx, mask=in_bounds, other=0.0)

        T_curr = T_final
        S_r = T_final * bg_r
        S_g = T_final * bg_g
        S_b = T_final * bg_b
        S_d = tl.zeros((TILE, TILE), dtype=tl.float32)

        count = end - start
        for rev in range(count):
            k = end - 1 - rev
            g = tl.load(sorted_g_ptr + k)
            u = tl.load(means2d_ptr + g * 2 + 0)
            v = tl.load(means2d_ptr + g * 2 + 1)
            a = tl.load(conic_ptr + g * 3 + 0)
            b = tl.load(conic_ptr + g * 3 + 1)
            c = tl.load(conic_ptr + g * 3 + 2)
            op = tl.load(opacities_ptr + g)
            cr = tl.load(colors_ptr + g * 3 + 0)
            cg = tl.load(colors_ptr + g * 3 + 1)
            cb = tl.load(colors_ptr + g * 3 + 2)
            zg = tl.load(depths_ptr + g)

            dx = px - u
            dy = py - v
            power = -0.5 * (a * dx * dx + 2.0 * b * dx * dy + c * dy * dy)
            gauss = tl.exp(tl.minimum(power, 0.0))
            raw_alpha = op * gauss
            alpha = tl.minimum(0.99, raw_alpha)

            active = in_bounds & (k <= last_k) & (power <= 0.0) & (alpha > 1e-4)
            one_m_a = 1.0 - alpha
            T_k = tl.where(active, T_curr / one_m_a, T_curr)
            w = tl.where(active, T_k * alpha, 0.0)

            # Color and depth gradients
            g_cr = tl.sum(w * dL_dr)
            g_cg = tl.sum(w * dL_dg)
            g_cb = tl.sum(w * dL_db)
            g_z = tl.sum(w * dL_dd)

            # Alpha gradient
            d_alpha = (
                dL_dr * (T_k * cr - S_r / one_m_a)
                + dL_dg * (T_k * cg - S_g / one_m_a)
                + dL_db * (T_k * cb - S_b / one_m_a)
                + dL_dd * (T_k * zg - S_d / one_m_a)
                + dL_da * (T_final / one_m_a)
            )
            d_raw_alpha = tl.where(active & (raw_alpha < 0.99), d_alpha, 0.0)
            g_op = tl.sum(d_raw_alpha * gauss)
            d_power = d_raw_alpha * op * gauss

            g_u = tl.sum(d_power * (a * dx + b * dy))
            g_v = tl.sum(d_power * (b * dx + c * dy))
            g_a = tl.sum(d_power * (-0.5 * dx * dx))
            g_b = tl.sum(d_power * (-dx * dy))
            g_c = tl.sum(d_power * (-0.5 * dy * dy))

            tl.atomic_add(grad_colors_ptr + g * 3 + 0, g_cr)
            tl.atomic_add(grad_colors_ptr + g * 3 + 1, g_cg)
            tl.atomic_add(grad_colors_ptr + g * 3 + 2, g_cb)
            tl.atomic_add(grad_depths_ptr + g, g_z)
            tl.atomic_add(grad_opacities_ptr + g, g_op)
            tl.atomic_add(grad_means2d_ptr + g * 2 + 0, g_u)
            tl.atomic_add(grad_means2d_ptr + g * 2 + 1, g_v)
            tl.atomic_add(grad_conic_ptr + g * 3 + 0, g_a)
            tl.atomic_add(grad_conic_ptr + g * 3 + 1, g_b)
            tl.atomic_add(grad_conic_ptr + g * 3 + 2, g_c)

            # Update suffix sums and T_curr
            S_r = tl.where(active, S_r + w * cr, S_r)
            S_g = tl.where(active, S_g + w * cg, S_g)
            S_b = tl.where(active, S_b + w * cb, S_b)
            S_d = tl.where(active, S_d + w * zg, S_d)
            T_curr = T_k


class _TritonSplatFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        means2d: torch.Tensor,
        conic: torch.Tensor,
        opacities: torch.Tensor,
        colors: torch.Tensor,
        depths: torch.Tensor,
        sorted_g_ids: torch.Tensor,
        tile_starts: torch.Tensor,
        tile_ends: torch.Tensor,
        n_tiles_x: int,
        n_tiles_y: int,
        width: int,
        height: int,
        bg_color: tuple[float, float, float],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        device = means2d.device
        m2d = means2d.contiguous().float()
        con = conic.contiguous().float()
        ops = opacities.contiguous().float()
        col = colors.contiguous().float()
        dep = depths.contiguous().float()

        out_rgb = torch.empty((height, width, 3), dtype=torch.float32, device=device)
        out_depth = torch.empty((height, width), dtype=torch.float32, device=device)
        out_alpha = torch.empty((height, width), dtype=torch.float32, device=device)
        out_T = torch.empty((height, width), dtype=torch.float32, device=device)
        out_last = torch.empty((height, width), dtype=torch.int32, device=device)

        grid = (n_tiles_x, n_tiles_y)
        _splat_fwd_kernel[grid](
            m2d,
            con,
            ops,
            col,
            dep,
            sorted_g_ids,
            tile_starts,
            tile_ends,
            out_rgb,
            out_depth,
            out_alpha,
            out_T,
            out_last,
            float(bg_color[0]),
            float(bg_color[1]),
            float(bg_color[2]),
            width,
            height,
            n_tiles_x,
            TILE=TILE_SIZE,
        )

        ctx.save_for_backward(
            m2d, con, ops, col, dep, sorted_g_ids, tile_starts, tile_ends, out_T, out_last
        )
        ctx.meta = (n_tiles_x, n_tiles_y, width, height, bg_color)
        return out_rgb, out_depth, out_alpha

    @staticmethod
    def backward(ctx, dL_drgb, dL_ddepth, dL_dalpha):
        m2d, con, ops, col, dep, sorted_g_ids, tile_starts, tile_ends, out_T, out_last = (
            ctx.saved_tensors
        )
        n_tiles_x, n_tiles_y, width, height, bg_color = ctx.meta

        g_m2d = torch.zeros_like(m2d)
        g_con = torch.zeros_like(con)
        g_ops = torch.zeros_like(ops)
        g_col = torch.zeros_like(col)
        g_dep = torch.zeros_like(dep)

        grid = (n_tiles_x, n_tiles_y)
        _splat_bwd_kernel[grid](
            m2d,
            con,
            ops,
            col,
            dep,
            sorted_g_ids,
            tile_starts,
            tile_ends,
            out_T,
            out_last,
            dL_drgb.contiguous().float(),
            dL_ddepth.contiguous().float(),
            dL_dalpha.contiguous().float(),
            g_m2d,
            g_con,
            g_ops,
            g_col,
            g_dep,
            float(bg_color[0]),
            float(bg_color[1]),
            float(bg_color[2]),
            width,
            height,
            n_tiles_x,
            TILE=TILE_SIZE,
        )

        return (
            g_m2d,
            g_con,
            g_ops,
            g_col,
            g_dep,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def _rasterize_torch(
    means2d: torch.Tensor,
    conic: torch.Tensor,
    opacities: torch.Tensor,
    colors: torch.Tensor,
    depths: torch.Tensor,
    radii: torch.Tensor,
    width: int,
    height: int,
    bg_color: tuple[float, float, float],
    tile_size: int = TILE_SIZE,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable PyTorch tiled splat rasterizer (CPU & GPU fallback)."""
    device = means2d.device
    dtype = means2d.dtype
    bg = torch.tensor(bg_color, device=device, dtype=dtype)

    if means2d.shape[0] == 0:
        out_rgb = bg.view(1, 1, 3).expand(height, width, 3).clone()
        out_depth = torch.zeros((height, width), device=device, dtype=dtype)
        out_alpha = torch.zeros((height, width), device=device, dtype=dtype)
        return out_rgb, out_depth, out_alpha

    sorted_g, tile_starts, tile_ends, n_tiles_x, n_tiles_y = _build_tile_bins(
        means2d, radii, depths, width, height, tile_size=tile_size
    )

    # Assemble output tile-by-tile to keep memory bounded
    row_rgb: list[torch.Tensor] = []
    row_depth: list[torch.Tensor] = []
    row_alpha: list[torch.Tensor] = []

    for ty in range(n_tiles_y):
        y0 = ty * tile_size
        y1 = min((ty + 1) * tile_size, height)
        th = y1 - y0
        py = torch.arange(y0, y1, device=device, dtype=dtype)

        col_rgb: list[torch.Tensor] = []
        col_depth: list[torch.Tensor] = []
        col_alpha: list[torch.Tensor] = []

        for tx in range(n_tiles_x):
            x0 = tx * tile_size
            x1 = min((tx + 1) * tile_size, width)
            tw = x1 - x0
            tid = ty * n_tiles_x + tx
            s = int(tile_starts[tid].item())
            e = int(tile_ends[tid].item())

            if s == e:
                col_rgb.append(bg.view(1, 1, 3).expand(th, tw, 3))
                col_depth.append(torch.zeros((th, tw), device=device, dtype=dtype))
                col_alpha.append(torch.zeros((th, tw), device=device, dtype=dtype))
                continue

            g_idx = sorted_g[s:e].long()
            px = torch.arange(x0, x1, device=device, dtype=dtype)
            yy, xx = torch.meshgrid(py, px, indexing="ij")  # (th, tw)

            # Process Gaussians in chunks of 64 to keep intermediate tensor memory small
            m2d_t = means2d[g_idx]  # (K, 2)
            con_t = conic[g_idx]    # (K, 3)
            op_t = opacities[g_idx]  # (K,)
            col_t = colors[g_idx]    # (K, 3)
            dep_t = depths[g_idx]    # (K,)

            dx = xx.unsqueeze(0) - m2d_t[:, 0].view(-1, 1, 1)
            dy = yy.unsqueeze(0) - m2d_t[:, 1].view(-1, 1, 1)
            a = con_t[:, 0].view(-1, 1, 1)
            b = con_t[:, 1].view(-1, 1, 1)
            c = con_t[:, 2].view(-1, 1, 1)
            power = -0.5 * (a * dx * dx + 2.0 * b * dx * dy + c * dy * dy)
            gauss = torch.exp(torch.clamp(power, max=0.0))
            alpha_k = torch.clamp(op_t.view(-1, 1, 1) * gauss, max=0.99)
            # Zero out non-positive power or sub-threshold contribution smoothly
            alpha_k = torch.where(power <= 0.0, alpha_k, torch.zeros_like(alpha_k))

            one_minus_a = 1.0 - alpha_k  # (K, th, tw)
            # Exclusive cumprod for transmittance T_k
            ones_head = torch.ones((1, th, tw), device=device, dtype=dtype)
            T_all = torch.cumprod(torch.cat([ones_head, one_minus_a], dim=0), dim=0)
            T_k = T_all[:-1]
            T_final = T_all[-1]

            weights = T_k * alpha_k  # (K, th, tw)
            tile_rgb = torch.einsum("khw,kc->hwc", weights, col_t) + T_final.unsqueeze(-1) * bg
            tile_depth = (weights * dep_t.view(-1, 1, 1)).sum(dim=0)
            tile_alpha = 1.0 - T_final

            col_rgb.append(tile_rgb)
            col_depth.append(tile_depth)
            col_alpha.append(tile_alpha)

        row_rgb.append(torch.cat(col_rgb, dim=1))
        row_depth.append(torch.cat(col_depth, dim=1))
        row_alpha.append(torch.cat(col_alpha, dim=1))

    return torch.cat(row_rgb, dim=0), torch.cat(row_depth, dim=0), torch.cat(row_alpha, dim=0)


def rasterize_gaussians(
    means: torch.Tensor,
    scales: torch.Tensor,
    quats: torch.Tensor,
    opacities: torch.Tensor,
    colors: torch.Tensor,
    K: torch.Tensor,
    R_w2c: torch.Tensor,
    t_w2c: torch.Tensor,
    width: int,
    height: int,
    bg_color: tuple[float, float, float] = (0.0, 0.0, 0.0),
    backend: Literal["auto", "gsplat", "triton", "torch"] = "auto",
) -> RenderOutput:
    """Project and rasterize 3D Gaussians into (rgb, depth, alpha).

    ``opacities`` may be shape ``(N,)`` or ``(N, 1)`` in ``[0, 1]``.
    """
    ops_flat = opacities.reshape(-1)
    chosen = resolve_backend(backend, means.device)

    if chosen == "gsplat":
        try:
            import gsplat  # type: ignore[import-not-found]

            viewmat = torch.eye(4, device=means.device, dtype=torch.float32)
            viewmat[:3, :3] = R_w2c.float()
            viewmat[:3, 3] = t_w2c.float()
            renders, alphas, meta = gsplat.rasterization(
                means=means.float(),
                quats=F.normalize(quats.float(), dim=-1),
                scales=scales.float(),
                opacities=ops_flat.float(),
                colors=colors.float(),
                viewmats=viewmat.unsqueeze(0),
                Ks=K.float().unsqueeze(0),
                width=width,
                height=height,
                render_mode="RGB+ED",
                packed=False,
            )
            rgb = renders[0, :, :, :3]
            depth = renders[0, :, :, 3]
            alpha = alphas[0, :, :, 0]
            means2d_all = meta["means2d"]  # (C, N, 2): the tensor the rasterizer's autograd node uses
            if means2d_all.requires_grad:
                # retain_grad must sit on the tensor the loss actually depends on (not on a slice or
                # indexed copy); densification reads ``RenderOutput.screen_grad()``.
                means2d_all.retain_grad()
            means2d = means2d_all[0]
            radii = meta["radii"][0].max(dim=-1).values.float()
            vis_idx = torch.where(radii > 0)[0]
            return RenderOutput(
                rgb=rgb,
                depth=depth,
                alpha=alpha,
                means2d=means2d[vis_idx],
                means2d_full=means2d_all,
                radii=radii[vis_idx],
                visible_indices=vis_idx,
            )
        except Exception as exc:
            logger.warning(f"gsplat backend failed ({exc}); falling back to Triton/Torch")
            chosen = "triton" if (means.device.type == "cuda" and _HAS_TRITON) else "torch"

    vis_idx, means2d, conic, radii, depths = project_gaussians(
        means, scales, quats, K, R_w2c, t_w2c, width, height
    )
    if means2d.requires_grad:
        means2d.retain_grad()

    cols_v = colors[vis_idx]
    ops_v = ops_flat[vis_idx]

    if chosen == "triton" and means2d.shape[0] > 0:
        sorted_g, tile_starts, tile_ends, n_tiles_x, n_tiles_y = _build_tile_bins(
            means2d, radii, depths, width, height, tile_size=TILE_SIZE
        )
        if sorted_g.numel() > 0:
            rgb, depth, alpha = _TritonSplatFunction.apply(
                means2d,
                conic,
                ops_v,
                cols_v,
                depths,
                sorted_g,
                tile_starts,
                tile_ends,
                n_tiles_x,
                n_tiles_y,
                width,
                height,
                bg_color,
            )
            return RenderOutput(
                rgb=rgb,
                depth=depth,
                alpha=alpha,
                means2d=means2d,
                radii=radii,
                visible_indices=vis_idx,
            )

    rgb, depth, alpha = _rasterize_torch(
        means2d, conic, ops_v, cols_v, depths, radii, width, height, bg_color
    )
    return RenderOutput(
        rgb=rgb,
        depth=depth,
        alpha=alpha,
        means2d=means2d,
        radii=radii,
        visible_indices=vis_idx,
    )
