"""Reference-canvas linear HDR+ & monochrome multi-sensor fusion with strict anti-ghosting."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from numpy.typing import NDArray

from l16processor.core.logging import get_logger
from l16processor.dslr.bayer_sr import multiview_ibp_refine_luminance
from l16processor.dslr.denoise import estimate_flat_noise_sigma, guided_filter
from l16processor.dslr.raw_isp import LinearSensorFrame
from l16processor.geometry.epipolar import _fundamental_matrix
from l16processor.lri.calibration import CalibrationDB

logger = get_logger(__name__)


@dataclass
class DSLRFusionConfig:
    """Configuration for linear multi-sensor HDR+ & monochrome fusion."""

    dis_max_flow: float = 340.0
    fb_max_err_px: float = 2.5
    anscombe_ghost_sigma_mult: float = 3.0
    mono_luminance_weight: float = 2.0
    enable_highlight_recovery: bool = True
    enable_mono_fusion: bool = True
    crop_valid_bounds: bool = True
    min_sharpness_ratio: float = 0.78
    max_epipolar_err_px: float = 4.5
    max_flow_jacobian: float = 0.28
    enable_freq_wiener_merge: bool = True
    mono_hf_only: bool = True
    mono_hf_sigma: float = 2.5
    enable_epipolar_1d_refine: bool = True
    enable_cross_focal_fusion: bool = True
    enable_bayer_detail_refine: bool = True


def _ar1335_noise_params(total_gain: float) -> tuple[float, float]:
    """Return gain-calibrated AR1335 (read_var, shot_k) in normalized [0, 1] linear units."""
    gain = float(np.clip(total_gain, 1.0, 64.0))
    read_std = 0.0010 + 0.0012 * gain
    read_var = read_std * read_std
    shot_k = 0.00022 * gain
    return read_var, shot_k


@dataclass
class DSLRFusionStats:
    """Diagnostics produced by linear multi-sensor fusion."""

    ref_cam_id: int
    fused_color_cams: list[int]
    fused_mono_cams: list[int]
    mean_secondary_weight: float
    recovered_highlight_pct: float
    mono_coverage_pct: float
    crop_box: tuple[int, int, int, int] = (0, 0, 0, 0)
    skipped_defocused_cams: list[int] = field(default_factory=list)


def _largest_valid_inscribed_rect(
    valid_mask: NDArray[np.bool_],
    margin: int = 4,
) -> tuple[int, int, int, int]:
    """Find largest interior rectangle completely inside True pixels of ``valid_mask``."""
    h, w = valid_mask.shape
    if np.all(valid_mask):
        return (0, h, 0, w)

    step = 4 if (h >= 64 and w >= 64) else 1
    m = valid_mask[::step, ::step]
    mh, mw = m.shape
    if not np.any(m):
        return (0, h, 0, w)

    heights = np.zeros(mw, dtype=np.int32)
    best_area = 0
    best = (0, mh, 0, mw)
    for r in range(mh):
        row = m[r]
        heights = np.where(row, heights + 1, 0)
        stack: list[tuple[int, int]] = []
        for c in range(mw + 1):
            cur_h = int(heights[c]) if c < mw else 0
            start = c
            while stack and stack[-1][1] > cur_h:
                idx, top_h = stack.pop()
                area = top_h * (c - idx)
                if area > best_area:
                    best_area = area
                    best = (r - top_h + 1, r + 1, idx, c)
                start = idx
            stack.append((start, cur_h))

    y0 = max(0, best[0] * step)
    y1 = min(h, best[1] * step)
    x0 = max(0, best[2] * step)
    x1 = min(w, best[3] * step)

    while (y1 - y0) > 8 and (x1 - x0) > 8 and not np.all(valid_mask[y0:y1, x0:x1]):
        if not np.all(valid_mask[y0, x0:x1]):
            y0 += 1
        elif not np.all(valid_mask[y1 - 1, x0:x1]):
            y1 -= 1
        elif not np.all(valid_mask[y0:y1, x0]):
            x0 += 1
        elif not np.all(valid_mask[y0:y1, x1 - 1]):
            x1 -= 1
        else:
            y0 += 1
            y1 -= 1
            x0 += 1
            x1 -= 1

    if margin > 0 and (y1 - y0) > (2 * margin + 16) and (x1 - x0) > (2 * margin + 16):
        y0 += margin
        y1 -= margin
        x0 += margin
        x1 -= margin

    return (y0, y1, x0, x1)


def _luminance(rgb: NDArray[np.float32]) -> NDArray[np.float32]:
    return (0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]).astype(np.float32)


def _isoluminant_vivid_mask(rgb: NDArray[np.float32]) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Return (vivid_iso_mask [0..1], smoothed_chroma_span) nonzero only on vivid low-luma-weight R/B features."""
    lum_s = cv2.boxFilter(_luminance(rgb), cv2.CV_32F, (5, 5))
    rgb_s = cv2.boxFilter(rgb, cv2.CV_32F, (5, 5))
    mx = np.max(rgb_s, axis=2)
    mn = np.min(rgb_s, axis=2)
    span = np.maximum(mx - mn, 0.0)
    iso_ratio = mx / np.maximum(lum_s, 1e-4)
    vivid = np.clip((iso_ratio - 2.6) / 1.0, 0.0, 1.0) * np.clip((span - 0.020) / 0.020, 0.0, 1.0)
    return vivid.astype(np.float32), span.astype(np.float32)


def _color_flow_signal(rgb: NDArray[np.float32]) -> NDArray[np.float32]:
    """Match BT.709 luminance everywhere except smoothed vivid isoluminant R/B features."""
    lum = _luminance(rgb)
    vivid, span = _isoluminant_vivid_mask(rgb)
    return (lum + 0.45 * span * vivid).astype(np.float32)


def _to_flow_u8(linear_lum: NDArray[np.float32]) -> NDArray[np.uint8]:
    """Map linear luminance to perceptually equalized uint8 for robust shadow+highlight DIS flow."""
    log_l = np.log1p(np.maximum(linear_lum, 0.0) * 16.0) / np.log1p(16.0)
    u8 = np.clip(log_l * 255.0, 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(u8)


def _calibrated_homography_to_ref(
    ref_frame: LinearSensorFrame,
    sec_frame: LinearSensorFrame,
    calib_db: CalibrationDB,
) -> NDArray[np.float64]:
    """Compute infinite-depth rotation homography H mapping sec pixels -> ref canvas."""
    cal_r = calib_db.get_sensor(ref_frame.camera_id)
    cal_s = calib_db.get_sensor(sec_frame.camera_id)
    if cal_r is None or cal_s is None:
        return np.eye(3, dtype=np.float64)

    geo_r = cal_r.get_geometry_for_capture(ref_frame.lens_position)
    geo_s = cal_s.get_geometry_for_capture(sec_frame.lens_position)
    if geo_r is None or geo_s is None or geo_r.fx <= 0 or geo_s.fx <= 0:
        return np.eye(3, dtype=np.float64)

    h, w = ref_frame.linear_rgb.shape[:2]
    # Undistort normalized all cameras to a shared focal length while keeping principal points
    f_common = 0.5 * (float(geo_r.fx) + float(geo_s.fx))
    K_r = np.array([[f_common, 0.0, geo_r.cx], [0.0, f_common, geo_r.cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    K_s = np.array([[f_common, 0.0, geo_s.cx], [0.0, f_common, geo_s.cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    R_r_w2c = geo_r.rotation.to_numpy().astype(np.float64) if geo_r.rotation.data else np.eye(3)
    R_s_w2c = geo_s.rotation.to_numpy().astype(np.float64) if geo_s.rotation.data else np.eye(3)
    R_sec_to_ref = R_r_w2c @ R_s_w2c.T
    H = K_r @ R_sec_to_ref @ np.linalg.inv(K_s)
    if abs(H[2, 2]) > 1e-12:
        H /= H[2, 2]
    _ = (h, w)
    return H


def _refine_homography_sift(
    sec_u8: NDArray[np.uint8],
    ref_u8: NDArray[np.uint8],
    H_init: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], int]:
    """Pre-warp sec with H_init, detect global residual shift/homography via SIFT, and compose."""
    h, w = ref_u8.shape[:2]
    eye3 = np.eye(3, dtype=np.float64)
    # Work at 0.5x scale for speed and robust keypoint matching
    hw, hh = w // 2, h // 2
    S = np.diag([0.5, 0.5, 1.0])
    S_inv = np.diag([2.0, 2.0, 1.0])
    H_half = S @ H_init @ S_inv

    ref_half = cv2.resize(ref_u8, (hw, hh), interpolation=cv2.INTER_AREA)
    sec_half_raw = cv2.resize(sec_u8, (hw, hh), interpolation=cv2.INTER_AREA)
    sec_warped = cv2.warpPerspective(sec_half_raw, H_half, (hw, hh), flags=cv2.INTER_LINEAR)

    sift = cv2.SIFT_create(nfeatures=4000)
    k1, d1 = sift.detectAndCompute(sec_warped, None)
    k2, d2 = sift.detectAndCompute(ref_half, None)
    if d1 is None or d2 is None or len(k1) < 12 or len(k2) < 12:
        return H_init, eye3, 0

    matches = cv2.BFMatcher().knnMatch(d1, d2, k=2)
    good = [m for pair in matches if len(pair) == 2 for m, n in [pair] if m.distance < 0.75 * n.distance]
    if len(good) < 12:
        return H_init, eye3, len(good)

    pts_s = np.float32([k1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    pts_r = np.float32([k2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H_delta_half, mask = cv2.findHomography(pts_s, pts_r, cv2.RANSAC, 4.0)
    if H_delta_half is None or mask is None:
        return H_init, eye3, 0

    inliers = int(mask.sum())
    if inliers < 15:
        return H_init, eye3, inliers

    # Guard against wild degenerate homography
    H_delta = S_inv @ H_delta_half @ S
    if abs(np.linalg.det(H_delta[:2, :2]) - 1.0) > 0.35:
        return H_init, eye3, inliers

    H_total = H_delta @ H_init
    if abs(H_total[2, 2]) > 1e-12:
        H_total /= H_total[2, 2]
    return H_total, H_delta, inliers


def _calibrated_fundamental_in_warped_canvas(
    ref_frame: LinearSensorFrame,
    sec_frame: LinearSensorFrame,
    calib_db: CalibrationDB,
    H_delta: NDArray[np.float64],
) -> NDArray[np.float64] | None:
    """Compute fundamental matrix F in H_total-warped canvas coordinates for epipolar projection."""
    cal_r = calib_db.get_sensor(ref_frame.camera_id)
    cal_s = calib_db.get_sensor(sec_frame.camera_id)
    if cal_r is None or cal_s is None:
        return None
    geo_r = cal_r.get_geometry_for_capture(ref_frame.lens_position)
    geo_s = cal_s.get_geometry_for_capture(sec_frame.lens_position)
    if geo_r is None or geo_s is None or geo_r.fx <= 0 or geo_s.fx <= 0:
        return None

    R_r = geo_r.rotation.to_numpy().astype(np.float64) if geo_r.rotation.data else np.eye(3)
    R_s = geo_s.rotation.to_numpy().astype(np.float64) if geo_s.rotation.data else np.eye(3)
    t_r = np.array(geo_r.translation, dtype=np.float64)
    t_s = np.array(geo_s.translation, dtype=np.float64)
    C_r = -R_r.T @ t_r
    C_s = -R_s.T @ t_s
    t_rel = R_r @ (C_r - C_s)
    if float(np.linalg.norm(t_rel)) < 1.0:
        return None

    f_c = 0.5 * (float(geo_r.fx) + float(geo_s.fx))
    K_r = np.array([[f_c, 0.0, geo_r.cx], [0.0, f_c, geo_r.cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    F_cal = _fundamental_matrix(K_r, K_r, np.eye(3, dtype=np.float64), t_rel)
    try:
        return np.linalg.inv(H_delta).T @ F_cal
    except np.linalg.LinAlgError:
        return F_cal


def _warp_with_bidirectional_dis(
    sec_img: NDArray[np.float32],
    sec_valid: NDArray[np.bool_],
    sec_sat: NDArray[np.bool_],
    sec_flow_u8: NDArray[np.uint8],
    ref_flow_u8: NDArray[np.uint8],
    H: NDArray[np.float64],
    max_flow: float,
    fb_max_err: float,
    F_warped: NDArray[np.float64] | None = None,
    max_epipolar_err_px: float = 3.5,
    max_flow_jacobian: float = 0.14,
    ref_sat: NDArray[np.bool_] | None = None,
    enable_epipolar_1d_refine: bool = True,
) -> tuple[NDArray[np.float32], NDArray[np.bool_], NDArray[np.bool_], NDArray[np.float32]]:
    """Homography-warp followed by epipolar-constrained rigid DIS optical flow."""
    h, w = ref_flow_u8.shape[:2]

    sec_h = cv2.warpPerspective(sec_img, H, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)
    valid_h = cv2.warpPerspective(
        sec_valid.astype(np.float32), H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
    )
    sat_h = cv2.warpPerspective(
        sec_sat.astype(np.float32), H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
    )
    sec_u8_h = cv2.warpPerspective(sec_flow_u8, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    # Smooth structure-preserving DIS flow (prevents per-pixel wavy distortion of straight lines)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setFinestScale(1)
    dis.setPatchSize(15)
    dis.setPatchStride(5)
    dis.setGradientDescentIterations(16)
    dis.setVariationalRefinementIterations(3)

    # Disparity flow: ref -> sec_h (such that sec_h(x + fx, y + fy) matches ref(x, y))
    flow_fwd = dis.calc(ref_flow_u8, sec_u8_h, None)
    flow_bwd = dis.calc(sec_u8_h, ref_flow_u8, None)
    flow_fwd = cv2.GaussianBlur(flow_fwd, (0, 0), sigmaX=2.0, sigmaY=2.0)

    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    epi_conf = np.ones((h, w), dtype=np.float32)

    if F_warped is not None:
        gx64 = grid_x.astype(np.float64)
        gy64 = grid_y.astype(np.float64)
        a = F_warped[0, 0] * gx64 + F_warped[0, 1] * gy64 + F_warped[0, 2]
        b = F_warped[1, 0] * gx64 + F_warped[1, 1] * gy64 + F_warped[1, 2]
        c = F_warped[2, 0] * gx64 + F_warped[2, 1] * gy64 + F_warped[2, 2]
        norm = np.hypot(a, b)
        safe_norm = np.where(norm > 1e-12, norm, 1.0)
        a_n = a / safe_norm
        b_n = b / safe_norm
        c_n = c / safe_norm
        u_sec = gx64 + flow_fwd[:, :, 0].astype(np.float64)
        v_sec = gy64 + flow_fwd[:, :, 1].astype(np.float64)
        d_epi = a_n * u_sec + b_n * v_sec + c_n
        abs_epi = np.abs(d_epi)
        valid_epi_lines = norm > 1e-12
        if np.any(valid_epi_lines) and float(np.median(abs_epi[valid_epi_lines])) < 6.0:
            # Orthogonally project flow onto 1D epipolar line so parallax cannot twist lines laterally
            u_proj = np.where(valid_epi_lines, u_sec - d_epi * a_n, u_sec)
            v_proj = np.where(valid_epi_lines, v_sec - d_epi * b_n, v_sec)
            fx_proj = (u_proj - gx64).astype(np.float32)
            fy_proj = (v_proj - gy64).astype(np.float32)
            if enable_epipolar_1d_refine:
                guide_f = ref_flow_u8.astype(np.float32) * np.float32(1.0 / 255.0)
                fx_proj = guided_filter(guide_f, fx_proj, radius=4, eps=0.002)
                fy_proj = guided_filter(guide_f, fy_proj, radius=4, eps=0.002)
                # Re-project after edge-preserving refinement to stay strictly on the 1D epipolar line
                u_ref = gx64 + fx_proj.astype(np.float64)
                v_ref = gy64 + fy_proj.astype(np.float64)
                d_ref = a_n * u_ref + b_n * v_ref + c_n
                fx_proj = (np.where(valid_epi_lines, u_ref - d_ref * a_n, u_ref) - gx64).astype(np.float32)
                fy_proj = (np.where(valid_epi_lines, v_ref - d_ref * b_n, v_ref) - gy64).astype(np.float32)
            flow_fwd[:, :, 0] = fx_proj
            flow_fwd[:, :, 1] = fy_proj
            epi_conf = np.exp(
                -0.5 * (np.maximum(abs_epi - 1.5, 0.0) / max(max_epipolar_err_px * 0.75, 1.2)) ** 2
            ).astype(np.float32)
            epi_conf[~valid_epi_lines] = 1.0

    if ref_sat is not None and np.any(ref_sat):
        # Where ref is clipped, photometric DIS flow has no texture to match; smoothly interpolate
        # flow_fwd from the unclipped border at 1/8 scale using normalized Gaussian convolution.
        dh, dw = max(8, h // 8), max(8, w // 8)
        unclip_s = cv2.resize((~ref_sat).astype(np.float32), (dw, dh), interpolation=cv2.INTER_AREA)
        flow_s = cv2.resize(flow_fwd, (dw, dh), interpolation=cv2.INTER_AREA)
        w_blur = cv2.GaussianBlur(unclip_s, (0, 0), sigmaX=6.0, sigmaY=6.0)
        fx_blur = cv2.GaussianBlur(flow_s[:, :, 0] * unclip_s, (0, 0), sigmaX=6.0, sigmaY=6.0)
        fy_blur = cv2.GaussianBlur(flow_s[:, :, 1] * unclip_s, (0, 0), sigmaX=6.0, sigmaY=6.0)
        # Fall back to 0 residual flow (= calibrated homography H) where no unclipped neighbors exist
        fx_interp = np.where(w_blur > 1e-3, fx_blur / np.maximum(w_blur, 1e-3), 0.0).astype(np.float32)
        fy_interp = np.where(w_blur > 1e-3, fy_blur / np.maximum(w_blur, 1e-3), 0.0).astype(np.float32)
        interp_flow = np.stack(
            [
                cv2.resize(fx_interp, (w, h), interpolation=cv2.INTER_LINEAR),
                cv2.resize(fy_interp, (w, h), interpolation=cv2.INTER_LINEAR),
            ],
            axis=-1,
        )
        sat_blend = cv2.GaussianBlur(ref_sat.astype(np.float32), (11, 11), 0)[..., None]
        flow_fwd = (flow_fwd * (1.0 - sat_blend) + interp_flow * sat_blend).astype(np.float32)
    else:
        sat_blend = np.zeros((h, w, 1), dtype=np.float32)

    map_x = grid_x + flow_fwd[:, :, 0]
    map_y = grid_y + flow_fwd[:, :, 1]

    # Sample backward flow at warped coordinates to check forward-backward cycle consistency
    bwd_at_target = cv2.remap(flow_bwd, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    fb_err = np.hypot(
        flow_fwd[:, :, 0] + bwd_at_target[:, :, 0],
        flow_fwd[:, :, 1] + bwd_at_target[:, :, 1],
    )
    flow_mag = np.hypot(flow_fwd[:, :, 0], flow_fwd[:, :, 1])

    in_bounds = (
        (map_x >= 1.0)
        & (map_x < float(w - 2))
        & (map_y >= 1.0)
        & (map_y < float(h - 2))
        & (flow_mag <= max_flow)
    )

    sec_warped = cv2.remap(sec_h, map_x, map_y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)
    valid_w = cv2.remap(valid_h, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    sat_w = cv2.remap(sat_h, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    valid_mask = in_bounds & (valid_w > 0.95)
    sat_mask = sat_w > 0.20

    # Smooth confidence decay when forward-backward error rises (> fb_max_err)
    fb_conf = np.exp(-0.5 * (np.maximum(fb_err - 0.75, 0.0) / max(fb_max_err * 0.6, 0.5)) ** 2).astype(
        np.float32
    )
    fb_conf *= epi_conf
    fb_conf[~valid_mask] = 0.0

    # Strict 2D Jacobian check rejects non-rigid bending/warping & depth-discontinuity tears
    du_dy, du_dx = np.gradient(flow_fwd[:, :, 0])
    dv_dy, dv_dx = np.gradient(flow_fwd[:, :, 1])
    jac = np.hypot(du_dx, dv_dy) + np.hypot(du_dy, dv_dx)
    stretch = np.exp(-0.5 * (np.maximum(jac - 0.22, 0.0) / max(max_flow_jacobian * 0.6, 0.12)) ** 2).astype(
        np.float32
    )
    fb_conf *= stretch

    # In clipped reference regions the photometric fb_err is meaningless, so floor fb_conf
    # there (zeroed outside valid_mask) so valid unclipped secondary sensors are never rejected.
    if ref_sat is not None and np.any(ref_sat):
        fb_floor = (0.85 * sat_blend[..., 0]) * (ref_sat & valid_mask)
        fb_conf = np.maximum(fb_conf, fb_floor).astype(np.float32)

    return np.maximum(sec_warped, 0.0).astype(np.float32), valid_mask, sat_mask, fb_conf


def _fine_rgb_gain_to_ref(
    ref_lin: NDArray[np.float32],
    sec_lin: NDArray[np.float32],
    valid: NDArray[np.bool_],
    ref_sat: NDArray[np.bool_],
    sec_sat: NDArray[np.bool_],
    nominal_scale: float,
) -> tuple[NDArray[np.float32], float]:
    """Match exposure scalar plus residual per-channel color calibration to reference linear RGB."""
    ref_y = _luminance(ref_lin)
    sec_y = _luminance(sec_lin) * nominal_scale
    ok = valid & (~ref_sat) & (~sec_sat) & (ref_y > 0.04) & (ref_y < 0.70) & (sec_y > 0.03) & (sec_y < 0.75)
    if int(np.count_nonzero(ok)) < 500:
        return np.array([nominal_scale, nominal_scale, nominal_scale], dtype=np.float32), nominal_scale

    ratios = ref_y[ok] / np.maximum(sec_y[ok], 1e-5)
    ev_gain = float(nominal_scale * np.clip(np.median(ratios), 0.75, 1.35))

    gains = np.empty(3, dtype=np.float32)
    for c in range(3):
        c_ratios = ref_lin[:, :, c][ok] / np.maximum(sec_lin[:, :, c][ok] * ev_gain, 1e-5)
        gains[c] = np.float32(ev_gain * np.clip(np.median(c_ratios), 0.85, 1.18))
    return gains, ev_gain


def fuse_linear_multiview_dslr(
    sensors: list[LinearSensorFrame],
    calib_db: CalibrationDB,
    config: DSLRFusionConfig | None = None,
    aux_frames: list[LinearSensorFrame] | None = None,
) -> tuple[NDArray[np.float32], DSLRFusionStats]:
    """Fuse multi-view L16 linear RGB + monochrome sensors onto reference canvas without ghosting."""
    cfg = config or DSLRFusionConfig()
    ref = sensors[0]
    h, w = ref.linear_rgb.shape[:2]

    ref_rgb = ref.linear_rgb
    ref_u8 = _to_flow_u8(_color_flow_signal(ref_rgb))

    # Soft feathered saturation mask on reference for seamless bracketed HDR highlight recovery
    ref_sat_soft = cv2.GaussianBlur(ref.sat_mask.astype(np.float32), (9, 9), 2.5)
    # Also detect pixels in reference very near clipping (>0.92 in any channel)
    ref_near_clip = np.clip((np.max(ref_rgb, axis=2) - 0.85) / 0.15, 0.0, 1.0).astype(np.float32)
    ref_clip_blend = np.maximum(ref_sat_soft, ref_near_clip)

    # Anscombe transform (sqrt luminance) stabilizes Poisson shot noise across all brightness levels
    ref_ansc = np.sqrt(np.maximum(ref_rgb, 0.0)).astype(np.float32)
    sigma_ansc = max(estimate_flat_noise_sigma(_luminance(ref_ansc)), 0.008)
    ghost_thresh = max(cfg.anscombe_ghost_sigma_mult * sigma_ansc, 0.024)

    # Reduce reference weight selectively where ref is clipped & recovery sensors exist
    base_ref_w = ref.valid_mask.astype(np.float32)
    ref_base_rgb = cv2.GaussianBlur(ref_rgb, (0, 0), sigmaX=1.5, sigmaY=1.5) if cfg.enable_freq_wiener_merge else ref_rgb
    ref_detail_rgb = (ref_rgb - ref_base_rgb).astype(np.float32) if cfg.enable_freq_wiener_merge else None
    accum_rgb = ref_base_rgb * base_ref_w[:, :, None]
    accum_w = base_ref_w.copy()
    accum_hf_rgb = (ref_detail_rgb * base_ref_w[:, :, None]) if ref_detail_rgb is not None else None
    accum_hf_w = base_ref_w.copy() if ref_detail_rgb is not None else None
    ibp_obs_y: list[NDArray[np.float32]] = [_luminance(ref_rgb)]
    ibp_obs_w: list[NDArray[np.float32]] = [base_ref_w.copy()]

    color_secs = [s for s in sensors[1:] if not s.is_monochrome]
    mono_secs = [s for s in sensors[1:] if s.is_monochrome]

    fused_color_ids: list[int] = [ref.camera_id]
    fused_mono_ids: list[int] = []
    skipped_defocused_ids: list[int] = []
    sec_weights_mean: list[float] = []
    recovered_hl_mask = np.zeros((h, w), dtype=bool)
    ref_vivid_raw, _ = _isoluminant_vivid_mask(ref_rgb)
    ref_vivid = (
        cv2.dilate(ref_vivid_raw, np.ones((9, 9), np.uint8))
        if np.any(ref_vivid_raw > 1e-3)
        else ref_vivid_raw
    )

    for sec in color_secs:
        s_ratio = (
            float(sec.sharpness_score) / max(float(ref.sharpness_score), 1e-6)
            if (sec.sharpness_score > 0.0 and ref.sharpness_score > 0.0)
            else 1.0
        )
        hl_only_recovery = False
        if s_ratio < cfg.min_sharpness_ratio:
            can_hl_rescue = (
                cfg.enable_highlight_recovery
                and np.any(ref.sat_mask)
                and float(np.mean(sec.sat_mask)) < float(np.mean(ref.sat_mask)) * 0.5
            )
            if not can_hl_rescue:
                skipped_defocused_ids.append(sec.camera_id)
                logger.info(
                    f"Skipping defocused color cam{sec.camera_id} (sharpness_ratio={s_ratio:.2f} < {cfg.min_sharpness_ratio:.2f})"
                )
                continue
            hl_only_recovery = True

        sharp_w = (
            0.0
            if hl_only_recovery
            else float(np.clip((s_ratio - 0.72) / 0.25, 0.15, 1.0) ** 2)
        )

        sec_flow_init = _color_flow_signal(sec.linear_rgb) * sec.exposure_scale_to_ref
        sec_u8 = _to_flow_u8(sec_flow_init)
        H_cal = _calibrated_homography_to_ref(ref, sec, calib_db)
        H_ref, H_delta, inliers = _refine_homography_sift(sec_u8, ref_u8, H_cal)
        F_warped = _calibrated_fundamental_in_warped_canvas(ref, sec, calib_db, H_delta)
        logger.debug(f"cam{sec.camera_id}->cam{ref.camera_id} H refined", inliers=inliers, sharp_ratio=round(s_ratio, 3))

        warped_rgb, w_valid, w_sat, fb_conf = _warp_with_bidirectional_dis(
            sec.linear_rgb,
            sec.valid_mask,
            sec.sat_mask,
            sec_u8,
            ref_u8,
            H_ref,
            cfg.dis_max_flow,
            cfg.fb_max_err_px,
            F_warped=F_warped,
            max_epipolar_err_px=cfg.max_epipolar_err_px,
            max_flow_jacobian=cfg.max_flow_jacobian,
            ref_sat=ref.sat_mask,
            enable_epipolar_1d_refine=cfg.enable_epipolar_1d_refine,
        )

        # Normalize warped exposure & per-channel color calibration residual into reference scale
        rgb_gains, ev_gain = _fine_rgb_gain_to_ref(
            ref_rgb, warped_rgb, w_valid, ref.sat_mask, w_sat, sec.exposure_scale_to_ref
        )
        warped_scaled = warped_rgb * rgb_gains.reshape(1, 1, 3)

        # Use Desktop-v1 7x7 3-ch mean across neutral/warm regions; switch to max(7x7, 0.55*3x3) only on vivid isoluminant features
        sec_ansc = np.sqrt(np.maximum(warped_scaled, 0.0)).astype(np.float32)
        ansc_delta = sec_ansc - ref_ansc
        box7 = np.abs(cv2.boxFilter(ansc_delta, cv2.CV_32F, (7, 7)))
        diff_v1 = np.mean(box7, axis=2)
        sec_vivid_raw, _ = _isoluminant_vivid_mask(warped_scaled)
        vivid_gate = np.maximum(ref_vivid, sec_vivid_raw)
        if np.any(vivid_gate > 1e-3):
            diff_3x3 = np.max(np.abs(cv2.boxFilter(ansc_delta, cv2.CV_32F, (3, 3))), axis=2)
            diff_iso = np.maximum(np.max(box7, axis=2), 0.55 * diff_3x3)
            signed_diff = (1.0 - vivid_gate) * diff_v1 + vivid_gate * diff_iso
        else:
            signed_diff = diff_v1
        w_ghost = np.exp(-0.5 * (signed_diff / ghost_thresh) ** 2).astype(np.float32)

        # Physical inverse-variance SNR weight per pixel (gain-calibrated AR1335 read + shot noise)
        read_var_ref, shot_k_ref = _ar1335_noise_params(ref.total_gain)
        read_var_sec, shot_k_sec = _ar1335_noise_params(sec.total_gain)
        ref_y_lin = np.maximum(_luminance(ref_rgb), 0.0)
        sec_y_raw = np.maximum(_luminance(warped_rgb), 0.0)
        var_ref = read_var_ref + shot_k_ref * ref_y_lin
        var_sec_scaled = (max(ev_gain, 0.1) ** 2) * (read_var_sec + shot_k_sec * sec_y_raw)
        inv_var_ratio = np.clip(var_ref / np.maximum(var_sec_scaled, 1e-8), 0.25, 4.0).astype(np.float32)

        w_sec = w_valid.astype(np.float32) * fb_conf * w_ghost * inv_var_ratio * sharp_w
        w_sec[w_sat] = 0.0

        # Deterministic highlight recovery: where ref clipped and sec did NOT clip, let sec replace clipped ref!
        if cfg.enable_highlight_recovery and np.any(ref.sat_mask):
            sec_scaled_y = np.maximum(_luminance(warped_scaled), 0.0)
            can_recover = (
                (ref_clip_blend > 0.15)
                & w_valid
                & (~w_sat)
                & (fb_conf > 0.35)
                & (sec_scaled_y >= 0.72 * ref_y_lin)
            )
            if np.any(can_recover):
                rec_w = ref_clip_blend * fb_conf * 2.0
                w_sec = np.where(can_recover, np.maximum(w_sec, rec_w), w_sec)
                # Deterministically attenuate clipped reference weight to 0 ONCE per pixel
                newly_recovered = can_recover & (~recovered_hl_mask)
                if np.any(newly_recovered):
                    att = np.where(newly_recovered, 1.0 - ref_clip_blend, 1.0).astype(np.float32)
                    accum_rgb *= att[:, :, None]
                    accum_w *= att
                    if accum_hf_rgb is not None and accum_hf_w is not None:
                        accum_hf_rgb *= att[:, :, None]
                        accum_hf_w *= att
                recovered_hl_mask |= can_recover

        if cfg.enable_freq_wiener_merge and accum_hf_rgb is not None and accum_hf_w is not None and ref_detail_rgb is not None:
            sec_base = cv2.GaussianBlur(warped_scaled, (0, 0), sigmaX=1.5, sigmaY=1.5)
            sec_detail = (warped_scaled - sec_base).astype(np.float32)
            hf_diff_sq = np.mean((sec_detail - ref_detail_rgb) ** 2, axis=2)
            wiener_gate = (var_ref / np.maximum(var_ref + var_sec_scaled + 0.5 * hf_diff_sq, 1e-8)).astype(np.float32)
            # In recovered highlights, pass full detail weight without attenuation
            w_hf = np.where(recovered_hl_mask, w_sec, w_sec * np.clip(wiener_gate * 2.0, 0.0, 1.0)).astype(np.float32)
            accum_rgb += sec_base * w_sec[:, :, None]
            accum_w += w_sec
            accum_hf_rgb += sec_detail * w_hf[:, :, None]
            accum_hf_w += w_hf
        else:
            accum_rgb += warped_scaled * w_sec[:, :, None]
            accum_w += w_sec
        if cfg.enable_bayer_detail_refine:
            ibp_obs_y.append(_luminance(warped_scaled))
            ibp_obs_w.append(w_sec)
        fused_color_ids.append(sec.camera_id)
        if np.any(w_valid):
            sec_weights_mean.append(float(np.mean(w_sec[w_valid])))

    if cfg.enable_freq_wiener_merge and accum_hf_rgb is not None and accum_hf_w is not None:
        fused_base = accum_rgb / np.maximum(accum_w[:, :, None], 1e-6)
        fused_detail = accum_hf_rgb / np.maximum(accum_hf_w[:, :, None], 1e-6)
        fused_rgb = np.maximum(fused_base + fused_detail, 0.0).astype(np.float32)
    else:
        fused_rgb = accum_rgb / np.maximum(accum_w[:, :, None], 1e-6)
    fused_y = _luminance(fused_rgb)

    mono_cov = 0.0
    if cfg.enable_mono_fusion and mono_secs:
        fused_flow_u8 = _to_flow_u8(fused_y)
        w_mono_accum = np.zeros((h, w), dtype=np.float32)
        y_mono_accum = np.zeros((h, w), dtype=np.float32)
        # Protect only vivid isoluminant chromatic features from panchromatic luminance skew in mono cam1
        fused_vivid_raw, _ = _isoluminant_vivid_mask(fused_rgb)
        fused_vivid = (
            cv2.dilate(fused_vivid_raw, np.ones((7, 7), np.uint8))
            if np.any(fused_vivid_raw > 1e-3)
            else fused_vivid_raw
        )
        chroma_protect = (1.0 - 0.80 * fused_vivid).astype(np.float32)

        for mono in mono_secs:
            mono_y_init = _luminance(mono.linear_rgb)
            # Match mono dynamic brightness directly to color reference (ignoring Bayer/mono relative_brightness skew)
            ref_pos = fused_y > 0.01
            mono_pos = mono_y_init > 0.01
            init_scale = (
                float(np.median(fused_y[ref_pos]) / max(float(np.median(mono_y_init[mono_pos])), 1e-4))
                if (np.any(ref_pos) and np.any(mono_pos))
                else 1.0
            )
            mono_u8 = _to_flow_u8(mono_y_init * np.float32(init_scale))
            H_cal = _calibrated_homography_to_ref(ref, mono, calib_db)
            H_ref, H_delta_m, inliers = _refine_homography_sift(mono_u8, fused_flow_u8, H_cal)
            F_warped_m = _calibrated_fundamental_in_warped_canvas(ref, mono, calib_db, H_delta_m)
            logger.debug(f"mono cam{mono.camera_id}->ref H refined", inliers=inliers)

            warped_m3, w_valid, w_sat, fb_conf = _warp_with_bidirectional_dis(
                mono.linear_rgb,
                mono.valid_mask,
                mono.sat_mask,
                mono_u8,
                fused_flow_u8,
                H_ref,
                cfg.dis_max_flow,
                cfg.fb_max_err_px,
                F_warped=F_warped_m,
                max_epipolar_err_px=cfg.max_epipolar_err_px,
                max_flow_jacobian=cfg.max_flow_jacobian,
            )
            m_y_raw = _luminance(warped_m3)
            ok_m = w_valid & (~w_sat) & (fused_y > 0.03) & (fused_y < 0.75) & (m_y_raw > 0.01)
            g_mono = (
                float(np.median(fused_y[ok_m] / np.maximum(m_y_raw[ok_m], 1e-5)))
                if int(np.count_nonzero(ok_m)) >= 500
                else init_scale
            )
            m_y = m_y_raw * np.float32(g_mono)

            # Match smooth low-frequency spectral response differences (skin/reds vs foliage)
            # so cam1 monochrome matches fused RGB local brightness while keeping 100% crisp detail!
            lf_rgb = cv2.GaussianBlur(fused_y, (0, 0), sigmaX=24.0, sigmaY=24.0)
            lf_mono = cv2.GaussianBlur(m_y, (0, 0), sigmaX=24.0, sigmaY=24.0)
            spec_ratio = np.clip(lf_rgb / np.maximum(lf_mono, 1e-4), 0.65, 1.55).astype(np.float32)
            m_y_matched = m_y * spec_ratio

            # Desktop-v1 7x7 Anscombe check everywhere neutral; add 3x3 guard strictly on vivid isoluminant features
            ansc_m_delta = np.sqrt(np.maximum(m_y_matched, 0.0)) - np.sqrt(np.maximum(fused_y, 0.0))
            diff_m_v1 = np.abs(cv2.boxFilter(ansc_m_delta, cv2.CV_32F, (7, 7)))
            if np.any(fused_vivid > 1e-3):
                diff_m_3x3 = np.abs(cv2.boxFilter(ansc_m_delta, cv2.CV_32F, (3, 3)))
                diff_m = (1.0 - fused_vivid) * diff_m_v1 + fused_vivid * np.maximum(diff_m_v1, 0.55 * diff_m_3x3)
            else:
                diff_m = diff_m_v1
            w_ghost_m = np.exp(-0.5 * (diff_m / (ghost_thresh * 1.1)) ** 2).astype(np.float32)
            w_m = (
                w_valid.astype(np.float32)
                * fb_conf
                * w_ghost_m
                * chroma_protect
                * float(cfg.mono_luminance_weight)
            )
            w_m[w_sat] = 0.0

            if cfg.mono_hf_only:
                m_base = cv2.GaussianBlur(
                    m_y_matched, (0, 0), sigmaX=cfg.mono_hf_sigma, sigmaY=cfg.mono_hf_sigma
                )
                m_detail = (m_y_matched - m_base).astype(np.float32)
                y_mono_accum += m_detail * w_m
            else:
                y_mono_accum += m_y_matched * w_m
            w_mono_accum += w_m
            if cfg.enable_bayer_detail_refine:
                ibp_obs_y.append(m_y_matched)
                ibp_obs_w.append(w_m * np.float32(0.75))
            fused_mono_ids.append(mono.camera_id)

        if np.any(w_mono_accum > 0):
            mono_cov = float(np.mean(w_mono_accum > 0.25) * 100.0)
            if cfg.mono_hf_only:
                y_base = cv2.GaussianBlur(
                    fused_y, (0, 0), sigmaX=cfg.mono_hf_sigma, sigmaY=cfg.mono_hf_sigma
                )
                y_detail = (fused_y - y_base).astype(np.float32)
                detail_final = (accum_w * y_detail + y_mono_accum) / np.maximum(accum_w + w_mono_accum, 1e-6)
                y_final = np.maximum(y_base + detail_final, 0.0).astype(np.float32)
            else:
                y_final = (accum_w * fused_y + y_mono_accum) / np.maximum(accum_w + w_mono_accum, 1e-6)
            lum_scale = y_final / np.maximum(fused_y, 1e-6)
            # Only scale luminance cleanly without blowing up near-zero RGB ratios
            safe_dark = fused_y < 1e-4
            fused_rgb = np.where(
                safe_dark[:, :, None],
                y_final[:, :, None],
                fused_rgb * lum_scale[:, :, None],
            ).astype(np.float32)

    # Optional cross-focal telephoto center fusion (e.g., 70mm detail into 28mm central ROI)
    if cfg.enable_cross_focal_fusion and aux_frames:
        fused_y_cf = _luminance(fused_rgb)
        fused_u8_cf = _to_flow_u8(fused_y_cf)
        y_base_cf = cv2.GaussianBlur(fused_y_cf, (0, 0), sigmaX=2.0, sigmaY=2.0)
        y_det_cf = (fused_y_cf - y_base_cf).astype(np.float32)
        cf_det_accum = np.zeros((h, w), dtype=np.float32)
        cf_w_accum = np.zeros((h, w), dtype=np.float32)
        for aux in aux_frames:
            if aux.is_monochrome or aux.focal_group == ref.focal_group:
                continue
            aux_y = _luminance(aux.linear_rgb)
            aux_u8 = _to_flow_u8(aux_y * np.float32(aux.exposure_scale_to_ref))
            H_cal_a = _calibrated_homography_to_ref(ref, aux, calib_db)
            H_ref_a, _, _ = _refine_homography_sift(aux_u8, fused_u8_cf, H_cal_a)
            warped_a, valid_a, sat_a, fb_a = _warp_with_bidirectional_dis(
                aux.linear_rgb,
                aux.valid_mask,
                aux.sat_mask,
                aux_u8,
                fused_u8_cf,
                H_ref_a,
                cfg.dis_max_flow,
                cfg.fb_max_err_px,
                enable_epipolar_1d_refine=False,
            )
            if not np.any(valid_a):
                continue
            a_y_raw = _luminance(warped_a)
            ok_a = valid_a & (~sat_a) & (fused_y_cf > 0.03) & (fused_y_cf < 0.80) & (a_y_raw > 0.01)
            g_aux = (
                float(np.median(fused_y_cf[ok_a] / np.maximum(a_y_raw[ok_a], 1e-5)))
                if int(np.count_nonzero(ok_a)) >= 500
                else float(aux.exposure_scale_to_ref)
            )
            a_y = a_y_raw * np.float32(g_aux)
            a_base = cv2.GaussianBlur(a_y, (0, 0), sigmaX=2.0, sigmaY=2.0)
            a_det = (a_y - a_base).astype(np.float32)
            # Smoothly feather the interior of the telephoto overlap so no seam is visible
            feather = cv2.GaussianBlur(valid_a.astype(np.float32), (31, 31), 8.0)
            w_a = feather * fb_a * (~sat_a).astype(np.float32) * np.float32(1.5)
            cf_det_accum += a_det * w_a
            cf_w_accum += w_a
            if cfg.enable_bayer_detail_refine:
                ibp_obs_y.append(a_y)
                ibp_obs_w.append(w_a * np.float32(1.25))
        if np.any(cf_w_accum > 0.05):
            det_out = (accum_w * y_det_cf + cf_det_accum) / np.maximum(accum_w + cf_w_accum, 1e-6)
            y_cf_out = np.maximum(y_base_cf + det_out, 0.0).astype(np.float32)
            cf_scale = y_cf_out / np.maximum(fused_y_cf, 1e-6)
            fused_rgb = np.where(
                (fused_y_cf < 1e-4)[:, :, None],
                y_cf_out[:, :, None],
                fused_rgb * cf_scale[:, :, None],
            ).astype(np.float32)

    if cfg.enable_bayer_detail_refine and len(ibp_obs_y) > 1:
        fused_rgb = multiview_ibp_refine_luminance(
            fused_rgb,
            ibp_obs_y,
            ibp_obs_w,
            psf_sigma=0.70,
            iterations=3,
            step_alpha=0.55,
        )

    if cfg.crop_valid_bounds and not np.all(ref.valid_mask):
        y0, y1, x0, x1 = _largest_valid_inscribed_rect(ref.valid_mask, margin=4)
        fused_rgb = fused_rgb[y0:y1, x0:x1]
    else:
        y0, y1, x0, x1 = 0, h, 0, w

    stats = DSLRFusionStats(
        ref_cam_id=ref.camera_id,
        fused_color_cams=fused_color_ids,
        fused_mono_cams=fused_mono_ids,
        mean_secondary_weight=round(float(np.mean(sec_weights_mean)) if sec_weights_mean else 0.0, 3),
        recovered_highlight_pct=round(float(np.mean(recovered_hl_mask) * 100.0), 3),
        mono_coverage_pct=round(mono_cov, 2),
        crop_box=(y0, y1, x0, x1),
        skipped_defocused_cams=skipped_defocused_ids,
    )
    logger.info("DSLR linear multi-view fusion complete", **stats.__dict__)
    return np.maximum(fused_rgb, 0.0).astype(np.float32), stats
