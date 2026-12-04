"""Tests for multi-view bundle adjustment on synthetic L16-like rigs."""

from __future__ import annotations

import cv2
import numpy as np

from l16processor.core.types import FocalGroup
from l16processor.geometry.bundle_adjust import (
    BundleAdjustmentConfig,
    bundle_adjust_from_observations,
    bundle_adjust_rig,
)
from l16processor.geometry.rig import CameraRig, CameraView


def _axis_angle_rot(axis: np.ndarray, angle_deg: float) -> np.ndarray:
    a = axis / np.linalg.norm(axis)
    th = np.radians(angle_deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]], dtype=np.float64)
    return np.eye(3) + np.sin(th) * K + (1.0 - np.cos(th)) * (K @ K)


def test_bundle_adjust_recovers_injected_pose_errors() -> None:
    """Inject 0.5 deg rotation and 1.5mm translation noise and recover ground truth."""
    rng = np.random.default_rng(123)
    K = np.array([[1000.0, 0.0, 320.0], [0.0, 1000.0, 240.0], [0.0, 0.0, 1.0]])
    img = np.zeros((480, 640, 3), dtype=np.float32)

    gt_poses = [
        (np.eye(3), np.zeros(3)),
        (_axis_angle_rot(np.array([0.0, 1.0, 0.0]), 0.4), np.array([25.0, 0.0, 0.0])),
        (_axis_angle_rot(np.array([1.0, 0.0, 0.0]), -0.3), np.array([-30.0, 15.0, 0.0])),
        (_axis_angle_rot(np.array([0.0, 0.0, 1.0]), 0.5), np.array([45.0, -20.0, 2.0])),
        (_axis_angle_rot(np.array([1.0, 1.0, 0.0]), 0.2), np.array([-50.0, -10.0, -1.0])),
    ]

    # Generate 200 3D landmarks spanning 600mm - 4000mm depth
    pts_3d = np.column_stack(
        [
            rng.uniform(-400.0, 400.0, 200),
            rng.uniform(-300.0, 300.0, 200),
            rng.uniform(600.0, 4000.0, 200),
        ]
    )

    tracks: list[list[tuple[int, float, float]]] = []
    for X in pts_3d:
        obs: list[tuple[int, float, float]] = []
        for vi, (R_c2w, t_c2w) in enumerate(gt_poses):
            p_cam = R_c2w.T @ (X - t_c2w)
            uv = K @ (p_cam / p_cam[2])
            if 10 <= uv[0] < 630 and 10 <= uv[1] < 470:
                obs.append((vi, float(uv[0]), float(uv[1])))
        if len(obs) >= 3:
            tracks.append(obs)

    # Perturb secondary poses with 0.5 deg rotation & 1.5mm translation noise
    noisy_views: list[CameraView] = []
    for vi, (R_c2w, t_c2w) in enumerate(gt_poses):
        if vi == 0:
            noisy_views.append(CameraView(vi, FocalGroup.WIDE, img, False, K, R_c2w, t_c2w))
        else:
            axis = rng.normal(size=3)
            R_noise = _axis_angle_rot(axis, 0.5)
            t_noise = rng.normal(scale=0.9, size=3)
            noisy_views.append(
                CameraView(vi, FocalGroup.WIDE, img, False, K, R_c2w @ R_noise, t_c2w + t_noise)
            )

    noisy_rig = CameraRig(views=noisy_views, reference_idx=0)
    cfg = BundleAdjustmentConfig(prior_rot_std_rad=0.05, prior_trans_std_mm=5.0, max_nfev=150)
    refined_rig, res = bundle_adjust_from_observations(noisy_rig, tracks, cfg)

    assert res.converged
    assert res.initial_reproj_rmse_px > 2.5
    assert res.final_reproj_rmse_px < 0.05

    for vi, (R_gt, t_gt) in enumerate(gt_poses):
        R_err = R_gt.T @ refined_rig.views[vi].R_c2w
        ang_err = np.degrees(np.arccos(np.clip((np.trace(R_err) - 1.0) * 0.5, -1.0, 1.0)))
        t_err = float(np.linalg.norm(t_gt - refined_rig.views[vi].t_c2w))
        assert ang_err < 0.05
        assert t_err < 0.3


def test_bundle_adjust_rig_end_to_end_textured() -> None:
    """End-to-end SIFT track extraction + BA on textured multi-view synthetic plane."""
    rng = np.random.default_rng(7)
    h, w = 240, 320
    # Rich multi-scale textured pattern so SIFT finds plenty of keypoints
    tex = np.zeros((h, w, 3), dtype=np.float32)
    for _ in range(180):
        cx, cy = int(rng.integers(20, w - 20)), int(rng.integers(20, h - 20))
        rad = int(rng.integers(3, 14))
        col = rng.uniform(0.1, 1.0, size=3).tolist()
        cv2.circle(tex, (cx, cy), rad, col, -1)

    K = np.array([[600.0, 0.0, 160.0], [0.0, 600.0, 120.0], [0.0, 0.0, 1.0]])
    z_plane = 1200.0

    # Render 3 camera views viewing plane at Z=1200mm
    gt_t = [np.zeros(3), np.array([25.0, 0.0, 0.0]), np.array([-25.0, 10.0, 0.0])]
    views: list[CameraView] = []
    for vi, t_c2w in enumerate(gt_t):
        # Homography from ref (Z=z_plane) -> view_i
        # P_i = P_ref - t_c2w = (I - t_c2w n^T / z_plane) P_ref
        H_ref_to_i = K @ (np.eye(3) - np.outer(t_c2w, np.array([0.0, 0.0, 1.0])) / z_plane) @ np.linalg.inv(K)
        img_i = cv2.warpPerspective(tex, H_ref_to_i, (w, h), flags=cv2.INTER_LINEAR)
        # Perturb initial pose for secondary cameras by 0.6 deg
        R_init = np.eye(3) if vi == 0 else _axis_angle_rot(np.array([0.2, 1.0, 0.0]), 0.6)
        views.append(CameraView(vi, FocalGroup.WIDE, img_i, False, K, R_init, t_c2w))

    rig = CameraRig(views=views, reference_idx=0)
    cfg = BundleAdjustmentConfig(feature_scale=1.0, min_tracks=8, max_nfev=80)
    refined, res = bundle_adjust_rig(rig, cfg)

    assert res.n_tracks >= 8
    assert res.final_reproj_rmse_px < res.initial_reproj_rmse_px
    assert res.final_epipolar_err_px < 0.6
    assert refined.views[1].R_c2w.shape == (3, 3)
