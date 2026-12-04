"""Tests for hybrid MVS + monocular metric depth fusion and disocclusion seeding."""

from __future__ import annotations

import numpy as np

from l16processor.core.types import FocalGroup
from l16processor.depth.mvs_fusion import (
    MetricDepthConfig,
    align_monocular_to_mvs,
    detect_disoccluded_secondary_points,
    fuse_mvs_and_monocular,
)
from l16processor.geometry.rig import CameraRig, CameraView


def test_align_monocular_to_mvs_recovers_metric_scale() -> None:
    """Robust Huber affine regression recovers metric depth from scaled/shifted disparity."""
    h, w = 64, 64
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    gt_depth = (800.0 + 30.0 * xx + 15.0 * yy).astype(np.float32)

    # Monocular relative disparity = affine transform of 1/depth + outliers
    inv_gt = 1.0 / gt_depth
    a_true = 2500.0
    b_true = -0.2
    mono_disp = ((inv_gt - b_true) / a_true).astype(np.float32)

    mvs_depth = gt_depth.copy()
    mvs_conf = np.full((h, w), 0.85, dtype=np.float32)
    # Inject low-confidence outlier region
    mvs_depth[:16, :16] = 25000.0
    mvs_conf[:16, :16] = 0.05

    aligned = align_monocular_to_mvs(mono_disp, mvs_depth, mvs_conf, min_conf=0.4)
    rel_err = np.median(np.abs(aligned - gt_depth) / gt_depth)
    assert rel_err < 0.02

    guide = np.ones((h, w, 3), dtype=np.float32) * 0.5
    fused, conf = fuse_mvs_and_monocular(mvs_depth, mvs_conf, aligned, guide, MetricDepthConfig())
    assert fused.shape == (h, w)
    assert conf.shape == (h, w)
    # Corrupted low-confidence region should be healed by aligned monocular depth
    assert np.median(np.abs(fused[:16, :16] - gt_depth[:16, :16]) / gt_depth[:16, :16]) < 0.05


def test_detect_disoccluded_secondary_points() -> None:
    """Secondary camera reveals background pixels occluded behind foreground in ref view."""
    h, w = 64, 64
    K = np.array([[100.0, 0.0, 32.0], [0.0, 100.0, 32.0], [0.0, 0.0, 1.0]])
    # Ref depth: foreground bar at Z=400mm on x in [20, 44], background at Z=2000mm
    ref_depth = np.full((h, w), 2000.0, dtype=np.float32)
    ref_depth[16:48, 20:44] = 400.0

    img_ref = np.full((h, w, 3), 0.4, dtype=np.float32)
    img_sec = np.full((h, w, 3), 0.6, dtype=np.float32)

    # Secondary camera shifted +60mm in X -> foreground bar shifts left, exposing background!
    v_ref = CameraView(2, FocalGroup.WIDE, img_ref, False, K, np.eye(3), np.zeros(3))
    v_sec = CameraView(4, FocalGroup.WIDE, img_sec, False, K, np.eye(3), np.array([60.0, 0.0, 0.0]))
    rig = CameraRig(views=[v_ref, v_sec], reference_idx=0)

    pts, cols = detect_disoccluded_secondary_points(
        rig, ref_depth, MetricDepthConfig(disocclusion_stride=2)
    )
    assert pts.shape[0] > 0
    assert cols.shape == pts.shape
    assert np.all(np.isfinite(pts))
