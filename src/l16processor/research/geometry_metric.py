"""Geometry quality metric for multi-sensor alignment.

Measures alignment error in pixels using SIFT feature matching residuals.

  mean_error_px  = mean pixel distance between matched features after RANSAC
                   (lower = better alignment)
  n_inliers      = number of RANSAC inliers used (higher = more confident)

The metric is computed independently per secondary camera vs reference (cam2).
It captures local geometric misalignment from residual parallax after the
rotation homography — the exact cause of ghosting at depth boundaries.

Typical values:
  < 2px  — near-perfect alignment, no visible ghosting
  2-5px  — subtle ghosting at sharp depth boundaries
  5-15px — clear ghosting (keyboard, foreground objects)
  > 15px — severe ghosting
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray


@dataclass
class CameraGeometryResult:
    camera_id: int
    mean_error_px: float
    rms_error_px: float
    n_inliers: int
    n_matches: int

    def __str__(self) -> str:
        return (
            f"cam{self.camera_id}: mean_err={self.mean_error_px:.2f}px  "
            f"rms={self.rms_error_px:.2f}px  inliers={self.n_inliers}/{self.n_matches}"
        )


@dataclass
class GeometryQualityResult:
    per_camera: list[CameraGeometryResult]
    mean_error_px: float   # mean across cameras (weighted by inlier count)
    rms_error_px: float

    def __str__(self) -> str:
        return (
            f"GeometryQuality: mean_error={self.mean_error_px:.2f}px  "
            f"rms={self.rms_error_px:.2f}px  "
            f"cameras={[r.camera_id for r in self.per_camera]}"
        )


def _measure_alignment_error(
    reference: NDArray[np.float32],
    warped: NDArray[np.float32],
    n_features: int = 5000,
    ratio_thresh: float = 0.75,
    ransac_threshold: float = 5.0,
) -> tuple[float, float, int, int]:
    """Measure SIFT feature matching residual error between reference and warped.

    Args:
        reference: (H, W, 3) or (H, W) float32 in [0, 1]
        warped: (H, W, 3) or (H, W) float32 in [0, 1], warped to reference frame
        n_features: max SIFT features to detect
        ratio_thresh: Lowe's ratio test threshold
        ransac_threshold: RANSAC inlier threshold in pixels

    Returns:
        (mean_error_px, rms_error_px, n_inliers, n_matches)
    """
    # Convert to grayscale uint8
    if reference.ndim == 3:
        ref_gray = (reference.mean(2) * 255).astype(np.uint8)
    else:
        ref_gray = (reference * 255).astype(np.uint8)

    if warped.ndim == 3:
        warp_gray = (warped.mean(2) * 255).astype(np.uint8)
    else:
        warp_gray = (warped * 255).astype(np.uint8)

    # Exclude canvas borders in warped (zero regions = no data)
    warp_valid_mask = (warp_gray > 5).astype(np.uint8) * 255

    sift = cv2.SIFT_create(nfeatures=n_features, contrastThreshold=0.03)
    kp_ref, desc_ref = sift.detectAndCompute(ref_gray, warp_valid_mask)
    kp_warp, desc_warp = sift.detectAndCompute(warp_gray, warp_valid_mask)

    if desc_ref is None or desc_warp is None or len(kp_ref) < 8 or len(kp_warp) < 8:
        return float("inf"), float("inf"), 0, 0

    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    raw_matches = bf.knnMatch(desc_ref, desc_warp, k=2)

    # Lowe's ratio test
    good = []
    for pair in raw_matches:
        if len(pair) == 2:
            m, n = pair
            if m.distance < ratio_thresh * n.distance:
                good.append(m)

    if len(good) < 8:
        return float("inf"), float("inf"), 0, len(good)

    pts_ref = np.float32([kp_ref[m.queryIdx].pt for m in good])
    pts_warp = np.float32([kp_warp[m.trainIdx].pt for m in good])

    # RANSAC to find inliers (removes gross outliers from textureless region confusion)
    _, mask = cv2.findHomography(pts_ref, pts_warp, cv2.RANSAC, ransac_threshold)
    if mask is None:
        return float("inf"), float("inf"), 0, len(good)

    inlier_mask = mask.ravel().astype(bool)
    n_inliers = int(inlier_mask.sum())
    if n_inliers < 4:
        return float("inf"), float("inf"), n_inliers, len(good)

    # Residual pixel error at inlier matches (after the global RANSAC transform)
    # We do NOT re-apply the RANSAC homography — we measure raw reprojection error
    # at the matched feature positions, which reflects actual geometric misalignment
    inlier_ref = pts_ref[inlier_mask]
    inlier_warp = pts_warp[inlier_mask]

    # For perfect alignment: same keypoint should map to the same pixel position.
    # Residual = distance between matched positions in the warped image.
    residuals = np.linalg.norm(inlier_ref - inlier_warp, axis=1)

    mean_err = float(np.mean(residuals))
    rms_err = float(np.sqrt(np.mean(residuals**2)))

    return mean_err, rms_err, n_inliers, len(good)


def measure_geometry_quality(
    reference: NDArray[np.float32],
    warped_secondaries: list[tuple[int, NDArray[np.float32]]],
    n_features: int = 5000,
    ratio_thresh: float = 0.75,
    ransac_threshold: float = 5.0,
) -> GeometryQualityResult:
    """Measure alignment quality between reference and warped secondaries.

    Args:
        reference: cam2 undistorted image (H, W, 3) float32 in [0, 1]
        warped_secondaries: list of (camera_id, warped_image) tuples;
            warped images must be in cam2 pixel coordinates
        n_features: max SIFT features per image
        ratio_thresh: Lowe's ratio test threshold
        ransac_threshold: RANSAC inlier threshold in pixels

    Returns:
        GeometryQualityResult with per-camera and aggregate metrics
    """
    results: list[CameraGeometryResult] = []

    for cam_id, warped in warped_secondaries:
        mean_err, rms_err, n_inliers, n_matches = _measure_alignment_error(
            reference, warped, n_features, ratio_thresh, ransac_threshold
        )
        results.append(CameraGeometryResult(
            camera_id=cam_id,
            mean_error_px=mean_err,
            rms_error_px=rms_err,
            n_inliers=n_inliers,
            n_matches=n_matches,
        ))

    # Weighted mean by inlier count
    total_inliers = sum(r.n_inliers for r in results)
    if total_inliers > 0:
        weighted_mean = sum(
            r.mean_error_px * r.n_inliers for r in results if np.isfinite(r.mean_error_px)
        ) / total_inliers
        weighted_rms = sum(
            r.rms_error_px * r.n_inliers for r in results if np.isfinite(r.rms_error_px)
        ) / total_inliers
    else:
        weighted_mean = float("inf")
        weighted_rms = float("inf")

    return GeometryQualityResult(
        per_camera=results,
        mean_error_px=weighted_mean,
        rms_error_px=weighted_rms,
    )
