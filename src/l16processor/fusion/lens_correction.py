"""Lens distortion correction for L16 sensors.

This module provides lens distortion estimation and correction using:
1. Standard Brown-Conrady distortion model
2. Self-calibration via line detection
3. Per-focal-group distortion parameters

L16 uses three different lens types:
- 2.8mm (28mm equiv): Wide angle, likely barrel distortion
- 7.0mm (70mm equiv): Standard, minimal distortion
- 15.0mm (150mm equiv): Telephoto, possible pincushion

Usage:
    from l16processor.fusion.lens_correction import undistort_image, L16LensProfiles
    
    undistorted = undistort_image(image, L16LensProfiles.WIDE_28MM)
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Literal

import cv2
import numpy as np
try:
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - optional ML dependency
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
from numpy.typing import NDArray

from l16processor.core.logging import get_logger
from l16processor.core.types import FocalGroup

if TYPE_CHECKING:
    from l16processor.lri.proto import DistortionCRA, DistortionPolynomial

logger = get_logger(__name__)


@dataclass
class LensDistortionModel:
    """Brown-Conrady lens distortion model.
    
    Distortion equation:
        x_distorted = x * (1 + k1*r² + k2*r⁴ + k3*r⁶) + 2*p1*x*y + p2*(r² + 2*x²)
        y_distorted = y * (1 + k1*r² + k2*r⁴ + k3*r⁶) + p1*(r² + 2*y²) + 2*p2*x*y
    
    Where r² = x² + y² (normalized coordinates from center)
    
    Attributes:
        k1: Radial distortion coefficient (r²)
        k2: Radial distortion coefficient (r⁴)
        k3: Radial distortion coefficient (r⁶)
        p1: Tangential distortion coefficient
        p2: Tangential distortion coefficient
        fx: Focal length x (pixels)
        fy: Focal length y (pixels)
        cx: Principal point x (pixels)
        cy: Principal point y (pixels)
    """
    k1: float = 0.0
    k2: float = 0.0
    k3: float = 0.0
    p1: float = 0.0
    p2: float = 0.0
    fx: float = 2000.0
    fy: float = 2000.0
    cx: float = 2080.0  # Center of 4160
    cy: float = 1560.0  # Center of 3120
    output_fx: float | None = None

    def to_opencv_params(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Convert to OpenCV format (camera_matrix, dist_coeffs)."""
        camera_matrix = np.array([
            [self.fx, 0, self.cx],
            [0, self.fy, self.cy],
            [0, 0, 1]
        ], dtype=np.float64)
        
        dist_coeffs = np.array([self.k1, self.k2, self.p1, self.p2, self.k3], dtype=np.float64)
        
        return camera_matrix, dist_coeffs

    @classmethod
    def from_calibration(
        cls, dist: DistortionPolynomial, fx: float, fy: float, cx: float, cy: float, target_fx: float | None = None
    ) -> LensDistortionModel:
        """Create a distortion model from factory calibration data.

        The L16 distortion polynomial has 5 coefficients [c0, c1, c2, c3, c4]
        where c2 and c3 are always 0.  The polynomial maps as:
            r_dist = r * (1 + c0*r^2 + c1*r^4 + c4*r^10)
        with r normalized by (norm_x, norm_y) (typically 4160).

        OpenCV uses radial coordinates normalized by focal length (fx, fy):
            r_dist = r * (1 + k1*r^2 + k2*r^4 + k3*r^6)

        Conversion: since r_opencv = r_l16 * (norm/fx), we need:
            k_n(opencv) = c_n(l16) * (norm/fx)^(2*power)

        Args:
            dist: DistortionPolynomial from calibration.
            fx, fy, cx, cy: Intrinsic parameters.
            target_fx: Optional target focal length for normalization.

        Returns:
            LensDistortionModel instance.
        """
        # L16 coeffs: [c0(r^2), c1(r^4), c2(unused), c3(unused), c4(r^10)]
        c0 = dist.coeffs[0] if len(dist.coeffs) > 0 else 0.0
        c1 = dist.coeffs[1] if len(dist.coeffs) > 1 else 0.0
        c4 = dist.coeffs[4] if len(dist.coeffs) > 4 else 0.0

        # Normalization ratio: L16 uses norm_x (image width), OpenCV uses fx
        # r_opencv = r_l16 * (norm_x / fx)
        norm_ratio = dist.norm_x / fx if fx > 0 else 1.0

        # Convert: k_opencv = c_l16 * norm_ratio^(2*n) where n is the r^(2n) power
        k1 = c0 * (norm_ratio ** 2)   # r^2 term
        k2 = c1 * (norm_ratio ** 4)   # r^4 term
        # c4 is r^10 in L16 poly.  OpenCV k3 is r^6.
        # Approximate: fold c4's effect into k3 (r^6) with a scale factor.
        # At the image edge, r_norm ~ 0.5-0.7, so r^10/r^6 = r^4 ~ 0.06-0.24.
        # Use median edge radius r~0.6: scale = r^4 = 0.13
        k3 = c4 * (norm_ratio ** 6) * 0.13

        logger.debug(
            f"Distortion conversion: L16 [{c0:.4f},{c1:.4f},{c4:.4f}] "
            f"norm_ratio={norm_ratio:.3f} -> OpenCV k=[{k1:.6f},{k2:.6f},{k3:.6f}]"
        )

        return cls(
            k1=k1, k2=k2, p1=0.0, p2=0.0, k3=k3, fx=fx, fy=fy,
            cx=dist.center_x, cy=dist.center_y, output_fx=target_fx
        )


# Pre-calibrated distortion models for L16 lens groups
# These are estimated values - real calibration would improve accuracy
class L16LensProfiles:
    """Pre-calibrated lens profiles for L16 focal groups.
    
    Distortion values estimated from typical small sensor lenses:
    - Wide (2.8mm/28mm equiv): Moderate barrel distortion
    - Tele (7.0mm/70mm equiv): Minimal distortion
    - UltraTele (15.0mm/150mm equiv): Slight pincushion
    """
    
    # 2.8mm wide-angle lens: Barrel distortion typical
    # Estimated ~2-3% barrel at edges
    WIDE_28MM = LensDistortionModel(
        k1=-0.12,   # Negative = barrel distortion
        k2=0.05,    # Slight correction at extreme edges
        k3=0.0,
        p1=0.0,
        p2=0.0,
        fx=2000.0,  # 2.8mm / 1.4um = 2000px
        fy=2000.0,
        cx=2080.0,
        cy=1560.0,
    )
    
    # 7.0mm standard lens: Minimal distortion
    TELE_70MM = LensDistortionModel(
        k1=-0.02,   # Very slight barrel
        k2=0.0,
        k3=0.0,
        p1=0.0,
        p2=0.0,
        fx=5000.0,  # 7.0mm / 1.4um = 5000px
        fy=5000.0,
        cx=2080.0,
        cy=1560.0,
    )
    
    # 15.0mm telephoto lens: Possible slight pincushion
    ULTRA_TELE_150MM = LensDistortionModel(
        k1=0.01,    # Positive = pincushion distortion
        k2=0.0,
        k3=0.0,
        p1=0.0,
        p2=0.0,
        fx=10714.0,  # 15.0mm / 1.4um ≈ 10714px
        fy=10714.0,
        cx=2080.0,
        cy=1560.0,
    )
    
    @classmethod
    def get_profile(cls, focal_group: FocalGroup) -> LensDistortionModel:
        """Get lens profile for a focal group."""
        if focal_group == FocalGroup.WIDE:
            return cls.WIDE_28MM
        elif focal_group == FocalGroup.TELEPHOTO:
            return cls.TELE_70MM
        else:
            return cls.ULTRA_TELE_150MM


def undistort_l16_cuda(
    image: NDArray[np.float32],
    dist: DistortionPolynomial,
    device: str = "cuda",
    target_fx: float | None = None,
    source_fx: float | None = None,
) -> NDArray[np.float32]:
    """Undistort image using L16's native distortion polynomial on CUDA.

    The L16 distortion model:
        factor = 1 + c0*r² + c1*r⁴ + c4*r¹⁰
        sample_x = center_x + dx * factor
        sample_y = center_y + dy * factor

    where r = sqrt((dx/norm_x)² + (dy/norm_y)²), dx = x - center_x,
    dy = y - center_y.

    The polynomial is a forward model (undistorted → distorted sample position),
    so to undistort we compute where each output pixel should sample from in
    the distorted input.

    Args:
        image: Input image (H, W, 3) or (H, W), float32 [0, 1]
        dist: DistortionPolynomial from calibration
        device: CUDA device
        target_fx: Optional target focal length — rescales output to match
            a common fx across sensors (for focal length normalization)
        source_fx: Source sensor fx (required if target_fx is set)

    Returns:
        Undistorted image, same shape and type
    """
    if not torch.cuda.is_available() and device == "cuda":
        device = "cpu"

    h, w = image.shape[:2]

    # Extract coefficients
    coeffs = dist.coeffs
    c0 = coeffs[0] if len(coeffs) > 0 else 0.0
    c1 = coeffs[1] if len(coeffs) > 1 else 0.0
    # c2, c3 are always 0 — skip
    c4 = coeffs[4] if len(coeffs) > 4 else 0.0

    # Distortion center and normalization
    cx = dist.center_x
    cy = dist.center_y
    norm_x = dist.norm_x if dist.norm_x > 0 else float(w)
    norm_y = dist.norm_y if dist.norm_y > 0 else float(h)

    # Build pixel coordinate grids
    y_px = torch.arange(h, device=device, dtype=torch.float32)
    x_px = torch.arange(w, device=device, dtype=torch.float32)
    grid_y, grid_x = torch.meshgrid(y_px, x_px, indexing='ij')

    # Offset from distortion center
    dx = grid_x - cx
    dy = grid_y - cy

    # If target_fx normalization requested, scale the output grid
    if target_fx is not None and source_fx is not None and source_fx > 0:
        scale = target_fx / source_fx
        dx = dx / scale
        dy = dy / scale

    # Normalized radius
    rx = dx / norm_x
    ry = dy / norm_y
    r2 = rx ** 2 + ry ** 2
    r4 = r2 ** 2
    r10 = r4 * r4 * r2  # r^10 = r^4 * r^4 * r^2

    # Forward distortion factor: maps undistorted → distorted position
    factor = 1.0 + c0 * r2 + c1 * r4 + c4 * r10

    # Sample position in the distorted input image (multiply, not divide)
    sample_x = cx + dx * factor
    sample_y = cy + dy * factor

    # Normalize to [-1, 1] for grid_sample (align_corners=True)
    sample_x_norm = 2.0 * sample_x / (w - 1) - 1.0
    sample_y_norm = 2.0 * sample_y / (h - 1) - 1.0

    # Build sampling grid (H, W, 2) → (1, H, W, 2)
    grid = torch.stack([sample_x_norm, sample_y_norm], dim=-1).unsqueeze(0)

    # Convert image to tensor (1, C, H, W)
    img_tensor = torch.from_numpy(image.astype(np.float32)).to(device)
    if img_tensor.ndim == 2:
        img_tensor = img_tensor.unsqueeze(-1)
    img_tensor = img_tensor.permute(2, 0, 1).unsqueeze(0)

    # Sample
    undistorted = F.grid_sample(
        img_tensor, grid, mode='bilinear', padding_mode='zeros', align_corners=True
    )

    # Convert back
    result = undistorted.squeeze(0).permute(1, 2, 0).cpu().numpy()
    if image.ndim == 2:
        result = result.squeeze(-1)

    return result


def undistort_l16_cra_cuda(
    image: NDArray[np.float32],
    cra: "DistortionCRA",
    device: str = "cuda",
    target_fx: float | None = None,
    source_fx: float | None = None,
) -> NDArray[np.float32]:
    """Undistort image using L16's Chief Ray Angle (CRA) model on CUDA.

    The CRA model maps physical radius in mm on the sensor to a pixel displacement.
    """
    import torch
    import torch.nn.functional as F

    h, w = image.shape[:2]

    # Create coordinate grid for undistorted output
    y, x = torch.meshgrid(
        torch.arange(h, device=device, dtype=torch.float32),
        torch.arange(w, device=device, dtype=torch.float32),
        indexing="ij",
    )

    # Distortion center
    cx = cra.center_x
    cy = cra.center_y

    dx = x - cx
    dy = y - cy

    if target_fx is not None and source_fx is not None and source_fx > 0:
        scale = target_fx / source_fx
        dx = dx / scale
        dy = dy / scale

    # Radius in pixels
    r_px = torch.sqrt(dx**2 + dy**2)
    # Physical radius in mm
    r_mm = r_px * cra.pixel_size

    # Interpolate CRA table
    cra_x = torch.tensor([pt[0] for pt in cra.cra_table], device=device, dtype=torch.float32)
    cra_y = torch.tensor([pt[1] for pt in cra.cra_table], device=device, dtype=torch.float32)

    # Find the lower bounds for interpolation
    indices = torch.searchsorted(cra_x, r_mm, right=False)
    indices = torch.clamp(indices, 1, len(cra_x) - 1)

    x0 = cra_x[indices - 1]
    x1 = cra_x[indices]
    y0 = cra_y[indices - 1]
    y1 = cra_y[indices]

    t = (r_mm - x0) / (x1 - x0 + 1e-6)
    delta_px = y0 + t * (y1 - y0)

    # Forward distortion factor: mapping r_px -> r_px + delta_px
    factor = torch.where(r_px > 1e-6, (r_px + delta_px) / r_px, torch.ones_like(r_px))

    # Sample position in the distorted input image
    sample_x = cx + dx * factor
    sample_y = cy + dy * factor

    # Normalize to [-1, 1] for grid_sample (align_corners=True)
    sample_x_norm = 2.0 * sample_x / (w - 1) - 1.0
    sample_y_norm = 2.0 * sample_y / (h - 1) - 1.0

    # Build sampling grid (H, W, 2) → (1, H, W, 2)
    grid = torch.stack([sample_x_norm, sample_y_norm], dim=-1).unsqueeze(0)

    # Convert image to tensor (1, C, H, W)
    img_tensor = torch.from_numpy(image.astype(np.float32)).to(device)
    if img_tensor.ndim == 2:
        img_tensor = img_tensor.unsqueeze(-1)
    img_tensor = img_tensor.permute(2, 0, 1).unsqueeze(0)

    # Perform backward mapping
    undistorted = F.grid_sample(
        img_tensor,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )

    # Convert back to numpy (H, W, C)
    result = undistorted.squeeze(0).permute(1, 2, 0).cpu().numpy()
    if image.ndim == 2:
        result = result.squeeze(-1)

    return result


def undistort_image_opencv(
    image: NDArray[np.float32],
    model: LensDistortionModel,
) -> NDArray[np.float32]:
    """Undistort image using OpenCV.
    
    Args:
        image: Input image (H, W, 3) or (H, W), float32 [0, 1]
        model: Lens distortion model
        
    Returns:
        Undistorted image, same shape and type
    """
    h, w = image.shape[:2]
    
    # Get OpenCV params
    camera_matrix, dist_coeffs = model.to_opencv_params()
    
    # Adjust principal point if image size differs from expected
    if w != 4160 or h != 3120:
        camera_matrix[0, 2] = w / 2
        camera_matrix[1, 2] = h / 2
        # Scale focal length proportionally
        scale = w / 4160
        camera_matrix[0, 0] *= scale
        camera_matrix[1, 1] *= scale
    
    # Compute optimal new camera matrix
    if model.output_fx is not None:
        new_camera_matrix = np.array([
            [model.output_fx, 0, model.cx],
            [0, model.output_fx, model.cy],
            [0, 0, 1]
        ], dtype=np.float64)
    else:
        new_camera_matrix, roi = cv2.getOptimalNewCameraMatrix(
            camera_matrix, dist_coeffs, (w, h), 1, (w, h)
        )
    
    img_f32 = np.clip(image, 0, 1).astype(np.float32)
    undistorted = cv2.undistort(img_f32, camera_matrix, dist_coeffs, None, new_camera_matrix)
    return undistorted


def undistort_image_cuda(
    image: NDArray[np.float32],
    model: LensDistortionModel,
    device: str = "cuda",
) -> NDArray[np.float32]:
    """Undistort image using CUDA via PyTorch grid_sample.
    
    Faster than OpenCV for GPU workflows.
    
    Args:
        image: Input image (H, W, 3), float32 [0, 1]
        model: Lens distortion model
        device: CUDA device
        
    Returns:
        Undistorted image (H, W, 3)
    """
    if not torch.cuda.is_available() and device == "cuda":
        logger.warning("CUDA not available, falling back to OpenCV")
        return undistort_image_opencv(image, model)
    
    h, w = image.shape[:2]
    
    # Create normalized coordinate grid
    y_coords = torch.linspace(-1, 1, h, device=device, dtype=torch.float32)
    x_coords = torch.linspace(-1, 1, w, device=device, dtype=torch.float32)
    grid_y, grid_x = torch.meshgrid(y_coords, x_coords, indexing='ij')
    
    # Convert to centered pixel coordinates
    # Normalized coords are in [-1, 1], convert to pixels from center
    cx_norm = float((model.cx - w / 2) / (w / 2)) if w == 4160 else 0.0
    cy_norm = float((model.cy - h / 2) / (h / 2)) if h == 3120 else 0.0
    
    x = grid_x - cx_norm
    y = grid_y - cy_norm
    
    # Scale coordinates if output_fx is specified (focal length normalization)
    if model.output_fx is not None:
        scale_x = float(model.output_fx / model.fx)
        scale_y = float(model.output_fx / model.fy)
        x = x / scale_x
        y = y / scale_y
    
    # Compute radius squared
    r2 = x ** 2 + y ** 2
    r4 = r2 ** 2
    r6 = r2 ** 3
    
    # Radial distortion factor
    radial = 1 + float(model.k1) * r2 + float(model.k2) * r4 + float(model.k3) * r6
    
    # Apply inverse distortion to get undistorted coords
    # We want: where in the distorted image do we sample to get undistorted pixel
    # Approximation: invert by applying negative distortion
    x_undist = x / radial + cx_norm
    y_undist = y / radial + cy_norm
    
    # Tangential distortion (simpler approximation)
    if model.p1 != 0 or model.p2 != 0:
        x_undist -= 2 * float(model.p1) * x * y + float(model.p2) * (r2 + 2 * x**2)
        y_undist -= float(model.p1) * (r2 + 2 * y**2) + 2 * float(model.p2) * x * y
    
    # Create sampling grid
    grid = torch.stack([x_undist, y_undist], dim=-1).unsqueeze(0)
    
    # Convert image to tensor
    img_tensor = torch.from_numpy(image.astype(np.float32)).to(device)
    if img_tensor.ndim == 2:
        img_tensor = img_tensor.unsqueeze(-1)
    img_tensor = img_tensor.permute(2, 0, 1).unsqueeze(0)  # (1, C, H, W)
    
    # Sample
    undistorted = F.grid_sample(
        img_tensor, grid, mode='bilinear', padding_mode='zeros', align_corners=True
    )
    
    # Convert back
    result = undistorted.squeeze(0).permute(1, 2, 0).cpu().numpy()
    if image.ndim == 2:
        result = result.squeeze(-1)
    
    return result


def undistort_l16_poly_cpu(
    image: NDArray[np.float32],
    dist: "DistortionPolynomial",
    target_fx: float | None = None,
    source_fx: float | None = None,
    interpolation: int = cv2.INTER_CUBIC,
) -> NDArray[np.float32]:
    """Undistort image on CPU using L16's native polynomial distortion model."""
    h, w = image.shape[:2]
    coeffs = dist.coeffs
    c0 = float(coeffs[0]) if len(coeffs) > 0 else 0.0
    c1 = float(coeffs[1]) if len(coeffs) > 1 else 0.0
    c4 = float(coeffs[4]) if len(coeffs) > 4 else 0.0

    cx = float(dist.center_x)
    cy = float(dist.center_y)
    norm_x = float(dist.norm_x) if dist.norm_x > 0 else float(w)
    norm_y = float(dist.norm_y) if dist.norm_y > 0 else float(h)

    y_px = np.arange(h, dtype=np.float32)
    x_px = np.arange(w, dtype=np.float32)
    grid_x, grid_y = np.meshgrid(x_px, y_px, indexing="xy")

    dx = grid_x - cx
    dy = grid_y - cy
    if target_fx is not None and source_fx is not None and source_fx > 0:
        scale = float(target_fx) / float(source_fx)
        dx = dx / scale
        dy = dy / scale

    rx = dx / norm_x
    ry = dy / norm_y
    r2 = rx * rx + ry * ry
    r4 = r2 * r2
    r10 = r4 * r4 * r2
    factor = 1.0 + c0 * r2 + c1 * r4 + c4 * r10

    map_x = (cx + dx * factor).astype(np.float32)
    map_y = (cy + dy * factor).astype(np.float32)
    return cv2.remap(
        np.asarray(image, dtype=np.float32),
        map_x,
        map_y,
        interpolation=interpolation,
        borderMode=cv2.BORDER_CONSTANT,
    )


def undistort_l16_cra_cpu(
    image: NDArray[np.float32],
    cra: "DistortionCRA",
    target_fx: float | None = None,
    source_fx: float | None = None,
    interpolation: int = cv2.INTER_CUBIC,
) -> NDArray[np.float32]:
    """Undistort image on CPU using L16's Chief Ray Angle (CRA) lookup model."""
    h, w = image.shape[:2]
    cx = float(cra.center_x)
    cy = float(cra.center_y)

    y_px = np.arange(h, dtype=np.float32)
    x_px = np.arange(w, dtype=np.float32)
    grid_x, grid_y = np.meshgrid(x_px, y_px, indexing="xy")

    dx = grid_x - cx
    dy = grid_y - cy
    if target_fx is not None and source_fx is not None and source_fx > 0:
        scale = float(target_fx) / float(source_fx)
        dx = dx / scale
        dy = dy / scale

    r_px = np.hypot(dx, dy)
    r_mm = r_px * float(cra.pixel_size)
    cra_x = np.array([pt[0] for pt in cra.cra_table], dtype=np.float32)
    cra_y = np.array([pt[1] for pt in cra.cra_table], dtype=np.float32)
    delta_px = np.interp(r_mm, cra_x, cra_y, left=cra_y[0], right=cra_y[-1]).astype(np.float32)
    factor = np.where(r_px > 1e-6, (r_px + delta_px) / np.maximum(r_px, 1e-6), 1.0)

    map_x = (cx + dx * factor).astype(np.float32)
    map_y = (cy + dy * factor).astype(np.float32)
    return cv2.remap(
        np.asarray(image, dtype=np.float32),
        map_x,
        map_y,
        interpolation=interpolation,
        borderMode=cv2.BORDER_CONSTANT,
    )


def undistort_image(
    image: NDArray[np.float32],
    model: LensDistortionModel | FocalGroup | "DistortionCRA" | "DistortionPolynomial",
    use_cuda: bool = True,
    target_fx: float | None = None,
    source_fx: float | None = None,
) -> NDArray[np.float32]:
    """Undistort image with automatic method selection.

    Args:
        image: Input image (H, W, 3) or (H, W), float32 [0, 1]
        model: LensDistortionModel or FocalGroup to get default profile
        use_cuda: Use CUDA if available
        target_fx: Target focal length for fx normalization
        source_fx: Source sensor focal length

    Returns:
        Undistorted image
    """
    from l16processor.lri.proto import DistortionCRA, DistortionPolynomial

    # Get model from focal group if needed
    if isinstance(model, FocalGroup):
        model = L16LensProfiles.get_profile(model)

    if use_cuda and torch is not None and torch.cuda.is_available():
        if isinstance(model, DistortionCRA):
            return undistort_l16_cra_cuda(image, model, target_fx=target_fx, source_fx=source_fx)
        elif isinstance(model, DistortionPolynomial):
            return undistort_l16_cuda(image, model, target_fx=target_fx, source_fx=source_fx)
        else:
            return undistort_image_cuda(image, model, "cuda")
    else:
        # Exact CPU path for L16 factory calibration models
        if isinstance(model, DistortionCRA):
            return undistort_l16_cra_cpu(image, model, target_fx=target_fx, source_fx=source_fx)
        if isinstance(model, DistortionPolynomial):
            return undistort_l16_poly_cpu(image, model, target_fx=target_fx, source_fx=source_fx)
        return undistort_image_opencv(image, model)


def estimate_distortion_from_lines(
    image: NDArray[np.float32],
    min_line_length: int = 100,
    max_lines: int = 50,
) -> LensDistortionModel:
    """Estimate lens distortion by detecting straight lines.
    
    Uses Hough line detection to find lines in the image, then
    estimates distortion based on line curvature.
    
    Args:
        image: Input image (H, W, 3), float32 [0, 1]
        min_line_length: Minimum line length to consider
        max_lines: Maximum number of lines to use
        
    Returns:
        Estimated LensDistortionModel
    """
    h, w = image.shape[:2]
    
    # Convert to grayscale uint8
    if image.ndim == 3:
        gray = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    else:
        gray = (image * 255).astype(np.uint8)
    
    # Edge detection
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    
    # Hough line detection
    lines = cv2.HoughLinesP(
        edges, 1, np.pi/180, 50,
        minLineLength=min_line_length,
        maxLineGap=10
    )
    
    if lines is None or len(lines) < 5:
        logger.warning("Not enough lines detected for calibration, using defaults")
        return LensDistortionModel()
    
    # Analyze line curvature to estimate distortion
    # For barrel distortion, lines curve outward from center
    # For pincushion, lines curve inward
    
    # Take horizontal and vertical lines near edges
    horizontal_lines = []
    vertical_lines = []
    
    for line in lines[:max_lines]:
        x1, y1, x2, y2 = line[0]
        angle = abs(np.arctan2(y2 - y1, x2 - x1))
        
        # Horizontal lines (within 10 degrees)
        if angle < 0.17 or angle > np.pi - 0.17:
            horizontal_lines.append(line[0])
        # Vertical lines
        elif abs(angle - np.pi/2) < 0.17:
            vertical_lines.append(line[0])
    
    # Estimate k1 from line curvature at edges
    # This is a simplified estimation
    k1_estimates = []
    
    cx, cy = w / 2, h / 2
    
    # Check how much lines deviate from straight at the edges
    for x1, y1, x2, y2 in horizontal_lines:
        # Distance from center
        mid_y = (y1 + y2) / 2
        r = abs(mid_y - cy) / cy  # Normalized radius
        
        # If line endpoints have different y, there's curvature
        if r > 0.3:  # Only consider edge lines
            curvature = (y2 - y1) / (x2 - x1 + 1e-6)
            k1_estimate = -curvature * 10 / (r ** 2 + 1e-6)
            k1_estimates.append(np.clip(k1_estimate, -0.5, 0.5))
    
    if k1_estimates:
        k1 = np.median(k1_estimates)
    else:
        k1 = 0.0
    
    logger.info(f"Estimated distortion k1={k1:.4f} from {len(horizontal_lines)} horizontal, {len(vertical_lines)} vertical lines")
    
    return LensDistortionModel(
        k1=k1,
        k2=0.0,
        k3=0.0,
        p1=0.0,
        p2=0.0,
        fx=w / 2,  # Rough estimate
        fy=h / 2,
        cx=w / 2,
        cy=h / 2,
    )


def create_undistortion_map(
    model: LensDistortionModel,
    width: int = 4160,
    height: int = 3120,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Create undistortion lookup maps for efficient processing.
    
    Args:
        model: Lens distortion model
        width: Image width
        height: Image height
        
    Returns:
        Tuple of (map_x, map_y) for cv2.remap()
    """
    camera_matrix, dist_coeffs = model.to_opencv_params()
    
    # Adjust for actual size
    if width != 4160 or height != 3120:
        camera_matrix[0, 2] = width / 2
        camera_matrix[1, 2] = height / 2
        scale = width / 4160
        camera_matrix[0, 0] *= scale
        camera_matrix[1, 1] *= scale
    
    new_camera_matrix, _ = cv2.getOptimalNewCameraMatrix(
        camera_matrix, dist_coeffs, (width, height), 1, (width, height)
    )
    
    map_x, map_y = cv2.initUndistortRectifyMap(
        camera_matrix, dist_coeffs, None, new_camera_matrix,
        (width, height), cv2.CV_32FC1
    )
    
    return map_x, map_y


def undistort_batch(
    images: list[NDArray[np.float32]],
    model: LensDistortionModel,
) -> list[NDArray[np.float32]]:
    """Undistort a batch of images efficiently.
    
    Creates undistortion map once and applies to all images.
    
    Args:
        images: List of images (H, W, 3), all same size
        model: Lens distortion model
        
    Returns:
        List of undistorted images
    """
    if not images:
        return []
    
    h, w = images[0].shape[:2]
    map_x, map_y = create_undistortion_map(model, w, h)
    
    results = []
    for img in images:
        img_f32 = np.clip(img, 0, 1).astype(np.float32)
        undistorted = cv2.remap(img_f32, map_x, map_y, cv2.INTER_LINEAR)
        results.append(undistorted)
    
    return results


def visualize_distortion(
    model: LensDistortionModel,
    width: int = 800,
    height: int = 600,
    grid_spacing: int = 50,
) -> NDArray[np.uint8]:
    """Visualize distortion model with a grid pattern.
    
    Args:
        model: Lens distortion model
        width: Output width
        height: Output height
        grid_spacing: Grid line spacing
        
    Returns:
        Visualization image (H, W, 3) uint8
    """
    # Create grid image
    grid = np.ones((height, width, 3), dtype=np.uint8) * 255
    
    # Draw grid lines
    for x in range(0, width, grid_spacing):
        cv2.line(grid, (x, 0), (x, height), (200, 200, 200), 1)
    for y in range(0, height, grid_spacing):
        cv2.line(grid, (0, y), (width, y), (200, 200, 200), 1)
    
    # Draw center cross
    cv2.line(grid, (width//2, 0), (width//2, height), (0, 0, 255), 2)
    cv2.line(grid, (0, height//2), (width, height//2), (0, 0, 255), 2)
    
    # Apply distortion (inverse of undistortion to show effect)
    grid_float = grid.astype(np.float32) / 255.0
    
    # Create distorted version using inverse transform
    scaled_model = LensDistortionModel(
        k1=-model.k1,  # Invert to show distortion
        k2=-model.k2,
        k3=-model.k3,
        p1=-model.p1,
        p2=-model.p2,
        fx=model.fx * width / 4160,
        fy=model.fy * height / 3120,
        cx=width / 2,
        cy=height / 2,
    )
    
    distorted = undistort_image_opencv(grid_float, scaled_model)
    
    return (distorted * 255).astype(np.uint8)
