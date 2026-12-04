"""Stereo depth estimation using neural networks.

This module provides stereo depth estimation from image pairs using
neural network-based stereo matching models like CREStereo.

Usage:
    from l16processor.depth.stereo import StereoDepthEstimator

    estimator = StereoDepthEstimator()
    depth = estimator.estimate(left_image, right_image, baseline, focal_length)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray

from l16processor.core.logging import get_logger
from l16processor.core.types import CameraParams, DepthMap, FocalGroup
from l16processor.models.loader import LoadedModel, ModelLoader
from l16processor.models.zoo import ModelInfo, ModelType, get_model_info

logger = get_logger(__name__)


# L16 sensor baselines (approximate, in mm)
# These are rough estimates based on camera geometry
L16_BASELINES = {
    # Wide sensors (2.8mm) - roughly 40-60mm apart
    (0, 1): 45.0,
    (0, 2): 50.0,
    (1, 2): 45.0,
    # Tele sensors (7.0mm) - roughly 30-50mm apart
    (5, 6): 40.0,
    (5, 7): 45.0,
    (6, 7): 40.0,
    # Ultra-tele sensors (15.0mm) - roughly 20-40mm apart
    (10, 11): 35.0,
    (10, 12): 40.0,
    (11, 12): 35.0,
}


@dataclass
class StereoPair:
    """A stereo image pair for depth estimation.

    Attributes:
        left_image: Left image, shape (H, W, 3), float32 [0, 1]
        right_image: Right image, shape (H, W, 3), float32 [0, 1]
        baseline_mm: Distance between cameras in mm
        focal_length_px: Focal length in pixels
        left_sensor_id: Left sensor ID (0-15)
        right_sensor_id: Right sensor ID (0-15)
    """

    left_image: NDArray[np.float32]
    right_image: NDArray[np.float32]
    baseline_mm: float
    focal_length_px: float
    left_sensor_id: int | None = None
    right_sensor_id: int | None = None


@dataclass
class StereoDepthConfig:
    """Configuration for stereo depth estimation.

    Attributes:
        model_name: Stereo matching model to use
        input_size: Resize input to this size (H, W)
        max_disparity: Maximum disparity to search
        device: Inference device
        half_precision: Use FP16 inference
    """

    model_name: str = "crestereo"
    input_size: tuple[int, int] | None = None
    max_disparity: int = 256
    device: str = "cuda"
    half_precision: bool = False


def disparity_to_depth(
    disparity: NDArray[np.float32],
    baseline_mm: float,
    focal_length_px: float,
    min_disparity: float = 1.0,
) -> NDArray[np.float32]:
    """Convert disparity map to depth map.

    Depth = (baseline * focal_length) / disparity

    Args:
        disparity: Disparity map in pixels
        baseline_mm: Stereo baseline in mm
        focal_length_px: Focal length in pixels
        min_disparity: Minimum disparity to avoid division by zero

    Returns:
        Depth map in mm
    """
    # Avoid division by zero
    disparity_safe = np.maximum(disparity, min_disparity)

    # Convert to depth
    depth = (baseline_mm * focal_length_px) / disparity_safe

    # Mask out invalid disparities
    depth[disparity < min_disparity] = np.inf

    return depth.astype(np.float32)


def select_stereo_pairs(
    available_sensors: list[int],
    focal_group: FocalGroup | None = None,
    min_baseline_mm: float = 20.0,
    max_baseline_mm: float = 100.0,
) -> list[tuple[int, int]]:
    """Select optimal stereo pairs from available sensors.

    Args:
        available_sensors: List of available sensor IDs
        focal_group: Restrict to sensors of this focal group
        min_baseline_mm: Minimum acceptable baseline
        max_baseline_mm: Maximum acceptable baseline

    Returns:
        List of (left_sensor_id, right_sensor_id) tuples
    """
    pairs = []

    # Filter by focal group if specified
    if focal_group is not None:
        from l16processor.lri.extractor import L16_SENSOR_SPECS

        available_sensors = [
            s for s in available_sensors
            if s in L16_SENSOR_SPECS and L16_SENSOR_SPECS[s].focal_group == focal_group
        ]

    # Find pairs with known baselines
    for (left, right), baseline in L16_BASELINES.items():
        if left in available_sensors and right in available_sensors:
            if min_baseline_mm <= baseline <= max_baseline_mm:
                pairs.append((left, right))

    # If no known pairs, create pairs from same focal group
    if not pairs:
        # Group sensors by focal length
        from l16processor.lri.extractor import L16_SENSOR_SPECS

        groups: dict[float, list[int]] = {}
        for sensor_id in available_sensors:
            if sensor_id in L16_SENSOR_SPECS:
                fl = L16_SENSOR_SPECS[sensor_id].focal_length_mm
                if fl not in groups:
                    groups[fl] = []
                groups[fl].append(sensor_id)

        # Create pairs within each group
        for fl, sensors in groups.items():
            for i, left in enumerate(sensors):
                for right in sensors[i + 1 :]:
                    pairs.append((left, right))

    return pairs


class StereoDepthEstimator:
    """Stereo depth estimation using neural networks.

    This class provides stereo matching using models like CREStereo
    and converts disparity to metric depth.
    """

    def __init__(
        self,
        config: StereoDepthConfig | None = None,
    ) -> None:
        """Initialize stereo depth estimator.

        Args:
            config: Estimation configuration
        """
        self.config = config or StereoDepthConfig()
        self._model: LoadedModel | None = None
        self._model_info: ModelInfo | None = None
        self._device = torch.device(self.config.device)

    def load_model(self) -> None:
        """Load the stereo matching model."""
        if self._model is not None:
            return

        # Get model info
        self._model_info = get_model_info(self.config.model_name)
        if self._model_info is None:
            raise ValueError(f"Unknown model: {self.config.model_name}")

        if self._model_info.model_type != ModelType.STEREO:
            raise ValueError(
                f"Model {self.config.model_name} is not a stereo model "
                f"(type: {self._model_info.model_type})"
            )

        logger.info("Loading stereo model", model=self.config.model_name)

        loader = ModelLoader(
            device=self._device,
            half_precision=self.config.half_precision,
        )

        self._model = loader.load_from_info(self._model_info)
        logger.info("Stereo model loaded")

    def unload_model(self) -> None:
        """Unload the model to free memory."""
        if self._model is not None:
            del self._model
            self._model = None
            torch.cuda.empty_cache()

    @property
    def model(self) -> LoadedModel:
        """Get the loaded model."""
        if self._model is None:
            self.load_model()
        return self._model  # type: ignore

    def preprocess_stereo(
        self,
        left: NDArray[np.float32],
        right: NDArray[np.float32],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Preprocess stereo pair for model input.

        Args:
            left: Left image (H, W, 3)
            right: Right image (H, W, 3)

        Returns:
            Tuple of (left_tensor, right_tensor) each (1, 3, H, W)
        """
        # Convert to tensors
        left_t = torch.from_numpy(left).permute(2, 0, 1).unsqueeze(0).float()
        right_t = torch.from_numpy(right).permute(2, 0, 1).unsqueeze(0).float()

        # Resize if needed
        if self.config.input_size is not None:
            left_t = F.interpolate(
                left_t,
                size=self.config.input_size,
                mode="bilinear",
                align_corners=False,
            )
            right_t = F.interpolate(
                right_t,
                size=self.config.input_size,
                mode="bilinear",
                align_corners=False,
            )

        # Move to device
        left_t = left_t.to(self._device)
        right_t = right_t.to(self._device)

        if self.config.half_precision:
            left_t = left_t.half()
            right_t = right_t.half()

        return left_t, right_t

    def estimate_disparity(
        self,
        left: NDArray[np.float32],
        right: NDArray[np.float32],
        output_size: tuple[int, int] | None = None,
    ) -> NDArray[np.float32]:
        """Estimate disparity between stereo pair.

        Args:
            left: Left image (H, W, 3)
            right: Right image (H, W, 3)
            output_size: Resize output to this size

        Returns:
            Disparity map in pixels
        """
        orig_h, orig_w = left.shape[:2]

        # Preprocess
        left_t, right_t = self.preprocess_stereo(left, right)

        # Run inference
        with torch.no_grad():
            output = self.model.module(left_t, right_t)

        # Handle different output formats
        if isinstance(output, dict):
            disparity = output.get("disparity", output.get("disp"))
        elif isinstance(output, (list, tuple)):
            disparity = output[-1]  # Usually the final refined disparity
        else:
            disparity = output

        # Convert to numpy
        if disparity.ndim == 4:
            disparity = disparity.squeeze(0).squeeze(0)
        elif disparity.ndim == 3:
            disparity = disparity.squeeze(0)

        # Resize to output size
        target_size = output_size or (orig_h, orig_w)
        if disparity.shape != target_size:
            disparity = disparity.unsqueeze(0).unsqueeze(0)
            disparity = F.interpolate(
                disparity,
                size=target_size,
                mode="bilinear",
                align_corners=False,
            )
            disparity = disparity.squeeze(0).squeeze(0)

            # Scale disparity by resize ratio
            scale_w = target_size[1] / self.config.input_size[1] if self.config.input_size else 1.0
            disparity = disparity * scale_w

        return disparity.cpu().numpy().astype(np.float32)

    def estimate(
        self,
        pair: StereoPair,
    ) -> DepthMap:
        """Estimate depth from stereo pair.

        Args:
            pair: Stereo image pair with calibration info

        Returns:
            DepthMap with metric depth in mm
        """
        # Estimate disparity
        disparity = self.estimate_disparity(
            pair.left_image,
            pair.right_image,
        )

        # Convert to depth
        depth = disparity_to_depth(
            disparity,
            pair.baseline_mm,
            pair.focal_length_px,
        )

        # Create confidence from disparity validity
        confidence = np.ones_like(depth)
        confidence[disparity < 1.0] = 0.0
        confidence[np.isinf(depth)] = 0.0

        return DepthMap(
            data=depth,
            unit="mm",
            min_depth=0.0,
            max_depth=np.nanmax(depth[np.isfinite(depth)]) if np.any(np.isfinite(depth)) else float("inf"),
            confidence=confidence,
            source_sensor_id=pair.left_sensor_id,
        )

    def estimate_from_sensors(
        self,
        left_image: NDArray[np.float32],
        right_image: NDArray[np.float32],
        left_params: CameraParams,
        right_params: CameraParams,
    ) -> DepthMap:
        """Estimate depth using camera parameters.

        Args:
            left_image: Left image
            right_image: Right image
            left_params: Left camera parameters
            right_params: Right camera parameters

        Returns:
            DepthMap with metric depth
        """
        # Calculate baseline from translations
        if left_params.translation is not None and right_params.translation is not None:
            baseline = np.linalg.norm(left_params.translation - right_params.translation)
        else:
            # Use default baseline from lookup
            pair_key = (left_params.sensor_id, right_params.sensor_id)
            baseline = L16_BASELINES.get(pair_key, 40.0)

        # Use average focal length
        focal_px = (left_params.focal_length_px[0] + right_params.focal_length_px[0]) / 2

        pair = StereoPair(
            left_image=left_image,
            right_image=right_image,
            baseline_mm=baseline,
            focal_length_px=focal_px,
            left_sensor_id=left_params.sensor_id,
            right_sensor_id=right_params.sensor_id,
        )

        return self.estimate(pair)


def rectify_stereo_pair(
    left: NDArray[np.float32],
    right: NDArray[np.float32],
    left_params: CameraParams,
    right_params: CameraParams,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Rectify stereo pair for horizontal epipolar lines.

    This is a placeholder - full implementation would use OpenCV
    stereo rectification.

    Args:
        left: Left image
        right: Right image
        left_params: Left camera parameters
        right_params: Right camera parameters

    Returns:
        Tuple of (rectified_left, rectified_right)
    """
    # TODO: Implement stereo rectification using cv2.stereoRectify
    # For now, return images unchanged
    logger.warning("Stereo rectification not implemented, returning unrectified images")
    return left, right


# =============================================================================
# Classical Stereo Matching (No Neural Networks)
# =============================================================================


@dataclass
class ClassicalStereoConfig:
    """Configuration for classical stereo matching.
    
    Attributes:
        block_size: Block size for matching (odd number, 5-21)
        min_disparity: Minimum disparity to search
        num_disparities: Number of disparities to search (must be divisible by 16)
        uniqueness_ratio: Margin in % by which best match must win
        speckle_window_size: Window size for speckle filtering
        speckle_range: Maximum disparity variation within each component
        use_wls_filter: Apply weighted least squares filter for smoothing
    """
    block_size: int = 9
    min_disparity: int = 0
    num_disparities: int = 128  # Must be divisible by 16
    uniqueness_ratio: int = 10
    speckle_window_size: int = 100
    speckle_range: int = 2
    use_wls_filter: bool = True


def classical_stereo_match(
    left: NDArray[np.float32],
    right: NDArray[np.float32],
    config: ClassicalStereoConfig | None = None,
) -> NDArray[np.float32]:
    """Compute disparity map using classical block matching.
    
    Uses Semi-Global Block Matching (SGBM) which is a good balance
    between speed and quality. No neural network required.
    
    Args:
        left: Left image (H, W, 3) float32 [0, 1]
        right: Right image (H, W, 3) float32 [0, 1]  
        config: Stereo matching configuration
        
    Returns:
        Disparity map (H, W) float32 in pixels
    """
    try:
        import cv2
    except ImportError:
        logger.warning("OpenCV not available, using fallback phase correlation")
        return _fallback_disparity_from_phase_correlation(left, right)
    
    cfg = config or ClassicalStereoConfig()
    
    # Convert to uint8 grayscale for SGBM
    left_gray = (np.mean(left, axis=2) * 255).astype(np.uint8)
    right_gray = (np.mean(right, axis=2) * 255).astype(np.uint8)
    
    # Create SGBM matcher
    # P1, P2 control disparity smoothness (larger = smoother)
    P1 = 8 * 3 * cfg.block_size ** 2
    P2 = 32 * 3 * cfg.block_size ** 2
    
    stereo_left = cv2.StereoSGBM_create(
        minDisparity=cfg.min_disparity,
        numDisparities=cfg.num_disparities,
        blockSize=cfg.block_size,
        P1=P1,
        P2=P2,
        disp12MaxDiff=1,
        uniquenessRatio=cfg.uniqueness_ratio,
        speckleWindowSize=cfg.speckle_window_size,
        speckleRange=cfg.speckle_range,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    
    # Compute disparity (left to right)
    disparity = stereo_left.compute(left_gray, right_gray)
    
    # SGBM returns fixed-point disparity (divide by 16)
    disparity = disparity.astype(np.float32) / 16.0
    
    # Apply WLS filter for smoother results
    if cfg.use_wls_filter:
        try:
            # Create right matcher for WLS
            stereo_right = cv2.ximgproc.createRightMatcher(stereo_left)
            disparity_right = stereo_right.compute(right_gray, left_gray)
            disparity_right = disparity_right.astype(np.float32) / 16.0
            
            # WLS filter
            wls_filter = cv2.ximgproc.createDisparityWLSFilter(stereo_left)
            wls_filter.setLambda(8000)
            wls_filter.setSigmaColor(1.5)
            
            # Need to convert back to int16 for WLS filter
            disparity_int = (disparity * 16).astype(np.int16)
            disparity_right_int = (disparity_right * 16).astype(np.int16)
            
            disparity_filtered = wls_filter.filter(
                disparity_int, left_gray, disparity_map_right=disparity_right_int
            )
            disparity = disparity_filtered.astype(np.float32) / 16.0
            
        except AttributeError:
            # ximgproc not available
            logger.debug("OpenCV ximgproc not available, skipping WLS filter")
    
    # Mask invalid disparities
    disparity[disparity < 0] = 0
    
    return disparity


def _fallback_disparity_from_phase_correlation(
    left: NDArray[np.float32],
    right: NDArray[np.float32],
) -> NDArray[np.float32]:
    """Fallback disparity estimation using phase correlation.
    
    This is a simple approach that estimates a global disparity.
    Not as accurate as SGBM but works without OpenCV.
    
    Args:
        left: Left image
        right: Right image
        
    Returns:
        Estimated disparity map (constant across image)
    """
    from skimage.registration import phase_cross_correlation
    from skimage.transform import resize
    
    # Convert to grayscale
    left_gray = np.mean(left, axis=2)
    right_gray = np.mean(right, axis=2)
    
    # Downsample for speed
    h, w = left_gray.shape
    scale = 4
    left_small = resize(left_gray, (h // scale, w // scale), anti_aliasing=True)
    right_small = resize(right_gray, (h // scale, w // scale), anti_aliasing=True)
    
    # Compute global shift
    shift, _, _ = phase_cross_correlation(left_small, right_small, upsample_factor=10)
    
    # The horizontal shift (dx) is approximately the disparity
    disparity_value = abs(shift[1]) * scale
    
    logger.info(f"Fallback disparity estimation: {disparity_value:.1f}px (global)")
    
    # Return constant disparity map
    return np.full((h, w), disparity_value, dtype=np.float32)


def stereo_depth_from_sensors(
    left_image: NDArray[np.float32],
    right_image: NDArray[np.float32],
    baseline_mm: float,
    focal_length_px: float,
    config: ClassicalStereoConfig | None = None,
) -> DepthMap:
    """Compute depth map from a stereo pair using classical matching.
    
    This is the main entry point for classical stereo depth estimation.
    No neural networks required.
    
    Args:
        left_image: Left image (H, W, 3) float32 [0, 1]
        right_image: Right image (H, W, 3) float32 [0, 1]
        baseline_mm: Distance between cameras in mm
        focal_length_px: Focal length in pixels
        config: Stereo matching configuration
        
    Returns:
        DepthMap with depth values in mm
    """
    logger.info(
        f"Computing stereo depth (classical SGBM)",
        baseline_mm=baseline_mm,
        focal_length_px=focal_length_px,
    )
    
    # Compute disparity
    disparity = classical_stereo_match(left_image, right_image, config)
    
    # Convert to depth
    depth_mm = disparity_to_depth(disparity, baseline_mm, focal_length_px)
    
    # Compute valid depth range
    valid_depths = depth_mm[np.isfinite(depth_mm) & (depth_mm > 0)]
    min_depth = float(np.min(valid_depths)) if len(valid_depths) > 0 else 0.0
    max_depth = float(np.max(valid_depths)) if len(valid_depths) > 0 else 10000.0
    
    return DepthMap(
        data=depth_mm,
        unit="mm",
        min_depth=min_depth,
        max_depth=max_depth,
    )


def compute_stereo_depth_from_focal_group(
    sensors: list,
    focal_group: FocalGroup,
    baseline_mm: float | None = None,
) -> DepthMap | None:
    """Compute stereo depth from sensors in a focal group.
    
    Selects the best stereo pair from the available sensors in the
    specified focal group and computes depth using classical SGBM.
    
    Args:
        sensors: List of ExtractedSensor objects with rgb_image populated
        focal_group: Focal group to use (WIDE, TELEPHOTO, ULTRA_TELEPHOTO)
        baseline_mm: Override baseline (if None, uses estimate based on focal group)
        
    Returns:
        DepthMap if successful, None if insufficient sensors
    """
    # Filter sensors by focal group
    group_sensors = [s for s in sensors if s.focal_group == focal_group and s.rgb_image is not None]
    
    if len(group_sensors) < 2:
        logger.warning(f"Need at least 2 sensors for stereo, got {len(group_sensors)} in {focal_group.name}")
        return None
    
    # Find the pair with the largest shift (more baseline = better depth resolution)
    # We'll use phase correlation to estimate the shift
    from skimage.registration import phase_cross_correlation
    from skimage.transform import resize
    
    best_pair = None
    best_shift = 0
    
    reference = group_sensors[0]
    ref_gray = np.mean(reference.rgb_image, axis=2)
    h, w = ref_gray.shape
    ref_small = resize(ref_gray, (h // 4, w // 4), anti_aliasing=True)
    
    for i, sensor in enumerate(group_sensors[1:], start=1):
        src_gray = np.mean(sensor.rgb_image, axis=2)
        src_small = resize(src_gray, (h // 4, w // 4), anti_aliasing=True)
        
        try:
            shift, _, _ = phase_cross_correlation(ref_small, src_small, upsample_factor=10)
            shift_magnitude = np.sqrt(shift[0]**2 + shift[1]**2) * 4  # Scale back
            
            # Prefer horizontal shift (proper stereo) over vertical
            horizontal_shift = abs(shift[1]) * 4
            
            if horizontal_shift > best_shift:
                best_shift = horizontal_shift
                best_pair = (0, i)
                
        except Exception as e:
            logger.debug(f"Failed to compute shift for sensor {i}: {e}")
    
    if best_pair is None or best_shift < 5:  # Need at least 5px horizontal shift
        logger.warning(f"No suitable stereo pair found (best shift: {best_shift:.1f}px)")
        return None
    
    left_idx, right_idx = best_pair
    left_sensor = group_sensors[left_idx]
    right_sensor = group_sensors[right_idx]
    
    logger.info(
        f"Selected stereo pair: sensors {left_sensor.sensor_id} and {right_sensor.sensor_id}",
        horizontal_shift=f"{best_shift:.1f}px",
    )
    
    # Estimate baseline from shift if not provided
    # For L16: ~45mm baseline gives ~20px shift at typical scene distances
    if baseline_mm is None:
        # Rough estimate: larger shift = larger baseline
        baseline_mm = max(20.0, min(100.0, best_shift * 2.0))
        logger.debug(f"Estimated baseline: {baseline_mm:.1f}mm")
    
    # Focal length in pixels based on focal group
    # L16 sensor: 1.4um pixel size
    PIXEL_SIZE_MM = 0.0014
    focal_length_mm = {
        FocalGroup.WIDE: 2.8,
        FocalGroup.TELEPHOTO: 7.0,
        FocalGroup.ULTRA_TELEPHOTO: 15.0,
    }.get(focal_group, 2.8)
    
    focal_length_px = focal_length_mm / PIXEL_SIZE_MM
    
    # Compute stereo depth
    config = ClassicalStereoConfig(
        block_size=9,
        num_disparities=128,
        use_wls_filter=True,
    )
    
    return stereo_depth_from_sensors(
        left_sensor.rgb_image,
        right_sensor.rgb_image,
        baseline_mm,
        focal_length_px,
        config,
    )

