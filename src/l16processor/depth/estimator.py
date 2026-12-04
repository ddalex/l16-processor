"""Main depth estimation coordinator.

This module provides the high-level depth estimation pipeline that
combines monocular and stereo depth estimation with fusion.

Usage:
    from l16processor.depth.estimator import DepthEstimator

    estimator = DepthEstimator()
    result = estimator.estimate_from_lri("image.lri")
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from l16processor.core.logging import get_logger
from l16processor.core.types import DepthMap, FocalGroup

logger = get_logger(__name__)


@dataclass
class DepthEstimatorConfig:
    """Configuration for depth estimation pipeline.

    Attributes:
        mono_model: Monocular depth model name
        stereo_model: Stereo depth model name
        use_monocular: Enable monocular depth estimation
        use_stereo: Enable stereo depth estimation
        use_fusion: Fuse multiple depth sources
        reference_sensor: Sensor ID to use as reference (None for auto)
        stereo_focal_group: Focal group for stereo pairs
        device: Inference device
        half_precision: Use FP16 inference
    """

    mono_model: str = "depth-anything-v2-base"
    stereo_model: str = "crestereo"
    use_monocular: bool = True
    use_stereo: bool = True
    use_fusion: bool = True
    reference_sensor: int | None = None
    stereo_focal_group: FocalGroup | None = None
    device: str = "cuda"
    half_precision: bool = False


class DepthEstimator:
    """High-level depth estimation pipeline.

    Coordinates monocular and stereo depth estimation with fusion
    to produce the best possible depth map.

    Usage:
        estimator = DepthEstimator()

        # From single image
        depth = estimator.estimate(image)

        # From LRI file
        depth = estimator.estimate_from_lri("image.lri")
    """

    def __init__(self, config: DepthEstimatorConfig | None = None) -> None:
        """Initialize depth estimator.

        Args:
            config: Pipeline configuration
        """
        self.config = config or DepthEstimatorConfig()
        self._mono_estimator = None
        self._stereo_estimator = None
        self._fusion = None

    def _get_mono_estimator(self):
        """Get or create monocular depth estimator."""
        if self._mono_estimator is None:
            from l16processor.depth.monocular import (
                DepthEstimationConfig,
                MonocularDepthEstimator,
            )

            mono_config = DepthEstimationConfig(
                model_name=self.config.mono_model,
                device=self.config.device,
                half_precision=self.config.half_precision,
            )
            self._mono_estimator = MonocularDepthEstimator(config=mono_config)

        return self._mono_estimator

    def _get_stereo_estimator(self):
        """Get or create stereo depth estimator."""
        if self._stereo_estimator is None:
            from l16processor.depth.stereo import StereoDepthConfig, StereoDepthEstimator

            stereo_config = StereoDepthConfig(
                model_name=self.config.stereo_model,
                device=self.config.device,
                half_precision=self.config.half_precision,
            )
            self._stereo_estimator = StereoDepthEstimator(config=stereo_config)

        return self._stereo_estimator

    def _get_fusion(self):
        """Get or create depth fusion."""
        if self._fusion is None:
            from l16processor.depth.fusion import DepthFusion, DepthFusionConfig

            fusion_config = DepthFusionConfig(
                use_confidence_weighting=True,
                use_edge_aware_fusion=True,
            )
            self._fusion = DepthFusion(config=fusion_config)

        return self._fusion

    def estimate(
        self,
        image: NDArray[np.float32],
        sensor_id: int | None = None,
    ) -> DepthMap:
        """Estimate depth from a single image.

        Args:
            image: RGB image, shape (H, W, 3), values in [0, 1]
            sensor_id: Optional sensor ID for tracking

        Returns:
            Estimated depth map
        """
        if not self.config.use_monocular:
            raise ValueError("Monocular estimation disabled but no stereo data provided")

        mono = self._get_mono_estimator()
        return mono.estimate(image, source_sensor_id=sensor_id)

    def estimate_stereo(
        self,
        left_image: NDArray[np.float32],
        right_image: NDArray[np.float32],
        baseline_mm: float,
        focal_length_px: float,
        left_sensor_id: int | None = None,
        right_sensor_id: int | None = None,
    ) -> DepthMap:
        """Estimate depth from stereo pair.

        Args:
            left_image: Left RGB image
            right_image: Right RGB image
            baseline_mm: Stereo baseline in mm
            focal_length_px: Focal length in pixels
            left_sensor_id: Left sensor ID
            right_sensor_id: Right sensor ID

        Returns:
            Estimated depth map
        """
        if not self.config.use_stereo:
            raise ValueError("Stereo estimation disabled")

        from l16processor.depth.stereo import StereoPair

        stereo = self._get_stereo_estimator()

        pair = StereoPair(
            left_image=left_image,
            right_image=right_image,
            baseline_mm=baseline_mm,
            focal_length_px=focal_length_px,
            left_sensor_id=left_sensor_id,
            right_sensor_id=right_sensor_id,
        )

        return stereo.estimate(pair)

    def estimate_fused(
        self,
        images: list[NDArray[np.float32]],
        sensor_ids: list[int] | None = None,
        stereo_pairs: list[tuple[int, int]] | None = None,
        baseline_mm: float = 40.0,
        focal_length_px: float = 3000.0,
    ) -> DepthMap:
        """Estimate depth using multiple images and fusion.

        Args:
            images: List of RGB images
            sensor_ids: Optional sensor IDs for each image
            stereo_pairs: Optional list of (left_idx, right_idx) for stereo
            baseline_mm: Default stereo baseline
            focal_length_px: Default focal length in pixels

        Returns:
            Fused depth map
        """
        depth_maps = []

        # Monocular depth for reference image
        if self.config.use_monocular and images:
            mono = self._get_mono_estimator()
            ref_sensor = sensor_ids[0] if sensor_ids else None
            mono_depth = mono.estimate(images[0], source_sensor_id=ref_sensor)
            depth_maps.append(mono_depth)
            logger.debug("Added monocular depth estimate")

        # Stereo depth for pairs
        if self.config.use_stereo and stereo_pairs:
            stereo = self._get_stereo_estimator()

            for left_idx, right_idx in stereo_pairs:
                if left_idx >= len(images) or right_idx >= len(images):
                    continue

                from l16processor.depth.stereo import StereoPair

                pair = StereoPair(
                    left_image=images[left_idx],
                    right_image=images[right_idx],
                    baseline_mm=baseline_mm,
                    focal_length_px=focal_length_px,
                    left_sensor_id=sensor_ids[left_idx] if sensor_ids else None,
                    right_sensor_id=sensor_ids[right_idx] if sensor_ids else None,
                )

                stereo_depth = stereo.estimate(pair)
                depth_maps.append(stereo_depth)
                logger.debug(
                    "Added stereo depth estimate",
                    left=left_idx,
                    right=right_idx,
                )

        # Fuse if multiple sources
        if len(depth_maps) > 1 and self.config.use_fusion:
            fusion = self._get_fusion()
            result = fusion.fuse(depth_maps, reference_rgb=images[0] if images else None)
            logger.info("Fused depth maps", count=len(depth_maps))
        elif depth_maps:
            result = depth_maps[0]
        else:
            raise ValueError("No depth maps could be estimated")

        return result

    def estimate_from_lri(
        self,
        lri_path: Path | str,
        reference_sensor: int | None = None,
    ) -> DepthMap:
        """Estimate depth from LRI file.

        Args:
            lri_path: Path to LRI file
            reference_sensor: Sensor to use as reference (None for auto)

        Returns:
            Estimated depth map
        """
        from l16processor.lri.extractor import LRISensorExtractor

        lri_path = Path(lri_path)

        with LRISensorExtractor(lri_path) as extractor:
            # Get available sensors
            locations = extractor.get_sensor_locations()
            sensor_ids = [loc.sensor_id for loc in locations]

            if not sensor_ids:
                raise ValueError(f"No sensors found in LRI file: {lri_path}")

            # Select reference sensor
            if reference_sensor is not None:
                if reference_sensor not in sensor_ids:
                    raise ValueError(
                        f"Reference sensor {reference_sensor} not in LRI. "
                        f"Available: {sensor_ids}"
                    )
                ref_id = reference_sensor
            else:
                ref_id = self.config.reference_sensor or sensor_ids[0]

            logger.info(
                "Estimating depth from LRI",
                path=str(lri_path),
                reference_sensor=ref_id,
                total_sensors=len(sensor_ids),
            )

            # Extract reference image
            ref_sensor = extractor.extract_sensor_rgb(ref_id)
            if ref_sensor.rgb_data is None:
                raise ValueError(f"Could not extract RGB data for sensor {ref_id}")

            images = [ref_sensor.rgb_data]
            image_sensor_ids = [ref_id]

            # Extract additional images for stereo
            stereo_pairs = []
            if self.config.use_stereo:
                from l16processor.depth.stereo import select_stereo_pairs

                pairs = select_stereo_pairs(
                    sensor_ids,
                    focal_group=self.config.stereo_focal_group,
                )

                for left_id, right_id in pairs[:3]:  # Limit to 3 pairs
                    if left_id != ref_id and left_id not in image_sensor_ids:
                        sensor = extractor.extract_sensor_rgb(left_id)
                        if sensor.rgb_data is not None:
                            images.append(sensor.rgb_data)
                            image_sensor_ids.append(left_id)

                    if right_id != ref_id and right_id not in image_sensor_ids:
                        sensor = extractor.extract_sensor_rgb(right_id)
                        if sensor.rgb_data is not None:
                            images.append(sensor.rgb_data)
                            image_sensor_ids.append(right_id)

                # Map sensor IDs to image indices
                for left_id, right_id in pairs[:3]:
                    if left_id in image_sensor_ids and right_id in image_sensor_ids:
                        left_idx = image_sensor_ids.index(left_id)
                        right_idx = image_sensor_ids.index(right_id)
                        stereo_pairs.append((left_idx, right_idx))

            # Estimate focal length in pixels (approximate)
            from l16processor.lri.extractor import L16_SENSOR_SPECS

            spec = L16_SENSOR_SPECS.get(ref_id)
            if spec:
                # Focal length in pixels = focal_mm * width_px / sensor_width_mm
                focal_px = spec.focal_length_mm * spec.width / 5.82  # L16 sensor ~5.82mm
            else:
                focal_px = 3000.0

            # Run fusion pipeline
            return self.estimate_fused(
                images=images,
                sensor_ids=image_sensor_ids,
                stereo_pairs=stereo_pairs,
                focal_length_px=focal_px,
            )

    def unload_models(self) -> None:
        """Unload all models to free memory."""
        if self._mono_estimator is not None:
            self._mono_estimator.unload_model()
            self._mono_estimator = None

        if self._stereo_estimator is not None:
            self._stereo_estimator.unload_model()
            self._stereo_estimator = None

        self._fusion = None
        logger.debug("Unloaded depth estimation models")
