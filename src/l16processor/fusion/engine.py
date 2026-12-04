"""Main fusion engine coordinator.

This module provides the high-level multi-view fusion pipeline that
combines alignment, blending, and inpainting.

Usage:
    from l16processor.fusion.engine import FusionEngine

    engine = FusionEngine()
    result = engine.fuse_from_lri("image.lri")
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from l16processor.core.logging import get_logger
from l16processor.core.types import FocalGroup, ProcessingResult

logger = get_logger(__name__)


@dataclass
class FusionEngineConfig:
    """Configuration for fusion engine.

    Attributes:
        use_optical_flow: Enable optical flow alignment
        use_depth_warping: Enable depth-based warping
        use_inpainting: Enable neural inpainting
        blend_mode: Blending mode to use
        reference_sensor: Reference sensor ID (None for auto)
        focal_group: Focal group to use (None for largest available)
        max_sensors: Maximum number of sensors to fuse
        device: Inference device
    """

    use_optical_flow: bool = True
    use_depth_warping: bool = False
    use_inpainting: bool = True
    blend_mode: Literal["average", "weighted", "median", "exposure", "laplacian"] = "weighted"
    reference_sensor: int | None = None
    focal_group: FocalGroup | None = None
    max_sensors: int = 8
    device: str = "cuda"


class FusionEngine:
    """Multi-view image fusion engine.

    Coordinates the full fusion pipeline:
    1. Sensor image extraction
    2. Alignment (optical flow or depth-based)
    3. Occlusion detection
    4. Blending
    5. Inpainting

    Usage:
        engine = FusionEngine()
        result = engine.fuse([img1, img2, img3])
    """

    def __init__(self, config: FusionEngineConfig | None = None) -> None:
        """Initialize fusion engine.

        Args:
            config: Engine configuration
        """
        self.config = config or FusionEngineConfig()
        self._aligner = None
        self._blender = None
        self._inpainter = None

    def _get_aligner(self):
        """Get or create flow aligner."""
        if self._aligner is None:
            from l16processor.fusion.alignment import FlowAligner, FlowConfig

            flow_config = FlowConfig(device=self.config.device)
            self._aligner = FlowAligner(config=flow_config)

        return self._aligner

    def _get_blender(self):
        """Get or create image blender."""
        if self._blender is None:
            from l16processor.fusion.blending import BlendConfig, BlendMode, ImageBlender

            mode_map = {
                "average": BlendMode.AVERAGE,
                "weighted": BlendMode.WEIGHTED,
                "median": BlendMode.MEDIAN,
                "exposure": BlendMode.EXPOSURE_WEIGHTED,
                "laplacian": BlendMode.LAPLACIAN,
            }

            blend_config = BlendConfig(
                mode=mode_map.get(self.config.blend_mode, BlendMode.WEIGHTED),
                exposure_compensation=True,
                color_consistency=True,
            )
            self._blender = ImageBlender(config=blend_config)

        return self._blender

    def _get_inpainter(self):
        """Get or create neural inpainter."""
        if self._inpainter is None:
            from l16processor.fusion.inpainting import InpaintConfig, NeuralInpainter

            inpaint_config = InpaintConfig(device=self.config.device)
            self._inpainter = NeuralInpainter(config=inpaint_config)

        return self._inpainter

    def fuse(
        self,
        images: list[NDArray[np.float32]],
        sensor_ids: list[int] | None = None,
        weights: list[NDArray[np.float32]] | None = None,
        reference_idx: int = 0,
    ) -> NDArray[np.float32]:
        """Fuse multiple images.

        Args:
            images: List of RGB images (H, W, 3)
            sensor_ids: Optional sensor IDs
            weights: Optional per-pixel weights
            reference_idx: Index of reference image

        Returns:
            Fused image
        """
        if not images:
            raise ValueError("No images to fuse")

        if len(images) == 1:
            return images[0].copy()

        logger.info("Fusing images", count=len(images), reference=reference_idx)

        # Step 1: Align images to reference
        if self.config.use_optical_flow:
            aligner = self._get_aligner()
            aligned = aligner.align_images(images, reference_idx)
            logger.debug("Aligned images using optical flow")
        else:
            aligned = images

        # Step 2: Compute occlusion masks
        occlusion_masks = []
        if self.config.use_optical_flow:
            aligner = self._get_aligner()
            reference = images[reference_idx]

            for i, image in enumerate(images):
                if i == reference_idx:
                    occlusion_masks.append(None)
                else:
                    try:
                        mask = aligner.compute_occlusions(image, reference)
                        occlusion_masks.append(mask)
                    except Exception as e:
                        logger.warning("Failed to compute occlusion mask", error=str(e))
                        occlusion_masks.append(None)
        else:
            occlusion_masks = [None] * len(images)

        # Step 3: Blend aligned images
        blender = self._get_blender()
        fused = blender.blend(
            aligned,
            weights=weights,
            reference_idx=reference_idx,
            occlusion_masks=occlusion_masks,
        )
        logger.debug("Blended images")

        # Step 4: Inpaint disoccluded regions
        if self.config.use_inpainting:
            # Combine occlusion masks
            combined_mask = np.zeros(fused.shape[:2], dtype=bool)
            for mask in occlusion_masks:
                if mask is not None:
                    combined_mask |= mask

            if np.sum(combined_mask) > 0:
                inpainter = self._get_inpainter()
                try:
                    fused = inpainter.inpaint(fused, combined_mask)
                    logger.debug("Inpainted disoccluded regions")
                except Exception as e:
                    logger.warning("Inpainting failed", error=str(e))

        return fused

    def fuse_from_lri(
        self,
        lri_path: Path | str,
    ) -> ProcessingResult:
        """Fuse images from an LRI file.

        Args:
            lri_path: Path to LRI file

        Returns:
            ProcessingResult with fused image
        """
        import time

        from l16processor.lri.extractor import L16_SENSOR_SPECS, LRISensorExtractor

        start_time = time.time()
        lri_path = Path(lri_path)

        with LRISensorExtractor(lri_path) as extractor:
            # Get available sensors
            locations = extractor.get_sensor_locations()

            # Filter by focal group if specified
            if self.config.focal_group is not None:
                locations = [
                    loc for loc in locations
                    if loc.sensor_id in L16_SENSOR_SPECS
                    and L16_SENSOR_SPECS[loc.sensor_id].focal_group == self.config.focal_group
                ]

            if not locations:
                raise ValueError("No suitable sensors found in LRI file")

            # Limit number of sensors
            locations = locations[: self.config.max_sensors]

            logger.info(
                "Fusing from LRI",
                path=str(lri_path),
                sensors=len(locations),
            )

            # Extract images
            images = []
            sensor_ids = []

            for loc in locations:
                sensor = extractor.extract_sensor_rgb(loc.sensor_id)
                if sensor.rgb_data is not None:
                    images.append(sensor.rgb_data)
                    sensor_ids.append(loc.sensor_id)

            if not images:
                raise ValueError("Could not extract any sensor images")

            # Select reference
            if self.config.reference_sensor is not None:
                if self.config.reference_sensor in sensor_ids:
                    reference_idx = sensor_ids.index(self.config.reference_sensor)
                else:
                    reference_idx = 0
            else:
                reference_idx = 0

            # Run fusion
            fused = self.fuse(images, sensor_ids, reference_idx=reference_idx)

            processing_time = time.time() - start_time

            return ProcessingResult(
                output_image=fused,
                source_path=lri_path,
                sensors_used=sensor_ids,
                processing_time_s=processing_time,
                metadata={
                    "fusion_mode": self.config.blend_mode,
                    "reference_sensor": sensor_ids[reference_idx],
                },
            )

    def unload_models(self) -> None:
        """Unload all models to free memory."""
        if self._aligner is not None:
            self._aligner.unload_model()
            self._aligner = None

        if self._inpainter is not None:
            self._inpainter.unload_model()
            self._inpainter = None

        self._blender = None
        logger.debug("Unloaded fusion models")
