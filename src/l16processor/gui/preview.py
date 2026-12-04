"""Preview generation pipeline for the GUI.

This module provides downsampled preview generation with async
processing support for responsive UI updates.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtCore import QObject, Signal

from l16processor.core.logging import get_logger

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from l16processor.gui.controls import ProcessingSettings
    from l16processor.lri import LRIFile

logger = get_logger(__name__)


@dataclass
class PreviewRequest:
    """Request for preview generation."""

    lri: LRIFile
    settings: ProcessingSettings
    preview_size: int = 1024
    request_id: int = 0


@dataclass
class PreviewResult:
    """Result of preview generation."""

    request_id: int
    image: NDArray[np.uint8] | None
    depth_map: NDArray[np.float32] | None
    error: str | None = None


class PreviewGenerator:
    """Generates preview images from LRI files.

    Runs in a background thread to keep the UI responsive.
    """

    def __init__(self, preview_size: int = 1024) -> None:
        """Initialize the preview generator.

        Args:
            preview_size: Maximum dimension for preview images
        """
        self._preview_size = preview_size
        self._cancel_flag = threading.Event()

    def generate(
        self,
        lri: LRIFile,
        settings: ProcessingSettings,
        progress_callback: Callable[[str, float], None] | None = None,
    ) -> PreviewResult:
        """Generate a preview image.

        Args:
            lri: LRI file to process
            settings: Processing settings
            progress_callback: Optional callback(stage, progress)

        Returns:
            PreviewResult with image and depth map
        """
        self._cancel_flag.clear()
        request_id = id(lri)

        try:
            if progress_callback:
                progress_callback("Loading sensors", 0.0)

            # Extract reference sensor
            from l16processor.lri import LRISensorExtractor, SensorExtractionConfig

            extractor_config = SensorExtractionConfig(
                apply_color_correction=True,
                apply_gamma=True,
            )
            extractor = LRISensorExtractor(lri, extractor_config)

            # Get reference image (first 150mm sensor typically)
            ref_image = self._get_reference_image(extractor)

            if self._cancel_flag.is_set():
                return PreviewResult(request_id, None, None, "Cancelled")

            if progress_callback:
                progress_callback("Generating depth", 0.3)

            # Generate depth map
            depth_map = self._generate_depth(ref_image, settings)

            if self._cancel_flag.is_set():
                return PreviewResult(request_id, None, None, "Cancelled")

            if progress_callback:
                progress_callback("Applying bokeh", 0.6)

            # Apply bokeh if aperture is set
            if settings.aperture < 16.0:
                output = self._apply_bokeh(
                    ref_image, depth_map, settings
                )
            else:
                output = ref_image

            if self._cancel_flag.is_set():
                return PreviewResult(request_id, None, None, "Cancelled")

            if progress_callback:
                progress_callback("Tone mapping", 0.8)

            # Apply tone mapping if HDR is enabled
            if settings.enable_hdr:
                output = self._apply_tonemap(output, settings)

            if progress_callback:
                progress_callback("Complete", 1.0)

            # Convert to display format
            display_image = self._to_display(output)
            display_depth = self._to_display_depth(depth_map)

            return PreviewResult(request_id, display_image, display_depth)

        except Exception as e:
            logger.error(f"Preview generation failed: {e}")
            return PreviewResult(request_id, None, None, str(e))

    def cancel(self) -> None:
        """Cancel the current preview generation."""
        self._cancel_flag.set()

    def _get_reference_image(
        self, extractor
    ) -> NDArray[np.float32]:
        """Get reference image for preview.

        Args:
            extractor: LRI sensor extractor

        Returns:
            Reference image as float32 array
        """
        # Use first available sensor
        sensors = extractor.extract_all()
        if not sensors:
            raise ValueError("No sensors extracted from LRI file")

        # Prefer longer focal length sensors (150mm)
        for sensor in sensors:
            if sensor.location.focal_length_mm > 100:
                image = sensor.rgb_image
                break
        else:
            image = sensors[0].rgb_image

        # Downsample for preview
        h, w = image.shape[:2]
        scale = min(1.0, self._preview_size / max(h, w))

        if scale < 1.0:
            new_h = int(h * scale)
            new_w = int(w * scale)
            # Simple bilinear resize
            image = self._resize(image, new_h, new_w)

        return image

    def _resize(
        self, image: NDArray[np.float32], new_h: int, new_w: int
    ) -> NDArray[np.float32]:
        """Resize image using bilinear interpolation.

        Args:
            image: Input image
            new_h: New height
            new_w: New width

        Returns:
            Resized image
        """
        try:
            from PIL import Image

            h, w = image.shape[:2]
            if image.ndim == 3:
                # Convert to PIL
                img_uint8 = (np.clip(image, 0, 1) * 255).astype(np.uint8)
                pil_img = Image.fromarray(img_uint8)
                resized = pil_img.resize((new_w, new_h), Image.Resampling.BILINEAR)
                return np.array(resized).astype(np.float32) / 255.0
            else:
                img_uint8 = (np.clip(image, 0, 1) * 255).astype(np.uint8)
                pil_img = Image.fromarray(img_uint8, mode='L')
                resized = pil_img.resize((new_w, new_h), Image.Resampling.BILINEAR)
                return np.array(resized).astype(np.float32) / 255.0
        except ImportError:
            # Fallback to simple nearest neighbor
            h, w = image.shape[:2]
            y_indices = np.linspace(0, h - 1, new_h).astype(int)
            x_indices = np.linspace(0, w - 1, new_w).astype(int)
            return image[np.ix_(y_indices, x_indices)]

    def _generate_depth(
        self,
        image: NDArray[np.float32],
        settings: ProcessingSettings,
    ) -> NDArray[np.float32]:
        """Generate depth map for image.

        Args:
            image: Input image
            settings: Processing settings

        Returns:
            Depth map (H, W) with values in meters
        """
        try:
            from l16processor.depth import DepthEstimator, DepthEstimatorConfig

            # Configure depth estimation
            quality_map = {
                "fast": "depth-anything-v2-small",
                "balanced": "depth-anything-v2-base",
                "quality": "depth-anything-v2-large",
            }
            model_name = quality_map.get(settings.depth_quality, "depth-anything-v2-base")

            config = DepthEstimatorConfig(
                model_name=model_name,
                use_stereo=False,  # For preview, just use monocular
            )
            estimator = DepthEstimator(config)

            depth = estimator.estimate(image)
            return depth

        except Exception as e:
            logger.warning(f"Depth estimation failed: {e}, using placeholder")
            # Return placeholder depth (gradient)
            h, w = image.shape[:2]
            return np.linspace(1, 10, h).reshape(-1, 1).repeat(w, axis=1).astype(np.float32)

    def _apply_bokeh(
        self,
        image: NDArray[np.float32],
        depth: NDArray[np.float32],
        settings: ProcessingSettings,
    ) -> NDArray[np.float32]:
        """Apply bokeh blur effect.

        Args:
            image: Input image
            depth: Depth map
            settings: Processing settings

        Returns:
            Image with bokeh applied
        """
        try:
            from l16processor.bokeh import BokehCompositor, BokehConfig

            config = BokehConfig(
                aperture=settings.aperture,
                focus_distance=settings.focus_distance,
                aperture_shape=settings.aperture_shape.value,
                bokeh_intensity=settings.bokeh_intensity,
            )
            compositor = BokehCompositor(config)

            return compositor.apply(image, depth)

        except Exception as e:
            logger.warning(f"Bokeh rendering failed: {e}")
            return image

    def _apply_tonemap(
        self,
        image: NDArray[np.float32],
        settings: ProcessingSettings,
    ) -> NDArray[np.float32]:
        """Apply tone mapping.

        Args:
            image: Input HDR image
            settings: Processing settings

        Returns:
            Tone mapped image
        """
        try:
            from l16processor.hdr import ToneMapConfig, ToneMapper

            config = ToneMapConfig(
                operator=settings.tonemap_operator.value,
                exposure=settings.exposure_compensation,
            )
            tonemapper = ToneMapper(config)

            return tonemapper.apply(image)

        except Exception as e:
            logger.warning(f"Tone mapping failed: {e}")
            # Simple exposure compensation
            exposure_factor = 2 ** settings.exposure_compensation
            return np.clip(image * exposure_factor, 0, 1)

    def _to_display(self, image: NDArray[np.float32]) -> NDArray[np.uint8]:
        """Convert float image to display format.

        Args:
            image: Float image (H, W, 3) in range [0, 1]

        Returns:
            Uint8 image for display
        """
        return (np.clip(image, 0, 1) * 255).astype(np.uint8)

    def _to_display_depth(
        self, depth: NDArray[np.float32]
    ) -> NDArray[np.float32]:
        """Normalize depth map for display.

        Args:
            depth: Depth map in meters

        Returns:
            Normalized depth map [0, 1]
        """
        d_min, d_max = depth.min(), depth.max()
        if d_max > d_min:
            return (depth - d_min) / (d_max - d_min)
        return np.zeros_like(depth)


class AsyncPreviewManager(QObject):
    """Manages async preview generation for the GUI.

    Handles request queuing, cancellation of stale requests,
    and Qt signal emission for results.

    Signals:
        preview_ready: Emitted when preview is ready (PreviewResult)
        progress_updated: Emitted on progress (stage, progress)
    """

    preview_ready = Signal(object)  # PreviewResult
    progress_updated = Signal(str, float)

    def __init__(
        self,
        preview_size: int = 1024,
        parent: QObject | None = None,
    ) -> None:
        """Initialize the async preview manager.

        Args:
            preview_size: Maximum preview dimension
            parent: Parent QObject
        """
        super().__init__(parent)

        self._generator = PreviewGenerator(preview_size)
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._pending_request: int | None = None
        self._lock = threading.Lock()

    def request_preview(
        self,
        lri: LRIFile,
        settings: ProcessingSettings,
    ) -> None:
        """Request a preview generation.

        Cancels any pending request and starts a new one.

        Args:
            lri: LRI file to process
            settings: Processing settings
        """
        with self._lock:
            # Cancel pending
            if self._pending_request is not None:
                self._generator.cancel()

            request_id = id(lri) ^ id(settings)
            self._pending_request = request_id

        # Submit to executor
        future = self._executor.submit(
            self._generate_preview,
            lri,
            settings,
            request_id,
        )

    def _generate_preview(
        self,
        lri: LRIFile,
        settings: ProcessingSettings,
        request_id: int,
    ) -> None:
        """Generate preview in background thread.

        Args:
            lri: LRI file
            settings: Processing settings
            request_id: Request identifier
        """
        def progress_callback(stage: str, progress: float) -> None:
            # Emit progress signal (thread-safe via Qt)
            self.progress_updated.emit(stage, progress)

        result = self._generator.generate(lri, settings, progress_callback)

        with self._lock:
            # Only emit if this is still the current request
            if self._pending_request == request_id:
                self._pending_request = None
                self.preview_ready.emit(result)

    def cancel(self) -> None:
        """Cancel any pending preview request."""
        with self._lock:
            self._generator.cancel()
            self._pending_request = None

    def shutdown(self) -> None:
        """Shut down the executor."""
        self.cancel()
        self._executor.shutdown(wait=False)
