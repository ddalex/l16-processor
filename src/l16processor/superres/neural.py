"""Super-resolution using neural networks.

This module provides neural super-resolution for image upscaling
using Real-ESRGAN and similar models.

Usage:
    from l16processor.superres.neural import NeuralUpscaler

    upscaler = NeuralUpscaler()
    hr_image = upscaler.upscale(lr_image, scale=4)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray

from l16processor.core.logging import get_logger
from l16processor.models.loader import LoadedModel, ModelLoader
from l16processor.models.zoo import ModelInfo, ModelType, get_model_info

logger = get_logger(__name__)


@dataclass
class UpscaleConfig:
    """Configuration for neural upscaling.

    Attributes:
        model_name: Model to use for upscaling
        scale: Upscale factor (must match model)
        tile_size: Size of processing tiles
        tile_overlap: Overlap between tiles
        denoise_strength: Denoising strength (0-1)
        device: Inference device
        half_precision: Use FP16 inference
    """

    model_name: str = "realesrgan-x4"
    scale: int = 4
    tile_size: int = 256
    tile_overlap: int = 32
    denoise_strength: float = 0.5
    device: str = "cuda"
    half_precision: bool = False


class NeuralUpscaler:
    """Neural network-based image upscaling.

    Uses Real-ESRGAN or similar models for high-quality upscaling.
    """

    def __init__(self, config: UpscaleConfig | None = None) -> None:
        """Initialize upscaler.

        Args:
            config: Upscale configuration
        """
        self.config = config or UpscaleConfig()
        self._model: LoadedModel | None = None
        self._model_info: ModelInfo | None = None
        self._device = torch.device(self.config.device)

    def load_model(self) -> None:
        """Load the upscaling model."""
        if self._model is not None:
            return

        self._model_info = get_model_info(self.config.model_name)
        if self._model_info is None:
            raise ValueError(f"Unknown model: {self.config.model_name}")

        if self._model_info.model_type != ModelType.SUPERRES:
            raise ValueError(
                f"Model {self.config.model_name} is not a super-resolution model"
            )

        logger.info("Loading upscale model", model=self.config.model_name)

        loader = ModelLoader(
            device=self._device,
            half_precision=self.config.half_precision,
        )

        self._model = loader.load_from_info(self._model_info)
        logger.info("Upscale model loaded")

    def unload_model(self) -> None:
        """Unload model to free memory."""
        if self._model is not None:
            del self._model
            self._model = None
            torch.cuda.empty_cache()

    @property
    def model(self) -> LoadedModel:
        """Get loaded model."""
        if self._model is None:
            self.load_model()
        return self._model  # type: ignore

    def upscale(
        self,
        image: NDArray[np.float32],
        scale: int | None = None,
    ) -> NDArray[np.float32]:
        """Upscale image using neural network.

        Args:
            image: Input image (H, W, 3) in [0, 1]
            scale: Upscale factor (default from config)

        Returns:
            Upscaled image
        """
        scale = scale or self.config.scale
        h, w = image.shape[:2]

        logger.debug(
            "Upscaling image",
            input_size=(h, w),
            scale=scale,
            output_size=(h * scale, w * scale),
        )

        # Check if image fits in single tile
        if h <= self.config.tile_size and w <= self.config.tile_size:
            return self._upscale_tile(image)

        # Process with tiling
        return self._upscale_tiled(image, scale)

    def _upscale_tile(
        self,
        tile: NDArray[np.float32],
    ) -> NDArray[np.float32]:
        """Upscale a single tile.

        Args:
            tile: Input tile (H, W, 3)

        Returns:
            Upscaled tile
        """
        # Prepare tensor
        tile_t = torch.from_numpy(tile).permute(2, 0, 1).unsqueeze(0).float()
        tile_t = tile_t.to(self._device)

        if self.config.half_precision:
            tile_t = tile_t.half()

        # Pad to multiple of 4 for model
        h, w = tile.shape[:2]
        pad_h = (4 - h % 4) % 4
        pad_w = (4 - w % 4) % 4

        if pad_h > 0 or pad_w > 0:
            tile_t = F.pad(tile_t, (0, pad_w, 0, pad_h), mode="reflect")

        # Run model
        with torch.no_grad():
            output = self.model.module(tile_t)

        # Handle output
        if isinstance(output, (list, tuple)):
            output = output[0]

        # Remove padding from output (scaled)
        scale = self.config.scale
        if pad_h > 0:
            output = output[:, :, : h * scale, :]
        if pad_w > 0:
            output = output[:, :, :, : w * scale]

        # Convert to numpy
        result = output.squeeze(0).permute(1, 2, 0).cpu().numpy()

        return np.clip(result, 0, 1).astype(np.float32)

    def _upscale_tiled(
        self,
        image: NDArray[np.float32],
        scale: int,
    ) -> NDArray[np.float32]:
        """Upscale with tiling for large images.

        Args:
            image: Input image
            scale: Upscale factor

        Returns:
            Upscaled image
        """
        h, w = image.shape[:2]
        tile_size = self.config.tile_size
        overlap = self.config.tile_overlap

        # Output image
        out_h, out_w = h * scale, w * scale
        output = np.zeros((out_h, out_w, 3), dtype=np.float64)
        weight_sum = np.zeros((out_h, out_w), dtype=np.float64)

        # Process tiles
        stride = tile_size - overlap

        for y in range(0, h, stride):
            for x in range(0, w, stride):
                # Extract tile with clamping
                y_end = min(y + tile_size, h)
                x_end = min(x + tile_size, w)
                y_start = max(0, y_end - tile_size)
                x_start = max(0, x_end - tile_size)

                tile = image[y_start:y_end, x_start:x_end]

                # Upscale tile
                upscaled = self._upscale_tile(tile)

                # Create blending weight (higher in center)
                tile_h, tile_w = upscaled.shape[:2]
                y_weight = np.hanning(tile_h)
                x_weight = np.hanning(tile_w)
                blend_weight = np.outer(y_weight, x_weight)

                # Output coordinates
                out_y_start = y_start * scale
                out_x_start = x_start * scale
                out_y_end = out_y_start + tile_h
                out_x_end = out_x_start + tile_w

                # Accumulate
                output[out_y_start:out_y_end, out_x_start:out_x_end] += (
                    upscaled * blend_weight[:, :, np.newaxis]
                )
                weight_sum[out_y_start:out_y_end, out_x_start:out_x_end] += blend_weight

        # Normalize
        weight_sum = np.maximum(weight_sum, 1e-6)
        output /= weight_sum[:, :, np.newaxis]

        return output.astype(np.float32)


class RealESRGANUpscaler(NeuralUpscaler):
    """Real-ESRGAN specific upscaler with convenient defaults."""

    def __init__(
        self,
        scale: Literal[2, 4] = 4,
        device: str = "cuda",
    ) -> None:
        """Initialize Real-ESRGAN upscaler.

        Args:
            scale: Upscale factor (2x or 4x)
            device: Inference device
        """
        model_name = f"realesrgan-x{scale}"

        config = UpscaleConfig(
            model_name=model_name,
            scale=scale,
            device=device,
        )

        super().__init__(config=config)
