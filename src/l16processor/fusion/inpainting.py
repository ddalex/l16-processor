"""Neural inpainting for disoccluded regions.

This module provides neural inpainting to fill regions that are
visible in one sensor but not in others (disocclusions).

Usage:
    from l16processor.fusion.inpainting import NeuralInpainter

    inpainter = NeuralInpainter()
    filled = inpainter.inpaint(image, mask)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray

from l16processor.core.logging import get_logger
from l16processor.models.loader import LoadedModel, ModelLoader
from l16processor.models.zoo import ModelInfo, ModelType, get_model_info

logger = get_logger(__name__)


@dataclass
class InpaintConfig:
    """Configuration for neural inpainting.

    Attributes:
        model_name: Inpainting model to use
        tile_size: Size of processing tiles
        tile_overlap: Overlap between tiles
        device: Inference device
        half_precision: Use FP16
    """

    model_name: str = "lama"
    tile_size: int = 512
    tile_overlap: int = 64
    device: str = "cuda"
    half_precision: bool = False


def dilate_mask(
    mask: NDArray[np.bool_] | NDArray[np.uint8],
    iterations: int = 2,
    kernel_size: int = 3,
) -> NDArray[np.uint8]:
    """Dilate binary mask.

    Args:
        mask: Binary mask
        iterations: Number of dilation iterations
        kernel_size: Size of dilation kernel

    Returns:
        Dilated mask as uint8
    """
    from scipy import ndimage

    mask_uint8 = mask.astype(np.uint8)

    for _ in range(iterations):
        mask_uint8 = ndimage.maximum_filter(mask_uint8, size=kernel_size)

    return mask_uint8


def erode_mask(
    mask: NDArray[np.bool_] | NDArray[np.uint8],
    iterations: int = 2,
    kernel_size: int = 3,
) -> NDArray[np.uint8]:
    """Erode binary mask.

    Args:
        mask: Binary mask
        iterations: Number of erosion iterations
        kernel_size: Size of erosion kernel

    Returns:
        Eroded mask as uint8
    """
    from scipy import ndimage

    mask_uint8 = mask.astype(np.uint8)

    for _ in range(iterations):
        mask_uint8 = ndimage.minimum_filter(mask_uint8, size=kernel_size)

    return mask_uint8


def feather_mask(
    mask: NDArray[np.bool_] | NDArray[np.uint8],
    feather_radius: int = 5,
) -> NDArray[np.float32]:
    """Create feathered (soft-edge) mask.

    Args:
        mask: Binary mask
        feather_radius: Radius for feathering

    Returns:
        Feathered mask in [0, 1]
    """
    from scipy import ndimage

    mask_float = mask.astype(np.float32)

    if feather_radius > 0:
        mask_float = ndimage.gaussian_filter(mask_float, sigma=feather_radius)

    return mask_float


def generate_disocclusion_mask(
    occlusion_mask: NDArray[np.bool_],
    depth: NDArray[np.float32] | None = None,
    depth_gradient_threshold: float = 0.1,
) -> NDArray[np.bool_]:
    """Generate mask for regions needing inpainting.

    Combines occlusion detection with depth-based edge detection.

    Args:
        occlusion_mask: Mask of occluded pixels
        depth: Optional depth map for edge detection
        depth_gradient_threshold: Threshold for depth edges

    Returns:
        Binary mask of regions to inpaint
    """
    # Start with occlusion mask
    inpaint_mask = occlusion_mask.copy()

    # Add depth discontinuity regions if depth is provided
    if depth is not None:
        from scipy import ndimage

        # Compute depth gradient
        dy = ndimage.sobel(depth, axis=0)
        dx = ndimage.sobel(depth, axis=1)
        gradient_mag = np.sqrt(dx ** 2 + dy ** 2)

        # Normalize by depth to handle relative discontinuities
        depth_safe = np.maximum(depth, 1e-6)
        relative_gradient = gradient_mag / depth_safe

        # Mark high-gradient regions as needing inpainting
        depth_edges = relative_gradient > depth_gradient_threshold
        inpaint_mask = inpaint_mask | depth_edges

    # Dilate slightly to ensure coverage
    inpaint_mask = dilate_mask(inpaint_mask, iterations=1)

    return inpaint_mask.astype(bool)


class NeuralInpainter:
    """Neural network-based image inpainting.

    Uses LaMa or similar models to fill missing regions.
    """

    def __init__(self, config: InpaintConfig | None = None) -> None:
        """Initialize inpainter.

        Args:
            config: Inpainting configuration
        """
        self.config = config or InpaintConfig()
        self._model: LoadedModel | None = None
        self._model_info: ModelInfo | None = None
        self._device = torch.device(self.config.device)

    def load_model(self) -> None:
        """Load the inpainting model."""
        if self._model is not None:
            return

        self._model_info = get_model_info(self.config.model_name)
        if self._model_info is None:
            raise ValueError(f"Unknown model: {self.config.model_name}")

        if self._model_info.model_type != ModelType.INPAINT:
            raise ValueError(
                f"Model {self.config.model_name} is not an inpainting model"
            )

        logger.info("Loading inpainting model", model=self.config.model_name)

        loader = ModelLoader(
            device=self._device,
            half_precision=self.config.half_precision,
        )

        self._model = loader.load_from_info(self._model_info)
        logger.info("Inpainting model loaded")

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

    def inpaint(
        self,
        image: NDArray[np.float32],
        mask: NDArray[np.bool_] | NDArray[np.uint8],
        dilate_mask_pixels: int = 0,
    ) -> NDArray[np.float32]:
        """Inpaint masked regions of image.

        Args:
            image: RGB image (H, W, 3) in [0, 1]
            mask: Binary mask where True = inpaint
            dilate_mask_pixels: Optionally dilate mask

        Returns:
            Inpainted image
        """
        h, w = image.shape[:2]

        # Prepare mask
        mask_uint8 = mask.astype(np.uint8) * 255
        if dilate_mask_pixels > 0:
            mask_uint8 = dilate_mask(mask_uint8, iterations=dilate_mask_pixels)

        # Check if mask has any pixels to inpaint
        if np.sum(mask_uint8) == 0:
            return image.copy()

        # If image is small enough, process directly
        if h <= self.config.tile_size and w <= self.config.tile_size:
            return self._inpaint_single(image, mask_uint8)

        # Otherwise, process in tiles
        return self._inpaint_tiled(image, mask_uint8)

    def _inpaint_single(
        self,
        image: NDArray[np.float32],
        mask: NDArray[np.uint8],
    ) -> NDArray[np.float32]:
        """Inpaint without tiling.

        Args:
            image: RGB image
            mask: Binary mask (0/255)

        Returns:
            Inpainted image
        """
        # Prepare tensors
        image_t = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).to(self._device)
        mask_t = torch.from_numpy(mask.astype(np.float32) / 255.0).unsqueeze(0).unsqueeze(0).to(self._device)

        if self.config.half_precision:
            image_t = image_t.half()
            mask_t = mask_t.half()

        # Pad to model's expected size
        target_h = ((image_t.shape[2] + 7) // 8) * 8
        target_w = ((image_t.shape[3] + 7) // 8) * 8

        if target_h != image_t.shape[2] or target_w != image_t.shape[3]:
            image_t = F.pad(
                image_t,
                (0, target_w - image_t.shape[3], 0, target_h - image_t.shape[2]),
                mode="reflect",
            )
            mask_t = F.pad(
                mask_t,
                (0, target_w - mask_t.shape[3], 0, target_h - mask_t.shape[2]),
                mode="constant",
                value=0,
            )

        # Run model
        with torch.no_grad():
            output = self.model.module(image_t, mask_t)

        # Handle output format
        if isinstance(output, dict):
            inpainted = output.get("inpainted", output.get("output"))
        else:
            inpainted = output

        # Crop and convert
        inpainted = inpainted[:, :, : image.shape[0], : image.shape[1]]
        inpainted = inpainted.squeeze(0).permute(1, 2, 0).cpu().numpy()

        return np.clip(inpainted, 0, 1).astype(np.float32)

    def _inpaint_tiled(
        self,
        image: NDArray[np.float32],
        mask: NDArray[np.uint8],
    ) -> NDArray[np.float32]:
        """Inpaint with tiling for large images.

        Args:
            image: RGB image
            mask: Binary mask

        Returns:
            Inpainted image
        """
        h, w = image.shape[:2]
        tile_size = self.config.tile_size
        overlap = self.config.tile_overlap

        output = image.copy()
        weight_sum = np.zeros((h, w, 1), dtype=np.float32)
        value_sum = np.zeros((h, w, 3), dtype=np.float32)

        # Process tiles
        stride = tile_size - overlap
        for y in range(0, h, stride):
            for x in range(0, w, stride):
                # Extract tile
                y_end = min(y + tile_size, h)
                x_end = min(x + tile_size, w)
                y_start = max(0, y_end - tile_size)
                x_start = max(0, x_end - tile_size)

                tile_img = image[y_start:y_end, x_start:x_end]
                tile_mask = mask[y_start:y_end, x_start:x_end]

                # Skip if no mask in tile
                if np.sum(tile_mask) == 0:
                    continue

                # Inpaint tile
                inpainted_tile = self._inpaint_single(tile_img, tile_mask)

                # Create blending weight (higher in center)
                tile_h, tile_w = inpainted_tile.shape[:2]
                y_weight = np.linspace(0, 1, tile_h // 2).tolist() + np.linspace(1, 0, tile_h - tile_h // 2).tolist()
                x_weight = np.linspace(0, 1, tile_w // 2).tolist() + np.linspace(1, 0, tile_w - tile_w // 2).tolist()
                blend_weight = np.outer(y_weight, x_weight)[:, :, np.newaxis]

                # Only use inpainted values where mask is set
                mask_float = (tile_mask / 255.0)[:, :, np.newaxis]
                tile_weight = blend_weight * mask_float

                # Accumulate
                value_sum[y_start:y_end, x_start:x_end] += inpainted_tile * tile_weight
                weight_sum[y_start:y_end, x_start:x_end] += tile_weight

        # Normalize where we have inpainted values
        valid_weights = weight_sum > 0
        output = np.where(valid_weights, value_sum / weight_sum, output)

        return output.astype(np.float32)


def blend_inpainted_region(
    original: NDArray[np.float32],
    inpainted: NDArray[np.float32],
    mask: NDArray[np.bool_] | NDArray[np.uint8],
    feather_radius: int = 5,
) -> NDArray[np.float32]:
    """Blend inpainted regions seamlessly with original.

    Args:
        original: Original image
        inpainted: Inpainted result
        mask: Inpainting mask
        feather_radius: Radius for edge feathering

    Returns:
        Seamlessly blended result
    """
    # Create feathered mask
    alpha = feather_mask(mask, feather_radius)

    if alpha.ndim == 2:
        alpha = alpha[:, :, np.newaxis]

    # Blend
    blended = original * (1 - alpha) + inpainted * alpha

    return blended.astype(np.float32)
