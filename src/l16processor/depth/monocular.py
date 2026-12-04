"""Monocular depth estimation using neural networks.

This module provides depth estimation from single images using
pre-trained neural networks like Depth Anything V2 and MiDaS.

Usage:
    from l16processor.depth.monocular import MonocularDepthEstimator

    estimator = MonocularDepthEstimator(model="depth-anything-v2-base")
    depth_map = estimator.estimate(image)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray

from l16processor.core.logging import get_logger
from l16processor.core.types import DepthMap
from l16processor.models.loader import LoadedModel, ModelLoader
from l16processor.models.zoo import ModelInfo, ModelType, get_model_info

logger = get_logger(__name__)


@dataclass
class DepthEstimationConfig:
    """Configuration for depth estimation.

    Attributes:
        model_name: Name of the model to use
        input_size: Resize input to this size (H, W) or None for auto
        output_size: Resize output to this size (H, W) or None for original
        normalize_output: Whether to normalize output to [0, 1]
        invert_depth: Whether to invert depth (near=1, far=0)
        batch_size: Batch size for processing multiple images
        device: Device to use for inference
        half_precision: Use FP16 inference
    """

    model_name: str = "depth-anything-v2-base"
    input_size: tuple[int, int] | None = None
    output_size: tuple[int, int] | None = None
    normalize_output: bool = True
    invert_depth: bool = False
    batch_size: int = 1
    device: str = "cuda"
    half_precision: bool = False


# Standard normalization for ImageNet-pretrained models
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406])
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225])


def preprocess_for_depth(
    image: NDArray[np.float32] | torch.Tensor,
    input_size: tuple[int, int] | None = None,
    device: str | torch.device = "cuda",
) -> torch.Tensor:
    """Preprocess image for depth estimation model.

    Args:
        image: RGB image, shape (H, W, 3), values in [0, 1]
        input_size: Target size (H, W) or None to keep original
        device: Device to move tensor to

    Returns:
        Preprocessed tensor, shape (1, 3, H, W)
    """
    # Convert to tensor if needed
    if isinstance(image, np.ndarray):
        tensor = torch.from_numpy(image).float()
    else:
        tensor = image.float()

    # Ensure HWC format
    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(-1).repeat(1, 1, 3)
    elif tensor.ndim == 3 and tensor.shape[0] == 3:
        tensor = tensor.permute(1, 2, 0)

    # Convert HWC to CHW
    tensor = tensor.permute(2, 0, 1)

    # Add batch dimension
    tensor = tensor.unsqueeze(0)

    # Resize if needed
    if input_size is not None:
        tensor = F.interpolate(
            tensor,
            size=input_size,
            mode="bilinear",
            align_corners=False,
        )

    # Normalize with ImageNet stats
    mean = IMAGENET_MEAN.view(1, 3, 1, 1).to(tensor.device)
    std = IMAGENET_STD.view(1, 3, 1, 1).to(tensor.device)
    tensor = (tensor - mean) / std

    return tensor.to(device)


def postprocess_depth(
    depth: torch.Tensor,
    output_size: tuple[int, int] | None = None,
    normalize: bool = True,
    invert: bool = False,
) -> NDArray[np.float32]:
    """Postprocess depth estimation output.

    Args:
        depth: Depth tensor, shape (1, 1, H, W) or (1, H, W) or (H, W)
        output_size: Target size (H, W) or None to keep current
        normalize: Whether to normalize to [0, 1]
        invert: Whether to invert (near=1, far=0)

    Returns:
        Depth map as numpy array, shape (H, W)
    """
    # Remove batch and channel dimensions
    if depth.ndim == 4:
        depth = depth.squeeze(0).squeeze(0)
    elif depth.ndim == 3:
        depth = depth.squeeze(0)

    # Resize if needed
    if output_size is not None:
        depth = depth.unsqueeze(0).unsqueeze(0)
        depth = F.interpolate(
            depth,
            size=output_size,
            mode="bilinear",
            align_corners=False,
        )
        depth = depth.squeeze(0).squeeze(0)

    # Convert to numpy
    depth_np = depth.cpu().numpy().astype(np.float32)

    # Normalize
    if normalize:
        min_val = np.nanmin(depth_np)
        max_val = np.nanmax(depth_np)
        if max_val - min_val > 1e-6:
            depth_np = (depth_np - min_val) / (max_val - min_val)
        else:
            depth_np = np.zeros_like(depth_np)

    # Invert if requested
    if invert:
        depth_np = 1.0 - depth_np

    return depth_np


class MonocularDepthEstimator:
    """Monocular depth estimation using neural networks.

    This class provides a unified interface for various depth estimation
    models including Depth Anything V2, MiDaS, and others.

    Usage:
        estimator = MonocularDepthEstimator()
        depth = estimator.estimate(image)
    """

    def __init__(
        self,
        config: DepthEstimationConfig | None = None,
        model_name: str | None = None,
    ) -> None:
        """Initialize depth estimator.

        Args:
            config: Estimation configuration
            model_name: Model name (overrides config.model_name)
        """
        self.config = config or DepthEstimationConfig()
        if model_name:
            self.config.model_name = model_name

        self._model: LoadedModel | None = None
        self._model_info: ModelInfo | None = None
        self._device = torch.device(self.config.device)

    def load_model(self) -> None:
        """Load the depth estimation model."""
        if self._model is not None:
            return

        # Get model info
        self._model_info = get_model_info(self.config.model_name)
        if self._model_info is None:
            raise ValueError(f"Unknown model: {self.config.model_name}")

        if self._model_info.model_type != ModelType.DEPTH:
            raise ValueError(
                f"Model {self.config.model_name} is not a depth model "
                f"(type: {self._model_info.model_type})"
            )

        logger.info("Loading depth model", model=self.config.model_name)

        # Load model
        loader = ModelLoader(
            device=self._device,
            half_precision=self.config.half_precision,
        )

        model_class = None
        model_kwargs: dict[str, object] = {}
        if self.config.model_name.startswith("depth-anything-v2"):
            from depth_anything_v2.dpt import DepthAnythingV2

            variant = self.config.model_name.rsplit("-", 1)[-1]
            variant_configs: dict[str, dict[str, object]] = {
                "small": {
                    "encoder": "vits",
                    "features": 64,
                    "out_channels": [48, 96, 192, 384],
                },
                "base": {
                    "encoder": "vitb",
                    "features": 128,
                    "out_channels": [96, 192, 384, 768],
                },
                "large": {
                    "encoder": "vitl",
                    "features": 256,
                    "out_channels": [256, 512, 1024, 1024],
                },
            }
            if variant not in variant_configs:
                raise ValueError(
                    f"Unsupported Depth Anything V2 variant: {self.config.model_name}"
                )
            model_class = DepthAnythingV2
            model_kwargs = variant_configs[variant]

        self._model = loader.load_from_info(
            self._model_info,
            model_class=model_class,
            **model_kwargs,
        )
        logger.info("Depth model loaded", model=self.config.model_name)

    def unload_model(self) -> None:
        """Unload the model to free memory."""
        if self._model is not None:
            del self._model
            self._model = None
            torch.cuda.empty_cache()
            logger.debug("Unloaded depth model")

    @property
    def model(self) -> LoadedModel:
        """Get the loaded model, loading if necessary."""
        if self._model is None:
            self.load_model()
        return self._model  # type: ignore

    def estimate(
        self,
        image: NDArray[np.float32] | torch.Tensor,
        source_sensor_id: int | None = None,
    ) -> DepthMap:
        """Estimate depth from a single image.

        Args:
            image: RGB image, shape (H, W, 3), values in [0, 1]
            source_sensor_id: Optional sensor ID for tracking

        Returns:
            DepthMap with estimated depth
        """
        # Get original size
        if isinstance(image, np.ndarray):
            orig_h, orig_w = image.shape[:2]
        else:
            if image.ndim == 3 and image.shape[0] == 3:
                orig_h, orig_w = image.shape[1], image.shape[2]
            else:
                orig_h, orig_w = image.shape[:2]

        # Determine input size
        input_size = self.config.input_size
        if input_size is None and self._model_info and self._model_info.input_size:
            input_size = self._model_info.input_size
        if input_size is None and self.config.model_name.startswith("depth-anything-v2"):
            # Depth Anything V2 ViT patch size is 14; resize to ~518px multiple of 14
            scale = 518.0 / max(orig_h, orig_w, 1)
            h_14 = max(14, int(round(orig_h * scale / 14.0)) * 14)
            w_14 = max(14, int(round(orig_w * scale / 14.0)) * 14)
            input_size = (h_14, w_14)

        # Determine output size
        output_size = self.config.output_size
        if output_size is None:
            output_size = (orig_h, orig_w)

        # Preprocess
        input_tensor = preprocess_for_depth(image, input_size, self._device)

        if self.config.half_precision:
            input_tensor = input_tensor.half()

        # Run inference
        with torch.no_grad():
            if callable(self.model):
                depth_output = self.model(input_tensor)
            elif hasattr(self.model, "module"):
                depth_output = self.model.module(input_tensor)
            else:
                raise TypeError(
                    f"Loaded depth model is not callable: {type(self.model)}"
                )

        # Handle different output formats
        if isinstance(depth_output, dict):
            # Some models return dict with 'depth' key
            depth_tensor = depth_output.get("depth", depth_output.get("out"))
        elif isinstance(depth_output, (list, tuple)):
            # Some models return list of outputs
            depth_tensor = depth_output[0]
        else:
            depth_tensor = depth_output

        # Postprocess
        depth_np = postprocess_depth(
            depth_tensor,
            output_size=output_size,
            normalize=self.config.normalize_output,
            invert=self.config.invert_depth,
        )

        return DepthMap(
            data=depth_np,
            unit="relative",
            min_depth=0.0,
            max_depth=1.0 if self.config.normalize_output else float("inf"),
            source_sensor_id=source_sensor_id,
        )

    def estimate_batch(
        self,
        images: list[NDArray[np.float32]] | torch.Tensor,
    ) -> list[DepthMap]:
        """Estimate depth for a batch of images.

        Args:
            images: List of RGB images or batched tensor (B, H, W, 3)

        Returns:
            List of DepthMap objects
        """
        results = []

        # Process in batches
        batch_size = self.config.batch_size

        for i in range(0, len(images), batch_size):
            batch = images[i : i + batch_size]

            for img in batch:
                depth = self.estimate(img)
                results.append(depth)

        return results


class DepthAnythingV2Estimator(MonocularDepthEstimator):
    """Depth Anything V2 specific estimator.

    Provides optimized settings for Depth Anything V2 models.
    """

    def __init__(
        self,
        size: Literal["small", "base", "large"] = "base",
        device: str = "cuda",
        half_precision: bool = False,
    ) -> None:
        """Initialize Depth Anything V2 estimator.

        Args:
            size: Model size variant
            device: Inference device
            half_precision: Use FP16
        """
        model_name = f"depth-anything-v2-{size}"

        # Input sizes for each variant
        input_sizes = {
            "small": (392, 518),
            "base": (392, 518),
            "large": (392, 518),
        }

        config = DepthEstimationConfig(
            model_name=model_name,
            input_size=input_sizes.get(size),
            device=device,
            half_precision=half_precision,
        )

        super().__init__(config=config)


class MiDaSEstimator(MonocularDepthEstimator):
    """MiDaS depth estimator.

    Provides optimized settings for MiDaS models.
    """

    def __init__(
        self,
        model_type: Literal["dpt_large", "dpt_hybrid", "midas_small"] = "dpt_large",
        device: str = "cuda",
    ) -> None:
        """Initialize MiDaS estimator.

        Args:
            model_type: MiDaS model variant
            device: Inference device
        """
        model_name = f"midas-{model_type}"

        # MiDaS standard input sizes
        input_sizes = {
            "dpt_large": (384, 384),
            "dpt_hybrid": (384, 384),
            "midas_small": (256, 256),
        }

        config = DepthEstimationConfig(
            model_name=model_name,
            input_size=input_sizes.get(model_type, (384, 384)),
            device=device,
            invert_depth=True,  # MiDaS outputs inverse depth
        )

        super().__init__(config=config)
