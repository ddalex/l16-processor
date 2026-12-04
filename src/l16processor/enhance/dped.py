"""DPED (Deep Photo Enhancer) model for image quality enhancement.

This module implements the DPED model from:
"DSLR-Quality Photos on Mobile Devices with Deep Convolutional Networks"
Ignatov et al., ICCV 2017
https://github.com/aiff22/DPED

The model is a ResNet-style generator that transforms mobile phone images
to DSLR-quality images. We use the pretrained 'iphone_orig' model weights.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from l16processor.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class DPEDConfig:
    """Configuration for DPED enhancement."""

    # Model variant
    model: Literal["iphone", "sony", "blackberry"] = "iphone"

    # Processing
    device: str = "cuda"
    tile_size: int = 512  # Process in tiles to avoid OOM
    tile_overlap: int = 64  # Overlap between tiles to avoid seams

    # Model path (will download if not present)
    weights_dir: Path | None = None


class InstanceNorm2d(nn.Module):
    """Instance normalization with learnable parameters (matching TF implementation)."""

    def __init__(self, num_features: int, eps: float = 1e-3):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(1, num_features, 1, 1))
        self.shift = nn.Parameter(torch.zeros(1, num_features, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=(2, 3), keepdim=True)
        var = x.var(dim=(2, 3), keepdim=True, unbiased=False)
        x_norm = (x - mean) / (var + self.eps).sqrt()
        return self.scale * x_norm + self.shift


class ResidualBlock(nn.Module):
    """Residual block with instance normalization."""

    def __init__(self, channels: int = 64):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm1 = InstanceNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm2 = InstanceNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = F.relu(self.norm1(self.conv1(x)))
        out = F.relu(self.norm2(self.conv2(out)))
        return out + residual


class DPEDGenerator(nn.Module):
    """DPED ResNet generator for image enhancement.

    Architecture:
    - 9x9 conv, 64 filters, ReLU
    - 4x Residual blocks (each: 2x [3x3 conv, IN, ReLU])
    - 2x 3x3 conv, 64 filters, ReLU
    - 9x9 conv, 3 filters, tanh
    - Output scaling: tanh * 0.58 + 0.5
    """

    def __init__(self):
        super().__init__()

        # Initial convolution
        self.conv1 = nn.Conv2d(3, 64, 9, padding=4)

        # Residual blocks
        self.res_blocks = nn.ModuleList([ResidualBlock(64) for _ in range(4)])

        # Final convolutions
        self.conv10 = nn.Conv2d(64, 64, 3, padding=1)
        self.conv11 = nn.Conv2d(64, 64, 3, padding=1)
        self.conv12 = nn.Conv2d(64, 3, 9, padding=4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Initial conv
        out = F.relu(self.conv1(x))

        # Residual blocks
        for block in self.res_blocks:
            out = block(out)

        # Final convolutions
        out = F.relu(self.conv10(out))
        out = F.relu(self.conv11(out))
        out = torch.tanh(self.conv12(out)) * 0.58 + 0.5

        return out


class DPEDEnhancer:
    """DPED image enhancement processor.

    Usage:
        enhancer = DPEDEnhancer(config)
        enhanced = enhancer.enhance(image)

    The model expects input in [0, 1] range and outputs [0, 1] range.
    """

    def __init__(self, config: DPEDConfig | str | None = None):
        # Accept string model name or config
        if isinstance(config, str):
            self.config = DPEDConfig(model=config)  # type: ignore[arg-type]
        elif config is None:
            self.config = DPEDConfig()
        else:
            self.config = config
        self._model: DPEDGenerator | None = None
        self._device: torch.device | None = None

    def _get_device(self) -> torch.device:
        """Get the compute device."""
        if self._device is None:
            if self.config.device == "cuda" and torch.cuda.is_available():
                self._device = torch.device("cuda")
            else:
                self._device = torch.device("cpu")
        return self._device

    def _get_model(self) -> DPEDGenerator:
        """Get or load the model."""
        if self._model is None:
            self._model = DPEDGenerator()
            self._load_weights()
            self._model.to(self._get_device())
            self._model.eval()
        return self._model

    def _get_weights_path(self) -> Path:
        """Get path to model weights."""
        if self.config.weights_dir is not None:
            return self.config.weights_dir / f"dped_{self.config.model}.pth"

        # Default: use cache directory
        cache_dir = Path.home() / ".cache" / "l16processor" / "models"
        return cache_dir / f"dped_{self.config.model}.pth"

    def _load_weights(self) -> None:
        """Load pretrained weights."""
        weights_path = self._get_weights_path()

        if not weights_path.exists():
            logger.info(f"Downloading DPED {self.config.model} weights...")
            self._download_and_convert_weights(weights_path)

        logger.info(f"Loading DPED weights from {weights_path}")
        state_dict = torch.load(weights_path, map_location=self._get_device())
        self._model.load_state_dict(state_dict)

    def _download_and_convert_weights(self, output_path: Path) -> None:
        """Download TensorFlow weights and convert to PyTorch.

        The original DPED weights are in TensorFlow checkpoint format.
        We need to download and convert them to PyTorch.
        """

        # For now, raise an error with instructions
        # In production, we'd convert the TF weights
        raise FileNotFoundError(
            f"DPED weights not found at {output_path}.\n"
            f"Please convert the TensorFlow weights using:\n"
            f"  python -m l16processor.enhance.convert_dped_weights "
            f"--tf-model models_orig/{self.config.model}_orig "
            f"--output {output_path}\n\n"
            f"Or download pre-converted weights from HuggingFace."
        )

    def enhance(self, image: np.ndarray) -> np.ndarray:
        """Enhance an image using DPED model.

        Args:
            image: Input image, shape (H, W, 3), dtype float32, range [0, 1]

        Returns:
            Enhanced image, same shape and dtype, range [0, 1]
        """
        model = self._get_model()
        device = self._get_device()

        h, w, _ = image.shape
        tile_size = self.config.tile_size
        overlap = self.config.tile_overlap

        # If image is small enough, process directly
        if h <= tile_size and w <= tile_size:
            return self._enhance_tile(image, model, device)

        # Otherwise, process in tiles
        logger.info(f"Processing {w}x{h} image in tiles (tile_size={tile_size})")
        return self._enhance_tiled(image, model, device, tile_size, overlap)

    def _enhance_tile(
        self,
        tile: np.ndarray,
        model: DPEDGenerator,
        device: torch.device,
    ) -> np.ndarray:
        """Enhance a single tile."""
        # Convert to tensor: (H, W, C) -> (1, C, H, W)
        tensor = torch.from_numpy(tile).permute(2, 0, 1).unsqueeze(0).to(device)

        with torch.no_grad():
            enhanced = model(tensor)

        # Convert back: (1, C, H, W) -> (H, W, C)
        result = enhanced.squeeze(0).permute(1, 2, 0).cpu().numpy()
        return np.clip(result, 0, 1).astype(np.float32)

    def _enhance_tiled(
        self,
        image: np.ndarray,
        model: DPEDGenerator,
        device: torch.device,
        tile_size: int,
        overlap: int,
    ) -> np.ndarray:
        """Enhance image using tiled processing."""
        h, w, c = image.shape
        step = tile_size - overlap

        # Create output buffer and weight buffer for blending
        output = np.zeros((h, w, c), dtype=np.float32)
        weights = np.zeros((h, w), dtype=np.float32)

        # Create blending weight (cosine window)
        def create_weight(size: int) -> np.ndarray:
            if size <= overlap * 2:
                return np.ones(size)
            ramp = np.linspace(0, 1, overlap)
            flat = np.ones(size - 2 * overlap)
            return np.concatenate([ramp, flat, ramp[::-1]])

        # Process tiles
        y = 0
        while y < h:
            x = 0
            tile_h = min(tile_size, h - y)
            weight_y = create_weight(tile_h)

            while x < w:
                tile_w = min(tile_size, w - x)
                weight_x = create_weight(tile_w)

                # Extract tile (pad if necessary)
                tile = image[y : y + tile_h, x : x + tile_w]
                if tile.shape[0] < tile_size or tile.shape[1] < tile_size:
                    padded = np.zeros((tile_size, tile_size, c), dtype=np.float32)
                    padded[: tile.shape[0], : tile.shape[1]] = tile
                    enhanced = self._enhance_tile(padded, model, device)
                    enhanced = enhanced[: tile.shape[0], : tile.shape[1]]
                else:
                    enhanced = self._enhance_tile(tile, model, device)

                # Compute blending weight
                weight_2d = np.outer(weight_y, weight_x)

                # Add to output with blending
                output[y : y + tile_h, x : x + tile_w] += enhanced * weight_2d[:, :, np.newaxis]
                weights[y : y + tile_h, x : x + tile_w] += weight_2d

                x += step
            y += step

        # Normalize by weights
        weights = np.maximum(weights, 1e-6)
        output = output / weights[:, :, np.newaxis]

        return np.clip(output, 0, 1).astype(np.float32)


def enhance_with_dped(
    image: np.ndarray,
    model: str = "iphone",
    device: str = "cuda",
) -> np.ndarray:
    """Convenience function to enhance an image with DPED.

    Args:
        image: Input image (H, W, 3), float32 [0, 1]
        model: Model variant ("iphone", "sony", "blackberry")
        device: Device to use ("cuda" or "cpu")

    Returns:
        Enhanced image (H, W, 3), float32 [0, 1]
    """
    config = DPEDConfig(model=model, device=device)
    enhancer = DPEDEnhancer(config)
    return enhancer.enhance(image)
