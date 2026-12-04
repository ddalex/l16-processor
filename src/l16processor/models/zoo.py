"""Model registry and metadata for neural network models.

This module provides a registry of pre-trained models used for:
- Depth estimation (Depth Anything, MiDaS)
- Optical flow (RAFT)
- Stereo matching (CREStereo)
- Matting (ViTMatte)
- Inpainting (LaMa)
- Super-resolution (Real-ESRGAN)

Usage:
    from l16processor.models.zoo import get_model_info, list_models

    # List all available models
    for model in list_models():
        print(f"{model.name}: {model.description}")

    # Get specific model info
    info = get_model_info("depth-anything-v2-large")
    print(f"Size: {info.size_mb:.1f} MB")
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path

from l16processor.core.logging import get_logger

logger = get_logger(__name__)


class ModelType(Enum):
    """Type of neural network model."""

    DEPTH = auto()  # Monocular depth estimation
    STEREO = auto()  # Stereo depth matching
    FLOW = auto()  # Optical flow
    MATTE = auto()  # Alpha matting
    INPAINT = auto()  # Image inpainting
    SUPERRES = auto()  # Super-resolution
    DENOISE = auto()  # Denoising


class ModelBackend(Enum):
    """Model inference backend."""

    PYTORCH = auto()  # PyTorch .pth/.pt
    ONNX = auto()  # ONNX Runtime
    TENSORRT = auto()  # TensorRT engine


class ModelSize(Enum):
    """Model size variant."""

    SMALL = auto()  # Fast, lower quality
    BASE = auto()  # Balanced
    LARGE = auto()  # High quality, slower
    GIANT = auto()  # Highest quality


@dataclass
class ModelInfo:
    """Metadata for a pre-trained model.

    Attributes:
        name: Unique identifier for the model
        display_name: Human-readable name
        description: Brief description of the model
        model_type: Type of model (depth, stereo, etc.)
        size_variant: Size variant (small, base, large)
        url: Download URL (HuggingFace Hub or direct)
        sha256: SHA256 checksum of the model file
        size_mb: File size in megabytes
        input_size: Expected input size (H, W) or None for dynamic
        backend: Inference backend
        repo_id: HuggingFace Hub repository ID (if applicable)
        filename: Filename within the repository
        requires_license: Whether model requires license acceptance
        license: License type (e.g., "Apache-2.0", "CC-BY-NC-4.0")
        paper_url: URL to the paper (if available)
        extra: Additional model-specific metadata
    """

    name: str
    display_name: str
    description: str
    model_type: ModelType
    size_variant: ModelSize
    url: str
    sha256: str
    size_mb: float
    input_size: tuple[int, int] | None = None
    backend: ModelBackend = ModelBackend.PYTORCH
    repo_id: str | None = None
    filename: str | None = None
    requires_license: bool = False
    license: str = "Unknown"
    paper_url: str | None = None
    extra: dict[str, str] = field(default_factory=dict)

    @property
    def is_huggingface(self) -> bool:
        """Check if model is hosted on HuggingFace Hub."""
        return self.repo_id is not None

    @property
    def cache_filename(self) -> str:
        """Get the filename to use in local cache."""
        if self.filename:
            return self.filename
        # Extract filename from URL
        return Path(self.url).name


# =============================================================================
# Model Registry
# =============================================================================


class ModelRegistry:
    """Registry of available pre-trained models.

    Provides lookup and filtering of model metadata.
    """

    def __init__(self) -> None:
        self._models: dict[str, ModelInfo] = {}

    def register(self, model: ModelInfo) -> None:
        """Register a model in the registry."""
        if model.name in self._models:
            logger.warning("Overwriting model registration", model_name=model.name)
        self._models[model.name] = model

    def get(self, name: str) -> ModelInfo | None:
        """Get model info by name."""
        return self._models.get(name)

    def list_all(self) -> list[ModelInfo]:
        """List all registered models."""
        return list(self._models.values())

    def list_by_type(self, model_type: ModelType) -> list[ModelInfo]:
        """List models of a specific type."""
        return [m for m in self._models.values() if m.model_type == model_type]

    def list_by_size(self, size: ModelSize) -> list[ModelInfo]:
        """List models of a specific size variant."""
        return [m for m in self._models.values() if m.size_variant == size]

    def search(self, query: str) -> list[ModelInfo]:
        """Search models by name or description."""
        query = query.lower()
        return [
            m
            for m in self._models.values()
            if query in m.name.lower() or query in m.description.lower()
        ]


# Global registry instance
_registry = ModelRegistry()


# =============================================================================
# Built-in Model Definitions
# =============================================================================

# Depth Anything V2 models (Apache-2.0 license)
_DEPTH_ANYTHING_V2_MODELS = [
    ModelInfo(
        name="depth-anything-v2-small",
        display_name="Depth Anything V2 Small",
        description="Fast monocular depth estimation, ViT-S backbone",
        model_type=ModelType.DEPTH,
        size_variant=ModelSize.SMALL,
        repo_id="depth-anything/Depth-Anything-V2-Small",
        filename="depth_anything_v2_vits.pth",
        url="https://huggingface.co/depth-anything/Depth-Anything-V2-Small/resolve/main/depth_anything_v2_vits.pth",
        sha256="b36bac59f2a56bb06bb9e7edecf4ae8a1c3c9fe6ef5e1b07689e0b8967ac3896",
        size_mb=99.0,
        license="Apache-2.0",
        paper_url="https://arxiv.org/abs/2406.09414",
    ),
    ModelInfo(
        name="depth-anything-v2-base",
        display_name="Depth Anything V2 Base",
        description="Balanced monocular depth estimation, ViT-B backbone",
        model_type=ModelType.DEPTH,
        size_variant=ModelSize.BASE,
        repo_id="depth-anything/Depth-Anything-V2-Base",
        filename="depth_anything_v2_vitb.pth",
        url="https://huggingface.co/depth-anything/Depth-Anything-V2-Base/resolve/main/depth_anything_v2_vitb.pth",
        sha256="placeholder",  # TODO: update with real checksum
        size_mb=390.0,
        license="Apache-2.0",
        paper_url="https://arxiv.org/abs/2406.09414",
    ),
    ModelInfo(
        name="depth-anything-v2-large",
        display_name="Depth Anything V2 Large",
        description="High-quality monocular depth estimation, ViT-L backbone",
        model_type=ModelType.DEPTH,
        size_variant=ModelSize.LARGE,
        repo_id="depth-anything/Depth-Anything-V2-Large",
        filename="depth_anything_v2_vitl.pth",
        url="https://huggingface.co/depth-anything/Depth-Anything-V2-Large/resolve/main/depth_anything_v2_vitl.pth",
        sha256="a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0c1d2e3f4a5b6c7d8e9f0a1b2",  # Placeholder
        size_mb=1340.0,
        license="Apache-2.0",
        paper_url="https://arxiv.org/abs/2406.09414",
    ),
]

# MiDaS models (MIT license)
_MIDAS_MODELS = [
    ModelInfo(
        name="midas-v3.1-dpt-large",
        display_name="MiDaS v3.1 DPT-Large",
        description="Dense Prediction Transformer for depth estimation",
        model_type=ModelType.DEPTH,
        size_variant=ModelSize.LARGE,
        repo_id="Intel/dpt-large",
        filename="pytorch_model.bin",
        url="https://huggingface.co/Intel/dpt-large/resolve/main/pytorch_model.bin",
        sha256="placeholder",
        size_mb=1280.0,
        input_size=(384, 384),
        license="MIT",
        paper_url="https://arxiv.org/abs/2103.13413",
    ),
]

# CREStereo models (Apache-2.0 license)
_CRESTEREO_MODELS = [
    ModelInfo(
        name="crestereo-base",
        display_name="CREStereo Base",
        description="Cascaded Recurrent Stereo matching network",
        model_type=ModelType.STEREO,
        size_variant=ModelSize.BASE,
        url="https://github.com/megvii-research/CREStereo/releases/download/v1.0/crestereo_eth3d.pth",
        sha256="placeholder",
        size_mb=50.0,
        license="Apache-2.0",
        paper_url="https://arxiv.org/abs/2203.11483",
    ),
]

# RAFT models (BSD-3-Clause license)
_RAFT_MODELS = [
    ModelInfo(
        name="raft-things",
        display_name="RAFT (Things)",
        description="Recurrent All-Pairs Field Transforms for optical flow",
        model_type=ModelType.FLOW,
        size_variant=ModelSize.BASE,
        url="https://drive.google.com/uc?id=1MqDajR89k-xLV0HIrmJ0k-n8ZpG6_suM",
        sha256="placeholder",
        size_mb=20.0,
        license="BSD-3-Clause",
        paper_url="https://arxiv.org/abs/2003.12039",
    ),
]

# Real-ESRGAN models (BSD-3-Clause license)
_REALESRGAN_MODELS = [
    ModelInfo(
        name="realesrgan-x4plus",
        display_name="Real-ESRGAN x4+",
        description="4x super-resolution for real-world images",
        model_type=ModelType.SUPERRES,
        size_variant=ModelSize.BASE,
        url="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        sha256="placeholder",
        size_mb=63.0,
        license="BSD-3-Clause",
        paper_url="https://arxiv.org/abs/2107.10833",
    ),
    ModelInfo(
        name="realesrgan-x2plus",
        display_name="Real-ESRGAN x2+",
        description="2x super-resolution for real-world images",
        model_type=ModelType.SUPERRES,
        size_variant=ModelSize.BASE,
        url="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
        sha256="placeholder",
        size_mb=63.0,
        license="BSD-3-Clause",
        paper_url="https://arxiv.org/abs/2107.10833",
    ),
]

# LaMa models (Apache-2.0 license)
_LAMA_MODELS = [
    ModelInfo(
        name="lama-big",
        display_name="LaMa Big",
        description="Large Mask Inpainting with Fourier Convolutions",
        model_type=ModelType.INPAINT,
        size_variant=ModelSize.LARGE,
        url="https://huggingface.co/smartywu/big-lama/resolve/main/big-lama.pt",
        sha256="placeholder",
        size_mb=200.0,
        license="Apache-2.0",
        paper_url="https://arxiv.org/abs/2109.07161",
    ),
]


def _register_builtin_models() -> None:
    """Register all built-in models."""
    all_models = (
        _DEPTH_ANYTHING_V2_MODELS
        + _MIDAS_MODELS
        + _CRESTEREO_MODELS
        + _RAFT_MODELS
        + _REALESRGAN_MODELS
        + _LAMA_MODELS
    )
    for model in all_models:
        _registry.register(model)


# Initialize on import
_register_builtin_models()


# =============================================================================
# Public API
# =============================================================================


def get_model_info(name: str) -> ModelInfo:
    """Get model information by name.

    Args:
        name: Model identifier

    Returns:
        ModelInfo for the requested model

    Raises:
        KeyError: If model not found
    """
    info = _registry.get(name)
    if info is None:
        available = ", ".join(m.name for m in _registry.list_all())
        raise KeyError(f"Model '{name}' not found. Available: {available}")
    return info


def list_models(
    model_type: ModelType | None = None,
    size: ModelSize | None = None,
) -> list[ModelInfo]:
    """List available models with optional filtering.

    Args:
        model_type: Filter by model type
        size: Filter by size variant

    Returns:
        List of matching ModelInfo objects
    """
    models = _registry.list_all()

    if model_type is not None:
        models = [m for m in models if m.model_type == model_type]

    if size is not None:
        models = [m for m in models if m.size_variant == size]

    return models


def search_models(query: str) -> list[ModelInfo]:
    """Search models by name or description.

    Args:
        query: Search string

    Returns:
        List of matching ModelInfo objects
    """
    return _registry.search(query)


def get_default_depth_model() -> ModelInfo:
    """Get the default depth estimation model.

    Returns:
        ModelInfo for depth-anything-v2-base
    """
    return get_model_info("depth-anything-v2-base")


def get_default_superres_model() -> ModelInfo:
    """Get the default super-resolution model.

    Returns:
        ModelInfo for realesrgan-x4plus
    """
    return get_model_info("realesrgan-x4plus")
