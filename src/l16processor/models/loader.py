"""Model loading and device placement utilities.

This module handles:
- Loading PyTorch models from checkpoint files
- Moving models to appropriate devices (CPU/CUDA)
- Model warmup for JIT compilation
- TensorRT engine loading (when available)

Usage:
    from l16processor.models.loader import load_model, ModelLoader

    # Quick loading
    model = load_model("depth-anything-v2-base", device="cuda:0")

    # Advanced usage with ModelLoader
    loader = ModelLoader(device="cuda:0")
    model = loader.load("depth-anything-v2-base")
    loader.warmup(model, input_shape=(1, 3, 518, 518))
"""

from __future__ import annotations

import gc
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from l16processor.core.gpu import get_device
from l16processor.core.logging import get_logger
from l16processor.models.download import ensure_model, get_model_path
from l16processor.models.zoo import ModelBackend, ModelInfo, get_model_info

logger = get_logger(__name__)


class ModelLoadError(Exception):
    """Error loading a model."""

    pass


@dataclass
class LoadedModel:
    """Container for a loaded model with metadata.

    Attributes:
        model: The PyTorch model (nn.Module)
        info: Model metadata
        device: Device the model is on
        is_half: Whether model is in half precision (FP16)
    """

    model: nn.Module
    info: ModelInfo
    device: torch.device
    is_half: bool = False

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Forward pass through the model."""
        return self.model(*args, **kwargs)

    def to(self, device: torch.device | str) -> LoadedModel:
        """Move model to a different device."""
        device = torch.device(device) if isinstance(device, str) else device
        self.model = self.model.to(device)
        self.device = device
        return self

    def half(self) -> LoadedModel:
        """Convert model to half precision."""
        self.model = self.model.half()
        self.is_half = True
        return self

    def float(self) -> LoadedModel:
        """Convert model to full precision."""
        self.model = self.model.float()
        self.is_half = False
        return self

    def eval(self) -> LoadedModel:
        """Set model to evaluation mode."""
        self.model.eval()
        return self

    def train(self) -> LoadedModel:
        """Set model to training mode."""
        self.model.train()
        return self


def load_state_dict(path: Path) -> dict[str, Any]:
    """Load a state dict from a checkpoint file.

    Handles various checkpoint formats:
    - Plain state_dict
    - Full checkpoint with 'state_dict' or 'model' key
    - DDP wrapped models

    Args:
        path: Path to checkpoint file

    Returns:
        State dict (mapping of parameter names to tensors)

    Raises:
        ModelLoadError: If checkpoint format is unrecognized
    """
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as e:
        raise ModelLoadError(f"Failed to load checkpoint: {e}") from e

    # If it's already a state dict (no nested structure)
    if isinstance(checkpoint, dict):
        # Check for common wrapper keys
        for key in ["state_dict", "model", "model_state_dict", "params"]:
            if key in checkpoint:
                state_dict = checkpoint[key]
                logger.debug(f"Extracted state_dict from '{key}' key")
                break
        else:
            # Assume the checkpoint itself is the state dict
            state_dict = checkpoint

        # Handle DDP wrapped models (keys start with 'module.')
        if any(k.startswith("module.") for k in state_dict):
            state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
            logger.debug("Removed 'module.' prefix from state_dict keys")

        return state_dict

    raise ModelLoadError(f"Unrecognized checkpoint format: {type(checkpoint)}")


def load_pytorch_model(
    path: Path,
    model_class: type[nn.Module] | None = None,
    device: torch.device | str = "cpu",
    strict: bool = True,
    **model_kwargs: Any,
) -> nn.Module:
    """Load a PyTorch model from a checkpoint.

    Args:
        path: Path to checkpoint file
        model_class: Model class to instantiate (if None, tries to load full model)
        device: Device to load model on
        strict: Whether to require exact state_dict match
        **model_kwargs: Arguments to pass to model constructor

    Returns:
        Loaded nn.Module

    Raises:
        ModelLoadError: If loading fails
    """
    device = torch.device(device) if isinstance(device, str) else device

    if model_class is not None:
        # Instantiate model and load weights
        try:
            model = model_class(**model_kwargs)
        except Exception as e:
            raise ModelLoadError(f"Failed to instantiate model: {e}") from e

        state_dict = load_state_dict(path)

        try:
            model.load_state_dict(state_dict, strict=strict)
        except Exception as e:
            raise ModelLoadError(f"Failed to load state_dict: {e}") from e
    else:
        # Try to load full model
        try:
            model = torch.load(path, map_location=device, weights_only=False)
            if not isinstance(model, nn.Module):
                raise ModelLoadError(
                    "Checkpoint is not a full model, please provide model_class"
                )
        except Exception as e:
            raise ModelLoadError(f"Failed to load model: {e}") from e

    model = model.to(device)
    model.eval()

    return model


class ModelLoader:
    """Unified model loader with caching and device management.

    Handles loading various model types (depth, superres, etc.)
    with appropriate preprocessing and device placement.

    Example:
        loader = ModelLoader(device="cuda:0", half_precision=True)

        # Load a model
        depth_model = loader.load("depth-anything-v2-base")

        # Warmup for optimal performance
        loader.warmup(depth_model, input_shape=(1, 3, 518, 518))
    """

    def __init__(
        self,
        device: torch.device | str | None = None,
        half_precision: bool = False,
        download: bool = True,
    ) -> None:
        """Initialize model loader.

        Args:
            device: Target device (None for auto-select)
            half_precision: Use FP16 for GPU models
            download: Automatically download missing models
        """
        if device is None:
            self._device = get_device()
        else:
            self._device = torch.device(device) if isinstance(device, str) else device

        self._half_precision = half_precision and self._device.type == "cuda"
        self._download = download
        self._loaded_models: dict[str, LoadedModel] = {}

    @property
    def device(self) -> torch.device:
        """Get the target device."""
        return self._device

    def load(
        self,
        name: str,
        model_class: type[nn.Module] | None = None,
        cache: bool = True,
        **model_kwargs: Any,
    ) -> LoadedModel:
        """Load a model by name.

        Args:
            name: Model name from the registry
            model_class: Optional model class (auto-detected for known models)
            cache: Cache the loaded model for reuse
            **model_kwargs: Additional arguments for model instantiation

        Returns:
            LoadedModel containing the model and metadata

        Raises:
            ModelLoadError: If loading fails
        """
        # Check cache
        if cache and name in self._loaded_models:
            logger.debug("Using cached model", model_name=name)
            return self._loaded_models[name]

        # Get model info
        info = get_model_info(name)

        # Ensure model is downloaded
        path = get_model_path(name)
        if path is None:
            if not self._download:
                raise ModelLoadError(f"Model not downloaded: {name}")
            path = ensure_model(name)

        logger.info("Loading model", model_name=name, device=str(self._device))

        # Load based on backend
        if info.backend == ModelBackend.PYTORCH:
            model = load_pytorch_model(
                path,
                model_class=model_class,
                device=self._device,
                **model_kwargs,
            )
        elif info.backend == ModelBackend.TENSORRT:
            model = self._load_tensorrt(path)
        else:
            raise ModelLoadError(f"Unsupported backend: {info.backend}")

        # Create loaded model wrapper
        loaded = LoadedModel(
            model=model,
            info=info,
            device=self._device,
        )

        # Apply half precision
        if self._half_precision:
            loaded.half()

        # Cache
        if cache:
            self._loaded_models[name] = loaded

        return loaded

    def load_from_info(
        self,
        info: "ModelInfo",
        model_class: type[nn.Module] | None = None,
        cache: bool = True,
        **model_kwargs: Any,
    ) -> LoadedModel:
        """Load a model from ModelInfo.

        This is an alias for load() that accepts a ModelInfo object directly.

        Args:
            info: ModelInfo object with model metadata
            model_class: Optional model class (auto-detected for known models)
            cache: Cache the loaded model for reuse
            **model_kwargs: Additional arguments for model instantiation

        Returns:
            LoadedModel containing the model and metadata
        """
        return self.load(
            info.name,
            model_class=model_class,
            cache=cache,
            **model_kwargs,
        )

    def _load_tensorrt(self, path: Path) -> nn.Module:
        """Load a TensorRT engine.

        Args:
            path: Path to TensorRT engine file

        Returns:
            TensorRT model wrapper

        Raises:
            ModelLoadError: If TensorRT is not available
        """
        try:
            import tensorrt  # noqa: F401
            from torch2trt import TRTModule

            model = TRTModule()
            model.load_state_dict(torch.load(path))
            return model.to(self._device)

        except ImportError:
            raise ModelLoadError(
                "TensorRT not available. Install torch2trt for TensorRT support."
            ) from None

    def warmup(
        self,
        loaded_model: LoadedModel,
        input_shape: tuple[int, ...],
        num_iterations: int = 3,
    ) -> None:
        """Warmup a model with dummy inputs.

        Running warmup iterations triggers JIT compilation and
        optimizes GPU kernels for better performance.

        Args:
            loaded_model: Model to warmup
            input_shape: Input tensor shape (N, C, H, W)
            num_iterations: Number of warmup iterations
        """
        logger.info(
            "Warming up model",
            name=loaded_model.info.name,
            input_shape=input_shape,
            iterations=num_iterations,
        )

        dtype = torch.float16 if loaded_model.is_half else torch.float32

        with torch.no_grad():
            for _ in range(num_iterations):
                dummy_input = torch.randn(
                    input_shape,
                    dtype=dtype,
                    device=loaded_model.device,
                )
                loaded_model(dummy_input)

                # Sync CUDA
                if loaded_model.device.type == "cuda":
                    torch.cuda.synchronize()

        # Clear dummy data
        gc.collect()
        if loaded_model.device.type == "cuda":
            torch.cuda.empty_cache()

        logger.info("Warmup complete", model_name=loaded_model.info.name)

    def unload(self, name: str) -> bool:
        """Unload a cached model.

        Args:
            name: Model name to unload

        Returns:
            True if model was unloaded
        """
        if name in self._loaded_models:
            del self._loaded_models[name]
            gc.collect()
            if self._device.type == "cuda":
                torch.cuda.empty_cache()
            logger.info("Unloaded model", model_name=name)
            return True
        return False

    def unload_all(self) -> int:
        """Unload all cached models.

        Returns:
            Number of models unloaded
        """
        count = len(self._loaded_models)
        self._loaded_models.clear()
        gc.collect()
        if self._device.type == "cuda":
            torch.cuda.empty_cache()
        logger.info("Unloaded all models", count=count)
        return count

    def list_loaded(self) -> list[str]:
        """List currently loaded model names."""
        return list(self._loaded_models.keys())


# =============================================================================
# Convenience Functions
# =============================================================================


def load_model(
    name: str,
    device: torch.device | str | None = None,
    half_precision: bool = False,
    **kwargs: Any,
) -> LoadedModel:
    """Load a model by name (convenience function).

    Args:
        name: Model name from the registry
        device: Target device (None for auto)
        half_precision: Use FP16
        **kwargs: Additional loader arguments

    Returns:
        LoadedModel instance
    """
    loader = ModelLoader(device=device, half_precision=half_precision)
    return loader.load(name, **kwargs)
