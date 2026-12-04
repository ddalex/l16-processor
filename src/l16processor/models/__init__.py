"""Neural network model management and downloading.

This module provides:
- Model registry with metadata for pre-trained models
- Download manager with progress tracking and resume support
- Model loader with device placement and warmup

Usage:
    from l16processor.models import load_model, list_models

    # List available models
    for model in list_models():
        print(f"{model.name}: {model.description}")

    # Load a model
    model = load_model("depth-anything-v2-base", device="cuda:0")
    output = model(input_tensor)
"""

from l16processor.models.download import (
    ChecksumError,
    DownloadError,
    delete_model,
    download_model,
    ensure_model,
    get_download_size,
    get_model_path,
    get_models_dir,
    list_downloaded_models,
)
from l16processor.models.loader import (
    LoadedModel,
    ModelLoader,
    ModelLoadError,
    load_model,
)
from l16processor.models.zoo import (
    ModelBackend,
    ModelInfo,
    ModelRegistry,
    ModelSize,
    ModelType,
    get_default_depth_model,
    get_default_superres_model,
    get_model_info,
    list_models,
    search_models,
)

__all__ = [
    # Zoo
    "ModelBackend",
    "ModelInfo",
    "ModelRegistry",
    "ModelSize",
    "ModelType",
    "get_default_depth_model",
    "get_default_superres_model",
    "get_model_info",
    "list_models",
    "search_models",
    # Download
    "ChecksumError",
    "DownloadError",
    "delete_model",
    "download_model",
    "ensure_model",
    "get_download_size",
    "get_model_path",
    "get_models_dir",
    "list_downloaded_models",
    # Loader
    "LoadedModel",
    "ModelLoadError",
    "ModelLoader",
    "load_model",
]
