"""Tests for the models module (zoo, download, loader)."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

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


class TestModelInfo:
    """Test ModelInfo dataclass."""

    def test_creation(self) -> None:
        info = ModelInfo(
            name="test-model",
            display_name="Test Model",
            description="A test model",
            model_type=ModelType.DEPTH,
            size_variant=ModelSize.BASE,
            url="https://example.com/model.pth",
            sha256="abc123",
            size_mb=100.0,
        )
        assert info.name == "test-model"
        assert info.model_type == ModelType.DEPTH
        assert not info.is_huggingface

    def test_huggingface_model(self) -> None:
        info = ModelInfo(
            name="hf-model",
            display_name="HF Model",
            description="A HuggingFace model",
            model_type=ModelType.DEPTH,
            size_variant=ModelSize.BASE,
            url="https://huggingface.co/org/repo/model.pth",
            sha256="abc123",
            size_mb=100.0,
            repo_id="org/repo",
            filename="model.pth",
        )
        assert info.is_huggingface
        assert info.cache_filename == "model.pth"

    def test_cache_filename_from_url(self) -> None:
        info = ModelInfo(
            name="test",
            display_name="Test",
            description="Test",
            model_type=ModelType.DEPTH,
            size_variant=ModelSize.BASE,
            url="https://example.com/path/to/weights.pth",
            sha256="abc",
            size_mb=10.0,
        )
        assert info.cache_filename == "weights.pth"


class TestModelEnums:
    """Test model enums."""

    def test_model_types(self) -> None:
        assert ModelType.DEPTH.name == "DEPTH"
        assert ModelType.STEREO.name == "STEREO"
        assert ModelType.SUPERRES.name == "SUPERRES"

    def test_model_sizes(self) -> None:
        assert ModelSize.SMALL.name == "SMALL"
        assert ModelSize.BASE.name == "BASE"
        assert ModelSize.LARGE.name == "LARGE"

    def test_model_backends(self) -> None:
        assert ModelBackend.PYTORCH.name == "PYTORCH"
        assert ModelBackend.ONNX.name == "ONNX"
        assert ModelBackend.TENSORRT.name == "TENSORRT"


class TestModelRegistry:
    """Test ModelRegistry class."""

    def test_register_and_get(self) -> None:
        registry = ModelRegistry()
        info = ModelInfo(
            name="test",
            display_name="Test",
            description="Test model",
            model_type=ModelType.DEPTH,
            size_variant=ModelSize.BASE,
            url="https://example.com/test.pth",
            sha256="abc",
            size_mb=10.0,
        )
        registry.register(info)

        result = registry.get("test")
        assert result is not None
        assert result.name == "test"

    def test_get_nonexistent(self) -> None:
        registry = ModelRegistry()
        assert registry.get("nonexistent") is None

    def test_list_all(self) -> None:
        registry = ModelRegistry()
        for i in range(3):
            registry.register(
                ModelInfo(
                    name=f"model-{i}",
                    display_name=f"Model {i}",
                    description="Test",
                    model_type=ModelType.DEPTH,
                    size_variant=ModelSize.BASE,
                    url="https://example.com/test.pth",
                    sha256="abc",
                    size_mb=10.0,
                )
            )

        all_models = registry.list_all()
        assert len(all_models) == 3

    def test_list_by_type(self) -> None:
        registry = ModelRegistry()
        registry.register(
            ModelInfo(
                name="depth-1",
                display_name="Depth 1",
                description="Depth",
                model_type=ModelType.DEPTH,
                size_variant=ModelSize.BASE,
                url="https://example.com/test.pth",
                sha256="abc",
                size_mb=10.0,
            )
        )
        registry.register(
            ModelInfo(
                name="superres-1",
                display_name="Superres 1",
                description="Superres",
                model_type=ModelType.SUPERRES,
                size_variant=ModelSize.BASE,
                url="https://example.com/test.pth",
                sha256="abc",
                size_mb=10.0,
            )
        )

        depth_models = registry.list_by_type(ModelType.DEPTH)
        assert len(depth_models) == 1
        assert depth_models[0].name == "depth-1"

    def test_search(self) -> None:
        registry = ModelRegistry()
        registry.register(
            ModelInfo(
                name="depth-anything",
                display_name="Depth Anything",
                description="Fast monocular depth",
                model_type=ModelType.DEPTH,
                size_variant=ModelSize.BASE,
                url="https://example.com/test.pth",
                sha256="abc",
                size_mb=10.0,
            )
        )

        results = registry.search("depth")
        assert len(results) == 1

        results = registry.search("monocular")
        assert len(results) == 1


class TestBuiltinModels:
    """Test built-in model definitions."""

    def test_depth_anything_models_exist(self) -> None:
        models = list_models(model_type=ModelType.DEPTH)
        names = [m.name for m in models]
        assert "depth-anything-v2-small" in names
        assert "depth-anything-v2-base" in names
        assert "depth-anything-v2-large" in names

    def test_superres_models_exist(self) -> None:
        models = list_models(model_type=ModelType.SUPERRES)
        names = [m.name for m in models]
        assert "realesrgan-x4plus" in names

    def test_get_model_info(self) -> None:
        info = get_model_info("depth-anything-v2-base")
        assert info.name == "depth-anything-v2-base"
        assert info.model_type == ModelType.DEPTH
        assert info.size_variant == ModelSize.BASE

    def test_get_model_info_not_found(self) -> None:
        with pytest.raises(KeyError, match="not found"):
            get_model_info("nonexistent-model")

    def test_get_default_depth_model(self) -> None:
        info = get_default_depth_model()
        assert info.model_type == ModelType.DEPTH

    def test_get_default_superres_model(self) -> None:
        info = get_default_superres_model()
        assert info.model_type == ModelType.SUPERRES

    def test_search_models(self) -> None:
        results = search_models("depth")
        assert len(results) > 0
        for r in results:
            assert "depth" in r.name.lower() or "depth" in r.description.lower()


class TestListModels:
    """Test list_models function."""

    def test_list_all(self) -> None:
        models = list_models()
        assert len(models) > 0

    def test_filter_by_type(self) -> None:
        depth_models = list_models(model_type=ModelType.DEPTH)
        for m in depth_models:
            assert m.model_type == ModelType.DEPTH

    def test_filter_by_size(self) -> None:
        base_models = list_models(size=ModelSize.BASE)
        for m in base_models:
            assert m.size_variant == ModelSize.BASE

    def test_filter_by_both(self) -> None:
        models = list_models(model_type=ModelType.DEPTH, size=ModelSize.LARGE)
        for m in models:
            assert m.model_type == ModelType.DEPTH
            assert m.size_variant == ModelSize.LARGE


class TestDownloadModule:
    """Test download module functions."""

    def test_get_models_dir(self) -> None:
        from l16processor.models.download import get_models_dir

        path = get_models_dir()
        assert path.exists()
        assert path.is_dir()

    def test_get_model_path_not_downloaded(self) -> None:
        from l16processor.models.download import get_model_path

        # This model shouldn't be downloaded in tests
        path = get_model_path("depth-anything-v2-large")
        # May or may not exist depending on test environment
        # Just check it doesn't raise

    def test_verify_checksum_placeholder(self, tmp_path: Path) -> None:
        from l16processor.models.download import verify_checksum

        # Create a test file
        test_file = tmp_path / "test.bin"
        test_file.write_bytes(b"test data")

        # Placeholder should always pass
        assert verify_checksum(test_file, "placeholder") is True


class TestLoaderModule:
    """Test loader module functions."""

    def test_load_state_dict_plain(self, tmp_path: Path) -> None:
        from l16processor.models.loader import load_state_dict

        # Create a simple state dict checkpoint
        state_dict = {"layer.weight": torch.randn(10, 10)}
        path = tmp_path / "checkpoint.pth"
        torch.save(state_dict, path)

        loaded = load_state_dict(path)
        assert "layer.weight" in loaded

    def test_load_state_dict_wrapped(self, tmp_path: Path) -> None:
        from l16processor.models.loader import load_state_dict

        # Create a wrapped checkpoint
        checkpoint = {
            "state_dict": {"layer.weight": torch.randn(10, 10)},
            "epoch": 100,
        }
        path = tmp_path / "checkpoint.pth"
        torch.save(checkpoint, path)

        loaded = load_state_dict(path)
        assert "layer.weight" in loaded
        assert "epoch" not in loaded

    def test_load_state_dict_ddp(self, tmp_path: Path) -> None:
        from l16processor.models.loader import load_state_dict

        # Create a DDP-style checkpoint
        state_dict = {
            "module.layer.weight": torch.randn(10, 10),
            "module.layer.bias": torch.randn(10),
        }
        path = tmp_path / "checkpoint.pth"
        torch.save(state_dict, path)

        loaded = load_state_dict(path)
        assert "layer.weight" in loaded
        assert "layer.bias" in loaded
        assert "module.layer.weight" not in loaded


class TestModelLoader:
    """Test ModelLoader class."""

    def test_device_auto_select(self) -> None:
        from l16processor.models.loader import ModelLoader

        loader = ModelLoader()
        assert loader.device is not None

    def test_device_explicit(self) -> None:
        from l16processor.models.loader import ModelLoader

        loader = ModelLoader(device="cpu")
        assert loader.device == torch.device("cpu")

    def test_list_loaded_empty(self) -> None:
        from l16processor.models.loader import ModelLoader

        loader = ModelLoader()
        assert loader.list_loaded() == []


class TestLoadedModel:
    """Test LoadedModel wrapper."""

    def test_creation(self) -> None:
        from l16processor.models.loader import LoadedModel

        model = torch.nn.Linear(10, 5)
        info = get_model_info("depth-anything-v2-base")

        loaded = LoadedModel(
            model=model,
            info=info,
            device=torch.device("cpu"),
        )

        assert loaded.device == torch.device("cpu")
        assert not loaded.is_half

    def test_to_device(self) -> None:
        from l16processor.models.loader import LoadedModel

        model = torch.nn.Linear(10, 5)
        info = get_model_info("depth-anything-v2-base")

        loaded = LoadedModel(
            model=model,
            info=info,
            device=torch.device("cpu"),
        )

        loaded.to("cpu")  # Should not raise
        assert loaded.device == torch.device("cpu")

    def test_eval_mode(self) -> None:
        from l16processor.models.loader import LoadedModel

        model = torch.nn.Linear(10, 5)
        info = get_model_info("depth-anything-v2-base")

        loaded = LoadedModel(
            model=model,
            info=info,
            device=torch.device("cpu"),
        )

        loaded.eval()
        assert not model.training

        loaded.train()
        assert model.training

    def test_call(self) -> None:
        from l16processor.models.loader import LoadedModel

        model = torch.nn.Linear(10, 5)
        info = get_model_info("depth-anything-v2-base")

        loaded = LoadedModel(
            model=model,
            info=info,
            device=torch.device("cpu"),
        )

        x = torch.randn(2, 10)
        y = loaded(x)
        assert y.shape == (2, 5)
