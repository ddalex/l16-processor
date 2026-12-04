"""Tests for core/config.py module."""

import tempfile
from pathlib import Path

import pytest
import yaml

from l16processor.core.config import (
    Config,
    GPUConfig,
    ModelsConfig,
    OutputConfig,
    ProcessingConfig,
    deep_merge,
    load_config,
    parse_override,
    save_config,
)


class TestProcessingConfig:
    """Tests for ProcessingConfig."""
    
    def test_defaults(self):
        """Test default values."""
        config = ProcessingConfig()
        assert config.depth_layers == 32
        assert config.preview_divisor == 4
        assert config.use_tensorrt is True
    
    def test_validation_depth_layers(self):
        """Test depth_layers validation."""
        with pytest.raises(ValueError, match="depth_layers"):
            ProcessingConfig(depth_layers=0)
    
    def test_validation_preview_divisor(self):
        """Test preview_divisor validation."""
        with pytest.raises(ValueError, match="preview_divisor"):
            ProcessingConfig(preview_divisor=-1)


class TestGPUConfig:
    """Tests for GPUConfig."""
    
    def test_defaults(self):
        """Test default values."""
        config = GPUConfig()
        assert config.device == 0
        assert config.mixed_precision is True
        assert config.max_vram == 0
    
    def test_use_cpu(self):
        """Test CPU mode detection."""
        config = GPUConfig(device=-1)
        assert config.use_cpu is True
        
        config = GPUConfig(device=0)
        assert config.use_cpu is False


class TestModelsConfig:
    """Tests for ModelsConfig."""
    
    def test_defaults(self):
        """Test default values."""
        config = ModelsConfig()
        assert "l16processor" in config.cache_dir
        assert config.depth_variant == "large"
    
    def test_cache_path_expansion(self):
        """Test tilde expansion in cache path."""
        config = ModelsConfig(cache_dir="~/test/cache")
        assert not str(config.cache_path).startswith("~")
        assert "test/cache" in str(config.cache_path)
    
    def test_validation_depth_variant(self):
        """Test depth_variant validation."""
        with pytest.raises(ValueError, match="depth_variant"):
            ModelsConfig(depth_variant="invalid")


class TestOutputConfig:
    """Tests for OutputConfig."""
    
    def test_defaults(self):
        """Test default values."""
        config = OutputConfig()
        assert config.jpeg_quality == 95
        assert config.tiff_compression == "lzw"
        assert config.embed_exif is True
    
    def test_validation_jpeg_quality(self):
        """Test jpeg_quality range validation."""
        with pytest.raises(ValueError, match="jpeg_quality"):
            OutputConfig(jpeg_quality=0)
        with pytest.raises(ValueError, match="jpeg_quality"):
            OutputConfig(jpeg_quality=101)
    
    def test_validation_tiff_compression(self):
        """Test tiff_compression validation."""
        with pytest.raises(ValueError, match="tiff_compression"):
            OutputConfig(tiff_compression="invalid")


class TestConfig:
    """Tests for Config aggregate class."""
    
    def test_from_dict(self):
        """Test creating Config from dictionary."""
        data = {
            "processing": {"depth_layers": 16},
            "gpu": {"device": 1},
        }
        config = Config.from_dict(data)
        
        assert config.processing.depth_layers == 16
        assert config.gpu.device == 1
        # Other values should be defaults
        assert config.output.jpeg_quality == 95
    
    def test_to_dict(self):
        """Test converting Config to dictionary."""
        config = Config()
        data = config.to_dict()
        
        assert "processing" in data
        assert "gpu" in data
        assert "models" in data
        assert "output" in data
        assert "gui" in data


class TestDeepMerge:
    """Tests for deep_merge function."""
    
    def test_simple_merge(self):
        """Test merging flat dictionaries."""
        base = {"a": 1, "b": 2}
        override = {"b": 3, "c": 4}
        result = deep_merge(base, override)
        
        assert result == {"a": 1, "b": 3, "c": 4}
    
    def test_nested_merge(self):
        """Test merging nested dictionaries."""
        base = {"x": {"a": 1, "b": 2}}
        override = {"x": {"b": 3}}
        result = deep_merge(base, override)
        
        assert result == {"x": {"a": 1, "b": 3}}
    
    def test_original_unchanged(self):
        """Test that original dicts are not modified."""
        base = {"a": 1}
        override = {"a": 2}
        deep_merge(base, override)
        
        assert base == {"a": 1}


class TestParseOverride:
    """Tests for parse_override function."""
    
    def test_simple_key(self):
        """Test single-level key."""
        data: dict = {}
        parse_override("key", "value", data)
        assert data == {"key": "value"}
    
    def test_nested_key(self):
        """Test dot-notation key."""
        data: dict = {}
        parse_override("gpu.device", 1, data)
        assert data == {"gpu": {"device": 1}}
    
    def test_deep_nested_key(self):
        """Test deeply nested key."""
        data: dict = {}
        parse_override("a.b.c.d", 42, data)
        assert data == {"a": {"b": {"c": {"d": 42}}}}


class TestLoadConfig:
    """Tests for load_config function."""
    
    def test_load_defaults(self):
        """Test loading with just defaults."""
        config = load_config()
        
        assert config.processing.depth_layers == 32
        assert config.gpu.device == 0
    
    def test_load_with_overrides(self):
        """Test loading with runtime overrides."""
        config = load_config(overrides={"gpu.device": 2, "processing.depth_layers": 64})
        
        assert config.gpu.device == 2
        assert config.processing.depth_layers == 64
    
    def test_load_nonexistent_preset(self):
        """Test error on nonexistent preset."""
        with pytest.raises(FileNotFoundError):
            load_config(preset="nonexistent_preset_xyz")
    
    def test_load_nonexistent_config(self):
        """Test error on nonexistent config file."""
        with pytest.raises(FileNotFoundError):
            load_config(config_path="/nonexistent/path/config.yaml")


class TestSaveConfig:
    """Tests for save_config function."""
    
    def test_save_and_reload(self):
        """Test saving config and reloading it."""
        config = Config()
        config.processing.depth_layers = 64
        config.gpu.device = 2
        
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "test_config.yaml"
            save_config(config, path)
            
            # Verify file exists and is valid YAML
            assert path.exists()
            with open(path) as f:
                data = yaml.safe_load(f)
            
            assert data["processing"]["depth_layers"] == 64
            assert data["gpu"]["device"] == 2
