"""Configuration management for L16 Processor.

Handles loading, validation, and merging of YAML configuration files.
Supports layered configs: defaults → user config → CLI overrides.

Usage:
    from l16processor.core.config import Config, load_config

    # Load default config
    config = load_config()

    # Load with preset
    config = load_config(preset="fast")

    # Load with overrides
    config = load_config(overrides={"gpu.device": 1})
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from l16processor.core.logging import get_logger

logger = get_logger(__name__)


# Default configuration values
DEFAULTS: dict[str, Any] = {
    "processing": {
        "depth_layers": 32,
        "preview_divisor": 4,
        "use_tensorrt": True,
    },
    "gpu": {
        "device": 0,
        "mixed_precision": True,
        "max_vram": 0,  # 0 = unlimited
    },
    "models": {
        "cache_dir": "~/.cache/l16processor/models",
        "depth_variant": "large",
        "download_timeout": 300,
    },
    "output": {
        "jpeg_quality": 95,
        "tiff_compression": "lzw",
        "tiff_colorspace": "prophoto",
        "embed_exif": True,
    },
    "gui": {
        "theme": "system",
        "remember_position": True,
        "recent_files_limit": 10,
    },
}


@dataclass
class ProcessingConfig:
    """Processing pipeline settings."""
    depth_layers: int = 32
    preview_divisor: int = 4
    use_tensorrt: bool = True

    def __post_init__(self) -> None:
        if self.depth_layers < 1:
            raise ValueError(f"depth_layers must be >= 1, got {self.depth_layers}")
        if self.preview_divisor < 1:
            raise ValueError(f"preview_divisor must be >= 1, got {self.preview_divisor}")


@dataclass
class GPUConfig:
    """GPU/CUDA settings."""
    device: int = 0  # -1 for CPU
    mixed_precision: bool = True
    max_vram: float = 0  # GB, 0 = unlimited

    @property
    def use_cpu(self) -> bool:
        """Return True if CPU mode is selected."""
        return self.device < 0


@dataclass
class ModelsConfig:
    """Neural network model settings."""
    cache_dir: str = "~/.cache/l16processor/models"
    depth_variant: str = "large"  # "base" or "large"
    download_timeout: int = 300

    def __post_init__(self) -> None:
        if self.depth_variant not in ("base", "large"):
            raise ValueError(f"depth_variant must be 'base' or 'large', got {self.depth_variant}")

    @property
    def cache_path(self) -> Path:
        """Return expanded cache directory path."""
        return Path(os.path.expanduser(self.cache_dir))


@dataclass
class OutputConfig:
    """Output file settings."""
    jpeg_quality: int = 95
    tiff_compression: str = "lzw"  # "none", "lzw", "zip"
    tiff_colorspace: str = "prophoto"  # "srgb", "prophoto", "adobergb"
    embed_exif: bool = True

    def __post_init__(self) -> None:
        if not 1 <= self.jpeg_quality <= 100:
            raise ValueError(f"jpeg_quality must be 1-100, got {self.jpeg_quality}")
        if self.tiff_compression not in ("none", "lzw", "zip"):
            raise ValueError("tiff_compression must be 'none', 'lzw', or 'zip'")
        if self.tiff_colorspace not in ("srgb", "prophoto", "adobergb"):
            raise ValueError("tiff_colorspace must be 'srgb', 'prophoto', or 'adobergb'")


@dataclass
class GUIConfig:
    """GUI settings."""
    theme: str = "system"  # "system", "light", "dark"
    remember_position: bool = True
    recent_files_limit: int = 10

    def __post_init__(self) -> None:
        if self.theme not in ("system", "light", "dark"):
            raise ValueError("theme must be 'system', 'light', or 'dark'")


@dataclass
class Config:
    """Complete application configuration.

    Aggregates all configuration sections into a single object.
    """
    processing: ProcessingConfig = field(default_factory=ProcessingConfig)
    gpu: GPUConfig = field(default_factory=GPUConfig)
    models: ModelsConfig = field(default_factory=ModelsConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    gui: GUIConfig = field(default_factory=GUIConfig)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Config:
        """Create Config from a dictionary."""
        return cls(
            processing=ProcessingConfig(**data.get("processing", {})),
            gpu=GPUConfig(**data.get("gpu", {})),
            models=ModelsConfig(**data.get("models", {})),
            output=OutputConfig(**data.get("output", {})),
            gui=GUIConfig(**data.get("gui", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert Config to a dictionary."""
        return {
            "processing": {
                "depth_layers": self.processing.depth_layers,
                "preview_divisor": self.processing.preview_divisor,
                "use_tensorrt": self.processing.use_tensorrt,
            },
            "gpu": {
                "device": self.gpu.device,
                "mixed_precision": self.gpu.mixed_precision,
                "max_vram": self.gpu.max_vram,
            },
            "models": {
                "cache_dir": self.models.cache_dir,
                "depth_variant": self.models.depth_variant,
                "download_timeout": self.models.download_timeout,
            },
            "output": {
                "jpeg_quality": self.output.jpeg_quality,
                "tiff_compression": self.output.tiff_compression,
                "tiff_colorspace": self.output.tiff_colorspace,
                "embed_exif": self.output.embed_exif,
            },
            "gui": {
                "theme": self.gui.theme,
                "remember_position": self.gui.remember_position,
                "recent_files_limit": self.gui.recent_files_limit,
            },
        }


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge override dict into base dict.

    Args:
        base: Base dictionary (not modified)
        override: Override dictionary (values take precedence)

    Returns:
        New dictionary with merged values
    """
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def parse_override(key: str, value: Any, data: dict[str, Any]) -> None:
    """Parse a dot-notation override and apply it to data dict.

    Args:
        key: Dot-notation key like "gpu.device"
        value: Value to set
        data: Dictionary to modify in place
    """
    parts = key.split(".")
    current = data
    for part in parts[:-1]:
        if part not in current:
            current[part] = {}
        current = current[part]
    current[parts[-1]] = value


def get_config_dir() -> Path:
    """Return the configuration directory path.

    Returns l16-processor/configs/ relative to the package.
    """
    # Go up from core/ to l16processor/ to src/ to l16-processor/
    package_dir = Path(__file__).parent.parent.parent.parent
    return package_dir / "configs"


def load_config(
    config_path: str | Path | None = None,
    preset: str | None = None,
    overrides: dict[str, Any] | None = None,
) -> Config:
    """Load configuration with optional preset and overrides.

    Loading order (later values override earlier):
    1. Built-in defaults
    2. Preset file (if specified)
    3. User config file (if specified)
    4. Runtime overrides (if specified)

    Args:
        config_path: Path to user config YAML file
        preset: Name of preset config ("fast", "quality", or "default")
        overrides: Dict of overrides in dot-notation (e.g., {"gpu.device": 1})

    Returns:
        Validated Config object

    Raises:
        FileNotFoundError: If config_path doesn't exist
        ValueError: If config values are invalid
    """
    # Start with defaults
    data = DEFAULTS.copy()
    data = {k: v.copy() if isinstance(v, dict) else v for k, v in data.items()}

    config_dir = get_config_dir()

    # Load preset if specified
    if preset:
        preset_path = config_dir / f"{preset}.yaml"
        if not preset_path.exists():
            raise FileNotFoundError(f"Preset config not found: {preset_path}")
        logger.info("Loading preset config", preset=preset, path=str(preset_path))
        with open(preset_path) as f:
            preset_data = yaml.safe_load(f) or {}
        data = deep_merge(data, preset_data)

    # Load user config if specified
    if config_path:
        config_path = Path(config_path)
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        logger.info("Loading user config", path=str(config_path))
        with open(config_path) as f:
            user_data = yaml.safe_load(f) or {}
        data = deep_merge(data, user_data)

    # Apply runtime overrides
    if overrides:
        logger.debug("Applying config overrides", overrides=overrides)
        for key, value in overrides.items():
            parse_override(key, value, data)

    # Create and validate config
    try:
        config = Config.from_dict(data)
    except (TypeError, ValueError) as e:
        logger.error("Invalid configuration", error=str(e))
        raise ValueError(f"Invalid configuration: {e}") from e

    return config


def save_config(config: Config, path: str | Path) -> None:
    """Save configuration to a YAML file.

    Args:
        config: Config object to save
        path: Output file path
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w") as f:
        yaml.safe_dump(config.to_dict(), f, default_flow_style=False, sort_keys=False)

    logger.info("Saved config", path=str(path))
