"""Core utilities, types, and configuration.

This module provides foundational components used throughout l16processor:
- types: Data structures for sensors, depth maps, camera parameters
- config: YAML configuration loading and validation
- gpu: CUDA device management, memory tracking, OOM handling
- cache: Disk caching for intermediate results and models
- logging: Structured logging utilities
"""

from l16processor.core.cache import (
    CacheEntry,
    CacheStats,
    DiskCache,
    generate_cache_key,
    generate_file_key,
    get_cache,
    reset_cache,
)
from l16processor.core.config import Config, load_config, save_config
from l16processor.core.gpu import (
    DeviceInfo,
    GPUManager,
    MemoryStats,
    get_device,
    get_gpu_manager,
    handle_oom,
)
from l16processor.core.logging import get_logger, setup_logging
from l16processor.core.types import (
    L16_SENSOR_SPECS,
    BayerPattern,
    CameraParams,
    DepthMap,
    FocalGroup,
    ProcessingResult,
    RawFormat,
    SensorData,
    SensorSpec,
)

__all__ = [
    # Cache
    "CacheEntry",
    "CacheStats",
    "DiskCache",
    "generate_cache_key",
    "generate_file_key",
    "get_cache",
    "reset_cache",
    # Config
    "Config",
    "load_config",
    "save_config",
    # GPU
    "DeviceInfo",
    "GPUManager",
    "MemoryStats",
    "get_device",
    "get_gpu_manager",
    "handle_oom",
    # Logging
    "get_logger",
    "setup_logging",
    # Types
    "BayerPattern",
    "CameraParams",
    "DepthMap",
    "FocalGroup",
    "L16_SENSOR_SPECS",
    "ProcessingResult",
    "RawFormat",
    "SensorData",
    "SensorSpec",
]
