"""GPU management and CUDA utilities for L16 Processor.

Provides device detection, selection, memory tracking, OOM handling,
and CUDA stream management for efficient GPU utilization.

Usage:
    from l16processor.core.gpu import GPUManager, get_device

    # Quick device selection
    device = get_device()  # Auto-selects best GPU or CPU

    # Full GPU management
    gpu = GPUManager()
    gpu.select_device(0)
    with gpu.memory_tracking():
        # ... GPU operations ...
        print(f"Peak memory: {gpu.peak_memory_mb:.1f} MB")
"""

from __future__ import annotations

import functools
import gc
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, TypeVar

try:
    import torch
    import torch.cuda
except ImportError:  # pragma: no cover - optional ML dependency
    torch = None  # type: ignore[assignment]

from l16processor.core.logging import get_logger

logger = get_logger(__name__)

F = TypeVar("F", bound=Callable[..., Any])


@dataclass(frozen=True)
class DeviceInfo:
    """Information about a CUDA device.

    Attributes:
        index: Device index (0, 1, ...)
        name: Device name (e.g., "NVIDIA GeForce RTX 3080")
        total_memory_mb: Total VRAM in MB
        compute_capability: CUDA compute capability (major, minor)
        is_available: Whether device is usable
    """
    index: int
    name: str
    total_memory_mb: float
    compute_capability: tuple[int, int]
    is_available: bool = True

    @property
    def compute_capability_str(self) -> str:
        """Return compute capability as string (e.g., '8.6')."""
        return f"{self.compute_capability[0]}.{self.compute_capability[1]}"

    def __str__(self) -> str:
        return (
            f"[{self.index}] {self.name} "
            f"({self.total_memory_mb:.0f} MB, SM {self.compute_capability_str})"
        )


@dataclass
class MemoryStats:
    """GPU memory statistics snapshot.

    Attributes:
        allocated_mb: Currently allocated memory in MB
        reserved_mb: Currently reserved memory in MB (includes cached)
        peak_allocated_mb: Peak allocated memory since last reset
        total_mb: Total device memory in MB
    """
    allocated_mb: float
    reserved_mb: float
    peak_allocated_mb: float
    total_mb: float

    @property
    def free_mb(self) -> float:
        """Approximate free memory (total - reserved)."""
        return self.total_mb - self.reserved_mb

    @property
    def utilization(self) -> float:
        """Memory utilization ratio (0-1)."""
        return self.allocated_mb / self.total_mb if self.total_mb > 0 else 0.0


class GPUManager:
    """Manages GPU devices, memory, and CUDA streams.

    Provides centralized GPU resource management including:
    - Device enumeration and selection
    - Memory tracking and peak usage monitoring
    - OOM handling with automatic cleanup
    - CUDA stream management for async operations

    Example:
        gpu = GPUManager()
        gpu.select_device(0)

        with gpu.memory_tracking():
            tensor = torch.randn(1000, 1000, device=gpu.device)
            result = model(tensor)

        print(f"Peak memory: {gpu.peak_memory_mb:.1f} MB")
    """

    def __init__(self) -> None:
        """Initialize GPU manager."""
        self._device: Any = torch.device("cpu") if torch is not None else "cpu"
        self._device_info: DeviceInfo | None = None
        self._streams: dict[str, Any] = {}
        self._peak_memory_mb: float = 0.0
        self._tracking_enabled: bool = False

        # Check CUDA availability
        self._cuda_available = bool(torch is not None and torch.cuda.is_available())
        if self._cuda_available:
            self._device_count = torch.cuda.device_count()
            logger.info(
                "CUDA available",
                device_count=self._device_count,
                cuda_version=torch.version.cuda,
            )
        else:
            self._device_count = 0
            logger.warning("CUDA not available, using CPU")

    @property
    def cuda_available(self) -> bool:
        """Return True if CUDA is available."""
        return self._cuda_available

    @property
    def device_count(self) -> int:
        """Return number of CUDA devices."""
        return self._device_count

    @property
    def device(self) -> torch.device:
        """Return currently selected device."""
        return self._device

    @property
    def device_info(self) -> DeviceInfo | None:
        """Return info about currently selected device (None for CPU)."""
        return self._device_info

    @property
    def peak_memory_mb(self) -> float:
        """Return peak memory usage in MB since tracking started."""
        return self._peak_memory_mb

    def enumerate_devices(self) -> list[DeviceInfo]:
        """Enumerate all available CUDA devices.

        Returns:
            List of DeviceInfo for each available GPU
        """
        devices = []
        for i in range(self._device_count):
            try:
                props = torch.cuda.get_device_properties(i)
                devices.append(DeviceInfo(
                    index=i,
                    name=props.name,
                    total_memory_mb=props.total_memory / (1024 * 1024),
                    compute_capability=(props.major, props.minor),
                    is_available=True,
                ))
            except Exception as e:
                logger.warning("Failed to query device", device=i, error=str(e))
                devices.append(DeviceInfo(
                    index=i,
                    name="Unknown",
                    total_memory_mb=0,
                    compute_capability=(0, 0),
                    is_available=False,
                ))
        return devices

    def select_device(self, device_index: int = 0) -> torch.device:
        """Select a CUDA device or CPU.

        Args:
            device_index: Device index (0, 1, ...) or -1 for CPU

        Returns:
            Selected torch.device

        Raises:
            ValueError: If device index is invalid
        """
        if device_index < 0:
            # CPU mode
            self._device = torch.device("cpu")
            self._device_info = None
            logger.info("Selected CPU device")
            return self._device

        if not self._cuda_available:
            logger.warning("CUDA not available, falling back to CPU")
            self._device = torch.device("cpu")
            self._device_info = None
            return self._device

        if device_index >= self._device_count:
            raise ValueError(
                f"Invalid device index {device_index}, "
                f"only {self._device_count} devices available"
            )

        # Select CUDA device
        self._device = torch.device(f"cuda:{device_index}")
        torch.cuda.set_device(device_index)

        # Get device info
        props = torch.cuda.get_device_properties(device_index)
        self._device_info = DeviceInfo(
            index=device_index,
            name=props.name,
            total_memory_mb=props.total_memory / (1024 * 1024),
            compute_capability=(props.major, props.minor),
        )

        logger.info("Selected CUDA device", device=str(self._device_info))
        return self._device

    def select_best_device(self, min_memory_mb: float = 4000) -> torch.device:
        """Auto-select the best available device.

        Selects the GPU with the most available memory that meets
        the minimum memory requirement. Falls back to CPU if no
        suitable GPU is found.

        Args:
            min_memory_mb: Minimum required VRAM in MB

        Returns:
            Selected torch.device
        """
        if not self._cuda_available:
            logger.info("No CUDA devices, using CPU")
            return self.select_device(-1)

        devices = self.enumerate_devices()

        # Filter by availability and memory, sort by memory descending
        suitable = [
            d for d in devices
            if d.is_available and d.total_memory_mb >= min_memory_mb
        ]
        suitable.sort(key=lambda d: d.total_memory_mb, reverse=True)

        if not suitable:
            logger.warning(
                "No GPU with sufficient memory, using CPU",
                required_mb=min_memory_mb,
            )
            return self.select_device(-1)

        best = suitable[0]
        logger.info("Auto-selected best device", device=str(best))
        return self.select_device(best.index)

    def get_memory_stats(self) -> MemoryStats | None:
        """Get current memory statistics.

        Returns:
            MemoryStats for current device, or None if using CPU
        """
        if not self._cuda_available or self._device.type != "cuda":
            return None

        device_idx = self._device.index or 0
        props = torch.cuda.get_device_properties(device_idx)

        return MemoryStats(
            allocated_mb=torch.cuda.memory_allocated(device_idx) / (1024 * 1024),
            reserved_mb=torch.cuda.memory_reserved(device_idx) / (1024 * 1024),
            peak_allocated_mb=torch.cuda.max_memory_allocated(device_idx) / (1024 * 1024),
            total_mb=props.total_memory / (1024 * 1024),
        )

    @contextmanager
    def memory_tracking(self) -> Generator[None, None, None]:
        """Context manager to track memory usage.

        Resets peak memory counter on entry and updates peak_memory_mb on exit.

        Example:
            with gpu.memory_tracking():
                # ... operations ...
            print(f"Peak: {gpu.peak_memory_mb:.1f} MB")
        """
        if self._device.type != "cuda":
            self._peak_memory_mb = 0.0
            yield
            return

        device_idx = self._device.index or 0
        torch.cuda.reset_peak_memory_stats(device_idx)
        self._tracking_enabled = True

        try:
            yield
        finally:
            self._peak_memory_mb = (
                torch.cuda.max_memory_allocated(device_idx) / (1024 * 1024)
            )
            self._tracking_enabled = False

    def clear_cache(self) -> None:
        """Clear CUDA cache and run garbage collection.

        Useful for reclaiming memory after large operations.
        """
        gc.collect()
        if self._cuda_available:
            torch.cuda.empty_cache()
            logger.debug("Cleared CUDA cache")

    def get_stream(self, name: str = "default") -> torch.cuda.Stream | None:
        """Get or create a named CUDA stream.

        Args:
            name: Stream identifier

        Returns:
            CUDA stream, or None if using CPU
        """
        if self._device.type != "cuda":
            return None

        if name not in self._streams:
            self._streams[name] = torch.cuda.Stream(device=self._device)
            logger.debug("Created CUDA stream", name=name)

        return self._streams[name]

    @contextmanager
    def stream_context(self, name: str = "default") -> Generator[torch.cuda.Stream | None, None, None]:
        """Context manager for executing in a specific CUDA stream.

        Args:
            name: Stream identifier

        Yields:
            The CUDA stream (or None for CPU)
        """
        stream = self.get_stream(name)
        if stream is None:
            yield None
            return

        with torch.cuda.stream(stream):
            yield stream

    def synchronize(self) -> None:
        """Synchronize all CUDA streams."""
        if self._cuda_available and self._device.type == "cuda":
            torch.cuda.synchronize(self._device)


def handle_oom(
    fallback: Callable[..., Any] | None = None,
    clear_cache: bool = True,
    retry: bool = True,
) -> Callable[[F], F]:
    """Decorator to handle CUDA out-of-memory errors.

    When a CUDA OOM occurs:
    1. Clears CUDA cache (if clear_cache=True)
    2. Runs garbage collection
    3. Retries the operation once (if retry=True)
    4. Calls fallback function (if provided) or re-raises

    Args:
        fallback: Optional fallback function with same signature
        clear_cache: Whether to clear CUDA cache on OOM
        retry: Whether to retry once after cleanup

    Example:
        @handle_oom(retry=True)
        def process_large_image(image: Tensor) -> Tensor:
            return model(image)
    """
    def decorator(func: F) -> F:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            try:
                return func(*args, **kwargs)
            except torch.cuda.OutOfMemoryError as e:
                logger.warning(
                    "CUDA out of memory",
                    function=func.__name__,
                    error=str(e),
                )

                if clear_cache:
                    gc.collect()
                    torch.cuda.empty_cache()
                    logger.info("Cleared CUDA cache after OOM")

                if retry:
                    try:
                        logger.info("Retrying after OOM cleanup", function=func.__name__)
                        return func(*args, **kwargs)
                    except torch.cuda.OutOfMemoryError:
                        logger.error("Retry failed, still out of memory")

                if fallback is not None:
                    logger.info("Using fallback function", fallback=fallback.__name__)
                    return fallback(*args, **kwargs)

                # Re-raise with helpful message
                raise RuntimeError(
                    f"CUDA out of memory in {func.__name__}. "
                    "Try reducing preview_divisor or using configs/fast.yaml"
                ) from e

        return wrapper  # type: ignore

    return decorator


# Global GPU manager instance
_gpu_manager: GPUManager | None = None


def get_gpu_manager() -> GPUManager:
    """Get the global GPU manager instance."""
    global _gpu_manager
    if _gpu_manager is None:
        _gpu_manager = GPUManager()
    return _gpu_manager


def get_device(device_index: int | None = None, auto_select: bool = True) -> torch.device:
    """Convenience function to get a torch device.

    Args:
        device_index: Specific device index, or None for auto-selection
        auto_select: If True and device_index is None, auto-select best GPU

    Returns:
        torch.device for the selected device
    """
    manager = get_gpu_manager()

    if device_index is not None:
        return manager.select_device(device_index)
    elif auto_select:
        return manager.select_best_device()
    else:
        return manager.device
