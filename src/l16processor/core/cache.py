"""Disk cache for intermediate processing results and models.

This module provides a thread-safe LRU disk cache for storing:
- Intermediate processing results (numpy arrays, tensors)
- Downloaded model files
- Demosaiced sensor data for reuse

Usage:
    from l16processor.core.cache import DiskCache, get_cache

    # Quick access via singleton
    cache = get_cache()
    cache.set("my_key", my_array)
    result = cache.get("my_key")

    # Or configure a custom cache
    cache = DiskCache(
        cache_dir="/path/to/cache",
        max_size_gb=10.0,
    )
"""

from __future__ import annotations

import contextlib
import gc
import hashlib
import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from l16processor.core.logging import get_logger

logger = get_logger(__name__)

# Default cache location
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "l16processor"
DEFAULT_MAX_SIZE_GB = 10.0

# File extensions for different data types
NUMPY_EXT = ".npy"
TENSOR_EXT = ".pt"
METADATA_EXT = ".meta.json"


@dataclass
class CacheEntry:
    """Metadata for a cached item.

    Attributes:
        key: Unique cache key
        path: Path to the cached file
        size_bytes: Size of the cached file in bytes
        created_at: Unix timestamp when entry was created
        accessed_at: Unix timestamp when entry was last accessed
        data_type: Type of data ('numpy', 'tensor', 'bytes')
        dtype: NumPy dtype string (for numpy arrays)
        shape: Array shape (for numpy arrays and tensors)
    """

    key: str
    path: Path
    size_bytes: int
    created_at: float
    accessed_at: float
    data_type: str = "numpy"
    dtype: str | None = None
    shape: tuple[int, ...] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to JSON-serializable dictionary."""
        return {
            "key": self.key,
            "path": str(self.path),
            "size_bytes": self.size_bytes,
            "created_at": self.created_at,
            "accessed_at": self.accessed_at,
            "data_type": self.data_type,
            "dtype": self.dtype,
            "shape": list(self.shape) if self.shape else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CacheEntry:
        """Create from dictionary."""
        return cls(
            key=data["key"],
            path=Path(data["path"]),
            size_bytes=data["size_bytes"],
            created_at=data["created_at"],
            accessed_at=data["accessed_at"],
            data_type=data.get("data_type", "numpy"),
            dtype=data.get("dtype"),
            shape=tuple(data["shape"]) if data.get("shape") else None,
        )


@dataclass
class CacheStats:
    """Cache statistics.

    Attributes:
        total_entries: Number of cached items
        total_size_bytes: Total size of all cached items
        max_size_bytes: Maximum allowed cache size
        hits: Number of cache hits
        misses: Number of cache misses
        evictions: Number of items evicted
    """

    total_entries: int = 0
    total_size_bytes: int = 0
    max_size_bytes: int = 0
    hits: int = 0
    misses: int = 0
    evictions: int = 0

    @property
    def total_size_mb(self) -> float:
        """Total size in megabytes."""
        return self.total_size_bytes / (1024 * 1024)

    @property
    def max_size_mb(self) -> float:
        """Maximum size in megabytes."""
        return self.max_size_bytes / (1024 * 1024)

    @property
    def utilization(self) -> float:
        """Cache utilization as fraction (0-1)."""
        if self.max_size_bytes == 0:
            return 0.0
        return self.total_size_bytes / self.max_size_bytes

    @property
    def hit_rate(self) -> float:
        """Cache hit rate as fraction (0-1)."""
        total = self.hits + self.misses
        if total == 0:
            return 0.0
        return self.hits / total


def generate_cache_key(*args: Any, **kwargs: Any) -> str:
    """Generate a unique cache key from arguments.

    Creates a SHA256 hash from the string representation of all arguments.
    Useful for caching function results based on input parameters.

    Args:
        *args: Positional arguments to include in key
        **kwargs: Keyword arguments to include in key

    Returns:
        Hexadecimal SHA256 hash string (64 characters)

    Example:
        key = generate_cache_key("image.lri", sensor_id=5, width=4160)
    """
    # Build a string representation of all arguments
    parts = [repr(arg) for arg in args]
    parts.extend(f"{k}={repr(v)}" for k, v in sorted(kwargs.items()))
    key_string = "|".join(parts)

    # Hash it
    return hashlib.sha256(key_string.encode()).hexdigest()


def generate_file_key(path: Path | str, *extra: Any) -> str:
    """Generate a cache key based on file path and modification time.

    Args:
        path: Path to the file
        *extra: Additional values to include in key

    Returns:
        Cache key that changes when the file is modified
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    stat = path.stat()
    return generate_cache_key(
        str(path.resolve()),
        stat.st_size,
        stat.st_mtime,
        *extra,
    )


class DiskCache:
    """Thread-safe LRU disk cache for numpy arrays and tensors.

    Features:
    - Automatic LRU eviction when size limit is exceeded
    - Thread-safe access with locking
    - Support for numpy arrays and PyTorch tensors
    - Persistence across sessions via metadata file

    Example:
        cache = DiskCache(max_size_gb=5.0)

        # Store a numpy array
        cache.set("my_array", np.random.randn(1000, 1000))

        # Retrieve it
        array = cache.get("my_array")

        # Check if exists
        if cache.exists("my_array"):
            ...

        # Delete
        cache.delete("my_array")
    """

    def __init__(
        self,
        cache_dir: Path | str | None = None,
        max_size_gb: float = DEFAULT_MAX_SIZE_GB,
        auto_evict: bool = True,
    ) -> None:
        """Initialize disk cache.

        Args:
            cache_dir: Directory for cache files. Defaults to ~/.cache/l16processor
            max_size_gb: Maximum cache size in gigabytes
            auto_evict: Automatically evict old entries when size limit exceeded
        """
        self._cache_dir = Path(cache_dir) if cache_dir else DEFAULT_CACHE_DIR
        self._max_size_bytes = int(max_size_gb * 1024 * 1024 * 1024)
        self._auto_evict = auto_evict

        # Thread safety
        self._lock = threading.RLock()

        # In-memory index of cache entries
        self._entries: dict[str, CacheEntry] = {}

        # Statistics
        self._hits = 0
        self._misses = 0
        self._evictions = 0

        # Initialize cache
        self._init_cache_dir()
        self._load_index()

    def _init_cache_dir(self) -> None:
        """Create cache directory structure."""
        self._cache_dir.mkdir(parents=True, exist_ok=True)

        # Create subdirectories
        (self._cache_dir / "data").mkdir(exist_ok=True)
        (self._cache_dir / "models").mkdir(exist_ok=True)

        logger.debug("Initialized cache directory", path=str(self._cache_dir))

    def _index_path(self) -> Path:
        """Path to the cache index file."""
        return self._cache_dir / "index.json"

    def _load_index(self) -> None:
        """Load cache index from disk."""
        index_path = self._index_path()
        if not index_path.exists():
            return

        try:
            with open(index_path) as f:
                data = json.load(f)

            for entry_data in data.get("entries", []):
                entry = CacheEntry.from_dict(entry_data)
                # Verify file still exists
                if entry.path.exists():
                    self._entries[entry.key] = entry
                else:
                    logger.debug("Removing stale cache entry", key=entry.key)

            logger.debug(
                "Loaded cache index",
                entries=len(self._entries),
            )

        except (json.JSONDecodeError, KeyError) as e:
            logger.warning("Failed to load cache index", error=str(e))
            self._entries = {}

    def _save_index(self) -> None:
        """Save cache index to disk."""
        data = {
            "entries": [entry.to_dict() for entry in self._entries.values()],
            "updated_at": time.time(),
        }

        index_path = self._index_path()
        try:
            with open(index_path, "w") as f:
                json.dump(data, f, indent=2)
        except OSError as e:
            logger.warning("Failed to save cache index", error=str(e))

    def _data_path(self, key: str, data_type: str = "numpy") -> Path:
        """Get the file path for a cache key."""
        ext = NUMPY_EXT if data_type == "numpy" else TENSOR_EXT
        return self._cache_dir / "data" / f"{key}{ext}"

    @property
    def cache_dir(self) -> Path:
        """Get the cache directory path."""
        return self._cache_dir

    @property
    def max_size_bytes(self) -> int:
        """Get maximum cache size in bytes."""
        return self._max_size_bytes

    def get_stats(self) -> CacheStats:
        """Get cache statistics."""
        with self._lock:
            total_size = sum(e.size_bytes for e in self._entries.values())
            return CacheStats(
                total_entries=len(self._entries),
                total_size_bytes=total_size,
                max_size_bytes=self._max_size_bytes,
                hits=self._hits,
                misses=self._misses,
                evictions=self._evictions,
            )

    def exists(self, key: str) -> bool:
        """Check if a key exists in the cache.

        Args:
            key: Cache key to check

        Returns:
            True if key exists and file is valid
        """
        with self._lock:
            if key not in self._entries:
                return False
            entry = self._entries[key]
            return entry.path.exists()

    def get(
        self,
        key: str,
        default: np.ndarray | None = None,
    ) -> np.ndarray | None:
        """Get a numpy array from the cache.

        Args:
            key: Cache key
            default: Value to return if key not found

        Returns:
            Cached numpy array, or default if not found
        """
        with self._lock:
            if key not in self._entries:
                self._misses += 1
                return default

            entry = self._entries[key]
            if not entry.path.exists():
                # File was deleted externally
                del self._entries[key]
                self._save_index()
                self._misses += 1
                return default

            try:
                data = np.load(entry.path, allow_pickle=False)

                # Update access time
                entry.accessed_at = time.time()
                self._hits += 1

                logger.debug("Cache hit", key=key)
                return data

            except Exception as e:
                logger.warning("Failed to load cached data", key=key, error=str(e))
                self._misses += 1
                return default

    def get_tensor(self, key: str) -> Any:
        """Get a PyTorch tensor from the cache.

        Args:
            key: Cache key

        Returns:
            Cached tensor, or None if not found

        Note:
            Requires PyTorch to be installed.
        """
        import torch

        with self._lock:
            if key not in self._entries:
                self._misses += 1
                return None

            entry = self._entries[key]
            if entry.data_type != "tensor":
                return None

            if not entry.path.exists():
                del self._entries[key]
                self._save_index()
                self._misses += 1
                return None

            try:
                data = torch.load(entry.path, weights_only=True)
                entry.accessed_at = time.time()
                self._hits += 1
                return data

            except Exception as e:
                logger.warning("Failed to load cached tensor", key=key, error=str(e))
                self._misses += 1
                return None

    def set(
        self,
        key: str,
        data: np.ndarray,
        evict_if_needed: bool | None = None,
    ) -> bool:
        """Store a numpy array in the cache.

        Args:
            key: Cache key
            data: Numpy array to cache
            evict_if_needed: Whether to evict old entries if needed.
                           Defaults to auto_evict setting.

        Returns:
            True if successfully cached
        """
        if evict_if_needed is None:
            evict_if_needed = self._auto_evict

        with self._lock:
            path = self._data_path(key, "numpy")

            try:
                # Save array
                np.save(path, data, allow_pickle=False)
                size = path.stat().st_size

                # Check size limit
                current_size = sum(e.size_bytes for e in self._entries.values())
                if current_size + size > self._max_size_bytes:
                    if evict_if_needed:
                        self._evict_until_fits(size)
                    else:
                        path.unlink()
                        return False

                # Create entry
                now = time.time()
                entry = CacheEntry(
                    key=key,
                    path=path,
                    size_bytes=size,
                    created_at=now,
                    accessed_at=now,
                    data_type="numpy",
                    dtype=str(data.dtype),
                    shape=data.shape,
                )

                self._entries[key] = entry
                self._save_index()

                logger.debug(
                    "Cached array",
                    key=key,
                    shape=data.shape,
                    size_mb=size / (1024 * 1024),
                )
                return True

            except Exception as e:
                logger.warning("Failed to cache data", key=key, error=str(e))
                if path.exists():
                    path.unlink()
                return False

    def set_tensor(
        self,
        key: str,
        tensor: Any,
        evict_if_needed: bool | None = None,
    ) -> bool:
        """Store a PyTorch tensor in the cache.

        Args:
            key: Cache key
            tensor: PyTorch tensor to cache
            evict_if_needed: Whether to evict old entries if needed

        Returns:
            True if successfully cached
        """
        import torch

        if evict_if_needed is None:
            evict_if_needed = self._auto_evict

        with self._lock:
            path = self._data_path(key, "tensor")

            try:
                torch.save(tensor, path)
                size = path.stat().st_size

                current_size = sum(e.size_bytes for e in self._entries.values())
                if current_size + size > self._max_size_bytes:
                    if evict_if_needed:
                        self._evict_until_fits(size)
                    else:
                        path.unlink()
                        return False

                now = time.time()
                entry = CacheEntry(
                    key=key,
                    path=path,
                    size_bytes=size,
                    created_at=now,
                    accessed_at=now,
                    data_type="tensor",
                    dtype=str(tensor.dtype),
                    shape=tuple(tensor.shape),
                )

                self._entries[key] = entry
                self._save_index()
                return True

            except Exception as e:
                logger.warning("Failed to cache tensor", key=key, error=str(e))
                if path.exists():
                    path.unlink()
                return False

    def delete(self, key: str) -> bool:
        """Delete an entry from the cache.

        Args:
            key: Cache key to delete

        Returns:
            True if entry was deleted
        """
        with self._lock:
            if key not in self._entries:
                return False

            entry = self._entries[key]

            try:
                if entry.path.exists():
                    entry.path.unlink()
            except OSError:
                pass

            del self._entries[key]
            self._save_index()

            logger.debug("Deleted cache entry", key=key)
            return True

    def _evict_until_fits(self, required_bytes: int) -> int:
        """Evict oldest entries until there's room for new data.

        Args:
            required_bytes: Bytes needed for new entry

        Returns:
            Number of entries evicted
        """
        current_size = sum(e.size_bytes for e in self._entries.values())
        target_size = self._max_size_bytes - required_bytes

        if current_size <= target_size:
            return 0

        # Sort by access time (oldest first)
        sorted_entries = sorted(
            self._entries.values(),
            key=lambda e: e.accessed_at,
        )

        evicted = 0
        for entry in sorted_entries:
            if current_size <= target_size:
                break

            try:
                if entry.path.exists():
                    entry.path.unlink()
            except OSError:
                pass

            current_size -= entry.size_bytes
            del self._entries[entry.key]
            evicted += 1
            self._evictions += 1

            logger.debug("Evicted cache entry", key=entry.key)

        self._save_index()
        return evicted

    def clear(self) -> int:
        """Clear all cached data.

        Returns:
            Number of entries cleared
        """
        with self._lock:
            count = len(self._entries)

            # Delete all data files
            data_dir = self._cache_dir / "data"
            if data_dir.exists():
                for f in data_dir.iterdir():
                    with contextlib.suppress(OSError):
                        f.unlink()

            self._entries.clear()
            self._save_index()

            # Force garbage collection
            gc.collect()

            logger.info("Cleared cache", entries=count)
            return count

    def prune_orphans(self) -> int:
        """Remove cache files not in the index.

        Returns:
            Number of orphan files removed
        """
        with self._lock:
            indexed_paths = {e.path for e in self._entries.values()}
            data_dir = self._cache_dir / "data"

            removed = 0
            for f in data_dir.iterdir():
                if f not in indexed_paths:
                    try:
                        f.unlink()
                        removed += 1
                    except OSError:
                        pass

            if removed > 0:
                logger.info("Pruned orphan cache files", count=removed)

            return removed

    def get_size(self) -> int:
        """Get total size of cached data in bytes."""
        with self._lock:
            return sum(e.size_bytes for e in self._entries.values())


# Singleton instance
_cache_instance: DiskCache | None = None
_cache_lock = threading.Lock()


def get_cache(
    cache_dir: Path | str | None = None,
    max_size_gb: float | None = None,
) -> DiskCache:
    """Get the singleton cache instance.

    Args:
        cache_dir: Override default cache directory (only used on first call)
        max_size_gb: Override default max size (only used on first call)

    Returns:
        Shared DiskCache instance
    """
    global _cache_instance

    with _cache_lock:
        if _cache_instance is None:
            _cache_instance = DiskCache(
                cache_dir=cache_dir,
                max_size_gb=max_size_gb or DEFAULT_MAX_SIZE_GB,
            )
        return _cache_instance


def reset_cache() -> None:
    """Reset the singleton cache instance.

    Useful for testing or reconfiguration.
    """
    global _cache_instance

    with _cache_lock:
        _cache_instance = None
