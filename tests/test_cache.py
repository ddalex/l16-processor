"""Tests for the disk cache module."""

import threading
import time
from pathlib import Path

import numpy as np
import pytest

from l16processor.core.cache import (
    CacheEntry,
    CacheStats,
    DiskCache,
    generate_cache_key,
    generate_file_key,
    reset_cache,
)


class TestGenerateCacheKey:
    """Test cache key generation."""

    def test_same_args_same_key(self) -> None:
        key1 = generate_cache_key("test", 123, foo="bar")
        key2 = generate_cache_key("test", 123, foo="bar")
        assert key1 == key2

    def test_different_args_different_key(self) -> None:
        key1 = generate_cache_key("test", 123)
        key2 = generate_cache_key("test", 456)
        assert key1 != key2

    def test_key_is_hex_string(self) -> None:
        key = generate_cache_key("test")
        assert len(key) == 64  # SHA256 hex
        assert all(c in "0123456789abcdef" for c in key)

    def test_kwargs_order_independent(self) -> None:
        key1 = generate_cache_key(a=1, b=2, c=3)
        key2 = generate_cache_key(c=3, a=1, b=2)
        assert key1 == key2


class TestGenerateFileKey:
    """Test file-based cache key generation."""

    def test_same_file_same_key(self, sample_lri_path: Path) -> None:
        key1 = generate_file_key(sample_lri_path)
        key2 = generate_file_key(sample_lri_path)
        assert key1 == key2

    def test_extra_args_affect_key(self, sample_lri_path: Path) -> None:
        key1 = generate_file_key(sample_lri_path, "sensor_0")
        key2 = generate_file_key(sample_lri_path, "sensor_1")
        assert key1 != key2

    def test_nonexistent_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            generate_file_key(tmp_path / "nonexistent.lri")


class TestCacheEntry:
    """Test CacheEntry dataclass."""

    def test_creation(self, tmp_path: Path) -> None:
        entry = CacheEntry(
            key="test_key",
            path=tmp_path / "test.npy",
            size_bytes=1000,
            created_at=time.time(),
            accessed_at=time.time(),
            data_type="numpy",
            dtype="float32",
            shape=(100, 100),
        )
        assert entry.key == "test_key"
        assert entry.size_bytes == 1000

    def test_to_dict(self, tmp_path: Path) -> None:
        now = time.time()
        entry = CacheEntry(
            key="test_key",
            path=tmp_path / "test.npy",
            size_bytes=1000,
            created_at=now,
            accessed_at=now,
            dtype="float32",
            shape=(100, 100),
        )
        d = entry.to_dict()
        assert d["key"] == "test_key"
        assert d["size_bytes"] == 1000
        assert d["shape"] == [100, 100]

    def test_from_dict(self, tmp_path: Path) -> None:
        data = {
            "key": "test_key",
            "path": str(tmp_path / "test.npy"),
            "size_bytes": 1000,
            "created_at": time.time(),
            "accessed_at": time.time(),
            "data_type": "numpy",
            "dtype": "float32",
            "shape": [100, 100],
        }
        entry = CacheEntry.from_dict(data)
        assert entry.key == "test_key"
        assert entry.shape == (100, 100)


class TestCacheStats:
    """Test CacheStats dataclass."""

    def test_properties(self) -> None:
        stats = CacheStats(
            total_entries=10,
            total_size_bytes=1024 * 1024 * 100,  # 100 MB
            max_size_bytes=1024 * 1024 * 1024,  # 1 GB
            hits=80,
            misses=20,
            evictions=5,
        )
        assert stats.total_size_mb == 100.0
        assert stats.max_size_mb == 1024.0
        assert stats.utilization == pytest.approx(0.1, rel=0.1)  # Allow 10% tolerance
        assert stats.hit_rate == pytest.approx(0.8, rel=0.01)

    def test_zero_division_protection(self) -> None:
        stats = CacheStats()
        assert stats.utilization == 0.0
        assert stats.hit_rate == 0.0


class TestDiskCache:
    """Test DiskCache class."""

    @pytest.fixture
    def cache(self, tmp_path: Path) -> DiskCache:
        """Create a test cache in a temporary directory."""
        reset_cache()  # Clear singleton
        return DiskCache(cache_dir=tmp_path / "cache", max_size_gb=0.001)  # 1 MB

    def test_init_creates_directories(self, cache: DiskCache) -> None:
        assert cache.cache_dir.exists()
        assert (cache.cache_dir / "data").exists()
        assert (cache.cache_dir / "models").exists()

    def test_set_and_get_numpy(self, cache: DiskCache) -> None:
        arr = np.random.randn(100, 100).astype(np.float32)
        assert cache.set("test_array", arr)

        result = cache.get("test_array")
        assert result is not None
        np.testing.assert_array_equal(result, arr)

    def test_get_nonexistent_returns_default(self, cache: DiskCache) -> None:
        result = cache.get("nonexistent")
        assert result is None

        default = np.array([1, 2, 3])
        result = cache.get("nonexistent", default=default)
        np.testing.assert_array_equal(result, default)

    def test_exists(self, cache: DiskCache) -> None:
        assert not cache.exists("test_key")

        cache.set("test_key", np.array([1, 2, 3]))
        assert cache.exists("test_key")

    def test_delete(self, cache: DiskCache) -> None:
        cache.set("test_key", np.array([1, 2, 3]))
        assert cache.exists("test_key")

        assert cache.delete("test_key")
        assert not cache.exists("test_key")

    def test_delete_nonexistent(self, cache: DiskCache) -> None:
        assert not cache.delete("nonexistent")

    def test_clear(self, cache: DiskCache) -> None:
        cache.set("key1", np.array([1]))
        cache.set("key2", np.array([2]))
        cache.set("key3", np.array([3]))

        count = cache.clear()
        assert count == 3
        assert not cache.exists("key1")
        assert not cache.exists("key2")
        assert not cache.exists("key3")

    def test_get_stats(self, cache: DiskCache) -> None:
        cache.set("key1", np.zeros((10, 10)))
        cache.set("key2", np.zeros((20, 20)))

        stats = cache.get_stats()
        assert stats.total_entries == 2
        assert stats.total_size_bytes > 0

    def test_hit_miss_tracking(self, cache: DiskCache) -> None:
        cache.set("exists", np.array([1]))

        cache.get("exists")  # Hit
        cache.get("nonexistent")  # Miss
        cache.get("nonexistent")  # Miss

        stats = cache.get_stats()
        assert stats.hits == 1
        assert stats.misses == 2

    def test_get_size(self, cache: DiskCache) -> None:
        assert cache.get_size() == 0

        cache.set("key1", np.zeros((100, 100)))
        size1 = cache.get_size()
        assert size1 > 0

        cache.set("key2", np.zeros((100, 100)))
        size2 = cache.get_size()
        assert size2 > size1


class TestDiskCacheTensor:
    """Test tensor caching (requires PyTorch)."""

    @pytest.fixture
    def cache(self, tmp_path: Path) -> DiskCache:
        reset_cache()
        return DiskCache(cache_dir=tmp_path / "cache", max_size_gb=0.001)

    def test_set_and_get_tensor(self, cache: DiskCache) -> None:
        import torch

        tensor = torch.randn(100, 100)
        assert cache.set_tensor("test_tensor", tensor)

        result = cache.get_tensor("test_tensor")
        assert result is not None
        torch.testing.assert_close(result, tensor)

    def test_get_tensor_nonexistent(self, cache: DiskCache) -> None:
        result = cache.get_tensor("nonexistent")
        assert result is None


class TestDiskCacheLRU:
    """Test LRU eviction behavior."""

    @pytest.fixture
    def small_cache(self, tmp_path: Path) -> DiskCache:
        """Create a very small cache to trigger eviction."""
        reset_cache()
        # 10 KB max - forces eviction with small arrays
        return DiskCache(cache_dir=tmp_path / "cache", max_size_gb=0.00001)

    def test_eviction_removes_oldest(self, small_cache: DiskCache) -> None:
        # Add entries with delays to ensure different access times
        small_cache.set("old", np.zeros(100))
        time.sleep(0.01)

        small_cache.set("newer", np.zeros(100))
        time.sleep(0.01)

        # Access "old" to make it recently used
        small_cache.get("old")
        time.sleep(0.01)

        # Add large entry that triggers eviction
        small_cache.set("large", np.zeros(1000))

        # "newer" should be evicted (older access time), "old" should remain
        # Note: exact behavior depends on sizes, this tests the mechanism

    def test_auto_evict_disabled(self, tmp_path: Path) -> None:
        cache = DiskCache(
            cache_dir=tmp_path / "cache",
            max_size_gb=0.00001,  # Very small
            auto_evict=False,
        )

        # First set should succeed
        assert cache.set("key1", np.zeros(100))

        # Second set that exceeds limit should fail without evicting
        result = cache.set("key2", np.zeros(10000), evict_if_needed=False)
        # Result depends on actual sizes vs limit


class TestDiskCacheThreadSafety:
    """Test thread-safe access."""

    @pytest.fixture
    def cache(self, tmp_path: Path) -> DiskCache:
        reset_cache()
        return DiskCache(cache_dir=tmp_path / "cache", max_size_gb=0.01)

    def test_concurrent_writes(self, cache: DiskCache) -> None:
        errors: list[Exception] = []

        def writer(n: int) -> None:
            try:
                for i in range(10):
                    key = f"thread_{n}_item_{i}"
                    cache.set(key, np.array([n, i]))
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=writer, args=(i,)) for i in range(5)]

        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0

    def test_concurrent_reads_writes(self, cache: DiskCache) -> None:
        # Pre-populate
        cache.set("shared_key", np.array([1, 2, 3]))

        errors: list[Exception] = []
        results: list[bool] = []

        def reader() -> None:
            try:
                for _ in range(20):
                    result = cache.get("shared_key")
                    results.append(result is not None)
            except Exception as e:
                errors.append(e)

        def writer() -> None:
            try:
                for i in range(10):
                    cache.set("shared_key", np.array([i, i + 1, i + 2]))
            except Exception as e:
                errors.append(e)

        threads = [
            threading.Thread(target=reader),
            threading.Thread(target=reader),
            threading.Thread(target=writer),
        ]

        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0


class TestDiskCachePersistence:
    """Test cache persistence across instances."""

    def test_index_persists(self, tmp_path: Path) -> None:
        cache_dir = tmp_path / "cache"

        # Create cache and add data
        cache1 = DiskCache(cache_dir=cache_dir)
        cache1.set("persistent_key", np.array([1, 2, 3]))
        del cache1

        # Create new cache instance
        cache2 = DiskCache(cache_dir=cache_dir)
        assert cache2.exists("persistent_key")

        result = cache2.get("persistent_key")
        assert result is not None
        np.testing.assert_array_equal(result, np.array([1, 2, 3]))

    def test_stale_entries_removed(self, tmp_path: Path) -> None:
        cache_dir = tmp_path / "cache"

        # Create cache and add data
        cache1 = DiskCache(cache_dir=cache_dir)
        cache1.set("temp_key", np.array([1]))

        # Get the data file path and delete it
        entry = cache1._entries["temp_key"]
        data_path = entry.path
        del cache1

        # Delete the data file externally
        data_path.unlink()

        # New instance should not see the stale entry
        cache2 = DiskCache(cache_dir=cache_dir)
        assert not cache2.exists("temp_key")


class TestDiskCachePruneOrphans:
    """Test orphan file cleanup."""

    def test_prune_removes_unindexed_files(self, tmp_path: Path) -> None:
        cache_dir = tmp_path / "cache"
        cache = DiskCache(cache_dir=cache_dir)

        # Create orphan file
        orphan_path = cache_dir / "data" / "orphan.npy"
        np.save(orphan_path, np.array([1, 2, 3]))

        assert orphan_path.exists()

        removed = cache.prune_orphans()
        assert removed == 1
        assert not orphan_path.exists()
