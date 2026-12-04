"""Tests for core/gpu.py module."""

import pytest
import torch

from l16processor.core.gpu import (
    DeviceInfo,
    GPUManager,
    MemoryStats,
    get_device,
    get_gpu_manager,
    handle_oom,
)


class TestDeviceInfo:
    """Tests for DeviceInfo dataclass."""
    
    def test_creation(self):
        """Test creating DeviceInfo."""
        info = DeviceInfo(
            index=0,
            name="Test GPU",
            total_memory_mb=8192,
            compute_capability=(8, 6),
        )
        
        assert info.index == 0
        assert info.name == "Test GPU"
        assert info.total_memory_mb == 8192
        assert info.compute_capability == (8, 6)
    
    def test_compute_capability_str(self):
        """Test compute capability string format."""
        info = DeviceInfo(
            index=0,
            name="Test GPU",
            total_memory_mb=8192,
            compute_capability=(8, 6),
        )
        assert info.compute_capability_str == "8.6"
    
    def test_str_representation(self):
        """Test string representation."""
        info = DeviceInfo(
            index=0,
            name="NVIDIA RTX 3080",
            total_memory_mb=10240,
            compute_capability=(8, 6),
        )
        s = str(info)
        assert "NVIDIA RTX 3080" in s
        assert "10240" in s
        assert "8.6" in s


class TestMemoryStats:
    """Tests for MemoryStats dataclass."""
    
    def test_free_memory(self):
        """Test free memory calculation."""
        stats = MemoryStats(
            allocated_mb=2048,
            reserved_mb=3000,
            peak_allocated_mb=2500,
            total_mb=10240,
        )
        assert stats.free_mb == 10240 - 3000
    
    def test_utilization(self):
        """Test utilization calculation."""
        stats = MemoryStats(
            allocated_mb=5120,
            reserved_mb=6000,
            peak_allocated_mb=5500,
            total_mb=10240,
        )
        assert stats.utilization == pytest.approx(0.5, rel=0.01)


class TestGPUManager:
    """Tests for GPUManager class."""
    
    def test_initialization(self):
        """Test GPUManager initialization."""
        manager = GPUManager()
        
        # Should initialize without error
        assert manager.device == torch.device("cpu")
        assert manager.device_info is None
    
    def test_cuda_availability(self):
        """Test CUDA availability detection."""
        manager = GPUManager()
        
        # This should match torch's detection
        assert manager.cuda_available == torch.cuda.is_available()
        assert manager.device_count == (torch.cuda.device_count() if torch.cuda.is_available() else 0)
    
    def test_select_cpu(self):
        """Test selecting CPU device."""
        manager = GPUManager()
        device = manager.select_device(-1)
        
        assert device == torch.device("cpu")
        assert manager.device_info is None
    
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_select_cuda_device(self):
        """Test selecting a CUDA device."""
        manager = GPUManager()
        device = manager.select_device(0)
        
        assert device.type == "cuda"
        assert manager.device_info is not None
        assert manager.device_info.index == 0
        assert manager.device_info.total_memory_mb > 0
    
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_enumerate_devices(self):
        """Test enumerating CUDA devices."""
        manager = GPUManager()
        devices = manager.enumerate_devices()
        
        assert len(devices) == manager.device_count
        for device in devices:
            assert isinstance(device, DeviceInfo)
            assert device.name != ""
    
    def test_invalid_device_index(self):
        """Test error on invalid device index."""
        manager = GPUManager()
        
        if manager.cuda_available:
            with pytest.raises(ValueError, match="Invalid device index"):
                manager.select_device(999)
    
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_select_best_device(self):
        """Test auto-selecting best device."""
        manager = GPUManager()
        device = manager.select_best_device(min_memory_mb=1000)
        
        assert device.type == "cuda"
        assert manager.device_info is not None
    
    def test_select_best_device_cpu_fallback(self):
        """Test fallback to CPU when no suitable GPU."""
        manager = GPUManager()
        # Request more memory than any GPU has
        device = manager.select_best_device(min_memory_mb=999999999)
        
        assert device == torch.device("cpu")
    
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_memory_stats(self):
        """Test getting memory statistics."""
        manager = GPUManager()
        manager.select_device(0)
        
        stats = manager.get_memory_stats()
        assert stats is not None
        assert stats.total_mb > 0
        assert stats.allocated_mb >= 0
    
    def test_memory_stats_cpu(self):
        """Test memory stats returns None for CPU."""
        manager = GPUManager()
        manager.select_device(-1)
        
        stats = manager.get_memory_stats()
        assert stats is None
    
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_memory_tracking(self):
        """Test memory tracking context manager."""
        manager = GPUManager()
        manager.select_device(0)
        
        with manager.memory_tracking():
            # Allocate some memory
            tensor = torch.randn(1000, 1000, device=manager.device)
            del tensor
        
        # Peak memory should be recorded
        assert manager.peak_memory_mb > 0
    
    def test_clear_cache(self):
        """Test cache clearing doesn't raise."""
        manager = GPUManager()
        manager.clear_cache()  # Should not raise even on CPU
    
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_stream_management(self):
        """Test CUDA stream creation."""
        manager = GPUManager()
        manager.select_device(0)
        
        stream = manager.get_stream("test")
        assert stream is not None
        
        # Getting same stream name should return same stream
        stream2 = manager.get_stream("test")
        assert stream is stream2
    
    def test_stream_cpu(self):
        """Test stream returns None for CPU."""
        manager = GPUManager()
        manager.select_device(-1)
        
        stream = manager.get_stream("test")
        assert stream is None
    
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_stream_context(self):
        """Test stream context manager."""
        manager = GPUManager()
        manager.select_device(0)
        
        with manager.stream_context("test") as stream:
            assert stream is not None


class TestHandleOOM:
    """Tests for handle_oom decorator."""
    
    def test_normal_execution(self):
        """Test decorator doesn't affect normal execution."""
        @handle_oom()
        def normal_function(x: int) -> int:
            return x * 2
        
        result = normal_function(5)
        assert result == 10
    
    def test_with_fallback(self):
        """Test fallback function is called on OOM."""
        def fallback_fn(x: int) -> int:
            return -1
        
        call_count = 0
        
        @handle_oom(fallback=fallback_fn, retry=False)
        def oom_function(x: int) -> int:
            nonlocal call_count
            call_count += 1
            raise torch.cuda.OutOfMemoryError("Simulated OOM")
        
        result = oom_function(5)
        assert result == -1
        assert call_count == 1  # Should not retry when retry=False


class TestGetDevice:
    """Tests for get_device convenience function."""
    
    def test_get_cpu_device(self):
        """Test getting CPU device explicitly."""
        device = get_device(device_index=-1)
        assert device == torch.device("cpu")
    
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_get_cuda_device(self):
        """Test getting specific CUDA device."""
        device = get_device(device_index=0)
        assert device.type == "cuda"
    
    def test_auto_select(self):
        """Test auto-selection."""
        device = get_device(auto_select=True)
        # Should return either CPU or CUDA based on availability
        assert device.type in ("cpu", "cuda")


class TestGetGPUManager:
    """Tests for get_gpu_manager singleton."""
    
    def test_singleton(self):
        """Test that get_gpu_manager returns same instance."""
        manager1 = get_gpu_manager()
        manager2 = get_gpu_manager()
        
        assert manager1 is manager2
