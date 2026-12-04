import pytest
import torch
import numpy as np
import cv2
import kornia
from l16processor.fusion.cuda_fusion import (
    FusionConfig,
    rgb_to_ycbcr_cuda,
    ycbcr_to_rgb_cuda,
    color_match_cuda,
    warp_perspective_cuda,
    _to_tensor,
    _to_numpy,
    fuse_images_union_cuda
)

@pytest.fixture
def device():
    return "cuda" if torch.cuda.is_available() else "cpu"

def test_color_conversions_cuda(device):
    # Create a simple RGB tensor
    rgb = torch.rand((1, 3, 64, 64), device=device)
    
    # RGB -> YCbCr
    ycbcr = rgb_to_ycbcr_cuda(rgb)
    assert ycbcr.shape == rgb.shape
    
    # YCbCr -> RGB
    reconstructed_rgb = ycbcr_to_rgb_cuda(ycbcr)
    assert reconstructed_rgb.shape == rgb.shape
    
    # Check if reconstruction is close to original
    torch.testing.assert_close(rgb, reconstructed_rgb, atol=1e-3, rtol=1e-3)

def test_color_match_cuda(device):
    ref = torch.ones((1, 3, 64, 64), device=device) * 0.5
    src = torch.ones((1, 3, 64, 64), device=device) * 0.8
    
    matched = color_match_cuda(src, ref)
    
    # Mean of matched should be close to mean of ref (0.5)
    assert torch.abs(matched.mean() - 0.5) < 1e-2

def test_warp_perspective_cuda(device):
    img = torch.zeros((1, 3, 64, 64), device=device)
    img[:, :, 10:20, 10:20] = 1.0
    
    # Translation matrix (shift by 5 pixels)
    H = torch.tensor([[1, 0, 5], [0, 1, 5], [0, 0, 1]], device=device, dtype=torch.float32).unsqueeze(0)
    
    warped = warp_perspective_cuda(img, H, (64, 64))
    
    # Check if the square has moved
    assert float(img[0, 0, 10, 10]) == pytest.approx(1.0, abs=1e-5)
    assert float(warped[0, 0, 10, 10]) == pytest.approx(0.0, abs=1e-5)
    assert float(warped[0, 0, 15, 15]) == pytest.approx(1.0, abs=1e-5)

@pytest.mark.skipif(not torch.cuda.is_available(), reason="LoFTR requires CUDA for practical use in tests")
def test_loftr_matching():
    config = FusionConfig(feature_detector="loftr", device="cuda")
    img1 = np.random.rand(256, 256, 3).astype(np.float32)
    img2 = np.random.rand(256, 256, 3).astype(np.float32)
    
    # This might fail on random noise, but we just want to see if it runs
    try:
        from l16processor.fusion.cuda_fusion import _detect_and_match_loftr
        pts1, pts2 = _detect_and_match_loftr(img1, img2, config)
    except Exception as e:
        pytest.fail(f"LoFTR matching failed to run: {e}")

def test_fuse_images_union_cuda_basic(device):
    config = FusionConfig(device=device, feature_detector="orb") # Use orb for fast test
    img1 = np.zeros((100, 100, 3), dtype=np.float32)
    img1[20:40, 20:40, :] = 1.0
    
    img2 = np.zeros((100, 100, 3), dtype=np.float32)
    img2[20:40, 20:40, :] = 1.0 # Identical for simple alignment
    
    result = fuse_images_union_cuda([img1, img2], config)
    assert result.shape[0] >= 100
    assert result.shape[1] >= 100
    assert result.max() > 0.5
