"""Image alignment using optical flow.

This module provides image alignment and warping using optical flow
estimation with RAFT and other flow networks.

Usage:
    from l16processor.fusion.alignment import FlowAligner

    aligner = FlowAligner()
    warped = aligner.warp_to_reference(source, reference)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray

from l16processor.core.logging import get_logger
from l16processor.core.types import CameraParams, DepthMap
from l16processor.models.loader import LoadedModel, ModelLoader
from l16processor.models.zoo import ModelInfo, ModelType, get_model_info

logger = get_logger(__name__)


@dataclass
class FlowField:
    """Optical flow field.

    Attributes:
        flow: Flow vectors (H, W, 2), where flow[y, x] = (dx, dy)
        confidence: Optional confidence map (H, W)
        source_sensor_id: Source sensor ID
        target_sensor_id: Target sensor ID
    """

    flow: NDArray[np.float32]
    confidence: NDArray[np.float32] | None = None
    source_sensor_id: int | None = None
    target_sensor_id: int | None = None

    @property
    def shape(self) -> tuple[int, int]:
        """Return (H, W) of flow field."""
        return (self.flow.shape[0], self.flow.shape[1])


@dataclass
class FlowConfig:
    """Configuration for optical flow estimation.

    Attributes:
        model_name: Flow model to use
        iterations: Number of refinement iterations (for iterative models)
        input_size: Resize input to this size
        device: Inference device
        half_precision: Use FP16
    """

    model_name: str = "raft-things"
    iterations: int = 20
    input_size: tuple[int, int] | None = None
    device: str = "cuda"
    half_precision: bool = False


class OpticalFlowEstimator:
    """Estimate optical flow between image pairs.

    Uses RAFT or other flow networks for dense correspondence.
    """

    def __init__(self, config: FlowConfig | None = None) -> None:
        """Initialize flow estimator.

        Args:
            config: Flow estimation configuration
        """
        self.config = config or FlowConfig()
        self._model: LoadedModel | None = None
        self._model_info: ModelInfo | None = None
        self._device = torch.device(self.config.device)

    def load_model(self) -> None:
        """Load the flow estimation model."""
        if self._model is not None:
            return

        self._model_info = get_model_info(self.config.model_name)
        if self._model_info is None:
            raise ValueError(f"Unknown model: {self.config.model_name}")

        if self._model_info.model_type != ModelType.FLOW:
            raise ValueError(
                f"Model {self.config.model_name} is not a flow model"
            )

        logger.info("Loading flow model", model=self.config.model_name)

        loader = ModelLoader(
            device=self._device,
            half_precision=self.config.half_precision,
        )

        self._model = loader.load_from_info(self._model_info)
        logger.info("Flow model loaded")

    def unload_model(self) -> None:
        """Unload model to free memory."""
        if self._model is not None:
            del self._model
            self._model = None
            torch.cuda.empty_cache()

    @property
    def model(self) -> LoadedModel:
        """Get loaded model."""
        if self._model is None:
            self.load_model()
        return self._model  # type: ignore

    def preprocess(
        self,
        image: NDArray[np.float32],
    ) -> torch.Tensor:
        """Preprocess image for flow model.

        Args:
            image: RGB image (H, W, 3), values in [0, 1]

        Returns:
            Tensor (1, 3, H, W)
        """
        tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).float()

        # Resize if needed
        if self.config.input_size is not None:
            tensor = F.interpolate(
                tensor,
                size=self.config.input_size,
                mode="bilinear",
                align_corners=False,
            )

        # Scale to [0, 255] range expected by RAFT
        tensor = tensor * 255.0

        return tensor.to(self._device)

    def estimate(
        self,
        source: NDArray[np.float32],
        target: NDArray[np.float32],
        source_sensor_id: int | None = None,
        target_sensor_id: int | None = None,
    ) -> FlowField:
        """Estimate optical flow from source to target.

        Args:
            source: Source image (H, W, 3)
            target: Target image (H, W, 3)
            source_sensor_id: Optional source sensor ID
            target_sensor_id: Optional target sensor ID

        Returns:
            FlowField with flow vectors
        """
        orig_h, orig_w = source.shape[:2]

        # Preprocess
        source_t = self.preprocess(source)
        target_t = self.preprocess(target)

        if self.config.half_precision:
            source_t = source_t.half()
            target_t = target_t.half()

        # Run model
        with torch.no_grad():
            output = self.model.module(
                source_t,
                target_t,
                iters=self.config.iterations,
                test_mode=True,
            )

        # Handle output format
        if isinstance(output, (list, tuple)):
            flow_tensor = output[-1]  # Final flow
        else:
            flow_tensor = output

        # Remove batch dimension
        if flow_tensor.ndim == 4:
            flow_tensor = flow_tensor.squeeze(0)  # (2, H, W)

        # Resize to original size
        if flow_tensor.shape[1:] != (orig_h, orig_w):
            flow_tensor = flow_tensor.unsqueeze(0)
            flow_tensor = F.interpolate(
                flow_tensor,
                size=(orig_h, orig_w),
                mode="bilinear",
                align_corners=False,
            )

            # Scale flow by resize ratio
            if self.config.input_size:
                scale_h = orig_h / self.config.input_size[0]
                scale_w = orig_w / self.config.input_size[1]
                flow_tensor[:, 0] *= scale_w
                flow_tensor[:, 1] *= scale_h

            flow_tensor = flow_tensor.squeeze(0)

        # Convert to (H, W, 2) numpy array
        flow_np = flow_tensor.permute(1, 2, 0).cpu().numpy().astype(np.float32)

        return FlowField(
            flow=flow_np,
            source_sensor_id=source_sensor_id,
            target_sensor_id=target_sensor_id,
        )

    def estimate_bidirectional(
        self,
        image1: NDArray[np.float32],
        image2: NDArray[np.float32],
    ) -> tuple[FlowField, FlowField]:
        """Estimate bidirectional flow.

        Args:
            image1: First image
            image2: Second image

        Returns:
            Tuple of (flow_1_to_2, flow_2_to_1)
        """
        flow_12 = self.estimate(image1, image2)
        flow_21 = self.estimate(image2, image1)
        return flow_12, flow_21


def warp_with_flow(
    image: NDArray[np.float32],
    flow: FlowField | NDArray[np.float32],
    mode: Literal["bilinear", "nearest"] = "bilinear",
) -> NDArray[np.float32]:
    """Warp image using optical flow.

    Args:
        image: Image to warp (H, W, C)
        flow: Flow field (H, W, 2) or FlowField object
        mode: Interpolation mode

    Returns:
        Warped image
    """
    if isinstance(flow, FlowField):
        flow_arr = flow.flow
    else:
        flow_arr = flow

    h, w = image.shape[:2]

    # Create sampling grid
    y_coords = np.arange(h, dtype=np.float32)
    x_coords = np.arange(w, dtype=np.float32)
    xx, yy = np.meshgrid(x_coords, y_coords)

    # Add flow to get source coordinates
    src_x = xx + flow_arr[:, :, 0]
    src_y = yy + flow_arr[:, :, 1]

    # Convert to torch for grid_sample
    image_t = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0)

    # Normalize grid to [-1, 1]
    grid_x = 2.0 * src_x / (w - 1) - 1.0
    grid_y = 2.0 * src_y / (h - 1) - 1.0
    grid = torch.stack(
        [torch.from_numpy(grid_x), torch.from_numpy(grid_y)],
        dim=-1,
    ).unsqueeze(0)

    # Warp
    mode_str = mode
    warped = F.grid_sample(
        image_t,
        grid,
        mode=mode_str,
        padding_mode="border",
        align_corners=True,
    )

    return warped.squeeze(0).permute(1, 2, 0).numpy().astype(np.float32)


def warp_with_depth(
    image: NDArray[np.float32],
    depth: DepthMap,
    source_params: CameraParams,
    target_params: CameraParams,
) -> NDArray[np.float32]:
    """Warp image using depth and camera parameters.

    Projects source image to target view using depth-based reprojection.

    Args:
        image: Source image (H, W, C)
        depth: Depth map for source image
        source_params: Source camera parameters
        target_params: Target camera parameters

    Returns:
        Warped image
    """
    h, w = image.shape[:2]

    # Get camera matrices
    K_src = source_params.intrinsic_matrix
    K_tgt = target_params.intrinsic_matrix

    # Get relative pose (if available)
    if source_params.extrinsic_matrix is None or target_params.extrinsic_matrix is None:
        logger.warning("Camera extrinsics not available, returning original image")
        return image

    T_src = source_params.extrinsic_matrix
    T_tgt = target_params.extrinsic_matrix

    # Relative transformation: T_rel = T_tgt @ T_src^(-1)
    T_rel = T_tgt @ np.linalg.inv(T_src)

    # Create pixel grid
    y_coords = np.arange(h)
    x_coords = np.arange(w)
    xx, yy = np.meshgrid(x_coords, y_coords)

    # Flatten
    points_2d = np.stack([xx.ravel(), yy.ravel(), np.ones(h * w)], axis=0)  # (3, N)

    # Backproject to 3D using depth
    depth_flat = depth.data.ravel()
    K_src_inv = np.linalg.inv(K_src)
    points_3d = K_src_inv @ points_2d * depth_flat  # (3, N)

    # Transform to target frame
    points_3d_h = np.vstack([points_3d, np.ones(h * w)])  # (4, N)
    points_tgt_h = T_rel @ points_3d_h  # (4, N)
    points_tgt = points_tgt_h[:3] / points_tgt_h[3:4]  # (3, N)

    # Project to target image
    points_2d_tgt = K_tgt @ points_tgt
    points_2d_tgt = points_2d_tgt[:2] / points_2d_tgt[2:3]  # (2, N)

    # Reshape
    src_x = points_2d_tgt[0].reshape(h, w).astype(np.float32)
    src_y = points_2d_tgt[1].reshape(h, w).astype(np.float32)

    # Create flow field (displacement from original position)
    flow = np.stack([src_x - xx, src_y - yy], axis=-1)

    return warp_with_flow(image, flow)


def compute_occlusion_mask(
    flow_forward: FlowField,
    flow_backward: FlowField,
    threshold: float = 1.0,
) -> NDArray[np.bool_]:
    """Compute occlusion mask from bidirectional flow.

    Pixels where forward+backward flow doesn't return to original
    position are likely occluded.

    Args:
        flow_forward: Forward flow (1 -> 2)
        flow_backward: Backward flow (2 -> 1)
        threshold: Consistency threshold in pixels

    Returns:
        Boolean mask where True = occluded
    """
    h, w = flow_forward.shape

    # Warp backward flow using forward flow
    backward_warped = warp_with_flow(
        flow_backward.flow,
        flow_forward,
    )

    # Compute forward-backward consistency error
    flow_sum = flow_forward.flow + backward_warped
    error = np.sqrt(np.sum(flow_sum ** 2, axis=-1))

    # Pixels with high error are occluded
    occlusion = error > threshold

    return occlusion


class FlowAligner:
    """Align images using optical flow.

    Provides high-level interface for image alignment with
    flow estimation and warping.
    """

    def __init__(self, config: FlowConfig | None = None) -> None:
        """Initialize flow aligner.

        Args:
            config: Flow configuration
        """
        self.config = config or FlowConfig()
        self._flow_estimator = OpticalFlowEstimator(self.config)

    def warp_to_reference(
        self,
        source: NDArray[np.float32],
        reference: NDArray[np.float32],
        return_flow: bool = False,
    ) -> NDArray[np.float32] | tuple[NDArray[np.float32], FlowField]:
        """Warp source image to align with reference.

        Args:
            source: Source image to warp
            reference: Reference image to align to
            return_flow: Also return the flow field

        Returns:
            Warped source image, and optionally the flow field
        """
        # Estimate flow from source to reference
        flow = self._flow_estimator.estimate(source, reference)

        # Warp source using flow
        warped = warp_with_flow(source, flow)

        if return_flow:
            return warped, flow
        return warped

    def align_images(
        self,
        images: list[NDArray[np.float32]],
        reference_idx: int = 0,
    ) -> list[NDArray[np.float32]]:
        """Align all images to a reference.

        Args:
            images: List of images to align
            reference_idx: Index of reference image

        Returns:
            List of aligned images
        """
        if not images:
            return []

        reference = images[reference_idx]
        aligned = []

        for i, image in enumerate(images):
            if i == reference_idx:
                aligned.append(image)
            else:
                warped = self.warp_to_reference(image, reference)
                aligned.append(warped)

        return aligned

    def compute_occlusions(
        self,
        image1: NDArray[np.float32],
        image2: NDArray[np.float32],
    ) -> NDArray[np.bool_]:
        """Compute occlusion mask between two images.

        Args:
            image1: First image
            image2: Second image

        Returns:
            Occlusion mask for image1 (True = occluded in image2)
        """
        flow_12, flow_21 = self._flow_estimator.estimate_bidirectional(image1, image2)
        return compute_occlusion_mask(flow_12, flow_21)

    def unload_model(self) -> None:
        """Unload flow model."""
        self._flow_estimator.unload_model()
