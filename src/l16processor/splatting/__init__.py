"""3D Gaussian Splatting postprocessing for Light L16 multi-aperture imagery."""

from __future__ import annotations

from l16processor.splatting.model import GaussianSceneConfig, L16GaussianModel
from l16processor.splatting.optimizer import GaussianOptimizer, OptimizationStats
from l16processor.splatting.rasterizer import (
    RenderOutput,
    project_gaussians,
    rasterize_gaussians,
    resolve_backend,
)
from l16processor.splatting.renderer import (
    render_reference_view,
    render_synthetic_aperture,
    render_synthetic_aperture_linear,
    render_view,
)

__all__ = [
    "GaussianOptimizer",
    "GaussianSceneConfig",
    "L16GaussianModel",
    "OptimizationStats",
    "RenderOutput",
    "project_gaussians",
    "rasterize_gaussians",
    "render_reference_view",
    "render_synthetic_aperture",
    "render_synthetic_aperture_linear",
    "render_view",
    "resolve_backend",
]
