# L16 Processor

Desktop application for reprocessing Light L16 photos with modern computational photography algorithms.

## Status

**Alpha - Core Implementation Complete**

The processing pipeline is implemented with:
- ✅ LRI file parsing and sensor extraction
- ✅ Neural depth estimation (Depth Anything V2, MiDaS, stereo)
- ✅ Multi-view fusion with optical flow
- ✅ HDR merge and tone mapping (ACES, Reinhard, Filmic)
- ✅ Computational bokeh rendering
- ✅ Neural super-resolution (Real-ESRGAN)
- ✅ GUI application (PySide6/Qt6)
- ✅ CLI for batch processing

See [PLAN.md](PLAN.md) for detailed task breakdown.

## Overview

The Light L16 camera had revolutionary hardware (16 sensors, 3 focal lengths) but its software failed to deliver on promises of artifact-free fusion, accurate depth, and natural bokeh. This project unlocks the L16's potential using 2024-era neural networks and GPU acceleration.

## Features

- **Ghost-free fusion** - Merge 16 sensors without parallax artifacts
- **Accurate depth** - Neural depth estimation with stereo refinement
- **Natural bokeh** - Smooth alpha-blended depth-of-field effects
- **HDR processing** - High dynamic range from exposure variation
- **Super-resolution** - Resolution enhancement using neural upscaling
- **Interactive preview** - Real-time adjustments with live feedback
- **Ultra HDR JPEG** - ISO 21496-1 gain-map output (default)
- **Linear DNG** - Scene-referred linear master for raw editors
- **Web bundle** - Linear master + depth + preview + metadata (optionally the 3DGS scene)
- **Synthetic-aperture bokeh** - Virtual-aperture rendering with auto-focus
- **Batch processing** - Process a directory of LRI files in one run

## Requirements

- Linux (Ubuntu 22.04+ recommended)
- NVIDIA GPU with 8GB+ VRAM (RTX 3060 minimum)
- CUDA 11.8+
- Python 3.10+

## Installation

```bash
# Clone repository
git clone https://github.com/ddalex/l16-processor.git
cd l16-processor

# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -e ".[dev]"

# Download neural network models
python scripts/download_models.py
```

## Usage

```bash
# Launch GUI
l16-processor

# Or run directly
python -m l16processor --gui

# Command-line processing
l16-process photo.lri photo.tiff --aperture 2.8 --focus 2.0

# Quick preview (1/4 resolution)
l16-process photo.lri --preview

# See all options
l16-process --help
```

### CLI options — 3D Gaussian Splatting

`--fusion-method gaussian_splat` defaults to raw-native 3D Gaussian Splatting (fits scene-linear Gaussians to native Bayer + mono photosites). Useful flags:

- `--splat-input {raw,srgb}` — training data: raw linear Bayer/mono photosites (default) or srgb post-ISP previews
- `--splat-preset {quality,fast}` — raw-native iteration preset (~3000 / ~250 iters), default `quality`
- `--splat-sr-factor <float>` — output render resolution scale (default 1.0; 2.0 = 2x SR)
- `--splat-exr <path>` — write the linear scene-referred render as 32-bit EXR

The CUDA backend requires the optional `gsplat>=1.5` extra (falls back to PyTorch).

### Phase 2 — Single-Image Outputs

Single-image mode (no `--by-focal`) uses the full raw-native 3DGS scene and exposes scene-referred outputs:

- **Ultra HDR JPEG (default)** — `-f ultrahdr` writes an ISO 21496-1 gain-map JPEG with `hdrgm` XMP, readable on iPhone XDR, macOS, Chrome & Android (the linear master builds the gain map).
- **Linear DNG** — `-f dng` writes a 16-bit linear scene-referred DNG (`DNGVersion` 1.4.0, `PhotometricInterpretation = LINEAR_RAW`) for raw-editor post-processing.
- **Web bundle** — `--export-bundle <dir>` writes `linear.dng`, `depth_mm.npy`, `preview_uhdr.jpg` and `meta.json`; add `--bundle-scene` to also export the 3DGS `scene.pt` + `rig.json`.
- **Auto-focus synthetic-aperture bokeh** — `--synthetic-aperture` (with `--aperture <f>` and `--aperture-samples <n>`) renders bokeh by sampling virtual aperture positions in the scene, auto-focusing on the median 3DGS depth when `--focus` is omitted.
- **Batch directory** — pass a directory of `*.lri` files as the input; each is written to `<out_dir>/<name>.<ext>` (default `ultrahdr` → `.jpg`).

### Python API

```python
from l16processor import process_lri

# Process with custom settings
result = process_lri(
    "photo.lri",
    "photo.tiff",
    aperture=2.8,
    focus_distance=2.0,
    enable_hdr=True,
    enable_superres=True,
)

print(f"Processed in {result.total_time_seconds:.1f}s")
```

## Project Structure

```
l16-processor/
├── src/l16processor/     # Main source code
│   ├── lri/              # LRI file parsing
│   ├── depth/            # Depth estimation
│   ├── fusion/           # Multi-view fusion
│   ├── hdr/              # HDR processing
│   ├── bokeh/            # Bokeh rendering
│   ├── superres/         # Super-resolution
│   ├── output/           # Output encoding
│   ├── gui/              # Qt interface
│   ├── core/             # Core utilities
│   └── models/           # Neural network models
├── tests/                # Test suite
├── configs/              # Configuration files
├── scripts/              # Utility scripts
└── docs/                 # Documentation
```

## Development

See [PLAN.md](PLAN.md) for the task breakdown and implementation guide.

```bash
# Run tests
pytest

# Run linting
ruff check src/

# Run type checking
mypy src/
```

## License

Apache-2.0 License - See LICENSE file for details.

## Acknowledgments

- Light L16 community for reverse engineering efforts
- Depth Anything, CREStereo, RAFT, ViTMatte, LaMa authors for neural network models
