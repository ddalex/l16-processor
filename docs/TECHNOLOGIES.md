# Technologies Used in the L16 Processing Pipeline

This document catalogs every algorithm, model, and technique used in our current
pipeline, along with what the original Lumen binary used (where known). The goal
is to identify where 2018–2026 research offers better alternatives.

**Reference era**: Lumen v2.3.0.579 shipped November 2018. Most algorithms in it
date from 2012–2017. Our reimplementation started February 2025.

---

## 1. RAW Sensor Processing

### 1a. Bayer Demosaicing

| | Algorithm | Year | Reference |
|---|---|---|---|
| **Ours** | Malvar-He-Cutler (MHC) | 2004 | Malvar, He, Cutler — "High-Quality Linear Interpolation for Demosaicing of Bayer-Patterned Color Images" |
| **Lumen** | DemosaickLightV1 / DemosaickLightV2 | ~2016 | Custom Light algorithms, 4 Bayer-phase template variants |

MHC uses fixed 5×5 convolution kernels with edge-directed interpolation. It's a
solid mid-range algorithm — better than bilinear, worse than iterative methods.
Our implementation runs on GPU via PyTorch `F.conv2d` with reflection padding.

**Known limitations**: Zipper artifacts on high-frequency edges, checkerboard
patterns in fine textures. No iterative residual correction.

### 1b. Black Level & White Balance

| | Method | Notes |
|---|---|---|
| **Ours** | Fixed black level (64), per-channel Bayer-domain WB gains from calibration | `color_science.apply_white_balance()` |
| **Lumen** | AWB with `auto_white_balance.type` selector, ViewPreferences.ChannelGain | Multiple AWB modes |

### 1c. Vignetting (Lens Shading) Correction

| | Method | Notes |
|---|---|---|
| **Ours** | 17×13 calibration grid, bilinear resize to sensor, multiply | Mirror-angle model selection via hall code, `relative_brightness` parsed but not applied in fusion |
| **Lumen** | RemoveVignettingGeneric with coordinate-space mapping, crop-aware, IR co-correction | 3 template instantiations for different pixel types |

### 1d. Adaptive Desaturation (Highlight Protection)

| | Method | Notes |
|---|---|---|
| **Ours** | Smoothstep blend to luminance above threshold=0.8 | `adaptive_desaturate()` in extractor.py |
| **Lumen** | `adaptive_desaturation.type` ISP stage 7 | Details unknown beyond name |

### 1e. Color Correction

| | Method | Notes |
|---|---|---|
| **Ours** | Factory forward_matrix: camera RGB → XYZ(D50) → sRGB via IEC 61966 | D50-referenced matrices, per-illuminant selection |
| **Lumen** | 3×3 CCM optimized via Ceres LabCostFunction against 25-patch Macbeth chart | Per-illuminant, CIELAB perceptual optimization |

### 1f. Chroma Noise Reduction

| | Method | Year | Notes |
|---|---|---|---|
| **Ours** | Median filter on Cb/Cr channels (kernel=5, strength=0.4) | Classic | Simple spatial median |
| **Lumen** | NLM, bilateral, patch-NLM denoisers with VST noise model | 2005–2012 | 19+ variants with noise-adaptive thresholds |

### 1g. Gamma / Color Space

| | Method | Notes |
|---|---|---|
| **Ours** | IEC 61966-2-1 piecewise sRGB gamma | Standard sRGB output |
| **Lumen** | TMO_ACR (Adobe Camera Raw S-curve) or LinearTMO for DNG | Includes tone mapping, not just gamma |

---

## 2. Lens Distortion Correction

### 2a. Distortion Models

| | Model | Notes |
|---|---|---|
| **Ours** | Brown-Conrady polynomial (k1, k2, k3, p1, p2) + CRA (Chief Ray Angle) dispatch | Factory calibration intrinsics per sensor, per focus distance |
| **Lumen** | Same models: `Distortion.Polynomial` and `Distortion.CRA` | LensUndistortCRA class |

Both use `torch.nn.functional.grid_sample` (ours) or Halide kernels (Lumen) for
resampling. Our CRA implementation follows the same r→θ mapping.

### 2b. Focal Length Normalization

| | Method | Notes |
|---|---|---|
| **Ours** | Optional `target_fx` / `source_fx` rescaling during undistortion | Normalizes all sensors to common focal length |
| **Lumen** | Implicit via WarpField composition | Calibration warp includes focal normalization |

---

## 3. Multi-View Registration (Alignment)

This is the biggest architectural difference between our pipeline and Lumen.

### 3a. Our Approach: Depth-Based Forward Splatting

| Component | Algorithm | Year | Reference |
|---|---|---|---|
| Monocular depth | **Depth Anything V2** (ViT-Base DPT) | 2024 | Yang et al., "Depth Anything V2" |
| Depth scale correction | Projection-based per-camera scale via trimmed median | Custom | `depth_align.py` |
| View warping | Forward splatting with bilinear scatter + painter's algorithm | Classic | `lightfield_fusion.forward_splat()` |
| Geometry calibration | NCC + gradient loss optimization of R, t, scale per camera | Custom | `calibrate_geometry.py` |
| Outlier rejection | RANSAC with fundamental matrix | Classic | OpenCV |

**Pipeline**: Per-camera Depth Anything → scale correction → back-project to 3D →
forward-splat to reference view → Laplacian pyramid fusion.

**Hard limit**: ~100–120px parallax before DA depth edge blur (~15px wide) causes
ghosting. This restricts usable baselines to ~35mm.

### 3b. Our Approach: Feature-Based Homography (cuda_fusion.py)

| Component | Algorithm | Year | Reference |
|---|---|---|---|
| Feature matching | **LoFTR** (detector-free matcher) | 2021 | Sun et al., "LoFTR: Detector-Free Local Feature Matching with Transformers" |
| Global alignment | Homography (RANSAC) | Classic | OpenCV `findHomography` |
| Residual correction | **RAFT** optical flow | 2020 | Teed & Deng, "RAFT: Recurrent All-Pairs Field Transforms for Optical Flow" |
| Warping | `kornia.geometry.warp_perspective` + grid_sample flow warp | — | Kornia library |

**Pipeline**: LoFTR matching → homography → warp → RAFT residual flow → re-warp →
Laplacian pyramid fusion.

**Limitation**: Homography is a global transform — cannot model depth-dependent
parallax. RAFT residual flow helps but introduces its own smoothing artifacts.

### 3c. Lumen's Approach: SparseLNR + Dense WarpField

| Component | Algorithm | Notes |
|---|---|---|
| Feature detection | Grid-based with NMS (`FeatureDetector.findFeatures`) | Multi-scale, grid-adaptive |
| Feature matching | **SparseLNR** (Sparse Local Non-Rigid registration) | 8 pyramid levels (28/70mm), 12 levels (150mm) |
| Outlier rejection | `FundamentalMatrixFilter` — epipolar verification | RANSAC with `markInliers` |
| Dense interpolation | Sparse matches → dense **WarpField** (per-pixel Vec2<float>) | Interpolation method unknown |
| Image warping | `ImageWarp<order>` with orders 1, 2, 4, 5 | Clamped variant for border handling |
| Initial warp | Calibration-derived (LensUndistortCRA + extrinsics) | Bootstraps feature matching |

**Key advantage**: Direct image-to-image registration without depth estimation.
Handles non-rigid deformation (parallax varies spatially). No monocular depth
quality ceiling.

---

## 4. Multi-View Fusion

### 4a. Our Approach: Laplacian Pyramid in OKLab

| Component | Algorithm | Year | Reference |
|---|---|---|---|
| Color space | **OKLab** | 2021 | Ottosson, "A perceptual color space for image processing" |
| Pyramid decomposition | Laplacian pyramid (5 levels) | 1983 | Burt & Adelson, "A Multiresolution Spline" |
| Weight computation | Local sharpness (Laplacian variance) | Classic | Gradient-based quality metric |
| Weight smoothing | Gaussian pyramid of weight maps | 1983 | Burt & Adelson |
| Color matching | Best-reference selection (saturation − 2×cast), histogram transfer | Custom | `cuda_fusion.py` |
| Monochrome handling | L-only contribution (a,b channels zeroed) | Custom | For 150mm panchromatic sensors |

### 4b. Lumen's Approach: Dual-Path Fusion

| Component | Algorithm | Notes |
|---|---|---|
| **Path A**: Bayer-domain | `ColorFusionBayer` — fuse raw Bayer, then demosaic once | Preserves raw data quality |
| **Path B**: Demosaic-domain | `ColorFusionDemosaic` — fuse after ISP processing | Simpler, works after ISP |
| Weight LUT | Soft-clipping blending LUT (uint8 param, 256-entry float ramp) | Configurable transition width |
| MonoFusion weights | `excluded / (sensitivity × num_cameras + excluded)` | Variance-aware formula |
| Color kernel | 4-channel SIMD weighted sum (SSE/AVX vec4x32f) | Unrolled 32-pixel blocks |

### 4c. Lumen's Exposure Fusion

| Component | Algorithm | Notes |
|---|---|---|
| Histogram analysis | 100-bin log2 exposure histogram, 1%/0.5% thresholds | Black point detection |
| Tone adjustment | Laplacian pyramid with shadow/highlight/clarity controls | `tone_adjust.lpyr_*` params |
| Stack fusion | Multi-frame temporal noise reduction | `StackFusion` with 4 lambda stages |

### 4d. Our Approach: Raw-Native 3D Gaussian Splatting (`gaussian_splat`)

Fits scene-linear 3D Gaussians directly to native distorted Bayer + monochrome
photosites (no demosaic, no ISP), then renders a synthetic-aperture view.

| Component | Method | File |
|---|---|---|
| Raw views | Linear Bayer (G,B,R,G) + mono photosites at native sensor grid | `raw_views.py` |
| Native grid | Per-sensor photosite layout and geometry | `native_grid.py` |
| Resampling | Render-then-distort CRA; OpenCV rational models do not stably fit L16 CRA tables | `cra_fit.py` |
| Loss | Inverse-variance physical-noise NLL | `raw_loss.py` |
| Optimization | Gaussians + global illuminant with per-view delta_M (reference view locked) | `raw_optimizer.py` |
| Backend | Optional `gsplat>=1.5` CUDA (PyTorch fallback) | — |
| Output | AgX DSLR look; optional 32-bit scene-referred EXR | — |

---

## 5. Super-Resolution

### 5a. Our Status

Not yet implemented. Currently output is at native sensor resolution (~4160×3028).

### 5b. Lumen's ImageResolutionAmp

| Component | Algorithm | Notes |
|---|---|---|
| View alignment | Sub-pixel WarpFields from SparseLNR | Prerequisite: dense registration |
| Blending window | Hann (cosine) window for overlap zones | `0.5 − cos((i+0.5)×step) × 0.5` |
| Upscale factor | Per-view based on sample density, max 4× | Fast inverse sqrt + Newton-Raphson |
| Tile processing | 2×2 tile blocks, thread pool dispatch | Parallelized |
| Output scale | `sensor_resolution × scale` (2× for reduced, custom for full) | Configurable |

---

## 6. Depth Estimation

### 6a. Our Approach: Monocular + Scale Correction

| Component | Algorithm | Year | Reference |
|---|---|---|---|
| Monocular depth | **Depth Anything V2** (ViT-B, DPT head) | 2024 | Yang et al. |
| Architecture | Vision Transformer (ViT-Base) + Dense Prediction Transformer | 2020/2024 | Dosovitskiy et al. / Ranftl et al. |
| Scale correction | Project cam2 3D points into secondary cameras, derive per-camera scale via robust trimmed median | Custom | `depth_align.py` |

### 6b. Lumen's Approach: SGM Stereo + Flow Refinement

| Component | Algorithm | Year | Reference |
|---|---|---|---|
| Cost volume | **Semi-Global Matching (SGM)** | 2005/2008 | Hirschmüller, "Stereo Processing by Semiglobal Matching and Mutual Information" |
| Depth refinement | **Optical flow** (FlowLayer) | — | Post-SGM refinement |
| Upsampling | UpsampleLayer | — | Coarse-to-fine |
| 3D reconstruction | Triangulator::refine3dPoints | — | Multi-view triangulation |
| Disparity output | DepthToDisparity, InverseDepth | — | For synthetic DOF |
| Bundle adjustment | **Ceres Solver 1.12.0** (Levenberg-Marquardt) | 2015 | Agarwal et al. |
| Mirror angle | **ReProjectionCost** (1 param per module) | Custom | Runtime mirror refinement |

---

## 7. Tone Mapping & Final Processing

### 7a. Our Pipeline

| Stage | Method | Notes |
|---|---|---|
| Tone curve | sRGB gamma (IEC 61966-2-1 piecewise) | No artistic tone mapping |
| Sharpening | None (implicit from Laplacian pyramid fusion) | — |
| Denoising | Median filter on chroma only | Minimal |

### 7b. Lumen's ISP (15 stages)

| Stage | Name | Algorithm |
|---|---|---|
| 1 | Hot pixel removal | `ImagePatchHotPixels` with calibrated HotPixelMap |
| 2 | Bayer phase fix | AR1335 sensor-specific correction |
| 3 | Crosstalk correction | Calibrated CrosstalkModel (6 lambda variants) |
| 4 | Lens shading | RemoveVignettingGeneric + IR co-correction |
| 5 | White balance | AWB with multiple modes |
| 6 | Demosaicing | DemosaickLightV1/V2 (custom) |
| 7 | Adaptive desaturation | Highlight protection |
| 8 | Highlight recovery | RestoreHighlights (Bayer + RGB variants) |
| 9 | Denoising | NLM / bilateral / patch-NLM with VST noise model |
| 10 | Color correction | 3×3 CCM (Ceres-optimized in CIELAB) |
| 11 | Color noise reduction | Chroma-domain denoising |
| 12 | Tone adjustment | Laplacian pyramid shadow/highlight/clarity |
| 13 | Contrast | Local + global (AdjustShadowsAndHighlights) |
| 14 | Tone mapping | TMO_ACR (Adobe Camera Raw style) or LinearTMO |
| 15 | Final color | sRGB gamma, gamut clipping, unsharp mask |

---

## 8. Libraries & Infrastructure

| Library | Version/Era | Used For |
|---|---|---|
| **PyTorch** | 2.x (2024) | GPU compute, grid_sample, convolutions |
| **Kornia** | 0.7+ | Homography warping, LoFTR feature matching |
| **OpenCV** | 4.x | Feature detection fallback, RANSAC, color conversions |
| **torchvision** | 0.18+ | RAFT optical flow model |
| **Depth Anything V2** | 2024 | Monocular depth estimation |
| **protobuf** (grpcio-tools) | 3.x | LRI calibration data parsing |
| **NumPy/SciPy** | — | CPU array ops, convolutions, median filters |

Lumen used:
| Library | Version | Used For |
|---|---|---|
| **Halide** | ~2017 | Compiled image processing kernels |
| **Eigen** | 3.x | Linear algebra (3×3 matrices, vectors) |
| **Ceres Solver** | 1.12.0 (2016) | Bundle adjustment, CCM optimization |
| **Protocol Buffers** | 3.5.0 | Calibration serialization |
| **SSE/AVX SIMD** | — | Inner loops (4-wide float, 16× unrolled) |

---

## 9. Summary: Key Gaps for Research

| Area | Our approach | Gap | Research direction (2018–2026) |
|---|---|---|---|
| **Registration** | Depth Anything + forward splat OR LoFTR + homography + RAFT | No dense non-rigid warp; parallax ceiling | Learned dense matching, neural warp fields |
| **Demosaicing** | Malvar-He-Cutler (2004) | Fixed kernels, no iterative refinement | Deep learning demosaicing, joint demosaic-denoise |
| **Denoising** | Median filter (chroma only) | No luma denoising, no noise model | Self-supervised denoising, raw-domain networks |
| **Super-resolution** | Not implemented | Single-sensor resolution only | Multi-frame SR, neural implicit SR |
| **Tone mapping** | sRGB gamma only | No artistic tone curve, no HDR | Neural tone mapping, learned ISP |
| **Bayer fusion** | Not implemented | Fuse after demosaic (loses raw info) | Raw-domain fusion, joint processing |
| **Fusion weights** | Sharpness (Laplacian variance) | No noise model, no exposure normalization | Learned fusion weights, uncertainty-aware |
| **Highlight recovery** | Adaptive desaturation only | No channel cross-correlation recovery | Deep highlight reconstruction |
