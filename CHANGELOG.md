# L16 Processor Image Algorithm Changelog

This file tracks iterations of the image processing algorithms.

---

## [Unreleased]

### Raw-Native (Bayer + Mono) 3D Gaussian Splatting

1. **Raw-Native 3D Gaussian Splatting is now the default for `--fusion-method gaussian_splat`**
   - Fits scene-linear 3D Gaussians directly to native distorted Bayer + monochrome photosites (no demosaic, no ISP) via `raw_views.py`, `native_grid.py`, `raw_loss.py`, `raw_optimizer.py`
   - Render-then-distort CRA resampling (OpenCV rational models do not stably fit L16 CRA tables per `cra_fit.py`)
   - Inverse-variance physical-noise NLL; global illuminant with per-view delta_M (reference view locked)
   - Optional `gsplat>=1.5` CUDA backend; AgX DSLR look; optional 32-bit scene-referred EXR output

2. **New CLI flags**
   - `--splat-input {raw,srgb}` (default: raw) — 3DGS training data source
   - `--splat-preset {quality,fast}` — raw-native iteration preset (quality ~3000 iters, fast ~250)
   - `--splat-sr-factor` — output render resolution scale (e.g. 2.0 for 2x SR)
   - `--splat-exr` — write the linear scene-referred raw-native render as 32-bit EXR

3. **Optional dependency**
   - `gsplat>=1.5` (splat extra) for the CUDA backend; falls back to PyTorch without it

4. **Validation — 28 mm WIDE hold-out gate**
   - Raw-native beat sRGB baseline: 9/12 NLL wins, 12/12 median chi² wins across L16_00025, L16_00002, L16_00027

### Phase 2 — Single-Image Outputs

1. **Ultra HDR JPEG is the new default format**
   - `-f ultrahdr` (default) writes an ISO 21496-1 gain-map JPEG with `hdrgm` XMP (readable on iPhone XDR, macOS, Chrome, Android)
   - The linear scene-referred master (`linear_hdr`) builds the gain map; the SDR base is blended with it

2. **Linear DNG output**
   - `-f dng` writes a 16-bit linear scene-referred DNG: `DNGVersion` 1.4.0, `PhotometricInterpretation = LINEAR_RAW` (34892)

3. **Web bundle export**
   - `--export-bundle <dir>` writes `linear.dng`, `depth_mm.npy`, `preview_uhdr.jpg`, `meta.json`
   - `--bundle-scene` additionally exports the 3DGS `scene.pt` + `rig.json` (intrinsics + pose)

4. **Auto-focus linear synthetic-aperture bokeh**
   - `--synthetic-aperture` (with `--aperture <f>`, `--aperture-samples <n>`) renders bokeh by sampling virtual aperture positions in the 3DGS scene
   - Auto-focuses on the median 3DGS depth when `--focus` is omitted

5. **Batch directory processing**
   - Passing a directory of `*.lri` files processes each to `<out_dir>/<name>.<ext>` (default `ultrahdr` → `.jpg`)

6. **E2E coverage**
   - Added 5 `@requires_gpu` single-image e2e tests to `tests/test_e2e_splat_pipeline.py` (Ultra HDR JPEG, linear DNG, synthetic-aperture bokeh, web bundle + scene, batch directory)

---

## Iteration 8 (2026-02-26)

### Changes from i7

1. **UFM-based 2D fusion pipeline (`scripts/unified_fusion_pipeline.py`)**
   - New pipeline following Lumen's proven architecture: calibration homography → dense matching → fusion
   - Replaces depth-based 3D registration with UFM (Unified Flow Matching, NeurIPS 2025) dense correspondence
   - Eliminates the ~100-120px parallax ceiling from Depth Anything's blurred depth edges
   - All 5 WIDE cameras now contribute (vs. 3 usable with depth-based pipeline)
   - 6-step flow: load/undistort → calibration homographies → UFM alignment → brightness normalization → OKLab Laplacian fusion → save
   - Supports arbitrary camera pairs via homography composition through cam2
   - CLI: `--no-ufm` (debug), `--cameras 0,1,2,3,4`, `--save-intermediates`

2. **UFM integration in `cuda_fusion.py`**
   - `ModelCache.get_ufm()`: lazy-loads UFM-Refine from HuggingFace (`infinity1096/UFM-Refine`)
   - `compute_dense_flow_ufm()`: runs UFM, returns dense flow (1,2,H,W) + covisibility mask (1,1,H,W)
   - `homography_from_calibration()`: H = K_ref @ R @ K_sec_inv from factory extrinsics
   - `align_with_calibration_and_ufm()`: compose calibration warp + UFM flow via `grid_sample`
   - `compute_fusion_weights_with_covisibility()`: sharpness × covisibility weighting

3. **Brightness normalization**
   - Uses `relative_brightness` (0.74–1.54) from factory calibration to equalize exposure across cameras
   - Applied in linear RGB space before OKLab conversion

4. **Covisibility-aware fusion**
   - UFM predicts per-pixel covisibility mask (learned occlusion awareness)
   - Occluded/out-of-view pixels get zero weight, preventing ghosting artifacts

5. **Critical bug fix: UFM flow sign convention**
   - UFM flow points source→target; `grid_sample` needs target→source sampling
   - Fixed from `grid + flow` to `grid - flow`
   - Verified: alignment error dropped 0.30→0.13, SSIM improved 0.89→0.93

### Component mapping (Lumen → our pipeline)

| Lumen | Replacement |
|---|---|
| SparseLNR (Harris + NCC) | UFM dense flow |
| Catmull-Rom displacement grid | UFM direct (u,v) output |
| F-matrix RANSAC | UFM covisibility mask |
| Lanczos-5 resampling | `grid_sample` bicubic |
| Soft-clip LUT fusion | OKLab Laplacian pyramid |

### Performance
- ~11s per camera pair (including UFM inference at 560×420 internal resolution)
- ~15s for 5-camera unified fusion
- First run: ~5min (one-time model download from HuggingFace)

---

## Iteration 7 (2026-02-26)

### Changes from i6

1. **Fix CRA undistortion dispatch**
   - `undistort_image()` dispatcher now passes `target_fx`/`source_fx` through to both
     CRA and polynomial backends; previously these params were silently dropped
   - All scripts (pipeline, calibrate, validate) switched from `undistort_l16_cuda`
     (polynomial-only) to `undistort_image` dispatcher, fixing undistortion on CRA sensors
   - `grid_sample` padding changed from `'border'` to `'zeros'` to eliminate edge smearing
     artifacts where out-of-bounds pixels repeated edge values

2. **Fix vignetting correction direction**
   - Was `raw / gain_map` (making corners 3.7× darker — opposite of correct)
   - Fixed to `raw * gain_map` (boosting corners to compensate for lens falloff)
   - Interpolation changed from cubic to bilinear (matching Lumen binary)
   - Removed incorrect clip to 1.0 — adaptive desaturation handles highlight rolloff

3. **VignettingCalibration with mirror-angle model selection**
   - New `VignettingCalibration` dataclass stores all per-mirror-angle grids + `relative_brightness`
   - `get_grid(mirror_hall_code)` selects nearest calibration model by hall code distance
   - 8 of 16 sensors have 4 calibration models at different mirror positions
   - `relative_brightness` (0.74–1.54 range) parsed from protobuf for future fusion normalization

4. **Adaptive desaturation (ISP stage 7)**
   - Smoothstep desaturation of highlights approaching clipping
   - Prevents oversaturated/hue-shifted bright areas (e.g., sky going magenta)
   - Applied after demosaic + color correction, before final clip

5. **Vignetting deep dive (`reverse/VIGNETTING_DEEP_DIVE.md`)**
   - Full analysis: 28mm corners are 3.5–3.8× darker (1.9 stops), 70mm ~1.8×, 150mm ~1.5×
   - Mirror-dependent vignetting varies <3% between angles
   - Relative brightness varies 0.74–1.54 across cameras (critical for fusion)

---

## Iteration 6 (2026-02-24)

### Changes from i5

1. **3D light field pipeline (`scripts/lightfield_3d_pipeline.py`)**
   - 6-step pipeline: extract → depth → scale correct → point clouds → merge → fuse
   - Per-camera PLY export with oblique and top-down 3D renders
   - Virtual camera rendering via z-buffer painter's algorithm
   - Laplacian pyramid fusion in OKLab color space with sharpness weights
   - Monochrome cameras contribute lightness only (a,b channels zeroed)

2. **Cross-camera geometry calibration (`scripts/calibrate_geometry.py`)**
   - Optimizes R, t, scale per secondary camera vs cam2 reference
   - NCC + gradient loss (50/50) with factory calibration regularization
   - Handles 180-degree rotated sensors automatically
   - Corner alignment verification at 5 positions per camera
   - Results cached to `.cache/calibrated_geometry.json`

3. **Per-camera depth scale correction (`depth_align.py`)**
   - Replaced consensus fusion (forward-splat median) which destroyed per-camera depth quality
   - New `correct_depth_scales()`: projects cam2's 3D points into each secondary camera,
     samples DA depth at projected coords, derives per-camera scale via robust trimmed median
   - ~0.1s total, modifies only the scalar scale per camera, preserves DA depth shape

4. **Parallax analysis**
   - Wide camera pixel angular resolution: 1.02 arcmin (f=3376px)
   - Baselines: cam0=24.6mm, cam1=36.1mm, cam3=49.4mm, cam4=56.7mm
   - Practical depth-warp limit: ~100-120px parallax (cam0, cam1 are reliable; cam3, cam4 degrade)
   - Failure mode: DA blurs depth edges over ~15px → edge smear ≈ half the parallax

5. **Forward-splat image warping (`scripts/lightfield_fusion.py`)**
   - Bilinear scatter with painter's algorithm (far-to-near, near overwrites)
   - Per-camera depth maps, no cross-camera depth propagation
   - Coverage masks for zero-weight regions in fusion

6. **Calibrated lens undistortion (`fusion/lens_correction.py`)**
   - Per-sensor factory intrinsics and distortion (k1≈+0.02 pincushion for telephoto)
   - Optional `target_fx` normalization to common focal length
   - CUDA-accelerated via `torch.nn.functional.grid_sample`

---

## Iteration 5 (2026-02-23)

**Output prefix:** `i5_`

### Changes from i4

1. **proto.py redesigned using grpcio-tools**
   - Replaced 1,007-line hand-rolled protobuf parser with generated stubs from `lri-rs/lri-proto/proto/`
   - `grpcio-tools` added to dev dependencies; 29 `*_pb2.py` stubs generated to `_proto_gen/`
   - Fixed critical bug: `_parse_varint` was dead code — all parsing was silently broken
   - `scripts/gen_proto.sh` added for stub regeneration
   - File reduced to 571 lines; only adapter functions + public API

2. **Factory calibration data fully parsed (I5-B, I5-C, I5-D)**
   - `calibration.lri` parsed: 16 sensors × 3 focus bundles each (818mm / ~1500mm / ~300mm)
   - Intrinsics: per-sensor `fx/fy/cx/cy`; telephoto group fx≈8290–8329px, cx/cy varies ±40/±60px
   - Distortion: k1≈+0.019–0.023 (pincushion), k2≈−0.064 to −0.075 per telephoto sensor
   - Color calibration per illuminant (A/D50/D65/D75/F2/F7/F11/TL84): `forward_matrix`, `rg_ratio`, `bg_ratio`
   - **Note**: extrinsics (rotation/translation between cameras) are NOT stored in this file
   - `CalibrationDB.load_from_lri()` implemented; `SensorCalibrationData.get_color_cal()` / `.get_geometry_at_focus()`

3. **Correct Bayer pattern from metadata (I5-A, I5-E)**
   - `sensor_bayer_red_override` parsed per sensor from LRI capture metadata
   - `BAYER_OVERRIDE_MAP: {(0,0):RGGB, (1,0):GRBG, (0,1):GBRG, (1,1):BGGR}`
   - Extractor uses calibrated Bayer per sensor instead of focal-group hardcode
   - `ExtractedSensor` now exposes `analog_gain`, `digital_gain`, `exposure_ns`

4. **Vignetting correction (I5-F)** *(bugfix in i7: direction was inverted)*
   - `apply_vignetting_correction(raw, vignetting)` in `calibration.py`
   - Resizes factory vignetting grid to sensor resolution

5. **Proper color science pipeline (I5-G)**
   - New `lri/color_science.py` with `SRGB_FROM_XYZ_D65` and `BRADFORD_D50_TO_D65` constants
   - `apply_forward_matrix()`: camera RGB → XYZ D50 → Bradford → XYZ D65 → linear sRGB
   - `linear_to_srgb_gamma()`: IEC 61966-2-1 piecewise gamma

6. **Standalone 70mm processing script (I5-H)**
   - `scripts/process_70mm.py`: full calibration-guided pipeline for telephoto sensors
   - Steps: load calib → extract telephoto sensors → vignetting correction → WB from calibration → demosaic → color correct → exposure normalize → undistort → fuse → gamma → save
   - Flags: `--parse-calib-only`, `--no-fusion`, `--ccm`, `--illuminant`

7. **Calibrated lens distortion (I5-I)**
   - `LensDistortionModel.from_calibration(dist, fx, fy, cx, cy)` method added
   - Discovered estimated `k1=-0.02` has the **wrong sign** — factory data shows k1≈+0.020 (pincushion)
   - Method available but wiring to pipeline left for Iteration 6 (I6-A)

---

## Iteration 4 (2025-02-01) - IN PROGRESS

**Output prefix:** `i4_`

### Changes from i3

1. **DPED Neural Network Enhancement (Optional)**
   - Implements DPED (Ignatov et al., ICCV 2017) for DSLR-quality enhancement
   - Model: `iphone_orig` pretrained weights
   - Architecture: ResNet-style generator with 4 residual blocks + instance norm
   - Tiled processing for large images (512px tiles, 64px overlap)
   - Optional via `enable_dped=True` in PipelineConfig

2. **New Pipeline Config Options**
   - `enable_dped: bool = False` - Enable DPED enhancement
   - `dped_model: str = "iphone"` - Model variant (iphone/sony/blackberry)

### TODO
- [ ] Download and convert pretrained TensorFlow weights to PyTorch
- [ ] Test on sample images
- [ ] Benchmark performance

---

## Iteration 3 (2025-02-01)

**Output prefix:** `i3_`

### Changes from i2

1. **Luminance-Only Fusion Mode (tested, reverted)**
   - Fuses only Y channel, uses reference Cb/Cr
   - Fixed saturation loss from RGB averaging
   - Reverted in favor of color-matched RGB fusion

2. **Color-Matched RGB Fusion**
   - Matches all images to best reference before fusion
   - Reference selection: high saturation + low color cast
   - Score = saturation - 2.0 * color_cast penalty
   - Prevents magenta/green sensors from dominating

3. **2x Saturation Enhancement Matrix**
   - Increased from 1.4x to 2.0x
   - Matrix: [[1.667, -0.333, -0.333], [-0.333, 1.667, -0.333], [-0.333, -0.333, 1.667]]
   - Applied in pipeline (was disabled in i2)

4. **White Balance Tuning**
   - Daylight gains: (2.0, 1.0, 1.8) - more neutral than i2

### Results
- **28mm**: R=158.7, G=137.1, B=113.7 | Sat=45.0 (target was 41) ✅
- **70mm**: R=160.4, G=140.7, B=125.3 | Sat=35.1 (closer to target)
- Warm color balance without magenta cast
- Good dynamic range [0-250]

---

## Iteration 2 (2025-02-01)

**Output prefix:** `i2_`

### Changes from i1

1. **Disabled Color Correction Matrix**
   - CCM was causing red channel clipping (going negative)
   - Disabled until proper matrix is derived

2. **Fixed Auto Levels (Luminance-based)**
   - Per-channel levels was destroying saturation
   - Now uses luminance-based scaling to preserve colors

3. **CLAHE Local Contrast Enhancement**
   - Applied to L channel in LAB space
   - clip_limit=2.0, grid_size=8x8

4. **Saturation Boost 1.4x**
   - Increased from 1.15x to compensate for CLAHE desaturation

5. **White Balance: Daylight**
   - Reverted from auto (gray_world) which was making images grayscale
   - Using fixed daylight gains (1.8, 1.2, 2.4)

### Results
- Saturation: 7.9 → 35.0 (4.4x improvement)
- Full 0-255 dynamic range
- Colors preserved through enhancement pipeline

---

## Iteration 1 (2026-02-01)

**Output prefix:** `i1_`

### Changes from baseline

1. **Correct Bayer Pattern per Focal Group**
   - WIDE (28mm): GRBG pattern
   - TELEPHOTO (70mm): RGGB pattern
   - Fixed in `extractor.py` - determines pattern based on `focal_group`

2. **Automatic White Balance**
   - Default changed from "daylight" to "auto" (gray world algorithm)
   - Neutralizes color cast automatically per sensor

3. **Chroma Noise Reduction**
   - New `reduce_chroma_noise()` function using median filter on Cr/Cb channels
   - Default strength: 0.4 (kernel size 5)

4. **AKAZE Feature Alignment**
   - Changed from ORB to AKAZE for more robust low-texture alignment
   - Phase correlation fallback for failed feature matching

5. **Laplacian Pyramid Fusion**
   - 6-level pyramid with sharpness-weighted blending on CUDA

### Results
- G_ratio: 1.00 (neutral white balance)
- Magenta cast: eliminated
- Processing time: ~35s for 10 sensors (5 WIDE + 5 TELEPHOTO)

### Known Issues
- Some demosaicing artifacts remain (zipper, checkerboard)
- Quantization banding in 8-bit output (use --16bit)
- Edge aliasing on high-contrast boundaries

---
