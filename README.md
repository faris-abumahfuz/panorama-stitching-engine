# Classical Image Stitching & Interactive Panorama Studio

A modular computer vision panorama stitching engine implemented in Python using classical projective geometry, SIFT feature matching, normalized DLT + RANSAC homography estimation, multi-surface projections, exposure-compensated Laplacian pyramid blending, and an interactive Tkinter studio.

## Pipeline Architecture (v1.1)
1. **Image Loading & Geometry Utilities (`src/utils.py`):** Natural filename sorting (e.g., `img2.jpg` before `img10.jpg`), canvas bound computation, and mask-aware black border cropping.
2. **Feature Extraction & Ratio Test (`src/features.py`):** SIFT keypoint detection with FLANN/BFMatcher and Lowe's ratio test ($r = 0.75$).
3. **Robust Homography Estimation (`src/homography.py`):** Hartley coordinate normalization ($\mu = 0, \bar{d} = \sqrt{2}$) paired with vectorized Direct Linear Transform (DLT) and RANSAC outlier rejection.
4. **Multi-Surface Projection (`src/warping.py`):** C++-accelerated inverse mapping (`cv2.remap`) supporting **Mode 0: Planar (Flat)**, **Mode 1: Cylindrical Outward**, **Mode 2: Cylindrical Inward**, **Mode 3: Spherical**, and **Mode 4: Stereographic / Circular**, plus analytical keypoint projection.
5. **Horizon Leveling & Clamped Edge Rectangling (`src/optimizer.py`, `src/rectangling.py`):** Global rotational drift correction, multi-objective parameter auto-fitting, and bounded 1D vertical edge straightening.
6. **Exposure-Compensated Multi-Band Blending (`src/blending.py`):** Per-channel gain compensation in overlap regions followed by 6-level Gaussian/Laplacian pyramid blending computed inside active ROIs using center-out ordering with nearest-neighbor eroded masks.
7. **Interactive Studio (`interactive.py`):** Multi-threaded GUI with a horizontally scrollable selectable photo gallery filmstrip, real-time parameter diagnostics, cross-platform zoom/pan inspection, and HD export.

## Quick Start
```bash
pip install -r requirements.txt
python interactive.py
# Or run the headless CLI pipeline:
python main.py --input_dir data/raw --output data/output/panorama.jpg --blend multiband
```

## Development Workflow
Changes are developed iteratively on versioned branches (e.g., `v1.0`, `v1.1`) keeping the pipeline strictly classical (no ML/AI).