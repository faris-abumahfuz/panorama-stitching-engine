# Classical Image Stitching & Panorama Studio (v1.5)

A strictly classical, university-level Image Processing panorama stitching engine implemented in Python.

- **Zero ML / AI** — no neural networks, learned matchers, or deep inpainting.
- **Zero high-level OpenCV stitching wrappers** — no `cv2.Stitcher`, no `cv2.findHomography`, and no `cv2.detail.*`.
- **Unordered N-image stitching** — handles unordered photo sets, multi-row sweeps, 360° loops, and automatic distractor rejection via connected components.

---

## Pipeline Architecture

```mermaid
flowchart TD
    A["load_images (src/utils.py): Natural sort, Unicode-safe I/O"] --> B["features.py: SIFT / ORB, FLANN, Lowe ratio, mutual cross-check"]
    B --> C["homography.py: Hartley-normalized DLT and adaptive RANSAC"]
    C --> D["graph.py: Brown & Lowe verification, connected components, MST, Kabsch SO(3) init, focal self-calib"]
    D --> E["bundle_adjustment.py: Sparse LM BA, 3D wave correction, sparse ROI inverse warp"]
    E --> F["blending.py: Brown & Lowe global gain comp, Voronoi / DP seams, N-way masked Laplacian pyramid"]
    F --> G["rectangling.py: crop, O(WH) max inscribed rect, bounded straighten, small-sliver inpaint"]
    G --> H["metrics.py: PSNR, SSIM, CIE76 Delta-E, seam discontinuity, sharpness, entropy"]
```

All stages are orchestrated by `src/pipeline.py` through two reusable phases — `prepare_geometry` (run once) and `render_from_geometry` (re-run cheaply as projection, seam, gain, blend, or boundary settings change).

---

## Quick Start

### Setup

```bash
pip install -r requirements.txt
```

> **Note:** v1.2+ requires `scipy>=1.10.0` (used for sparse Levenberg–Marquardt bundle adjustment via `scipy.optimize.least_squares` and `scipy.sparse.lil_matrix`) in addition to `opencv-python>=4.8.0` and `numpy>=1.24.0`.

### Interactive GUI Studio

```bash
python interactive.py
```

### Headless CLI (`main.py`)

```bash
# Default v1.4 pipeline (SIFT, cylindrical, DP seams, multiband blending, gain compensation)
python main.py --input_dir data/raw --output data/output/panorama.jpg

# Quantitative evaluation report (overlap PSNR / SSIM / Delta-E, seam discontinuity, sharpness, entropy)
python main.py --input_dir data/raw --output data/output/panorama.jpg --evaluate

# Side-by-side ablation comparison (e.g., feather vs. multiband, Voronoi vs. DP, raw vs. gain-compensated)
python main.py --input_dir data/raw --output data/output/panorama.jpg --compare

# Stitch every valid connected component instead of only the largest (useful with distractors/multiple scenes)
python main.py --input_dir data/raw --output data/output/panorama.jpg --all-components

# Zero-distortion maximum inscribed rectangle crop (exact O(WH) monotonic stack algorithm)
python main.py --input_dir data/raw --output data/output/panorama.jpg --boundary max_rect

# Spherical projection with DP optimal seam cutting
python main.py --input_dir data/raw --output data/output/panorama.jpg --projection spherical --seam dp

# Fast binary descriptors (ORB) instead of SIFT
python main.py --input_dir data/raw --output data/output/panorama.jpg --feature orb --seam dp --boundary max_rect
```

**Supported options in `src/pipeline.py` (`StitchConfig`):**
- **Features:** `sift`, `orb`
- **Projections:** `planar`, `cylindrical`, `spherical`, `stereographic`, `mercator`
- **Seam finding:** `dp` (dynamic programming cut), `voronoi` (distance transform)
- **Blending:** `multiband` (6-level mask-normalized Laplacian pyramid), `feather`
- **Boundary modes:** `none`, `crop`, `max_rect`, `straighten`, `inpaint`
- **Wave correction:** `horiz`, `vert`, `auto`, `none`

---

## Module Structure

| Path | Role |
| :--- | :--- |
| `main.py` | Headless CLI entry point for batch stitching, ablation comparisons, and evaluation. |
| `interactive.py` | Redesigned dark studio GUI (`Controls` / `Metrics` / `Guide` tabs, presets, live descriptions, tooltips, exposure gain chart, zoom/pan, HD export). |
| `src/__init__.py` | Package marker for `src`. |
| `src/pipeline.py` | Unified v1.4 orchestrator (`StitchConfig`, `prepare_geometry`, `render_from_geometry`). |
| `src/utils.py` | Natural-order image loading (Unicode-safe), canvas bound calculation, and mask cropping. |
| `src/features.py` | Spatially bucketed SIFT/ORB extraction with FLANN/BF matching, Lowe ratio test, and cross-check. |
| `src/homography.py` | From-scratch Hartley-normalized DLT, collinearity/validity guards, and adaptive RANSAC. |
| `src/graph.py` | Brown & Lowe match graph verification, connected components, MST, Kabsch `SO(3)` init, and focal self-calibration. |
| `src/bundle_adjustment.py` | Rodrigues `SO(3)` math, sparse Huber LM rotational bundle adjustment, 3D wave correction, and sparse ROI warp. |
| `src/blending.py` | Linearized sRGB global gain compensation, Voronoi/DP seam masks, and N-way masked Laplacian/feather blending. |
| `src/rectangling.py` | Exact `O(WH)` largest inscribed rectangle, bounded 1D edge straightening, and small-sliver border inpainting. |
| `src/metrics.py` | Classical objective metrics: PSNR, SSIM, CIE76 ΔE, seam discontinuity, sharpness, entropy, and report formatting. |
| `src/warping.py` | Legacy multi-surface inverse warping helpers (`planar`, `cylindrical`, `spherical`, `stereographic`) used by studio flows. |
| `src/optimizer.py` | Legacy pairwise horizon leveling and parameter auto-fitting helpers retained for the interactive studio. |

---

## Version History (integrated into `main`)

All upgrades developed on `classical-ip-upgrades` have been merged into `main`, with version tags preserved for comparison:

| Tag / Commit | Summary |
| :--- | :--- |
| `10252c8` (`v1.0`) | Initial classical panorama engine and interactive Tkinter studio. |
| `v1.1` | Core bug fixes, Hartley DLT + adaptive RANSAC, FLANN cross-check, clean nearest-neighbor masks. |
| `v1.2` | AutoStitch match graph, distractor rejection, MST + Kabsch init, focal self-calibration, sparse LM bundle adjustment, 3D wave correction, sparse ROI warping. |
| `v1.3` | Linearized global gain compensation, DP & Voronoi seam finding, N-way mask-normalized Laplacian pyramid, exact `O(WH)` max inscribed rect, objective metrics. |
| `v1.4` | Unified `src/pipeline.py` orchestrator, full CLI & GUI integration, ablation/evaluation workflows, and documentation. |
| `v1.5` (`main`) | Redesigned dark studio UI with quick presets, live inline descriptions, hover tooltips, exposure gain chart, and `USED`/`DROP` thumbnail badges. |

Jump between versions at any time with `git checkout`:

```bash
git checkout 10252c8   # Original v1.0 baseline
git checkout v1.1      # Core geometry & mask fixes
git checkout v1.2      # Match graph, BA, wave correction, sparse ROI warp
git checkout v1.3      # Gain comp, DP seams, N-way pyramid, max-rect, metrics
git checkout v1.4      # Unified pipeline, CLI & GUI
git checkout main      # Latest v1.5 integrated release
```

---

## Course Alignment & Classic References

| Image Processing Topic | Implementation in This Project |
| :--- | :--- |
| **Spatial Filtering & Smoothing** | Separable Gaussian/binomial kernels (`[1, 4, 6, 4, 1]/16`) for pyramids and periodic 1D boundary smoothing. |
| **Image Gradients & Edge Strength** | Gradient weighting in DP seam energy, seam discontinuity evaluation, and sharpness metrics. |
| **Pyramids & Frequency Blending** | 6-level N-way mask-normalized Gaussian/Laplacian pyramid blending (`src/blending.py`). |
| **Geometric Transforms & Warping** | Projective homographies, `SO(3)` rotations, analytical inverse mapping via `cv2.remap`, and 360° wrapping. |
| **Color Spaces & Photometry** | IEC 61966-2-1 sRGB linearization for global gain compensation and CIE76 Lab ΔE overlap error. |
| **Binary Morphology** | Nearest-neighbor mask warping, 3×3 erosion against interpolation halos, and hole/sliver masking. |
| **Dynamic Programming** | Minimum-energy seam cuts across image overlaps (`src/blending.py`). |
| **Objective Quality Metrics** | PSNR, SSIM, ΔE, seam gradient jump, sharpness, and Shannon entropy (`src/metrics.py`). |

### Canonical References

- Burt, P. J., & Adelson, E. H. (1983). *The Laplacian Pyramid as a Compact Image Code.* IEEE Transactions on Communications.
- Fischler, M. A., & Bolles, R. C. (1981). *Random Sample Consensus: A Paradigm for Model Fitting.* Communications of the ACM.
- Davis, J. (1998). *Mosaics of Scenes with Moving Objects.* CVPR.
- Shum, H.-Y., & Szeliski, R. (2000). *Systems and Experiment Paper: Construction of Panoramic Image Mosaics with Global and Local Alignment.* IJCV.
- Efros, A. A., & Freeman, W. T. (2001). *Image Quilting for Texture Synthesis and Transfer.* SIGGRAPH.
- Lowe, D. G. (2004). *Distinctive Image Features from Scale-Invariant Keypoints.* IJCV.
- Wang, Z., Bovik, A. C., Sheikh, H. R., & Simoncelli, E. P. (2004). *Image Quality Assessment: From Error Visibility to Structural Similarity.* IEEE TIP.
- Brown, M., & Lowe, D. G. (2007). *Automatic Panoramic Image Stitching using Invariant Features.* IJCV.
- Rublee, E., Rabaud, V., Konolige, K., & Bradski, G. (2011). *ORB: An Efficient Alternative to SIFT or SURF.* ICCV.
