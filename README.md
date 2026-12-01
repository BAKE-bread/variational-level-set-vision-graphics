# variational-level-set-vision-graphics

`variational-level-set-vision-graphics` is a **CV-CG variational signed distance field (SDF) pipeline** for multi-view 3D surface reconstruction, physically based inverse rendering (Inverse PBR), watertight smooth-boolean CSG editing, and Blender Cycles studio relighting.

The repository ships the neural variational **`gvls_next` (v1.0)** pipeline alongside the retained legacy **`gvls` (v1)** dense-grid pipeline for backward compatibility and regression testing.

---

## Core Design (`gvls_next`)

### Computer Vision: Reconstruction & Inverse Rendering
- **Adaptive Multi-View Bounds & Pinhole-Aware Sampling**: Derives tight cubic scene bounds automatically from calibrated cameras (`NeRF Synthetic` and real-world `DTU MVS` `KRt` projection matrices) and detects sub-pixel perforated screen pinholes (such as wire-mesh microphone grilles) via `7x7` morphological closing to prevent binary silhouette cratering while retaining full RGB and Patch NCC supervision.
- **Vectorized 16-Level Hash Grid & Geometric-Initialized Neural SDF**: Implements a pure-PyTorch multi-resolution hash-grid encoder (`16` to `2048` resolution) with progressive coarse-to-fine frequency masking, analytical sphere initialization (`negative_inside`), and isotropic tetrahedral finite-difference gradient and Laplacian evaluation.
- **Occupancy-Accelerated NeuS Volume Rendering**: Performs hierarchical coarse and dual-pass importance sampling with empty-space skipping on a live `96³` occupancy grid.
- **Variational & Multi-View Photometric Objectives**:
  - RGB photometric loss and pinhole-aware silhouette BCE + free-space carving;
  - Differentiable `5x5` tangent-plane homography **Patch NCC** (Geo-NeuS formulation) for concave and low-texture geometry;
  - Narrow-band and global **Eikonal** (`||∇φ|| = 1`), **DRLSE** double-well regularization, mean-curvature smoothing, and normal-orientation consistency.
- **Energy-Conserving Inverse PBR & Neutral SG Lighting**: Jointly estimates linear `Albedo`, `Roughness` in `[0.12, 0.95]`, and `Metallic` in `[0, 1]` under a 16-lobe near-achromatic Spherical Gaussian (SG) environment map using exact analytical `α²` normalization in the GGX specular convolution alongside dielectric sparsity and roughness priors.

### Computer Graphics: Geometry Processing, Editing & Relighting
- **Watertight Extraction, Sub-Voxel Newton Projection & Floater Pruning**: Runs `256³` to `320³` Marching Cubes with small-cavity sealing, 3-step continuous Newton-Raphson projection onto `φ_θ(x) = 0` (reducing continuous surface residual to `0.00000`), and area-threshold connected-component filtering.
- **Smooth-Boolean CSG & DRLSE Repair**: Supports multi-primitive (`Sphere`, `Box`, `Cylinder`, `Torus`, `PlaneCut`) polynomial `smooth_union` and `smooth_difference` with local DRLSE distance repair while preserving watertight topology and PBR vertex attributes.
- **Upright glTF 2.0 (`.glb`) & `.ply` Export**: Applies right-handed `Z-up` to `Y-up` conversion and `float32` per-vertex material packing:
  - `COLOR_0`: linear `RGB` albedo + alpha (`VEC4`, float32)
  - `COLOR_1` (when `--enable-pbr` is active): `R = Roughness`, `G = Metallic`, `B = 0`, `A = 1` (`VEC4`, float32)
- **Blender 4.1 Cycles OptiX Presentation & 3-Rig PBR Relighting**: Renders headless studio hero, pure clay geometry, `2x2` multi-angle contact sheets, and `2x2` relighting showcases (Neutral Museum, Golden-Hour Sunset, Dramatic Cyan-Magenta Rim, Clay).

---

## Environment & Installation

Validated environment:
- **Python 3.12** with **PyTorch 2.5.1** (CUDA 12.4) on NVIDIA RTX 4080 SUPER (16 GB VRAM)
- **Blender 4.1.0** (optional, for headless Cycles OptiX studio and PBR relighting renders)

Install dependencies and editable package from the repository root:

```powershell
python -m pip install -r requirements-torch-cu124.txt
python -m pip install -r requirements-torch-runtime.txt
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
python -m pip install --no-deps --no-build-isolation -e .
```

---

## Datasets

### 1. NeRF Synthetic (8 Blender Scenes)
Place the official [NeRF Synthetic](https://github.com/bmild/nerf) dataset under:

```text
data/raw/nerf_synthetic/
├── chair/
├── drums/
├── ficus/
├── hotdog/
├── lego/
├── materials/
├── mic/
└── ship/
```

### 2. Real-World DTU MVS Scans (`scan65` Skull, `scan122` Stone Owl)
Download preprocessed calibrated DTU scans (DSLR images, foreground masks, `cameras.npz`) automatically from Hugging Face:

```powershell
python scripts/download_dtu.py --scans scan65 scan122 --output-root data/raw/dtu
```

---

## Quick Start

### 1. Train & Export a Single Scene with Inverse PBR + Smooth-Boolean CSG
```powershell
python scripts/train_neural_sdf.py `
  --scene lego `
  --dataset-type nerf `
  --output-dir artifacts/gvls_next_v4_final/lego_final `
  --iterations 6000 `
  --enable-pbr `
  --with-smooth-csg `
  --mesh-resolution 256 `
  --newton-steps 3
```

### 2. High-Resolution Fine Wire-Mesh Scene (`mic`)
```powershell
python scripts/train_neural_sdf.py `
  --scene mic `
  --dataset-type nerf `
  --output-dir artifacts/gvls_next_v4_final/mic_final `
  --iterations 6000 `
  --hash-max-res 2048 `
  --mesh-resolution 320 `
  --enable-pbr
```

### 3. Real-World DTU MVS Reconstruction (`scan65` / `scan122`)
```powershell
python scripts/train_neural_sdf.py `
  --scene scan122 `
  --dataset-type dtu `
  --dataset-root data/raw/dtu `
  --output-dir artifacts/gvls_next_v4_final/dtu_scan122_owl_final `
  --iterations 5500 `
  --enable-pbr
```

### 4. Re-Export Meshes from an Existing Checkpoint (No Retraining)
```powershell
python scripts/train_neural_sdf.py `
  --scene lego `
  --resume-export-only artifacts/gvls_next_v4_final/lego_final/best.safetensors `
  --output-dir artifacts/reexport_lego `
  --mesh-resolution 256 `
  --with-smooth-csg
```

### 5. Run Full Benchmark Suite (with Optional Blender Cycles Renders)
```powershell
python scripts/run_v3_benchmark.py --help
python scripts/run_v3_benchmark.py --output-root artifacts/gvls_next_v4_final
```

### 6. Headless Blender 4.1 Studio & 3-Rig PBR Relighting
```powershell
blender --background --factory-startup --python-exit-code 1 `
  --python scripts/render_blender_v2.py -- `
  --asset artifacts/gvls_next_v4_final/lego_final/assets/lego_reconstructed.glb `
  --output-dir artifacts/gvls_next_v4_final/lego_final/presentation/reconstructed

blender --background --factory-startup --python-exit-code 1 `
  --python scripts/render_blender_relight.py -- `
  --asset artifacts/gvls_next_v4_final/materials_final/assets/materials_reconstructed.glb `
  --output-dir artifacts/gvls_next_v4_final/materials_final/relighting
```

### 7. Legacy `gvls` v1 Synthetic CPU Demo
```powershell
python -m demo.minimal_end_to_end --output-dir artifacts/demo
```

---

## Experimental Results

### A. Final Release (`gvls_next` v4: Inverse PBR, Patch NCC, Pinhole Masking, Newton Projection & Floater Pruning)

All exported meshes below are verified **watertight**, outward-oriented, zero continuous Newton residual (`0.00000`), and evaluated with geometric face-normal alignment against SDF gradients:

| Job | Dataset | Val PSNR (dB) | Val IoU | BF@2px | Watertight | Comps (Pruned) | Eikonal Err | Normal Align | Roughness Mean `[p05, p95]` | Metallic `[p50, p95]` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`mic_final`** (`320³`, `hash=2048`) | NeRF Synthetic | **28.62** | **0.9752** | 0.9230 | Yes | 1 (0) | 0.2286 | 0.9942 | 0.442 `[0.21, 0.74]` | `0.00, 0.00` |
| **`materials_final`** | NeRF Synthetic | **25.35** | **0.9934** | **0.9845** | Yes | 12 (0) | **0.1216** | **0.9966** | 0.557 `[0.22, 0.87]` | `0.00, 0.48` |
| **`lego_final`** (+ Smooth CSG) | NeRF Synthetic | **26.28** | **0.9935** | **0.9780** | Yes | 1 (1) | **0.1228** | 0.9933 | 0.720 `[0.57, 0.93]` | `0.00, 0.00` |
| **`dtu_scan122_owl_final`** | Real DTU MVS | **29.70** | **0.9937** | **0.9878** | Yes | 1 (2) | 0.1936 | 0.9884 | 0.622 `[0.45, 0.83]` | `0.00, 0.00` |
| **`dtu_scan65_skull_final`** | Real DTU MVS | **26.33** | **0.9904** | 0.9357 | Yes | 1 (16) | 0.1518 | 0.9890 | 0.713 `[0.29, 0.95]` | `0.00, 0.00` |

### B. Full 8/8 NeRF Synthetic Coverage (`gvls_next` v2 Baseline, `256³` Watertight)

| Scene | Val PSNR (dB) | Val IoU | BF@2px | Watertight |
| :--- | :---: | :---: | :---: | :---: |
| `hotdog` | 30.99 | 0.9979 | 0.9980 | Yes |
| `chair` | 29.50 | 0.9958 | 0.9981 | Yes |
| `mic` | 28.01 | 0.9728 | 0.9253 | Yes |
| `lego` | 26.38 | 0.9921 | 0.9758 | Yes |
| `ficus` | 25.51 | 0.8529 | 0.8345 | Yes |
| `materials` | 24.37 | 0.9925 | 0.9932 | Yes |
| `ship` | 23.78 | 0.9878 | 0.9482 | Yes |
| `drums` | 23.15 | 0.9556 | 0.9257 | Yes |

---

## Repository Structure & Script Index

- `src/gvls_next/`: Primary neural variational SDF, Inverse PBR, Patch NCC, Smooth-Boolean CSG, DTU MVS, and upright GLB pipeline.
- `src/gvls/`: Retained legacy v1 dense-grid visual-hull SDF pipeline and topology verification utilities.
- `scripts/train_neural_sdf.py`: Primary CLI for training, held-out evaluation, watertight extraction, CSG editing, and checkpoint re-export.
- `scripts/run_v3_benchmark.py`: Multi-scene benchmark driver (`--jobs`, `--output-root`, `--iterations`, `--skip-render`).
- `scripts/run_multiscene_v2.py`: Multi-scene NeRF Synthetic batch runner.
- `scripts/download_dtu.py`: Automated real-world DTU MVS scan downloader.
- `scripts/render_blender_v2.py`: Blender 4.1 headless Cycles studio hero, clay, and `2x2` multi-view renderer (supports both `COLOR_0` and `COLOR_0+COLOR_1` PBR GLBs).
- `scripts/render_blender_relight.py`: Blender 4.1 headless Cycles 3-rig PBR relighting showcase renderer.

---

## Verification & Automated Checks

```powershell
python -m ruff check src scripts tests demo
python -m mypy src demo
python -m pytest -q
```

All static checks (`ruff`, `mypy` across 68 source files) and **138 automated tests** (128 legacy `gvls` tests and 10 `gvls_next` unit, integration, and CLI tests) pass cleanly.

---

## Scope & Future Directions

1. **Nested Semi-Transparent Structures (`mic` wire-mesh grille)**: Pinhole-aware masking recovers a crisp cylindrical woven-mesh surface (`28.62 dB`) and eliminates silhouette cratering. Representing both an outer perforated cage and an inner suspended capsule simultaneously is a natural next step for multi-layer transmittance or unsigned-distance extensions.
2. **Thin Open Foliage (`ficus`)**: The single closed-manifold SDF prior prioritizes watertight geometry across solid objects; future extensions can pair neural SDF trunks with hybrid neural opacity sheets for zero-thickness leaves.
3. **Single-Hemisphere Real-World MVS (`DTU`)**: DTU captures upper-hemisphere views on a tilted tabletop arc, so lower unseen faces are closed smoothly by the SDF boundary margin and aligned to the camera-dome pole axis. Integrating gravity or plane estimation would yield full table-plane alignment when camera-ring tilt varies.
4. **Per-Vertex Material Representation**: PBR attributes are currently packed as `float32` vertex channels (`COLOR_0` and `COLOR_1`) for self-contained GLB portability; baking to UV texture atlases can be added downstream when lower triangle budgets are desired.
