# variational-level-set-vision-graphics

`variational-level-set-vision-graphics` is a research-grade **CV–CG variational signed distance field (SDF) pipeline** for multi-view 3D surface reconstruction, physically based inverse rendering (Inverse PBR), watertight smooth-boolean CSG editing, and Cycles studio relighting.

The repository ships the complete **`gvls_next` (v1.0)** neural variational pipeline alongside the fully retained legacy **`gvls` (v1)** dense-grid pipeline for backward compatibility and regression testing.

---

## Key Capabilities (`gvls_next`)

### Computer Vision (Reconstruction & Inverse Rendering)
- **Adaptive Multi-View Bounds & Pinhole-Aware Sampling**: Automatically computes tight cubic scene bounds from calibrated cameras (`NeRF Synthetic` and real-world `DTU MVS` `KRt` projection matrices) and detects sub-pixel perforated screen pinholes (e.g., wire-mesh microphone grilles) via morphological closing to prevent binary silhouette cratering.
- **Vectorized 16-Level Hash Grid + Geometric-Initialized Neural SDF**: Pure-PyTorch multi-resolution hash-grid encoder (`16`–`2048` resolution) with progressive coarse-to-fine frequency masking, analytical sphere initialization (`negative_inside`), and isotropic tetrahedral finite-difference gradient and Laplacian evaluation.
- **Occupancy-Accelerated NeuS Volume Rendering**: Hierarchical coarse + dual-pass importance sampling with empty-space skipping on a live `96³` occupancy grid.
- **Variational & Multi-View Photometric Losses**:
  - RGB photometric loss (`L1` + perceptual weight) & pinhole-aware silhouette BCE + free-space carving;
  - Differentiable `5×5` tangent-plane homography **Patch NCC** (Geo-NeuS style) for concave and low-texture detail;
  - Narrow-band + global **Eikonal** (`‖∇φ‖ = 1`), **DRLSE** double-well potential, mean-curvature smoothness, and back-facing normal orientation penalties.
- **Energy-Conserving Inverse PBR + Neutral SG Lighting**: Jointly decomposes linear `Albedo`, `Roughness ∈ [0.12, 0.95]`, and `Metallic ∈ [0, 1]` under a 16-lobe near-achromatic Spherical Gaussian (SG) environment map with analytical `α²` cancellation in the GGX specular convolution and dielectric/roughness anti-collapse priors.

### Computer Graphics (Geometry Processing, Editing & Relighting)
- **Watertight Extraction + Sub-Voxel Newton Projection + Floater Pruning**: High-resolution `256³`–`320³` Marching Cubes with small-cavity sealing, 3-step continuous Newton–Raphson projection onto `φ_θ(x) = 0` (driving continuous surface residual to `0.00000`), and area-threshold connected-component floater removal.
- **Smooth-Boolean CSG + DRLSE Repair**: Multi-primitive (`Sphere`, `Box`, `Cylinder`, `Torus`, `PlaneCut`) polynomial `smooth_union` / `smooth_difference` with local DRLSE distance repair and preserved watertightness and PBR vertex attributes.
- **Upright glTF 2.0 (`.glb`) & `.ply` Export**: Automatic right-handed `Z-up → Y-up` conversion and `float32` per-vertex material packing:
  - `COLOR_0`: linear `RGB` albedo + alpha (`VEC4`, float32)
  - `COLOR_1` (when `--enable-pbr` is active): `R = Roughness`, `G = Metallic`, `B = 0`, `A = 1` (`VEC4`, float32)
- **Blender 4.1 Cycles OptiX Presentation & 3-Rig PBR Relighting**: Headless studio hero, pure clay geometry, `2×2` multi-angle contact sheets, and `2×2` physically relit showcases (Neutral Museum, Golden-Hour Sunset, Dramatic Cyan-Magenta Rim, Clay).

---

## Environment & Installation

Validated environment:
- **Python 3.12** + **PyTorch 2.5.1** (CUDA 12.4) on NVIDIA RTX 4080 SUPER (16 GB VRAM)
- **Blender 4.1.0** (optional, for headless Cycles OptiX studio & PBR relighting renders)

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

## Verified Benchmark Results

### A. Final Release (`gvls_next` v4 — Inverse PBR + Patch NCC + Pinhole Masking + Newton + Floater Pruning)

All assets below are verified **watertight**, outward-oriented, zero continuous Newton residual (`0.00000`), and audited with non-tautological geometric face-normal alignment against SDF gradients:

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

- `src/gvls_next/`: Primary neural variational SDF + Inverse PBR + Patch NCC + Smooth-Boolean CSG + DTU MVS + upright GLB pipeline.
- `src/gvls/`: Retained legacy v1 dense-grid visual-hull SDF pipeline and topology/quality audit primitives.
- `scripts/train_neural_sdf.py`: Primary CLI for training, held-out evaluation, watertight extraction, CSG editing, and checkpoint re-export.
- `scripts/run_v3_benchmark.py`: Multi-scene benchmark driver (`--jobs`, `--output-root`, `--iterations`, `--skip-render`).
- `scripts/run_multiscene_v2.py`: Multi-scene NeRF Synthetic batch runner.
- `scripts/download_dtu.py`: Automated real-world DTU MVS scan downloader.
- `scripts/render_blender_v2.py`: Blender 4.1 headless Cycles studio hero, clay, and `2×2` multi-view renderer (supports both `COLOR_0` and `COLOR_0+COLOR_1` PBR GLBs).
- `scripts/render_blender_relight.py`: Blender 4.1 headless Cycles 3-rig PBR relighting showcase renderer.

---

## Verification & Quality Gates

```powershell
python -m ruff check src scripts tests demo
python -m mypy src demo
python -m pytest -q
```

All static checks (`ruff`, `mypy` across 68 source files) and **138 automated tests** (128 legacy `gvls` tests + 10 `gvls_next` unit/integration/CLI safety tests) pass cleanly.

---

## Known Limitations

1. **See-Through Perforated Screens (`mic` grille)**: Pinhole-aware masking eliminates the severe Swiss-cheese cratering of binary silhouettes and recovers a crisp cylindrical woven-mesh surface (`28.62 dB`), but a single-layer opaque SDF cannot geometrically represent both an outer perforated wire cage and an inner suspended capsule simultaneously (leaving a small localized recess where the foreground capsule meets the semi-transparent screen).
2. **Ultra-Thin Alpha-Cutout Foliage (`ficus`)**: Volumetric SDFs favor closed watertight manifolds over zero-thickness open leaf cards, so thin foliage edges remain softer than solid rigid objects.
3. **Single-Hemisphere Real-World MVS (`DTU`)**: DTU camera rigs cover a forward-tilted upper hemisphere; unseen undersides are closed smoothly by the SDF boundary margin, and the camera-pole upright alignment reflects the mean camera-arc viewing axis rather than a calibrated gravity vector.
4. **Per-Vertex Material Packing**: PBR attributes are exported as `float32` vertex colors (`COLOR_0` + `COLOR_1`) rather than external UV-unwrapped PNG texture maps.
