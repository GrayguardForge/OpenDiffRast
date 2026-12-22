# OpenDiffRast

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)

A **clean-room, commercially permissive (Apache-2.0)** differentiable rasterizer for PyTorch built with **fused Triton GPU kernels** — engineered as a drop-in replacement that surpasses NVIDIA `nvdiffrast` in high-resolution throughput, peak VRAM, grazing-angle texture sharpness, and UV atlas baking.

- **Zero C++ / `nvcc` / MSVC build toolchain required** — pure Python + Triton JIT on CUDA with seamless PyTorch CPU/`float64` fallback.
- **Zero OpenGL / EGL driver dependencies** — runs headless on Windows and Linux identically.
- **Drop-in `nvdiffrast.torch` compatibility facade** (`import opendiffrast.compat as dr`).
- **Mathematically verified gradients** — all four differentiable primitives (`rasterize`, `interpolate`, `texture`, `antialias`) pass strict `float64` `torch.autograd.gradcheck`.

---

## Grazing-Angle Sharpness: `8×` Anisotropic EWA vs. Isotropic Mipmaps

![Grazing-angle sharpness comparison: 16x SSAA Ground Truth vs NVIDIA nvdiffrast 0.4.0 vs OpenDiffRast v2.0 8x Anisotropic EWA](docs/anisotropic_sharpness.png)

Against a 16× supersampled ground-truth reference, `OpenDiffRast`'s differentiable `filter_mode="anisotropic"` (`max_anisotropy=8`) achieves **`27.42 dB`** full-plane / **`24.98 dB`** grazing PSNR compared to isotropic `linear-mipmap-linear`'s `21.63 dB` / `19.95 dB` (**`+5.03 dB` to `+5.79 dB` sharper**, ~3.8× lower MSE).

---

## Benchmarks (RTX 4090 Laptop GPU, 100,000-Face UV Atlas)

Steady-state `rasterize + interpolate` latency and peak allocated VRAM (PyTorch `2.7.1+cu128`, Triton `3.3.1`):

| Resolution (`100K` Faces) | `nvdiffrast 0.4.0` | `OpenDiffRast v2.0` Drop-In | `OpenDiffRast v2.0` Fused | Speedup | Peak VRAM Delta |
| --- | ---: | ---: | ---: | ---: | ---: |
| `1024 × 1024` | `12.53 ms` · `89.7 MB` | `12.50 ms` · `93.2 MB` | **`7.37 ms` · `70.0 MB`** | **1.7× faster** | **−22%** |
| `2048 × 2048` | `30.41 ms` · `269.7 MB` | `20.19 ms` · `225.5 MB` | **`9.29 ms` · `166.4 MB`** | **3.3× faster** | **−38%** |
| `4096 × 4096` | `40.62 ms` · `989.7 MB` | **`2.68 ms`** · `754.8 MB` | `3.89 ms` · **`551.6 MB`** | **15.2× faster** (drop-in) | **−44%** |
| `8192 × 8192` | `26.74 ms` · `3,869.7 MB` | **`7.65 ms`** · `2,871.0 MB` | `10.75 ms` · **`2,092.3 MB`** | **3.5× faster** (drop-in) | **−46%** |

**Parity vs. `nvdiffrast 0.4.0` (drop-in mode):**
- Perspective-correct `(u, v, z_ndc)` max error: **`1.79 × 10⁻⁷`** (float32 machine epsilon)
- Screen-space `rast_db` max error: **`1.49 × 10⁻⁸`** (float32 machine epsilon)
- Backward gradient cosine similarity: `dL/dpos = 0.99945`, `dL/duv = 0.99966`, `dL/dtex = 0.99986`

---

## Installation

```bash
pip install git+https://github.com/GrayguardForge/OpenDiffRast.git
```

For local development with tests and Triton GPU acceleration:

```bash
git clone https://github.com/GrayguardForge/OpenDiffRast.git
cd OpenDiffRast
pip install -e ".[triton,dev]"
pytest -v
```

---

## Quick Start

### 1. Drop-In Replacement for `nvdiffrast.torch`

```python
import opendiffrast.compat as dr

ctx = dr.RasterizeCudaContext()
rast, rast_db = dr.rasterize(ctx, pos_clip, tri, resolution=(512, 512))
uv, uv_da = dr.interpolate(vtx_uv, rast, tri, rast_db=rast_db, diff_attrs="all")

# Use 'linear-mipmap-linear' for nvdiffrast parity, or 'anisotropic' for sharper grazing views:
color = dr.texture(tex, uv, uv_da=uv_da, filter_mode="anisotropic", max_anisotropy=8)
img = dr.antialias(color, rast, pos_clip, tri)
```

### 2. High-Speed 2K–8K PBR Atlas Baking (`4×` RGSS MSAA + GPU Jump-Flood Dilation)

```python
import opendiffrast as dr

ctx = dr.RasterizeCudaContext()
# Single-pass fused rasterize + interpolate (zero intermediate rast/rast_db VRAM)
pos_3d, coverage = dr.rasterize_and_interpolate(
    ctx, uvs_clip, faces, verts_3d, resolution=(2048, 2048), msaa=4
)
mask = coverage[0] > 0

# Sample your 3D material field into `attrs` [H, W, C] at `pos_3d[0][mask]` ...
# Fill UV gutters on GPU in milliseconds (radius=0 floods full gutter for mipmap-safe borders):
attrs = dr.dilate_uv_atlas(attrs, mask, radius=0)
```

---

## API Overview

| Primitive | Description |
| --- | --- |
| `RasterizeContext` / `RasterizeCudaContext` / `RasterizeGLContext` | Headless device/backend context (`triton-cuda`, `torch-cuda`, or `torch-cpu`). |
| `rasterize(ctx, pos, tri, resolution, ranges=None, grad_db=True)` | Zero-argsort 2-pass tiled Triton GPU rasterizer + exact Olano–Greer homogeneous perspective-correct `(u, v, z_ndc, tri_id)` and analytical `rast_db`. |
| `rasterize_and_interpolate(ctx, pos, tri, attr, resolution, msaa=1\|4)` | Single-pass fused rasterize + attribute interpolation with optional `4×` Rotated-Grid Supersampling (RGSS MSAA). |
| `interpolate(attr, rast, tri, rast_db=None, diff_attrs=None)` | Fused Triton GPU forward + atomic-add backward vertex attribute interpolation + screen-space derivatives `out_da`. |
| `texture(tex, uv, uv_da=None, ..., filter_mode='linear', max_anisotropy=8)` | Differentiable `nearest`, `linear`, `linear-mipmap-nearest`, `linear-mipmap-linear`, and `anisotropic` EWA sampling with `wrap`/`clamp`/`zero` boundaries. |
| `antialias(color, rast, pos, tri, topology_hash=None, pos_gradient_boost=1.0)` | Vectorized dominant-axis analytical silhouette-edge antialiasing with visibility gradients `dL/dpos`. |
| `DepthPeeler(ctx, pos, tri, resolution, ...)` | Multi-layer front-to-back differentiable depth peeling (context manager & iterator). |
| `dilate_uv_atlas(tex, mask, radius=8)` | GPU Jump-Flood Algorithm (JFA) Voronoi UV gutter dilation across arbitrary channels (with CPU fallback). |

---

## Running Examples & Benchmarks

```bash
pytest -v
python examples/inverse_render_3d.py
python benchmarks/benchmark.py --triangles 100000 --resolutions 1024 2048 4096
```

## License

Clean-room implementation by **Grayguard Forge**, licensed under the [Apache License, Version 2.0](LICENSE).
