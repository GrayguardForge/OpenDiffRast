# OpenDiffRast

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)

OpenDiffRast is a headless PyTorch rasterizer for differentiable rendering and UV texture baking. The rendering primitives support PyTorch autograd. Optional Triton kernels accelerate supported CUDA operations.

**New in [2.1.0](CHANGELOG.md)** — `bake_uv` evaluates your material at each covered surface point before averaging the results. It also returns a coverage mask so you can distinguish painted texels from padded gutters.

- Use `opendiffrast.compat` for the familiar rasterization, interpolation and texture interfaces. Validate compatibility with your own scene and gradient requirements.
- Run on CPU with PyTorch, NumPy and SciPy. GPU acceleration requires a compatible CUDA-enabled PyTorch build and Triton runtime.
- No OpenGL context is required.

---

## Grazing-Angle Sharpness: `8×` Anisotropic EWA vs. Isotropic Mipmaps

![Grazing-angle sharpness comparison: 16x SSAA Ground Truth vs NVIDIA nvdiffrast 0.4.0 vs OpenDiffRast v2.0 8x Anisotropic EWA](docs/anisotropic_sharpness.png)

Against a 16× supersampled ground-truth reference, `OpenDiffRast`'s differentiable `filter_mode="anisotropic"` (`max_anisotropy=8`) achieves **`27.42 dB`** full-plane / **`24.98 dB`** grazing PSNR compared to isotropic `linear-mipmap-linear`'s `21.63 dB` / `19.95 dB` (**`+5.03 dB` to `+5.79 dB` sharper**, ~3.8× lower MSE).

---

## Historical v2.0 benchmarks (RTX 4090 Laptop GPU, 100,000-Face UV Atlas)

These v2.0 results cover linear interpolation on one GPU. Measure `bake_uv` separately with your own material callback to include lookup and dilation costs.

Steady-state `rasterize + interpolate` latency and peak allocated VRAM (PyTorch `2.7.1+cu128`, Triton `3.3.1`):

| Resolution (`100K` Faces) | `nvdiffrast 0.4.0` | `OpenDiffRast v2.0` Drop-In | `OpenDiffRast v2.0` Fused | Speedup | Peak VRAM Delta |
| --- | ---: | ---: | ---: | ---: | ---: |
| `1024 × 1024` | `12.53 ms` · `89.7 MB` | `12.50 ms` · `93.2 MB` | **`7.37 ms` · `70.0 MB`** | **1.7× faster** | **−22%** |
| `2048 × 2048` | `30.41 ms` · `269.7 MB` | `20.19 ms` · `225.5 MB` | **`9.29 ms` · `166.4 MB`** | **3.3× faster** | **−38%** |
| `4096 × 4096` | `40.62 ms` · `989.7 MB` | **`2.68 ms`** · `754.8 MB` | `3.89 ms` · **`551.6 MB`** | **15.2× faster** (drop-in) | **−44%** |
| `8192 × 8192` | `26.74 ms` · `3,869.7 MB` | **`7.65 ms`** · `2,871.0 MB` | `10.75 ms` · **`2,092.3 MB`** | **3.5× faster** (drop-in) | **−46%** |

**Parity vs. `nvdiffrast 0.4.0` (drop-in mode):**
- Perspective-correct `(u, v, z_ndc)` max error: **`1.79 × 10⁻⁷`**
- Screen-space `rast_db` max error: **`1.49 × 10⁻⁸`**
- Backward gradient cosine similarity: `dL/dpos = 0.99945`, `dL/duv = 0.99966`, `dL/dtex = 0.99986`

---

## Installation

```bash
pip install git+https://github.com/GrayguardForge/OpenDiffRast.git
```

For local development and CPU testing:

```bash
git clone https://github.com/GrayguardForge/OpenDiffRast.git
cd OpenDiffRast
pip install -e ".[dev]"
pytest -v
```

---

## Quick Start

### 1. Rendering with the compatibility interface

```python
import opendiffrast.compat as dr

ctx = dr.RasterizeCudaContext()
rast, rast_db = dr.rasterize(ctx, pos_clip, tri, resolution=(512, 512))
uv, uv_da = dr.interpolate(vtx_uv, rast, tri, rast_db=rast_db, diff_attrs="all")

# Use anisotropic filtering at grazing angles.
color = dr.texture(tex, uv, uv_da=uv_da, filter_mode="anisotropic", max_anisotropy=8)
img = dr.antialias(color, rast, pos_clip, tri)
```

### 2. Bake a procedural material to a UV atlas

Use `rasterize_and_interpolate` for linear attributes such as vertex colours. When a pixel straddles two UV islands, its average XYZ position may be in empty space. For material lookup, `bake_uv` samples each covered point separately, then averages the material values.

```python
import torch
import opendiffrast as dr

ctx = dr.RasterizeContext("cpu")
clip = torch.tensor([[[-1., -1., 0., 1.], [1., -1., 0., 1.], [-1., 1., 0., 1.]]])
faces = torch.tensor([[0, 1, 2]], dtype=torch.int32)
xyz = clip[..., :3].contiguous()

def material(points):
    return points.square()  # [N, 3] RGB values

atlas, mask = dr.bake_uv(ctx, clip, faces, xyz, size=256,
                         sample=material, channels=3, msaa=4)
assert atlas.shape == (256, 256, 3)
assert mask.dtype == torch.bool
```

Use a single mesh with non-overlapping UV charts. Map normalized UVs to `(2u-1, 2v-1, 0, 1)`. The first row corresponds to the low end of the V coordinate. Supply clip coordinates shaped `[1,V,4]`, faces `[F,3]` and positions `[1,V,3]`. For CUDA, create a CUDA context and move the mesh tensors to that device.

The callback receives batches of float32 positions and returns `[N,C]` or `[1,N,C]` on the mesh device. The boolean mask marks coverage before dilation. The float32 atlas includes filled gutters. This export function runs under `torch.no_grad()`.

If a UV kernel cannot start, the baker warns and disables Triton for that context. UV processing can fall back to CPU while the callback stays on the mesh device. CUDA out-of-memory and callback errors propagate.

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
| `bake_uv(ctx, clip, faces, xyz, size, sample, channels, msaa=1)` | Single-mesh export with one or four surface samples per texel and full gutter padding. |
| `dilate_uv_atlas(tex, mask, radius=8, *, use_triton=True)` | GPU jump flooding or CPU nearest-seed dilation. Zero or None fills all reachable gutters. Positive radii are measured in pixels. |

---

## GPU validation

Install CUDA-enabled PyTorch and a compatible Triton build. On platforms supported by the `triton` package, install the `.[dev,triton]` extras. Run the following checks on a CUDA machine before tagging a release. The first command ensures the GPU tests will run.

```bash
python -c "import opendiffrast as dr; assert dr.RasterizeContext().backend == 'triton-cuda'"
python -m pytest -v
```

## Running Examples & Benchmarks

```bash
pytest -v
python examples/inverse_render_3d.py
python benchmarks/benchmark.py --triangles 100000 --resolutions 1024 2048 4096
```

## License

Developed by **Grayguard Forge** and licensed under the [Apache License, Version 2.0](LICENSE).
