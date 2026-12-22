# OpenDiffRast

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)

OpenDiffRast is a headless PyTorch rasterizer for differentiable rendering and UV texture baking. The rendering primitives support PyTorch autograd. Optional Triton kernels accelerate supported CUDA operations.

**[2.2.0](CHANGELOG.md)** adds tiled CPU visibility, shared subpixel edge rules, rotated-grid sampling across backends, automatic mip filtering, principal-axis anisotropic filtering and cubemaps.

Use `opendiffrast.compat` to port common [nvdiffrast calls](https://nvlabs.github.io/nvdiffrast/). Test your scenes before switching. Differences remain where triangles cross the viewport or compete for depth. See [measurements and limitations](#measurements-and-limitations).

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

### Windows CUDA

Use [Triton Windows](https://github.com/woct0rdho/triton-windows) in the same environment as CUDA PyTorch. Select the matching minor version from the project's compatibility table. The following commands target the tested Python 3.12 and PyTorch 2.7.1 environment on Windows x64. Start with a fresh environment and a compatible NVIDIA driver.

```powershell
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install "triton-windows==3.3.1.post21"
python -m pip install -e ".[dev]"
python -c "import torch, triton; print(torch.__version__, triton.__version__, torch.cuda.is_available())"
python -m pytest -q
```

Use the full executable path for embedded Python. Check the project's notes on matching `include` and `libs` folders and the Visual C++ runtime. Avoid installing both Triton distributions in one environment. CUDA float32 rasterization uses Triton when available. CPU and other fallback paths use PyTorch.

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
| `rasterize(ctx, pos, tri, resolution, ranges=None, grad_db=True)` | Tiled GPU or PyTorch visibility with perspective-correct `(u, v, z_ndc, tri_id)` and analytical `rast_db`. |
| `rasterize_and_interpolate(ctx, pos, tri, attr, resolution, msaa=1\|4)` | Resolve linear attributes over one or four rotated-grid samples. Eligible CUDA forward calls use a fused kernel. |
| `interpolate(attr, rast, tri, rast_db=None, diff_attrs=None)` | Fused Triton GPU forward + atomic-add backward vertex attribute interpolation + screen-space derivatives `out_da`. |
| `texture(tex, uv, uv_da=None, ..., filter_mode='auto', max_anisotropy=8)` | Differentiable `nearest`, `linear`, `linear-mipmap-nearest`, `linear-mipmap-linear`, and `anisotropic` sampling with `wrap`/`clamp`/`zero`/`cube` boundaries. |
| `antialias(color, rast, pos, tri, topology_hash=None, pos_gradient_boost=1.0)` | Vectorized dominant-axis analytical silhouette-edge antialiasing with visibility gradients `dL/dpos`. |
| `DepthPeeler(ctx, pos, tri, resolution, ...)` | Multi-layer front-to-back differentiable depth peeling (context manager & iterator). |
| `bake_uv(ctx, clip, faces, xyz, size, sample, channels, msaa=1)` | Single-mesh export with one or four surface samples per texel and full gutter padding. |
| `dilate_uv_atlas(tex, mask, radius=8, *, use_triton=True)` | GPU jump flooding or CPU nearest-seed dilation. Zero or None fills all reachable gutters. Positive radii are measured in pixels. |

---

## Compatibility notes

- `texture` now uses bilinear filtering without derivatives or bias and trilinear filtering with either. Set `filter_mode="linear"` to preserve the previous default. `max_mip_level` is the inclusive highest index, so 0 selects the base and 1 permits one downsample. Constructed pyramids include the base. User-supplied lists may start with level 1. Odd dimensions use adaptive pooling, an extension to the reference behavior.
- `boundary_mode="cube"` accepts `[B,6,N,N,C]` faces in +X, -X, +Y, -Y, +Z, -Z order, `[B,H,W,3]` directions and optional `[B,H,W,6]` derivatives. Use `texture_construct_mip(tex, cube_mode=True)` for a cached pyramid. Bilinear taps cross face seams. Invalid directions return zero.
- `compat.rasterize(..., grad_db=False)` retains the forward derivative buffer and detaches it. The native `opendiffrast.rasterize` call can still omit that buffer. `compat.interpolate` returns an empty final dimension when derivatives are absent. `get_log_level` and `set_log_level` control the library logger. Manual GL context methods are headless no-ops.
- Positive-w triangles use half-open edges on a 1/16-pixel grid. Coverage includes the lower and left edges of an axis-aligned rectangle. Interpolation uses continuous coordinates, with barycentric weights constrained to the triangle. Equal computed depths prefer the lower triangle ID. Faces crossing the eye plane use conservative bounds and homogeneous edge tests. Geometry near clipping planes, silhouette gradients, and depth ties warrant application-specific checks.
- `anisotropic` uses up to eight trilinear taps along the principal axis of the texel footprint. This is a line filter, distinct from full elliptical weighted averaging. The extra taps and seam-aware cube sampling can cost more memory and time.

## Measurements and limitations

These results cover one synthetic workload run on an RTX 4090 Laptop GPU with PyTorch 2.7.1+cu128 and triton-windows 3.3.1.post21. The previous comparison used unequal derivative outputs and has been withdrawn.

| 100,000 triangles | OpenDiffRast median ms | nvdiffrast 0.4.0 median ms | Extra allocated MiB, OD / NV |
| --- | ---: | ---: | ---: |
| 1024² | 1.73 | 0.65 | 54.9 / 44.0 |
| 2048² | 2.05 | 1.19 | 179.4 / 176.0 |
| 4096² | 3.40 | 4.29 | 707.4 / 704.0 |
| 8192² | 8.80 | 15.66 | 2819.4 / 2816.0 |

Both calls keep raster, screen derivatives and three interpolated channels live. The benchmark synchronizes CUDA around each forward pass, alternates order, warms each implementation 10 times and records 30 samples. Memory measures the increase over the pre-call PyTorch allocation baseline. Driver allocations and persistent workspace outside that measurement are excluded. The optional `--fused` run returns fewer outputs and is reported separately. These timings exclude backward, texture lookup, baking and dilation.

- [Raw timing samples and percentiles](benchmarks/results/latency.json) and [CPU run](benchmarks/results/cpu.json). The four-thread CPU run took a median 69.83 ms for 10,000 grid triangles at 512².
- [Numerical results](benchmarks/results/quality.json) show zero coverage and ID disagreements on the 1K, 2K and 4K grid. Maximum absolute barycentric/depth error on matching foreground pixels was 1.20e-7 or less. This atlas has constant depth and w.
- On 512 overlapping perspective triangles at 512², 23 pixels differed in coverage and 107 differed in ID including coverage. Maximum shared-ID derivative error reached 0.01531. Restricting the test to fully in-viewport triangles eliminated coverage differences and left 41 ID disagreements. The gradient comparison uses a separate textured triangle and excludes silhouette pixels.
- The periodic texture stress test holds an 8 by 1 texel footprint fixed and rotates the screen basis through 0°, 22.5°, 45° and 90°. Against a 16 by 16 midpoint integration of bilinear samples, anisotropic filtering scored 33.52 dB and trilinear scored 17.38 dB at all four angles. This measures one synthetic pattern. It does not predict image quality across materials.

## Reproducing the checks

GitHub Actions tests CPU builds. Run CUDA validation locally with a compatible Triton runtime. The comparison flag requires a separately installed nvdiffrast subject to its own license. Without the flag, quality checks use OpenDiffRast CPU float64 as a numerical reference.

```bash
python -m pytest -q
python examples/inverse_render_3d.py
python benchmarks/benchmark.py --device cpu --triangles 10000 --resolutions 512 --output cpu.json
python -c "import opendiffrast as dr; assert dr.RasterizeContext().backend == 'triton-cuda'"
python benchmarks/benchmark.py --device cuda --compare-nvidia --triangles 100000 --resolutions 1024 2048 4096 8192 --warmup 10 --iterations 30 --output latency.json
python benchmarks/quality.py --device cuda --compare-nvidia --triangles 100000 --resolutions 1024 2048 4096 --output quality.json
```

Set `OMP_NUM_THREADS=4` to match the recorded host thread count. Reduce resolution or triangle count on memory-limited hardware.

## License

Developed by **Grayguard Forge** and licensed under the [Apache License, Version 2.0](LICENSE).
