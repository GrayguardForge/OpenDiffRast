# Changelog

## 2.2.2

- Fix `texture()` returning Python `int(0)` when all `uv_da` derivatives are `NaN`, and prevent float32 overflow (`Inf - Inf = NaN`) in `_footprint()` and anisotropic span calculation on extreme finite grazing derivatives.
- Propagate `NaN` inputs consistently across all `texture()` filter and boundary modes (`nearest`, `linear`, mipmapped, `anisotropic`, and `cube`) instead of silently turning `NaN` UVs into texel `0` or `NaN` cubemap directions into black, while keeping finite `(0, 0, 0)` cubemap background directions returning zero. Added opt-in strict `check_finite` validation (`RasterizeContext(..., check_finite=True)`, `texture(..., check_finite=True)`, or `OPENDIFFRAST_CHECK_FINITE=1`).
- Replace mesh-wide `_normalize_clip` with per-triangle power-of-two normalization on both CPU and Triton CUDA so a single distant vertex (`w = 1e20`) or huge finite coordinates (`1e30, w = 1`) never underflow or overflow other triangles. Guard `needs_clipping`, `clip_faces`, and Triton tile binning against non-finite vertices.
- Speed up large/full-screen triangles on the CPU visibility path with separable 2D bounding-box rasterization and early hit/depth filtering, and vectorize `antialias_construct_topology_hash`.

## 2.2.1

- Clip before snapping to the subpixel grid and preserve source triangle IDs through clipping. Compute visibility depth on that grid while evaluating returned values on the original face.
- Use visibility depth for successive peeled layers. Apply sample offsets after clipping so rotated samples agree across fused, differentiable and baking paths.
- Add CPU and CUDA regression tests for viewport boundaries, intersecting layers, range IDs, clipped batches and gradients. Record fresh measurements including extra scenes with depth clipping.

## 2.2.0

- Normalized homogeneous scale, unified half-open coverage and depth ties, and replaced exhaustive CPU visibility with bounded triangle tiles.
- Aligned four-sample offsets across the fused, differentiable, CPU and baking paths.
- Changed the texture default to auto and the mip cap to an inclusive level index. Explicit linear mode retains the previous filtering behavior.
- Added principal-axis footprint filtering, cube faces and seamless bilinear taps, context and logging hooks, and compatibility derivative buffers.
- Replaced the earlier benchmark table with matched measurements, numerical and image comparisons, raw JSON and a viewport stress test. Documented remaining disagreements and Windows setup.

## 2.1.0

- Added `bake_uv` for inference-time material baking. Four-sample mode evaluates the material at each covered position to avoid off-surface queries across UV seams.
- Fixed CPU atlas dilation stopping after 32 steps. Full-image mode now uses the nearest valid seed, and bounded padding uses Euclidean distance. Equal-distance ties may differ across backends.
- Added a CPU UV fallback for kernel failures during baking. The material callback still runs on the input device.
- Added NumPy and SciPy as runtime dependencies and exposed `bake_uv` through both public import paths.
- Added tests for seams, coverage, channel validation, empty atlas batches, radius limits and kernel failure recovery. Updated examples to distinguish linear attribute interpolation from material lookup.
