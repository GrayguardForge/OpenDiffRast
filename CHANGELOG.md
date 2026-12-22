# Changelog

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
