# Changelog

## 2.1.0

- Added `bake_uv` for inference-time material baking. Four-sample mode evaluates the material at each covered position to avoid off-surface queries across UV seams.
- Fixed CPU atlas dilation stopping after 32 steps. Full-image mode now uses the nearest valid seed, and bounded padding uses Euclidean distance. Equal-distance ties may differ across backends.
- Added a CPU UV fallback for kernel failures during baking. The material callback still runs on the input device.
- Added NumPy and SciPy as runtime dependencies and exposed `bake_uv` through both public import paths.
- Added tests for seams, coverage, channel validation, empty atlas batches, radius limits and kernel failure recovery. Updated examples to distinguish linear attribute interpolation from material lookup.
