"""Portable benchmark suite for OpenDiffRast v2.0.

Measures steady-state rasterization + interpolation throughput and peak VRAM across
1K/2K/4K/8K resolutions on CUDA (or CPU), and automatically compares against
`nvdiffrast` if it is installed in the current Python environment.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import opendiffrast as od


def make_synthetic_uv_atlas(num_triangles: int, device: str):
    """Generate a non-overlapping packed grid of triangles covering a UV atlas."""
    side = int((num_triangles // 2) ** 0.5) + 1
    n_quads = side * side
    gx, gy = torch.meshgrid(
        torch.arange(side, device=device, dtype=torch.float32),
        torch.arange(side, device=device, dtype=torch.float32),
        indexing="ij",
    )
    x0 = (gx.reshape(-1) / side) * 1.9 - 0.95
    y0 = (gy.reshape(-1) / side) * 1.9 - 0.95
    step = (1.9 / side) * 0.92
    x1 = x0 + step
    y1 = y0 + step

    v0 = torch.stack([x0, y0, torch.zeros_like(x0), torch.ones_like(x0)], dim=-1)
    v1 = torch.stack([x1, y0, torch.zeros_like(x0), torch.ones_like(x0)], dim=-1)
    v2 = torch.stack([x1, y1, torch.zeros_like(x0), torch.ones_like(x0)], dim=-1)
    v3 = torch.stack([x0, y1, torch.zeros_like(x0), torch.ones_like(x0)], dim=-1)
    pos = torch.stack([v0, v1, v2, v3], dim=1).reshape(1, n_quads * 4, 4).contiguous()

    base = torch.arange(n_quads, device=device, dtype=torch.int32) * 4
    t0 = torch.stack([base, base + 1, base + 2], dim=-1)
    t1 = torch.stack([base, base + 2, base + 3], dim=-1)
    tri = torch.cat([t0, t1], dim=0)[:num_triangles].contiguous()
    attr = torch.randn((1, pos.shape[1], 3), device=device, dtype=torch.float32)
    return pos, tri, attr


def run_benchmark(num_triangles: int = 100_000, resolutions: tuple[int, ...] = (1024, 2048, 4096)):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pos, tri, attr = make_synthetic_uv_atlas(num_triangles, device)

    try:
        import nvdiffrast.torch as nv
    except Exception:
        nv = None

    ctx_od = od.RasterizeContext(device=device)
    ctx_nv = nv.RasterizeCudaContext() if (nv is not None and device == "cuda") else None

    results = {
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "backend": ctx_od.backend,
        "opendiffrast_version": od.__version__,
        "triangles": int(tri.shape[0]),
        "cases": [],
    }

    for sz in resolutions:
        row = {"resolution": f"{sz}x{sz}"}
        iters = 3 if sz >= 4096 else 5

        if ctx_nv is not None:
            for _ in range(2):
                r, _ = nv.rasterize(ctx_nv, pos, tri, [sz, sz])
                _ = nv.interpolate(attr, r, tri)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            for _ in range(iters):
                r, _ = nv.rasterize(ctx_nv, pos, tri, [sz, sz])
                _ = nv.interpolate(attr, r, tri)
            torch.cuda.synchronize()
            row["nvdiffrast_ms"] = round((time.perf_counter() - t0) / iters * 1000.0, 2)
            row["nvdiffrast_vram_mb"] = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
            del r
            torch.cuda.empty_cache()

        for _ in range(2):
            r, _ = od.rasterize(ctx_od, pos, tri, [sz, sz], grad_db=False)
            _ = od.interpolate(attr, r, tri)
        if device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for _ in range(iters):
            r, _ = od.rasterize(ctx_od, pos, tri, [sz, sz], grad_db=False)
            _ = od.interpolate(attr, r, tri)
        if device == "cuda":
            torch.cuda.synchronize()
            row["opendiffrast_dropin_vram_mb"] = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        row["opendiffrast_dropin_ms"] = round((time.perf_counter() - t0) / iters * 1000.0, 2)
        del r
        if device == "cuda":
            torch.cuda.empty_cache()

        for _ in range(2):
            _ = od.rasterize_and_interpolate(ctx_od, pos, tri, attr, [sz, sz], msaa=1)
        if device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for _ in range(iters):
            p, c = od.rasterize_and_interpolate(ctx_od, pos, tri, attr, [sz, sz], msaa=1)
        if device == "cuda":
            torch.cuda.synchronize()
            row["opendiffrast_fused_vram_mb"] = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        row["opendiffrast_fused_ms"] = round((time.perf_counter() - t0) / iters * 1000.0, 2)
        del p, c
        if device == "cuda":
            torch.cuda.empty_cache()

        results["cases"].append(row)
        print(json.dumps(row))

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark OpenDiffRast v2.0")
    parser.add_argument("--triangles", type=int, default=100_000)
    parser.add_argument("--resolutions", type=int, nargs="+", default=[1024, 2048, 4096])
    args = parser.parse_args()
    run_benchmark(args.triangles, tuple(args.resolutions))
