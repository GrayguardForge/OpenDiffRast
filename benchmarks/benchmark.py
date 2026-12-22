"""Synchronized forward-only measurements on a deterministic synthetic UV grid."""
from __future__ import annotations

import argparse
import platform
import statistics
from importlib import metadata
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


def environment(device, compare):
    versions = {}
    for name in ("torch", "triton", "triton-windows", "nvdiffrast"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return dict(python=platform.python_version(), os=platform.system(), packages=versions,
                opendiffrast=od.__version__, cuda=torch.version.cuda, threads=torch.get_num_threads(),
                device=torch.cuda.get_device_name() if device == "cuda" else platform.processor(),
                backend=od.RasterizeContext(device).backend, compare_nvidia=compare)


def reference(device):
    if device != "cuda":
        raise ValueError("--compare-nvidia requires CUDA and a separately installed reference")
    import nvdiffrast.torch as nv
    return nv, nv.RasterizeCudaContext()


def forward(lib, ctx, mesh, resolution):
    pos, tri, attr = mesh
    rast, db = lib.rasterize(ctx, pos, tri, [resolution]*2, grad_db=True)
    values, _ = lib.interpolate(attr, rast, tri)
    if db is None or db.shape != rast.shape or values.shape[-1] != 3:
        raise RuntimeError("Mismatched benchmark outputs")
    return rast, db, values


def measure(cases, warmup, iterations, device):
    """Rotate first runner and release all returned tensors between invocations."""
    samples = {name: [] for name in cases}
    memory = {name: [] for name in cases}
    names = list(cases)
    cuda = device == "cuda"
    for i in range(warmup + iterations):
        for name in names:
            if cuda:
                torch.cuda.synchronize()
                baseline = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            outputs = cases[name]()
            if cuda:
                torch.cuda.synchronize()
            elapsed = 1000 * (time.perf_counter() - start)
            if i >= warmup:
                samples[name].append(elapsed)
                if cuda:
                    memory[name].append(torch.cuda.max_memory_allocated() - baseline)
            del outputs
        names = names[1:] + names[:1]
    result = {}
    for name, times in samples.items():
        q = statistics.quantiles(times, n=10, method="inclusive")
        peak = max(memory[name])/2**20 if cuda else None
        result[name] = dict(median_ms=statistics.median(times), p10_ms=q[0], p90_ms=q[8],
                            peak_extra_allocated_MiB=peak, samples_ms=times)
    return result


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--compare-nvidia", action="store_true")
    ap.add_argument("--triangles", type=int, default=10000)
    ap.add_argument("--resolutions", type=int, nargs="+", default=[512])
    ap.add_argument("--seed", type=int, default=1729)
    ap.add_argument("--output", type=pathlib.Path)
    return ap


def report(args):
    if min(args.triangles, *args.resolutions) <= 0:
        raise ValueError("Positive triangle counts and dimensions required")
    torch.manual_seed(args.seed)
    return dict(environment=environment(args.device, args.compare_nvidia),
                arguments={k: v for k, v in vars(args).items() if k != "output"}, results={})


def save(data, path):
    text = json.dumps(data, indent=2, allow_nan=False)
    if path:
        path.write_text(text + "\n", encoding="utf8")
    else:
        print(text)


@torch.no_grad()
def main():
    ap = parser()
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iterations", type=int, default=20)
    ap.add_argument("--fused", action="store_true", help="Time a separate reduced-output workload")
    args = ap.parse_args()
    if args.iterations < 2 or args.warmup < 1:
        ap.error("Use at least one warmup and two measured iterations")
    data = report(args)
    device = args.device
    ctx = od.RasterizeContext(device)
    mesh = make_synthetic_uv_atlas(args.triangles, device)
    if args.compare_nvidia:
        nv, nc = reference(device)
    for r in args.resolutions:
        cases = {"opendiffrast": lambda: forward(od, ctx, mesh, r)}
        if args.compare_nvidia:
            cases["nvdiffrast"] = lambda: forward(nv, nc, mesh, r)
        result = measure(cases, args.warmup, args.iterations, device)
        if args.fused:
            fused = {"attributes_and_coverage": lambda: od.rasterize_and_interpolate(ctx, *mesh, r)}
            result["separate_workload"] = measure(fused, args.warmup, args.iterations, device)
        data["results"][r] = result
    save(data, args.output)


if __name__ == "__main__":
    main()
