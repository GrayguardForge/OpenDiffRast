"""Surface-aware texture baking. UVs use clip coordinates, with z=0, w=1."""
from subprocess import CalledProcessError
import warnings

import torch

from .clip import clip_faces, needs_clipping
from .dilate import dilate_uv_atlas
from .rasterize import OFFSETS, _inside, rasterize_and_interpolate


def _cpu_uv(clip, faces, xyz, height, width, offset=(0., 0.)):
    """Rasterize only triangle bounding boxes. Never allocate faces x atlas."""
    import numpy as np
    points = clip[0].cpu()
    clip_needed = needs_clipping(points)
    center = np.array([width/2, height/2])
    sample = np.array(offset) + .5
    uv = points[:, :2].numpy().astype(np.float64) * center + (center - sample)
    triangles = faces.cpu().long()
    coords = xyz[0].cpu().numpy()
    out = np.zeros((height * width, 3), dtype=np.float32)
    hit = np.zeros(len(out), dtype=bool)
    for start in range(0, len(triangles), 32768):
        f = triangles[start:start+32768]
        if clip_needed:
            ndc, source = clip_faces(points[f])
            projected = ndc[..., :2].numpy()
            f = f[source]
        else:
            projected = points[:, :2].numpy()[f.numpy()]
        f = f.numpy()
        pts = uv[f]
        grid = np.rint(projected * (center*16).astype(np.float32)).astype(np.int64)
        grid += ((center - sample)*16).astype(np.int64)
        lo = np.maximum(np.ceil(grid.min(1)/16).astype(np.int64), 0)
        hi = np.minimum(np.floor(grid.max(1)/16).astype(np.int64), [width-1, height-1])
        sx, sy = np.maximum(0, hi-lo+1).T
        end = np.cumsum(sx*sy)
        if not len(end):
            continue
        a, b, c = pts.transpose(1, 0, 2)
        u, v = b-a, c-a
        det = u[:, 0]*v[:, 1] - u[:, 1]*v[:, 0]
        for first in range(0, int(end[-1]), 262144):
            k = np.arange(first, min(first+262144, end[-1]))
            i = np.searchsorted(end, k, side="right")
            rel = k - end[i] + sx[i]*sy[i]
            x, y = lo[i, 0]+rel%sx[i], lo[i, 1]+rel//sx[i]
            dx, dy = x-a[i, 0], y-a[i, 1]
            with np.errstate(divide="ignore", invalid="ignore"):
                t = (dx*v[i, 1]-dy*v[i, 0])/det[i]
                r = (dy*u[i, 0]-dx*u[i, 1])/det[i]
                mask = _inside(*grid[i].transpose(1, 0, 2), 16*x, 16*y) & (det[i] != 0)
            idx = (x+y*width)[mask]
            corners = coords[f[i[mask]]]
            t, r = t[mask, None], r[mask, None]
            first_weight, second_weight = np.maximum(0., 1-t-r), np.maximum(0., t)
            norm = np.maximum(1., first_weight + second_weight)
            u0, u1 = first_weight/norm, second_weight/norm
            out[idx] = corners[:, 0]*u0 + corners[:, 1]*u1 + corners[:, 2]*(1-u0-u1)
            hit[idx] = True
    return (torch.from_numpy(out.reshape(height, width, 3)).to(clip.device),
            torch.from_numpy(hit.reshape(height, width)).to(clip.device))


def _fallback(ctx, exc):
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        raise exc
    # Kernel compilation or driver setup failures can occur after importing Triton.
    warnings.warn(f"UV kernel unavailable ({exc}). Using CPU UV fallback.", RuntimeWarning)
    ctx.use_triton = False


@torch.no_grad()
def bake_uv(ctx, clip, faces, xyz, size, sample, channels, msaa=1):
    """Sample material channels at every covered point before resolving a pixel.

    Supply [1,V,4] UV clip coordinates (z=0, w=1), [F,3] integer faces
    and [1,V,3] XYZ positions. Use non-overlapping UV charts. The sample
    callback accepts [N,3] float32 positions and returns [N,channels] or
    [1,N,channels] on the same device. Returns a gutter-filled float32
    [size,size,channels] atlas and a boolean [size,size] coverage mask.
    This export operation runs without gradients. Kernel setup failure
    disables Triton for this context. Sampling stays on the mesh device.
    One sample plane is live at a time, including for 4K bakes.
    """
    if any(type(n) is not int for n in (size, channels, msaa)) or msaa not in OFFSETS or size < 1:
        raise ValueError("Expected 1 or 4 samples and a positive atlas size")
    if clip.ndim != 3 or clip.shape[0] != 1 or clip.shape[-1] != 4 or xyz.shape != (*clip.shape[:2], 3):
        raise ValueError("Expected one UV mesh with matching XYZ positions")
    if faces.ndim != 2 or faces.shape[1] != 3 or not faces.numel() or faces.min() < 0 or faces.max() >= clip.shape[1]:
        raise ValueError("Invalid UV faces")
    if faces.dtype not in (torch.int32, torch.int64) or channels < 1:
        raise ValueError("Expected integer faces and at least one material channel")
    if not clip.is_floating_point() or not xyz.is_floating_point():
        raise ValueError("Expected floating-point clip and XYZ tensors")
    clip, xyz = clip.float(), xyz.float()
    if not torch.isfinite(clip).all() or not torch.isfinite(xyz).all():
        raise ValueError("Non-finite UVs or vertices")
    if (clip[...,2]!=0).any() or (clip[...,3]!=1).any():
        raise ValueError("UV clip coordinates require z=0 and w=1")
    if (ctx.device.type != clip.device.type or xyz.device != clip.device or
            (ctx.device.index is not None and ctx.device.index != clip.device.index)):
        raise ValueError("Context and mesh must use the same device")
    faces = faces.to(device=clip.device, dtype=torch.int32).contiguous()
    result = torch.zeros((size*size, channels), device=clip.device, dtype=torch.float32)
    count = torch.zeros(size*size, device=clip.device, dtype=torch.uint8)
    for ox, oy in OFFSETS[msaa]:
        if ctx.use_triton and clip.is_cuda:
            try:
                points, coverage = rasterize_and_interpolate(
                    ctx, clip, faces, xyz, [size, size], msaa=1, _offset=(ox, oy))
                pos, mask = points[0], coverage[0] > 0
                del points, coverage
            except (ImportError, OSError, RuntimeError, SystemError, CalledProcessError) as exc:
                _fallback(ctx, exc)
        if not ctx.use_triton or not clip.is_cuda:
            pos, mask = _cpu_uv(clip, faces, xyz, size, size, (ox, oy))
        indices = mask.flatten().nonzero().flatten()
        for idx in indices.split(1048576):
            if idx.numel():
                values = sample(pos.view(-1, 3)[idx])
                if not isinstance(values, torch.Tensor) or values.device != result.device:
                    raise ValueError("Sampler must return a tensor on the mesh device")
                if values.shape not in ((idx.numel(), channels), (1, idx.numel(), channels)):
                    raise ValueError("Expected a material value per sample and channel")
                result[idx] += values.reshape(-1, channels).float()
                del values
                count[idx] += 1
        del pos, mask, indices
    if not count.any():
        raise ValueError("No texels covered by the UV layout")
    mask = count.view(size, size) > 0
    result.div_(count.clamp_min_(1).unsqueeze(-1))
    result = result.view(size, size, channels)
    if ctx.use_triton and result.is_cuda:
        try:
            return dilate_uv_atlas(result, mask, radius=0), mask
        except (ImportError, OSError, RuntimeError, SystemError, CalledProcessError) as exc:
            _fallback(ctx, exc)
    return dilate_uv_atlas(result, mask, radius=0, use_triton=False), mask
