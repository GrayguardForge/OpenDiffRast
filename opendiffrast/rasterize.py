"""Exact homogeneous perspective-correct differentiable rasterizer (Apache-2.0).

Supports:
  - Fused 16x16 tiled Triton GPU kernel on CUDA float32 (zero O(T*H*W) memory).
  - Bounding-box tiled PyTorch backend on CPU, CUDA, and float64 (for gradcheck).
  - Analytical backward pass for (u, v, z_ndc) and
    screen-space barycentric derivatives rast_db = (du/dx, du/dy, dv/dx, dv/dy)
    w.r.t. clip-space homogeneous vertex positions pos[..., 4].
  - Both batched mode (pos: [B, V, 4]) and nvdiffrast instanced ranges mode
    (pos: [V, 4], ranges: [B, 2]).
  - Optional per-pixel depth-peeling state (min_depth, prev_tri).
"""

from __future__ import annotations

import torch
from torch import Tensor

from .context import RasterizeContext
from .clip import clip_faces, needs_clipping


OFFSETS = {1: ((0., 0.),),
           4: ((-.375, -.125), (.125, -.375), (.375, .125), (-.125, .375))}


def _parse_resolution(resolution) -> tuple[int, int]:
    if isinstance(resolution, int):
        h = w = resolution
    elif isinstance(resolution, (list, tuple)) and len(resolution) == 2:
        h, w = int(resolution[0]), int(resolution[1])
    else:
        raise ValueError(f"resolution must be (H, W) or int, got {resolution!r}")
    if h <= 0 or w <= 0:
        raise ValueError(f"resolution must be positive, got ({h}, {w})")
    return h, w


def _unpack_triangles(pos: Tensor, tri: Tensor, ranges: Tensor | None):
    """Normalize batched or ranges-mode inputs into flat active triangle arrays.

    Returns:
        B: batch size
        pos_flat: [B, V, 4] (batched) or [1, V, 4] (ranges)
        tri_long: [T, 3] int64
        v0, v1, v2: [N, 4] active triangle vertices across all batches
        batch_ids: [N] int64 batch index
        tri_ids_1based: [N] int64 1-based index into `tri`
        is_ranges: bool
    """
    if tri.dim() != 2 or tri.shape[1] != 3:
        raise ValueError(f"tri must have shape [T, 3], got {tuple(tri.shape)}")
    tri_long = tri.to(device=pos.device, dtype=torch.int64)
    T = tri_long.shape[0]

    if ranges is not None:
        if pos.dim() != 2 or pos.shape[1] != 4:
            raise ValueError(f"With ranges, pos must be [V, 4], got {tuple(pos.shape)}")
        if ranges.dim() != 2 or ranges.shape[1] != 2:
            raise ValueError(f"ranges must be [B, 2], got {tuple(ranges.shape)}")
        B = ranges.shape[0]
        ranges_cpu = ranges.detach().to("cpu", dtype=torch.int64)
        idx_list = []
        b_list = []
        for b in range(B):
            start = int(ranges_cpu[b, 0].item())
            count = int(ranges_cpu[b, 1].item())
            if start < 0 or count < 0 or start + count > T:
                raise ValueError(f"Invalid range [{start}, {start + count}) for T={T}")
            if count > 0:
                t_slice = torch.arange(start, start + count, device=pos.device, dtype=torch.int64)
                idx_list.append(t_slice)
                b_list.append(torch.full((count,), b, device=pos.device, dtype=torch.int64))
        if idx_list:
            t_idx = torch.cat(idx_list, dim=0)
            batch_ids = torch.cat(b_list, dim=0)
            t_verts = tri_long[t_idx]
            v0 = pos[t_verts[:, 0]]
            v1 = pos[t_verts[:, 1]]
            v2 = pos[t_verts[:, 2]]
            tri_ids_1based = t_idx + 1
        else:
            empty_v = pos.new_empty((0, 4))
            empty_i = torch.empty((0,), device=pos.device, dtype=torch.int64)
            v0 = v1 = v2 = empty_v
            batch_ids = tri_ids_1based = empty_i
        return B, pos.unsqueeze(0), tri_long, v0, v1, v2, batch_ids, tri_ids_1based, True

    if pos.dim() != 3 or pos.shape[2] != 4:
        raise ValueError(f"pos must have shape [B, V, 4] (or [V, 4] with ranges), got {tuple(pos.shape)}")
    B, V, _ = pos.shape
    if T > 0 and (int(tri_long.min().item()) < 0 or int(tri_long.max().item()) >= V):
        raise ValueError(f"tri indices out of range [0, {V})")
    if T == 0:
        empty_v = pos.new_empty((0, 4))
        empty_i = torch.empty((0,), device=pos.device, dtype=torch.int64)
        return B, pos, tri_long, empty_v, empty_v, empty_v, empty_i, empty_i, False

    # Flatten [B, T, 4] -> [B*T, 4]
    v0 = pos[:, tri_long[:, 0], :].reshape(B * T, 4)
    v1 = pos[:, tri_long[:, 1], :].reshape(B * T, 4)
    v2 = pos[:, tri_long[:, 2], :].reshape(B * T, 4)
    batch_ids = torch.arange(B, device=pos.device, dtype=torch.int64).repeat_interleave(T)
    tri_ids_1based = (torch.arange(T, device=pos.device, dtype=torch.int64) + 1).repeat(B)
    return B, pos, tri_long, v0, v1, v2, batch_ids, tri_ids_1based, False


@torch.no_grad()
def _torch_rasterize_visibility(
    v0: Tensor,
    v1: Tensor,
    v2: Tensor,
    batch_ids: Tensor,
    tri_ids_1based: Tensor,
    B: int,
    H: int,
    W: int,
    double_sided: bool = True,
    min_depth: Tensor | None = None,
    prev_tri: Tensor | None = None,
    _visibility_depth: Tensor | None = None,
    _offset=(0., 0.),
) -> Tensor:
    """Stream 8x8 triangle/tile pairs in bounded batches, including on CPU."""
    device, dtype = v0.device, v0.dtype
    best_z = v0.new_full((B * H * W,), 2.)
    winners = torch.zeros_like(best_z, dtype=torch.long)
    if _visibility_depth is not None:
        _visibility_depth.fill_(2.)
    if not len(v0):
        return winners.view(B, H, W)
    verts = torch.stack((v0, v1, v2), 1)
    if needs_clipping(verts):
        ndc, source = clip_faces(verts)
        if not source.numel():
            return winners.view(B, H, W)
        batch_ids, tri_ids_1based = batch_ids[source], tri_ids_1based[source]
        verts = verts[source]
    else:
        ndc = verts[..., :3] * verts[..., 3:].reciprocal()
    scale = verts.new_tensor([W, H]) * 8
    snapped = (ndc[..., :2] * scale).round().long() + scale.long()
    extent = snapped.new_tensor([W, H])
    low = (snapped.amin(1) // 16).clamp_min(0)
    high = torch.minimum(snapped.amax(1) // 16, extent - 1)
    ox, oy = _offset
    size = 8
    nx, ny = ((high - low + size).clamp_min(0) // size).unbind(1)
    counts = nx * ny
    ends = counts.cumsum(0)
    total = int(ends[-1])
    lane = torch.arange(size**2, device=device)
    for first in range(0, total, 4096):
        pair = torch.arange(first, min(first+4096, total), device=device)
        face = torch.searchsorted(ends, pair, right=True)
        offset = pair - ends[face] + counts[face]
        x = (low[face, 0] + size * (offset % nx[face]))[:, None] + lane % size
        y = (low[face, 1] + size * (offset // nx[face]))[:, None] + lane // size
        keep = (x <= high[face, 0, None]) & (y <= high[face, 1, None])
        i = face[:, None].expand_as(keep)[keep]
        x, y = x[keep], y[keep]
        a, b, c = snapped[i].unbind(1)
        sx, sy = 16*x + 8 + int(16*ox), 16*y + 8 + int(16*oy)
        hit = _inside(a, b, c, sx, sy, double_sided)

        # Visibility uses the same quantized triangle as the coverage test.
        # The returned depth and interpolants still use the original vertices.
        dx, dy = sx-a[:, 0], sy-a[:, 1]
        ab, ac = b-a, c-a
        area = ab[:, 0]*ac[:, 1] - ab[:, 1]*ac[:, 0]
        eb = dx*ac[:, 1] - dy*ac[:, 0]
        ec = ab[:, 0]*dy - ab[:, 1]*dx
        za, zb, zc = ndc[i, :, 2].unbind(1)
        z = za + (eb.to(dtype)*(zb-za) + ec.to(dtype)*(zc-za)) / area.to(dtype)
        px = (x.to(dtype) + .5 + ox) * (2 / W) - 1
        py = (y.to(dtype) + .5 + oy) * (2 / H) - 1
        vx, vy, _, vw = verts[i].unbind(-1)
        rx, ry = vx - px[:, None]*vw, vy - py[:, None]*vw
        e = rx.roll(-1, 1)*ry.roll(1, 1) - ry.roll(-1, 1)*rx.roll(1, 1)
        valid = hit & ((e*vw).sum(1) / e.sum(1) > 0) & (e.sum(1) != 0)
        pix = (batch_ids[i]*H + y)*W + x
        tid = tri_ids_1based[i]
        if min_depth is not None:
            pz = min_depth.flatten()[pix]
            pt = prev_tri.flatten()[pix] if prev_tri is not None else 0
            valid &= (z > pz) | ((z == pz) & (tid > pt))
        pix, z, tid = pix[valid], z[valid], tid[valid]
        # Reset previous IDs only for closer fragments. Equal depths use lowest ID.
        winners[pix[z < best_z[pix]]] = torch.iinfo(torch.long).max
        best_z.scatter_reduce_(0, pix, z, reduce="amin")
        nearest = z == best_z[pix]
        winners.scatter_reduce_(0, pix[nearest], tid[nearest], reduce="amin")
    if _visibility_depth is not None:
        _visibility_depth.copy_(best_z.view(B, H, W))
    return winners.view(B, H, W)


def _inside(a, b, c, x, y, double_sided=True):
    """Half-open edges on a 1/16 pixel grid, shared by torch and NumPy."""
    area = (b[:, 0]-a[:, 0])*(c[:, 1]-a[:, 1]) - (b[:, 1]-a[:, 1])*(c[:, 0]-a[:, 0])
    sign = (area > 0) * 2 - 1
    hit = area != 0 if double_sided else area > 0
    for start, end in ((a, b), (b, c), (c, a)):
        dx = (end[:, 0] - start[:, 0]) * sign
        dy = (end[:, 1] - start[:, 1]) * sign
        edge = dx*(y-start[:, 1]) - dy*(x-start[:, 0])
        inclusive = (dy < 0) | ((dy == 0) & (dx > 0))
        hit &= (edge > 0) | ((edge == 0) & inclusive)
    return hit


def _eval_differentiable_barycentrics(
    pos_batched: Tensor,
    tri_long: Tensor,
    tri_id_1based: Tensor,
    is_ranges: bool,
    H: int,
    W: int,
    grad_db: bool,
    offset=(0., 0.),
) -> tuple[Tensor, Tensor | None]:
    """Differentiable O(B*H*W) exact homogeneous barycentric & derivative evaluation.

    Evaluates exact perspective-correct (u, v, z_ndc) and analytical screen-space
    derivatives (du/dx, du/dy, dv/dx, dv/dy) ONLY on pixels with tri_id > 0, so
    PyTorch autograd computes the exact analytical Jacobian d(u, v, z, db)/d(pos_clip)
    in both float32 and float64 (passing torch.autograd.gradcheck cleanly).
    """
    device = pos_batched.device
    dtype = pos_batched.dtype
    B = tri_id_1based.shape[0]

    rast_out = torch.zeros((B, H, W, 4), device=device, dtype=dtype)
    rast_db = torch.zeros((B, H, W, 4), device=device, dtype=dtype) if grad_db else None

    fg_mask = tri_id_1based > 0
    if not bool(fg_mask.any()):
        return rast_out, rast_db

    # Gather only foreground pixel coordinates: [M]
    b_idx, iy, ix = torch.nonzero(fg_mask, as_tuple=True)
    t_idx = tri_id_1based[b_idx, iy, ix] - 1  # 0-based into tri_long

    verts = tri_long[t_idx]  # [M, 3]
    pb = torch.zeros_like(b_idx) if is_ranges else b_idx
    v0 = pos_batched[pb, verts[:, 0]]  # [M, 4]
    v1 = pos_batched[pb, verts[:, 1]]
    v2 = pos_batched[pb, verts[:, 2]]

    inv_w = 2.0 / W
    inv_h = 2.0 / H
    px = (ix.to(dtype) + 0.5 + offset[0]) * inv_w - 1.0
    py = (iy.to(dtype) + 0.5 + offset[1]) * inv_h - 1.0

    x0, y0, z0, w0 = v0.unbind(-1)
    x1, y1, z1, w1 = v1.unbind(-1)
    x2, y2, z2, w2 = v2.unbind(-1)

    A0 = y1 * w2 - y2 * w1
    B0 = x2 * w1 - x1 * w2
    rx0, ry0 = x0 - px * w0, y0 - py * w0

    A1 = y2 * w0 - y0 * w2
    B1 = x0 * w2 - x2 * w0
    rx1, ry1 = x1 - px * w1, y1 - py * w1

    A2 = y0 * w1 - y1 * w0
    B2 = x1 * w0 - x0 * w1
    rx2, ry2 = x2 - px * w2, y2 - py * w2

    b0 = rx1 * ry2 - rx2 * ry1
    b1 = rx2 * ry0 - rx0 * ry2
    b2 = rx0 * ry1 - rx1 * ry0
    s = b0 + b1 + b2

    inv_s = 1.0 / s
    u = b0 * inv_s
    v = b1 * inv_s
    w_bary = 1.0 - u - v

    w_interp = u * w0 + v * w1 + w_bary * w2
    z_interp = u * z0 + v * z1 + w_bary * z2
    z_ndc = z_interp / w_interp

    # Quantized coverage can admit samples just outside the continuous simplex.
    u, v = u.clamp_min(0), v.clamp_min(0)
    norm = (u + v).clamp_min(1)
    u, v = u / norm, v / norm
    tid_f = tri_id_1based[b_idx, iy, ix].to(dtype)
    fg_rast = torch.stack([u, v, z_ndc, tid_f], dim=-1)  # [M, 4]

    # Scatter via flat index_put (out-of-place differentiable)
    flat_idx = (b_idx * H + iy) * W + ix
    rast_flat = torch.zeros((B * H * W, 4), device=device, dtype=dtype)
    rast_out = rast_flat.index_put((flat_idx,), fg_rast).view(B, H, W, 4)

    if grad_db:
        As = A0 + A1 + A2
        Bs = B0 + B1 + B2
        inv_s2 = inv_s * inv_s
        dudx = inv_w * (A0 * s - b0 * As) * inv_s2
        dudy = inv_h * (B0 * s - b0 * Bs) * inv_s2
        dvdx = inv_w * (A1 * s - b1 * As) * inv_s2
        dvdy = inv_h * (B1 * s - b1 * Bs) * inv_s2
        fg_db = torch.stack([dudx, dudy, dvdx, dvdy], dim=-1)
        db_flat = torch.zeros((B * H * W, 4), device=device, dtype=dtype)
        rast_db = db_flat.index_put((flat_idx,), fg_db).view(B, H, W, 4)

    return rast_out, rast_db


def _normalize_clip(pos):
    # One common positive factor per mesh preserves perspective and its Jacobian.
    if not pos.numel():
        return pos
    scale = pos.detach()[..., 3:4].abs().amax(dim=-2, keepdim=True)
    # A power of two avoids an extra rounding at subpixel boundaries.
    _, exponent = torch.frexp(scale)
    return pos * torch.ldexp(torch.ones_like(scale), -exponent.clamp(-120, 120))


def rasterize(
    ctx: RasterizeContext,
    pos: Tensor,
    tri: Tensor,
    resolution,
    ranges: Tensor | None = None,
    grad_db: bool = True,
    *,
    double_sided: bool = True,
    min_depth: Tensor | None = None,
    prev_tri: Tensor | None = None,
    _visibility_depth: Tensor | None = None,
    _offset=(0., 0.),
) -> tuple[Tensor, Tensor | None]:
    """Differentiable perspective-correct triangle rasterization.

    Args:
        ctx: :class:`RasterizeContext` specifying device and backend.
        pos: Clip-space homogeneous vertices ``[B, V, 4]`` (or ``[V, 4]`` with ``ranges``).
        tri: Triangle vertex indices ``[T, 3]`` (int32 or int64).
        resolution: Output image size ``(H, W)`` or integer ``H`` (square).
        ranges: Optional ``[B, 2]`` int32 ``[start, count]`` per-instance ranges.
        grad_db: If ``True``, also return screen-space barycentric derivatives
            ``rast_out_db`` ``[B, H, W, 4] = (du/dx, du/dy, dv/dx, dv/dy)``.
        double_sided: If ``True`` (default), rasterize both CCW and CW triangles.
        min_depth: Optional ``[B, H, W]`` depth threshold used by :class:`DepthPeeler`.
        prev_tri: Optional ``[B, H, W]`` previous winning 1-based triangle IDs for peeling.

    Returns:
        ``(rast_out, rast_out_db)`` where ``rast_out`` has shape ``[B, H, W, 4]``
        containing ``(u, v, z_ndc, tri_id_1based)`` and ``rast_out_db`` has shape
        ``[B, H, W, 4]`` (or ``None`` if ``grad_db=False``).
    """
    H, W = _parse_resolution(resolution)
    if pos.device != ctx.device:
        pos = pos.to(ctx.device)

    pos = _normalize_clip(pos)
    B, pos_batched, tri_long, v0, v1, v2, batch_ids, tri_ids_1based, is_ranges = _unpack_triangles(
        pos, tri, ranges
    )

    use_triton = (
        ctx.use_triton
        and pos.is_cuda
        and pos.dtype == torch.float32
    )

    if use_triton:
        from .backends.triton_rast import triton_rasterize_forward

        tri_i32 = tri_long.to(torch.int32)
        b_i32 = batch_ids.to(torch.int32) if is_ranges else None
        t_i32 = (tri_ids_1based - 1).to(torch.int32) if is_ranges else None

        rast_fwd, db_fwd = triton_rasterize_forward(
            pos_batched.detach(),
            tri_i32,
            B,
            H,
            W,
            is_ranges=is_ranges,
            batch_ids_i32=b_i32,
            tri_idx_i32=t_i32,
            grad_db=grad_db,
            visibility_depth=_visibility_depth,
            offset=_offset,
            double_sided=double_sided,
            min_depth=min_depth.detach() if min_depth is not None else None,
            prev_tri=prev_tri.detach() if prev_tri is not None else None,
        )
        if not pos.requires_grad:
            return rast_fwd, db_fwd
        # Attach exact analytical autograd graph ONLY on winning foreground pixels O(B*H*W)
        tri_id_1based = rast_fwd[..., 3].to(torch.int64)
        return _eval_differentiable_barycentrics(pos_batched, tri_long, tri_id_1based, is_ranges, H, W, grad_db, _offset)

    tri_id_1based = _torch_rasterize_visibility(
        v0.detach(),
        v1.detach(),
        v2.detach(),
        batch_ids,
        tri_ids_1based,
        B,
        H,
        W,
        _visibility_depth=_visibility_depth,
        _offset=_offset,
        double_sided=double_sided,
        min_depth=min_depth.detach() if min_depth is not None else None,
        prev_tri=prev_tri.detach() if prev_tri is not None else None,
    )
    return _eval_differentiable_barycentrics(pos_batched, tri_long, tri_id_1based, is_ranges, H, W, grad_db, _offset)


def rasterize_and_interpolate(
    ctx: RasterizeContext,
    pos: Tensor,
    tri: Tensor,
    attr: Tensor,
    resolution,
    *,
    msaa: int = 1,
    _offset=(0., 0.),
    double_sided: bool = True,
) -> tuple[Tensor, Tensor]:
    """Single-pass fused rasterize + attribute interpolation (with optional 4x RGSS MSAA).

    Resolve linear attributes, such as vertex colours, over the covered samples.
    For nonlinear material lookups at XYZ positions use bake_uv instead. Its
    per-sample lookup avoids resolving coordinates across unrelated surfaces.

    Returns:
        ``(out_attr, coverage)`` where ``out_attr`` is ``[B, H, W, C]`` and
        ``coverage`` is ``[B, H, W]`` fractional coverage in ``[0, 1]``.
    """
    H, W = _parse_resolution(resolution)
    if pos.device != ctx.device:
        pos = pos.to(ctx.device)
    if attr.device != ctx.device:
        attr = attr.to(ctx.device)
    if pos.dim() != 3 or pos.shape[2] != 4:
        raise ValueError(f"pos must have shape [B, V, 4], got {tuple(pos.shape)}")
    B = pos.shape[0]
    if attr.dim() not in (2, 3) or (attr.dim() == 3 and attr.shape[0] not in (1, B)):
        raise ValueError("Expected attributes [V,C], [1,V,C] or [B,V,C]")
    if tri.dim() != 2 or tri.shape[1] != 3 or tri.dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected integer triangles [T,3]")
    if tri.numel() and (tri.min() < 0 or tri.max() >= min(attr.shape[-2], pos.shape[1])):
        raise ValueError("Triangle index outside position or attribute buffer")
    C = attr.shape[-1]

    if ctx.use_triton and pos.is_cuda and pos.dtype == torch.float32 and attr.dtype == torch.float32 and attr.shape[-2] == pos.shape[1] and 1 <= C <= 4 and msaa in (1, 4) and not pos.requires_grad and not attr.requires_grad:
        from .backends.triton_rast import triton_rasterize_and_interpolate

        return triton_rasterize_and_interpolate(
            _normalize_clip(pos),
            tri.to(device=pos.device, dtype=torch.int32),
            attr,
            B,
            H,
            W,
            msaa=msaa,
            offset=_offset,
            double_sided=double_sided,
        )

    from .interpolate import interpolate

    if msaa not in OFFSETS:
        raise ValueError(f"msaa must be 1 or 4, got {msaa}")
    total = count = 0
    for offset in ([_offset] if msaa == 1 else OFFSETS[msaa]):
        rast, _ = rasterize(ctx, pos, tri, (H, W), grad_db=False, double_sided=double_sided, _offset=offset)
        sample, _ = interpolate(attr, rast, tri)
        total = total + sample
        count = count + (rast[..., 3] > 0).to(attr.dtype)
    return total / count.clamp_min(1).unsqueeze(-1), count / msaa
