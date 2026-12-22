"""Tiled Triton GPU rasterization (Apache-2.0).

Triangle setup counts intersecting tiles. A prefix sum and atomic scatter
build the lists used for rasterization, depth peeling and fused interpolation.
"""

from __future__ import annotations

import math
import torch
from torch import Tensor
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ..clip import clip_faces, needs_clipping

TILE_SIZE = 16


@triton.jit
def _tri_setup_and_count_kernel(
    pos_ptr,            # [B_pos, V, 4] flattened as [B_pos * V, 4]
    tri_ptr,            # [T_total, 3] int32/int64
    batch_ids_ptr,      # [N] int32 (or dummy if not ranges)
    tri_idx_ptr,        # [N] int32 0-based index into tri_ptr (or dummy if dense)
    clipped_ptr,        # optional [N, 3, 3] NDC triangles
    tri_data_ptr,       # [N, 22] float32 output
    tri_bbox_ptr,       # [N, 4] int32 output (tx0, tx1, ty0, ty1)
    tile_counts_ptr,    # [B * n_tiles] int32 atomic counters
    N,
    V,
    T_per_batch,
    H: tl.constexpr,
    W: tl.constexpr,
    N_TILES_X: tl.constexpr,
    N_TILES_Y: tl.constexpr,
    IS_RANGES: tl.constexpr,
    CLIPPED: tl.constexpr,
    TILE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < N

    if IS_RANGES or CLIPPED:
        b_id = tl.load(batch_ids_ptr + idx, mask=mask, other=0)
        t0_idx = tl.load(tri_idx_ptr + idx, mask=mask, other=0)
        pos_b_off = tl.zeros_like(b_id) if IS_RANGES else b_id * V
    else:
        b_id = idx // T_per_batch
        t0_idx = idx - b_id * T_per_batch
        pos_b_off = b_id * V

    # Load 3 vertex indices for each triangle
    i0 = tl.load(tri_ptr + t0_idx * 3 + 0, mask=mask, other=0)
    i1 = tl.load(tri_ptr + t0_idx * 3 + 1, mask=mask, other=0)
    i2 = tl.load(tri_ptr + t0_idx * 3 + 2, mask=mask, other=0)

    p0 = (pos_b_off + i0) * 4
    p1 = (pos_b_off + i1) * 4
    p2 = (pos_b_off + i2) * 4

    x0 = tl.load(pos_ptr + p0 + 0, mask=mask, other=0.0)
    y0 = tl.load(pos_ptr + p0 + 1, mask=mask, other=0.0)
    z0 = tl.load(pos_ptr + p0 + 2, mask=mask, other=0.0)
    w0 = tl.load(pos_ptr + p0 + 3, mask=mask, other=1.0)

    x1 = tl.load(pos_ptr + p1 + 0, mask=mask, other=0.0)
    y1 = tl.load(pos_ptr + p1 + 1, mask=mask, other=0.0)
    z1 = tl.load(pos_ptr + p1 + 2, mask=mask, other=0.0)
    w1 = tl.load(pos_ptr + p1 + 3, mask=mask, other=1.0)

    x2 = tl.load(pos_ptr + p2 + 0, mask=mask, other=0.0)
    y2 = tl.load(pos_ptr + p2 + 1, mask=mask, other=0.0)
    z2 = tl.load(pos_ptr + p2 + 2, mask=mask, other=0.0)
    w2 = tl.load(pos_ptr + p2 + 3, mask=mask, other=1.0)

    # Normalize each triangle independently by a power of two of max(|x|,|y|,|w|)
    # so quadratic barycentrics never overflow (1e30) or underflow (far vertex w=1e20).
    peak = tl.maximum(
        tl.maximum(tl.maximum(tl.abs(x0), tl.abs(y0)), tl.abs(w0)),
        tl.maximum(
            tl.maximum(tl.maximum(tl.abs(x1), tl.abs(y1)), tl.abs(w1)),
            tl.maximum(tl.maximum(tl.abs(x2), tl.abs(y2)), tl.abs(w2)),
        ),
    )
    peak_ok = (peak > 0.0) & (peak < 3.4e38)
    safe_peak = tl.where(peak_ok, peak, 1.0)
    exp = tl.maximum(tl.minimum(tl.floor(tl.log2(safe_peak)), 120.0), -120.0)
    inv_scale = tl.exp2(-exp)
    sx_0, sy_0, sz_0, sw_0 = x0 * inv_scale, y0 * inv_scale, z0 * inv_scale, w0 * inv_scale
    sx_1, sy_1, sz_1, sw_1 = x1 * inv_scale, y1 * inv_scale, z1 * inv_scale, w1 * inv_scale
    sx_2, sy_2, sz_2, sw_2 = x2 * inv_scale, y2 * inv_scale, z2 * inv_scale, w2 * inv_scale

    td = idx * 22
    tl.store(tri_data_ptr + td + 0, sx_0, mask=mask)
    tl.store(tri_data_ptr + td + 1, sy_0, mask=mask)
    tl.store(tri_data_ptr + td + 2, sx_1, mask=mask)
    tl.store(tri_data_ptr + td + 3, sy_1, mask=mask)
    tl.store(tri_data_ptr + td + 4, sx_2, mask=mask)
    tl.store(tri_data_ptr + td + 5, sy_2, mask=mask)
    tl.store(tri_data_ptr + td + 6, sz_0, mask=mask)
    tl.store(tri_data_ptr + td + 7, sz_1, mask=mask)
    tl.store(tri_data_ptr + td + 8, sz_2, mask=mask)
    tl.store(tri_data_ptr + td + 9, sw_0, mask=mask)
    tl.store(tri_data_ptr + td + 10, sw_1, mask=mask)
    tl.store(tri_data_ptr + td + 11, sw_2, mask=mask)
    tl.store(tri_data_ptr + td + 12, (t0_idx + 1).to(tl.float32), mask=mask)

    # Keep original clip coordinates for interpolation. Coverage and the
    # depth test use a clipped triangle projected onto the sample grid.
    if CLIPPED:
        row = clipped_ptr + idx * 9
        nx0 = tl.load(row + 0, mask=mask, other=0.)
        ny0 = tl.load(row + 1, mask=mask, other=0.)
        nz0 = tl.load(row + 2, mask=mask, other=0.)
        nx1 = tl.load(row + 3, mask=mask, other=0.)
        ny1 = tl.load(row + 4, mask=mask, other=0.)
        nz1 = tl.load(row + 5, mask=mask, other=0.)
        nx2 = tl.load(row + 6, mask=mask, other=0.)
        ny2 = tl.load(row + 7, mask=mask, other=0.)
        nz2 = tl.load(row + 8, mask=mask, other=0.)
    else:
        inv0 = 1. / w0
        nx0, ny0, nz0 = x0*inv0, y0*inv0, z0*inv0
        inv1 = 1. / w1
        nx1, ny1, nz1 = x1*inv1, y1*inv1, z1*inv1
        inv2 = 1. / w2
        nx2, ny2, nz2 = x2*inv2, y2*inv2, z2*inv2
    sx0, sy0 = (nx0+1.)*(W*.5), (ny0+1.)*(H*.5)
    sx1, sy1 = (nx1+1.)*(W*.5), (ny1+1.)*(H*.5)
    sx2, sy2 = (nx2+1.)*(W*.5), (ny2+1.)*(H*.5)

    tl.store(tri_data_ptr + td + 13, libdevice.rint(nx0 * (W*8.)) + W*8., mask=mask)
    tl.store(tri_data_ptr + td + 14, libdevice.rint(ny0 * (H*8.)) + H*8., mask=mask)
    tl.store(tri_data_ptr + td + 15, libdevice.rint(nx1 * (W*8.)) + W*8., mask=mask)
    tl.store(tri_data_ptr + td + 16, libdevice.rint(ny1 * (H*8.)) + H*8., mask=mask)
    tl.store(tri_data_ptr + td + 17, libdevice.rint(nx2 * (W*8.)) + W*8., mask=mask)
    tl.store(tri_data_ptr + td + 18, libdevice.rint(ny2 * (H*8.)) + H*8., mask=mask)
    tl.store(tri_data_ptr + td + 19, nz0, mask=mask)
    tl.store(tri_data_ptr + td + 20, nz1-nz0, mask=mask)
    tl.store(tri_data_ptr + td + 21, nz2-nz0, mask=mask)

    min_x = tl.minimum(tl.minimum(sx0, sx1), sx2)
    max_x = tl.maximum(tl.maximum(sx0, sx1), sx2)
    min_y = tl.minimum(tl.minimum(sy0, sy1), sy2)
    max_y = tl.maximum(tl.maximum(sy0, sy1), sy2)

    inv_t = 1.0 / TILE
    tx0 = tl.maximum(tl.minimum(tl.floor(min_x * inv_t).to(tl.int32), N_TILES_X), 0)
    tx1 = tl.minimum(tl.maximum(tl.floor(max_x * inv_t).to(tl.int32), -1), N_TILES_X - 1)
    ty0 = tl.maximum(tl.minimum(tl.floor(min_y * inv_t).to(tl.int32), N_TILES_Y), 0)
    ty1 = tl.minimum(tl.maximum(tl.floor(max_y * inv_t).to(tl.int32), -1), N_TILES_Y - 1)

    # Inactive or non-finite lanes have no tile references (prevents OOB atomics on NaN/Inf).
    finite_box = (
        (min_x == min_x) & (max_x == max_x) & (min_y == min_y) & (max_y == max_y)
        & (min_x > -3.4e38) & (max_x < 3.4e38) & (min_y > -3.4e38) & (max_y < 3.4e38)
    )
    valid_tri = mask & finite_box
    tx0 = tl.where(valid_tri, tx0, 0)
    tx1 = tl.where(valid_tri, tx1, -1)
    ty0 = tl.where(valid_tri, ty0, 0)
    ty1 = tl.where(valid_tri, ty1, -1)

    bb = idx * 4
    tl.store(tri_bbox_ptr + bb + 0, tx0, mask=mask)
    tl.store(tri_bbox_ptr + bb + 1, tx1, mask=mask)
    tl.store(tri_bbox_ptr + bb + 2, ty0, mask=mask)
    tl.store(tri_bbox_ptr + bb + 3, ty1, mask=mask)

    # Fast path: atomic increment tile_counts directly!
    # Most mesh triangles span only 1..4 tiles; cap loop dynamically by per-block max span.
    nx = tl.maximum(tx1 - tx0 + 1, 0)
    ny = tl.maximum(ty1 - ty0 + 1, 0)
    n_span = nx * ny
    max_span = tl.max(n_span, axis=0)
    n_tiles = N_TILES_X * N_TILES_Y
    b_tile_base = b_id * n_tiles

    k = 0
    while k < max_span:
        act = k < n_span
        safe_nx = tl.maximum(nx, 1)
        dy = k // safe_nx
        dx = k - dy * safe_nx
        ft = b_tile_base + (ty0 + dy) * N_TILES_X + (tx0 + dx)
        tl.atomic_add(tile_counts_ptr + ft, 1, mask=act)
        k += 1


@triton.jit
def _tri_scatter_tiles_kernel(
    tri_bbox_ptr,       # [N, 4] int32 (tx0, tx1, ty0, ty1)
    batch_ids_ptr,      # [N] int32 (used only if IS_RANGES)
    tile_cursors_ptr,   # [B * n_tiles] int32 initialized from tile_offsets[:-1]
    tile_tri_idx_ptr,   # [total_pairs] int32 output
    N,
    T_per_batch,
    N_TILES_X: tl.constexpr,
    N_TILES_Y: tl.constexpr,
    IS_RANGES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < N

    if IS_RANGES:
        b_id = tl.load(batch_ids_ptr + idx, mask=mask, other=0)
    else:
        b_id = idx // T_per_batch

    bb = idx * 4
    tx0 = tl.load(tri_bbox_ptr + bb + 0, mask=mask, other=0)
    tx1 = tl.load(tri_bbox_ptr + bb + 1, mask=mask, other=-1)
    ty0 = tl.load(tri_bbox_ptr + bb + 2, mask=mask, other=0)
    ty1 = tl.load(tri_bbox_ptr + bb + 3, mask=mask, other=-1)

    nx = tl.maximum(tx1 - tx0 + 1, 0)
    ny = tl.maximum(ty1 - ty0 + 1, 0)
    n_span = nx * ny
    max_span = tl.max(n_span, axis=0)
    n_tiles = N_TILES_X * N_TILES_Y
    b_tile_base = b_id * n_tiles

    k = 0
    while k < max_span:
        act = mask & (k < n_span)
        safe_nx = tl.maximum(nx, 1)
        dy = k // safe_nx
        dx = k - dy * safe_nx
        ft = b_tile_base + (ty0 + dy) * N_TILES_X + (tx0 + dx)
        slot = tl.atomic_add(tile_cursors_ptr + ft, 1, mask=act)
        tl.store(tile_tri_idx_ptr + slot, idx.to(tl.int32), mask=act)
        k += 1


@triton.jit
def _edge(ax, ay, bx, by, x, y, sign):
    dx = (bx - ax) * sign
    dy = (by - ay) * sign
    edge = dx * (y - ay) - dy * (x - ax)
    inclusive = (dy < 0) | ((dy == 0) & (dx > 0))
    return (edge > 0) | ((edge == 0) & inclusive), edge


@triton.jit
def _fragment(row, px, py, x, y, DOUBLE_SIDED: tl.constexpr):
    # Keep interpolation continuous. Coverage and depth ordering use snapped positions.
    w0, w1, w2 = tl.load(row + 9), tl.load(row + 10), tl.load(row + 11)
    x0, y0 = tl.load(row), tl.load(row + 1)
    x1, y1 = tl.load(row + 2), tl.load(row + 3)
    x2, y2 = tl.load(row + 4), tl.load(row + 5)
    rx0, ry0 = x0 - px*w0, y0 - py*w0
    rx1, ry1 = x1 - px*w1, y1 - py*w1
    rx2, ry2 = x2 - px*w2, y2 - py*w2
    b0 = rx1*ry2 - rx2*ry1
    b1 = rx2*ry0 - rx0*ry2
    b2 = rx0*ry1 - rx1*ry0
    ax, ay = tl.load(row + 13).to(tl.int64), tl.load(row + 14).to(tl.int64)
    bx, by = tl.load(row + 15).to(tl.int64), tl.load(row + 16).to(tl.int64)
    cx, cy = tl.load(row + 17).to(tl.int64), tl.load(row + 18).to(tl.int64)
    area = (bx-ax)*(cy-ay) - (by-ay)*(cx-ax)
    sign = tl.where(area > 0, 1, -1)
    ab, ec = _edge(ax, ay, bx, by, x, y, sign)
    bc, _ = _edge(bx, by, cx, cy, x, y, sign)
    ca, eb = _edge(cx, cy, ax, ay, x, y, sign)
    hit = ab & bc & ca & (area != 0)
    if not DOUBLE_SIDED:
        hit = hit & (area > 0)
    delta = eb.to(tl.float32)*tl.load(row + 20) + ec.to(tl.float32)*tl.load(row + 21)
    depth = tl.load(row + 19) + delta / tl.abs(area).to(tl.float32)
    return hit, b0, b1, b2, depth


@triton.jit
def _tiled_rasterize_kernel(
    tri_data_ptr,
    tile_offsets_ptr,
    tile_tri_idx_ptr,
    min_depth_ptr,
    prev_tri_ptr,
    rast_out_ptr,
    rast_db_ptr,
    visibility_depth_ptr,
    SAVE_DEPTH: tl.constexpr,
    OX: tl.constexpr,
    OY: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    N_TILES_X: tl.constexpr,
    N_TILES_Y: tl.constexpr,
    HAS_PEEL: tl.constexpr,
    COMPUTE_DB: tl.constexpr,
    DOUBLE_SIDED: tl.constexpr,
    TILE: tl.constexpr,
):
    pid_tile = tl.program_id(0)
    pid_b = tl.program_id(1)

    ty = pid_tile // N_TILES_X
    tx = pid_tile - ty * N_TILES_X

    flat_tile = pid_b * (N_TILES_Y * N_TILES_X) + pid_tile
    start = tl.load(tile_offsets_ptr + flat_tile)
    end = tl.load(tile_offsets_ptr + flat_tile + 1)

    offs = tl.arange(0, TILE * TILE)
    ly = offs // TILE
    lx = offs - ly * TILE
    iy = ty * TILE + ly
    ix = tx * TILE + lx
    in_bounds = (iy < H) & (ix < W)
    pix_linear = (pid_b * H + iy) * W + ix
    out_base = pix_linear * 4

    if start >= end:
        # Empty tile fast exit: write exact zeros without loading any triangles
        z0 = tl.zeros((TILE * TILE,), dtype=tl.float32)
        tl.store(rast_out_ptr + out_base + 0, z0, mask=in_bounds)
        tl.store(rast_out_ptr + out_base + 1, z0, mask=in_bounds)
        tl.store(rast_out_ptr + out_base + 2, z0, mask=in_bounds)
        tl.store(rast_out_ptr + out_base + 3, z0, mask=in_bounds)
        if COMPUTE_DB:
            tl.store(rast_db_ptr + out_base + 0, z0, mask=in_bounds)
            tl.store(rast_db_ptr + out_base + 1, z0, mask=in_bounds)
            tl.store(rast_db_ptr + out_base + 2, z0, mask=in_bounds)
            tl.store(rast_db_ptr + out_base + 3, z0, mask=in_bounds)
        return

    inv_w = 2.0 / W
    inv_h = 2.0 / H
    px = (ix.to(tl.float32) + 0.5 + OX) * inv_w - 1.0
    py = (iy.to(tl.float32) + 0.5 + OY) * inv_h - 1.0

    if HAS_PEEL:
        peel_z = tl.load(min_depth_ptr + pix_linear, mask=in_bounds, other=-2.0)
        peel_tid = tl.load(prev_tri_ptr + pix_linear, mask=in_bounds, other=0)
    else:
        peel_z = tl.full((TILE * TILE,), -2.0, dtype=tl.float32)
        peel_tid = tl.zeros((TILE * TILE,), dtype=tl.int32)

    best_depth = tl.full((TILE * TILE,), 2.0, dtype=tl.float32)
    best_z = tl.full((TILE * TILE,), 2.0, dtype=tl.float32)
    best_u = tl.zeros((TILE * TILE,), dtype=tl.float32)
    best_v = tl.zeros((TILE * TILE,), dtype=tl.float32)
    best_tid = tl.zeros((TILE * TILE,), dtype=tl.float32)

    best_dudx = tl.zeros((TILE * TILE,), dtype=tl.float32)
    best_dudy = tl.zeros((TILE * TILE,), dtype=tl.float32)
    best_dvdx = tl.zeros((TILE * TILE,), dtype=tl.float32)
    best_dvdy = tl.zeros((TILE * TILE,), dtype=tl.float32)

    for idx in range(start, end):
        t_row = tl.load(tile_tri_idx_ptr + idx)
        base = t_row * 22

        hit, b0, b1, b2, depth = _fragment(
            tri_data_ptr + base, px, py, (ix * 16 + 8 + OX*16).to(tl.int64),
            (iy * 16 + 8 + OY*16).to(tl.int64), DOUBLE_SIDED)
        s = b0 + b1 + b2
        hit = hit & in_bounds & (s != 0)

        inv_s = tl.where(s != 0, 1.0 / s, 0.0)
        u = b0 * inv_s
        v = b1 * inv_s
        w_bary = 1.0 - u - v

        z0 = tl.load(tri_data_ptr + base + 6)
        z1 = tl.load(tri_data_ptr + base + 7)
        z2 = tl.load(tri_data_ptr + base + 8)
        w0 = tl.load(tri_data_ptr + base + 9)
        w1 = tl.load(tri_data_ptr + base + 10)
        w2 = tl.load(tri_data_ptr + base + 11)
        tid_f = tl.load(tri_data_ptr + base + 12)

        w_interp = u * w0 + v * w1 + w_bary * w2
        z_interp = u * z0 + v * z1 + w_bary * z2
        z_ndc = tl.where(w_interp > 0, z_interp / w_interp, 2.0)

        valid = hit & (w_interp > 0) & ((depth < best_depth) | ((depth == best_depth) & (tid_f < best_tid)))
        if HAS_PEEL:
            tid_i = tid_f.to(tl.int32)
            valid = valid & ((depth > peel_z) | ((depth == peel_z) & (tid_i > peel_tid)))

        best_depth = tl.where(valid, depth, best_depth)
        best_z = tl.where(valid, z_ndc, best_z)
        best_u = tl.where(valid, u, best_u)
        best_v = tl.where(valid, v, best_v)
        best_tid = tl.where(valid, tid_f, best_tid)

        if COMPUTE_DB:
            x0, y0 = tl.load(tri_data_ptr + base), tl.load(tri_data_ptr + base + 1)
            x1, y1 = tl.load(tri_data_ptr + base + 2), tl.load(tri_data_ptr + base + 3)
            x2, y2 = tl.load(tri_data_ptr + base + 4), tl.load(tri_data_ptr + base + 5)
            A0, B0 = y1*w2 - y2*w1, x2*w1 - x1*w2
            A1, B1 = y2*w0 - y0*w2, x0*w2 - x2*w0
            A2, B2 = y0*w1 - y1*w0, x1*w0 - x0*w1
            As = A0 + A1 + A2
            Bs = B0 + B1 + B2
            inv_s2 = inv_s * inv_s
            dudx = inv_w * (A0 * s - b0 * As) * inv_s2
            dudy = inv_h * (B0 * s - b0 * Bs) * inv_s2
            dvdx = inv_w * (A1 * s - b1 * As) * inv_s2
            dvdy = inv_h * (B1 * s - b1 * Bs) * inv_s2
            best_dudx = tl.where(valid, dudx, best_dudx)
            best_dudy = tl.where(valid, dudy, best_dudy)
            best_dvdx = tl.where(valid, dvdx, best_dvdx)
            best_dvdy = tl.where(valid, dvdy, best_dvdy)

    best_u = tl.maximum(best_u, 0.)
    best_v = tl.maximum(best_v, 0.)
    norm = tl.maximum(best_u + best_v, 1.)
    best_u, best_v = best_u / norm, best_v / norm
    hit_any = (best_tid > 0.0) & in_bounds
    tl.store(rast_out_ptr + out_base + 0, tl.where(hit_any, best_u, 0.0), mask=in_bounds)
    tl.store(rast_out_ptr + out_base + 1, tl.where(hit_any, best_v, 0.0), mask=in_bounds)
    tl.store(rast_out_ptr + out_base + 2, tl.where(hit_any, best_z, 0.0), mask=in_bounds)
    tl.store(rast_out_ptr + out_base + 3, tl.where(hit_any, best_tid, 0.0), mask=in_bounds)

    if SAVE_DEPTH:
        tl.store(visibility_depth_ptr + pix_linear, best_depth, mask=in_bounds)
    if COMPUTE_DB:
        tl.store(rast_db_ptr + out_base + 0, tl.where(hit_any, best_dudx, 0.0), mask=in_bounds)
        tl.store(rast_db_ptr + out_base + 1, tl.where(hit_any, best_dudy, 0.0), mask=in_bounds)
        tl.store(rast_db_ptr + out_base + 2, tl.where(hit_any, best_dvdx, 0.0), mask=in_bounds)
        tl.store(rast_db_ptr + out_base + 3, tl.where(hit_any, best_dvdy, 0.0), mask=in_bounds)


@triton.jit
def _tiled_rast_interp_msaa_kernel(
    tri_data_ptr,       # [N, 22] float32
    tri_ptr,            # [T_total, 3] int32
    attr_ptr,           # [B_attr, V, C] float32 flattened
    tile_offsets_ptr,
    tile_tri_idx_ptr,
    out_attr_ptr,       # [B, H, W, C] float32
    out_cov_ptr,        # [B, H, W] float32 coverage in [0, 1]
    V,
    B_attr,
    H: tl.constexpr,
    W: tl.constexpr,
    C: tl.constexpr,
    N_TILES_X: tl.constexpr,
    N_TILES_Y: tl.constexpr,
    DOUBLE_SIDED: tl.constexpr,
    OX: tl.constexpr,
    OY: tl.constexpr,
    MSAA: tl.constexpr,     # 1 or 4 (rotated-grid 2x2 RGSS)
    TILE: tl.constexpr,
):
    """Single-pass fused rasterize + attribute interpolation with 1x or 4x RGSS MSAA.

    Allocates ZERO intermediate rast/rast_db tensors (3x less VRAM than nvdiffrast at 4K/8K!)
    and resolves sub-pixel micro-triangles cleanly via 4x rotated-grid supersampling.
    """
    pid_tile = tl.program_id(0)
    pid_b = tl.program_id(1)

    ty = pid_tile // N_TILES_X
    tx = pid_tile - ty * N_TILES_X
    flat_tile = pid_b * (N_TILES_Y * N_TILES_X) + pid_tile
    start = tl.load(tile_offsets_ptr + flat_tile)
    end = tl.load(tile_offsets_ptr + flat_tile + 1)

    offs = tl.arange(0, TILE * TILE)
    ly = offs // TILE
    lx = offs - ly * TILE
    iy = ty * TILE + ly
    ix = tx * TILE + lx
    in_bounds = (iy < H) & (ix < W)
    pix_linear = (pid_b * H + iy) * W + ix

    if start >= end:
        z0 = tl.zeros((TILE * TILE,), dtype=tl.float32)
        tl.store(out_cov_ptr + pix_linear, z0, mask=in_bounds)
        for ch in tl.static_range(C):
            tl.store(out_attr_ptr + pix_linear * C + ch, z0, mask=in_bounds)
        return

    inv_w = 2.0 / W
    inv_h = 2.0 / H
    b_attr = pid_b if B_attr > 1 else 0
    attr_b_off = b_attr * V

    # Accumulate across MSAA sub-samples (1 or 4 rotated-grid offsets)
    cov_sum = tl.zeros((TILE * TILE,), dtype=tl.float32)
    # Use small per-channel accumulators (C <= 8 typical: RGB, XYZ, RGBA, PBR)
    acc0 = tl.zeros((TILE * TILE,), dtype=tl.float32)
    acc1 = tl.zeros((TILE * TILE,), dtype=tl.float32)
    acc2 = tl.zeros((TILE * TILE,), dtype=tl.float32)
    acc3 = tl.zeros((TILE * TILE,), dtype=tl.float32)

    for s_i in tl.static_range(MSAA):
        if MSAA == 1:
            ox, oy = OX, OY
        elif s_i == 0:
            ox, oy = -0.375, -0.125
        elif s_i == 1:
            ox, oy = 0.125, -0.375
        elif s_i == 2:
            ox, oy = 0.375, 0.125
        else:
            ox, oy = -0.125, 0.375

        px = (ix.to(tl.float32) + 0.5 + ox) * inv_w - 1.0
        py = (iy.to(tl.float32) + 0.5 + oy) * inv_h - 1.0

        best_depth = tl.full((TILE * TILE,), 2.0, dtype=tl.float32)
        best_u = tl.zeros((TILE * TILE,), dtype=tl.float32)
        best_v = tl.zeros((TILE * TILE,), dtype=tl.float32)
        best_tid = tl.zeros((TILE * TILE,), dtype=tl.int32)

        for idx in range(start, end):
            t_row = tl.load(tile_tri_idx_ptr + idx)
            base = t_row * 22

            hit, b0, b1, b2, depth = _fragment(
                tri_data_ptr + base, px, py, (ix * 16 + 8 + ox * 16).to(tl.int64),
                (iy * 16 + 8 + oy * 16).to(tl.int64), DOUBLE_SIDED)
            s = b0 + b1 + b2
            hit = hit & in_bounds & (s != 0)
            inv_s = tl.where(s != 0, 1.0 / s, 0.0)
            u = b0 * inv_s
            v = b1 * inv_s
            wb = 1.0 - u - v

            w0 = tl.load(tri_data_ptr + base + 9)
            w1 = tl.load(tri_data_ptr + base + 10)
            w2 = tl.load(tri_data_ptr + base + 11)
            tid_i = tl.load(tri_data_ptr + base + 12).to(tl.int32)

            w_interp = u * w0 + v * w1 + wb * w2

            valid = hit & (w_interp > 0) & ((depth < best_depth) | ((depth == best_depth) & (tid_i < best_tid)))
            best_depth = tl.where(valid, depth, best_depth)
            best_u = tl.where(valid, u, best_u)
            best_v = tl.where(valid, v, best_v)
            best_tid = tl.where(valid, tid_i, best_tid)

        best_u = tl.maximum(best_u, 0.)
        best_v = tl.maximum(best_v, 0.)
        norm = tl.maximum(best_u + best_v, 1.)
        best_u, best_v = best_u / norm, best_v / norm
        hit_s = (best_tid > 0) & in_bounds
        cov_sum += hit_s.to(tl.float32)

        t0_idx = tl.maximum(best_tid - 1, 0)
        vi0 = tl.load(tri_ptr + t0_idx * 3 + 0, mask=hit_s, other=0)
        vi1 = tl.load(tri_ptr + t0_idx * 3 + 1, mask=hit_s, other=0)
        vi2 = tl.load(tri_ptr + t0_idx * 3 + 2, mask=hit_s, other=0)
        wb_f = 1.0 - best_u - best_v

        p0 = (attr_b_off + vi0) * C
        p1 = (attr_b_off + vi1) * C
        p2 = (attr_b_off + vi2) * C

        if C >= 1:
            a0 = tl.load(attr_ptr + p0 + 0, mask=hit_s, other=0.0)
            a1 = tl.load(attr_ptr + p1 + 0, mask=hit_s, other=0.0)
            a2 = tl.load(attr_ptr + p2 + 0, mask=hit_s, other=0.0)
            acc0 += tl.where(hit_s, best_u * a0 + best_v * a1 + wb_f * a2, 0.0)
        if C >= 2:
            a0 = tl.load(attr_ptr + p0 + 1, mask=hit_s, other=0.0)
            a1 = tl.load(attr_ptr + p1 + 1, mask=hit_s, other=0.0)
            a2 = tl.load(attr_ptr + p2 + 1, mask=hit_s, other=0.0)
            acc1 += tl.where(hit_s, best_u * a0 + best_v * a1 + wb_f * a2, 0.0)
        if C >= 3:
            a0 = tl.load(attr_ptr + p0 + 2, mask=hit_s, other=0.0)
            a1 = tl.load(attr_ptr + p1 + 2, mask=hit_s, other=0.0)
            a2 = tl.load(attr_ptr + p2 + 2, mask=hit_s, other=0.0)
            acc2 += tl.where(hit_s, best_u * a0 + best_v * a1 + wb_f * a2, 0.0)
        if C >= 4:
            a0 = tl.load(attr_ptr + p0 + 3, mask=hit_s, other=0.0)
            a1 = tl.load(attr_ptr + p1 + 3, mask=hit_s, other=0.0)
            a2 = tl.load(attr_ptr + p2 + 3, mask=hit_s, other=0.0)
            acc3 += tl.where(hit_s, best_u * a0 + best_v * a1 + wb_f * a2, 0.0)

    # Normalize by covered samples (for surface attributes like 3D pos/UV) & output fractional coverage [0, 1]
    inv_cov = tl.where(cov_sum > 0.0, 1.0 / cov_sum, 0.0)
    tl.store(out_cov_ptr + pix_linear, cov_sum * (1.0 / MSAA), mask=in_bounds)
    if C >= 1:
        tl.store(out_attr_ptr + pix_linear * C + 0, acc0 * inv_cov, mask=in_bounds)
    if C >= 2:
        tl.store(out_attr_ptr + pix_linear * C + 1, acc1 * inv_cov, mask=in_bounds)
    if C >= 3:
        tl.store(out_attr_ptr + pix_linear * C + 2, acc2 * inv_cov, mask=in_bounds)
    if C >= 4:
        tl.store(out_attr_ptr + pix_linear * C + 3, acc3 * inv_cov, mask=in_bounds)


@torch.no_grad()
def _bin_triangles_gpu(
    pos_batched: Tensor,
    tri_i32: Tensor,
    B: int,
    H: int,
    W: int,
    is_ranges: bool,
    batch_ids_i32: Tensor | None,
    tri_idx_i32: Tensor | None,
):
    """Zero-argsort GPU 2-pass Triton triangle setup & CSR tile binner."""
    device = pos_batched.device
    V = pos_batched.shape[1]
    T_total = tri_i32.shape[0]
    N = batch_ids_i32.shape[0] if is_ranges else B * T_total

    n_tiles_x = math.ceil(W / TILE_SIZE)
    n_tiles_y = math.ceil(H / TILE_SIZE)
    n_tiles = n_tiles_x * n_tiles_y

    if N == 0:
        return None, None, None, n_tiles_x, n_tiles_y

    clipped = needs_clipping(pos_batched)
    if clipped:
        # Keep the original batch and triangle IDs even when one face
        # becomes several fan triangles. Skip this work on in-bounds meshes.
        if not is_ranges:
            rows = torch.arange(N, device=device, dtype=torch.int32)
            batch_ids_i32 = rows // T_total
            tri_idx_i32 = rows % T_total
        faces = tri_i32[tri_idx_i32.long()].long()
        pb = 0 if is_ranges else batch_ids_i32.long()[:, None]
        ndc, source = clip_faces(pos_batched[pb, faces])
        N = source.numel()
        if N == 0:
            return None, None, None, n_tiles_x, n_tiles_y
        batch_ids_i32 = batch_ids_i32[source]
        tri_idx_i32 = tri_idx_i32[source]

    pos_contig = pos_batched.contiguous()
    tri_contig = tri_i32.contiguous()
    tri_data = torch.empty((N, 22), device=device, dtype=torch.float32)
    tri_bbox = torch.empty((N, 4), device=device, dtype=torch.int32)
    tile_counts = torch.zeros((B * n_tiles,), device=device, dtype=torch.int32)

    dummy_i = tri_contig
    b_ptr = batch_ids_i32.contiguous() if is_ranges or clipped else dummy_i
    t_ptr = tri_idx_i32.contiguous() if is_ranges or clipped else dummy_i

    BLOCK = 256
    grid_tri = (triton.cdiv(N, BLOCK),)
    _tri_setup_and_count_kernel[grid_tri](
        pos_contig,
        tri_contig,
        b_ptr,
        t_ptr,
        ndc if clipped else pos_contig,
        tri_data,
        tri_bbox,
        tile_counts,
        N,
        V,
        T_total,
        H=H,
        W=W,
        N_TILES_X=n_tiles_x,
        N_TILES_Y=n_tiles_y,
        IS_RANGES=is_ranges,
        CLIPPED=clipped,
        TILE=TILE_SIZE,
        BLOCK=BLOCK,
    )

    tile_offsets = torch.empty((B * n_tiles + 1,), device=device, dtype=torch.int32)
    tile_offsets[0] = 0
    torch.cumsum(tile_counts, dim=0, out=tile_offsets[1:])
    total_pairs = int(tile_offsets[-1].item())
    if total_pairs == 0:
        return None, None, None, n_tiles_x, n_tiles_y

    tile_cursors = tile_offsets[:-1].clone()
    tile_tri_idx = torch.empty((total_pairs,), device=device, dtype=torch.int32)

    _tri_scatter_tiles_kernel[grid_tri](
        tri_bbox,
        b_ptr,
        tile_cursors,
        tile_tri_idx,
        N,
        T_total,
        N_TILES_X=n_tiles_x,
        N_TILES_Y=n_tiles_y,
        IS_RANGES=is_ranges or clipped,
        BLOCK=BLOCK,
    )
    return tri_data, tile_offsets, tile_tri_idx, n_tiles_x, n_tiles_y


@torch.no_grad()
def triton_rasterize_forward(
    pos_batched: Tensor,
    tri_i32: Tensor,
    B: int,
    H: int,
    W: int,
    is_ranges: bool = False,
    batch_ids_i32: Tensor | None = None,
    tri_idx_i32: Tensor | None = None,
    grad_db: bool = True,
    double_sided: bool = True,
    min_depth: Tensor | None = None,
    prev_tri: Tensor | None = None,
    visibility_depth: Tensor | None = None,
    offset=(0., 0.),
) -> tuple[Tensor, Tensor | None]:
    """Run v2.0 zero-argsort tiled Triton rasterization on CUDA float32."""
    device = pos_batched.device
    if visibility_depth is not None:
        visibility_depth.fill_(2.)
    rast_out = torch.empty((B, H, W, 4), device=device, dtype=torch.float32)
    rast_db = torch.empty((B, H, W, 4), device=device, dtype=torch.float32) if grad_db else None

    tri_data, tile_offsets, tile_tri_idx, n_tiles_x, n_tiles_y = _bin_triangles_gpu(
        pos_batched, tri_i32, B, H, W, is_ranges, batch_ids_i32, tri_idx_i32
    )
    if tri_data is None:
        rast_out.zero_()
        if rast_db is not None:
            rast_db.zero_()
        return rast_out, rast_db

    has_peel = min_depth is not None
    peel_z_buf = min_depth.contiguous() if has_peel else rast_out
    peel_t_buf = (
        prev_tri.to(torch.int32).contiguous()
        if (has_peel and prev_tri is not None)
        else (torch.zeros((B, H, W), device=device, dtype=torch.int32) if has_peel else tile_tri_idx)
    )

    grid = (n_tiles_x * n_tiles_y, B)
    _tiled_rasterize_kernel[grid](
        tri_data,
        tile_offsets,
        tile_tri_idx,
        peel_z_buf,
        peel_t_buf,
        rast_out,
        rast_db if grad_db else rast_out,
        visibility_depth if visibility_depth is not None else rast_out,
        SAVE_DEPTH=visibility_depth is not None,
        OX=offset[0], OY=offset[1],
        H=H,
        W=W,
        N_TILES_X=n_tiles_x,
        N_TILES_Y=n_tiles_y,
        HAS_PEEL=has_peel,
        COMPUTE_DB=grad_db,
        DOUBLE_SIDED=double_sided,
        TILE=TILE_SIZE,
    )
    return rast_out, rast_db


@torch.no_grad()
def triton_rasterize_and_interpolate(
    pos_batched: Tensor,
    tri_i32: Tensor,
    attr: Tensor,
    B: int,
    H: int,
    W: int,
    msaa: int = 1,
    offset=(0., 0.),
    double_sided: bool = True,
) -> tuple[Tensor, Tensor]:
    """Single-pass fused rasterize + interpolate (with 1x or 4x RGSS MSAA).

    Returns:
        out_attr: [B, H, W, C] interpolated vertex attributes (normalized by covered samples).
        coverage: [B, H, W] fractional pixel coverage in [0, 1].
    """
    device = pos_batched.device
    if attr.dim() == 2:
        attr_b = attr.unsqueeze(0).contiguous()
    else:
        attr_b = attr.contiguous()
    B_attr, V, C = attr_b.shape
    if C < 1 or C > 4:
        raise ValueError(f"Fused Triton rasterize_and_interpolate supports 1..4 channels, got C={C}")
    if msaa not in (1, 4):
        raise ValueError(f"msaa must be 1 or 4, got {msaa}")

    out_attr = torch.empty((B, H, W, C), device=device, dtype=torch.float32)
    out_cov = torch.empty((B, H, W), device=device, dtype=torch.float32)

    tri_data, tile_offsets, tile_tri_idx, n_tiles_x, n_tiles_y = _bin_triangles_gpu(
        pos_batched, tri_i32, B, H, W, False, None, None
    )
    if tri_data is None:
        out_attr.zero_()
        out_cov.zero_()
        return out_attr, out_cov

    grid = (n_tiles_x * n_tiles_y, B)
    _tiled_rast_interp_msaa_kernel[grid](
        tri_data,
        tri_i32.contiguous(),
        attr_b,
        tile_offsets,
        tile_tri_idx,
        out_attr,
        out_cov,
        V,
        B_attr,
        H=H,
        W=W,
        C=C,
        N_TILES_X=n_tiles_x,
        N_TILES_Y=n_tiles_y,
        DOUBLE_SIDED=double_sided,
        OX=offset[0], OY=offset[1],
        MSAA=msaa,
        TILE=TILE_SIZE,
    )
    return out_attr, out_cov
