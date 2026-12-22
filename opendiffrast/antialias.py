"""Vectorized Laine et al. (2020) analytical silhouette-edge antialiasing (Apache-2.0).

Provides smooth sub-pixel silhouette coverage and exact analytical visibility
gradients ``dL/dpos`` along both foreground-vs-background and inter-triangle
occlusion silhouette discontinuities — 100% vectorized on GPU/CPU with zero
Python per-pixel loops and exact float64 ``torch.autograd.gradcheck`` support.
"""

from __future__ import annotations

import torch
from torch import Tensor


class _GradScale(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, scale: float) -> Tensor:
        ctx.scale = scale
        return x

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        return grad_out * ctx.scale, None


def antialias_construct_topology_hash(tri: Tensor) -> dict:
    """Build mesh edge adjacency topology for silhouette detection.

    Identifies which triangle pairs share a mesh edge so interior shared edges
    between adjacent triangles are NOT treated as silhouettes, whereas boundary
    edges and depth-discontinuous non-adjacent triangle edges ARE antialiased.

    Args:
        tri: ``[T, 3]`` int32/int64 triangle vertex indices.

    Returns:
        Dictionary containing ``tri_edges_v`` (``[T, 3, 2]`` vertex pairs),
        ``edge_is_boundary`` (``[T, 3]`` bool), and ``adj_tri`` (``[T, 3]``
        neighbor triangle 0-based index, or ``-1`` if boundary/non-manifold).
    """
    if tri.dim() != 2 or tri.shape[1] != 3:
        raise ValueError(f"tri must have shape [T, 3], got {tuple(tri.shape)}")

    device = tri.device
    tri_l = tri.detach().to(device=device, dtype=torch.int64)
    T = tri_l.shape[0]

    tri_edges_v = torch.stack(
        [
            tri_l[:, [0, 1]],
            tri_l[:, [1, 2]],
            tri_l[:, [2, 0]],
        ],
        dim=1,
    )  # [T, 3, 2]

    adj_tri = torch.full((T, 3), -1, device=device, dtype=torch.int64)
    edge_is_boundary = torch.ones((T, 3), device=device, dtype=torch.bool)
    if T > 0:
        e_min = tri_edges_v.amin(dim=-1).reshape(-1)
        e_max = tri_edges_v.amax(dim=-1).reshape(-1)
        v_span = int(e_max.max().item()) + 1
        keys = e_min * v_span + e_max
        order = torch.argsort(keys)
        _, counts = torch.unique_consecutive(keys[order], return_counts=True)
        starts = counts.cumsum(0) - counts
        pair_starts = starts[counts == 2]
        if pair_starts.numel():
            a = order[pair_starts]
            b = order[pair_starts + 1]
            t0, e0 = a // 3, a % 3
            t1, e1 = b // 3, b % 3
            adj_tri[t0, e0] = t1
            adj_tri[t1, e1] = t0
            edge_is_boundary[t0, e0] = False
            edge_is_boundary[t1, e1] = False

    return {
        "tri_edges_v": tri_edges_v,
        "adj_tri": adj_tri,
        "edge_is_boundary": edge_is_boundary,
        "num_triangles": T,
    }


def _process_axis_pairs(
    color: Tensor,
    ndc: Tensor,
    tri_id: Tensor,
    z_ndc: Tensor,
    tri_edges_v: Tensor,
    adj_tri: Tensor,
    axis: int,
) -> Tensor:
    """Vectorized analytical silhouette antialiasing delta for one axis (0=vertical, 1=horizontal).

    For every adjacent pixel pair (p, q) with different triangle IDs that do NOT
    share a mesh edge:
      1. Identify the foreground pixel (covered over background, or smaller z_ndc).
      2. Intersect the 1D segment between pixel centers p -> q against the 3 edges
         of the foreground triangle in 2D NDC space (exact analytical t in [0, 1]).
      3. Apply Laine et al. (2020) area-coverage displacement:
         - If t < 0.5: edge cuts into foreground pixel -> blend fg toward other by (0.5 - t).
         - If t > 0.5: edge extends into opposite pixel -> blend other toward fg by (t - 0.5).
    """
    B, H, W, C = color.shape
    device = color.device
    dtype = color.dtype

    if axis == 1:  # horizontal: (y, x) <-> (y, x+1)
        if W < 2:
            return torch.zeros_like(color)
        tid_p = tri_id[:, :, :-1]
        tid_q = tri_id[:, :, 1:]
        z_p = z_ndc[:, :, :-1]
        z_q = z_ndc[:, :, 1:]
        dy, dx = 0, 1
    else:  # vertical: (y, x) <-> (y+1, x)
        if H < 2:
            return torch.zeros_like(color)
        tid_p = tri_id[:, :-1, :]
        tid_q = tri_id[:, 1:, :]
        z_p = z_ndc[:, :-1, :]
        z_q = z_ndc[:, 1:, :]
        dy, dx = 1, 0

    diff_mask = tid_p != tid_q
    if not bool(diff_mask.any()):
        return torch.zeros_like(color)

    b_i, y_p, x_p = torch.nonzero(diff_mask, as_tuple=True)
    y_q = y_p + dy
    x_q = x_p + dx

    tp = tid_p[b_i, y_p, x_p]  # 1-based (0 = bg)
    tq = tid_q[b_i, y_p, x_p]
    zp = z_p[b_i, y_p, x_p]
    zq = z_q[b_i, y_p, x_p]

    # Determine whether p is foreground vs q:
    # - if q is background (tq == 0), p is foreground
    # - if p is background (tp == 0), q is foreground
    # - if both covered, smaller z_ndc is foreground
    p_is_fg = (tq == 0) | ((tp > 0) & (zp <= zq))
    fg_tid = torch.where(p_is_fg, tp, tq)  # 1-based > 0
    ot_tid = torch.where(p_is_fg, tq, tp)  # 1-based or 0

    fg_t0 = fg_tid - 1  # 0-based
    # Exclude interior edges between adjacent triangles sharing a mesh edge
    both_fg = ot_tid > 0
    if bool(both_fg.any()):
        neighbors = adj_tri[fg_t0]  # [M, 3]
        shared = (neighbors == (ot_tid - 1).unsqueeze(-1)).any(dim=-1) & both_fg
        keep = ~shared
        if not bool(keep.any()):
            return torch.zeros_like(color)
        b_i = b_i[keep]
        y_p, x_p = y_p[keep], x_p[keep]
        y_q, x_q = y_q[keep], x_q[keep]
        p_is_fg = p_is_fg[keep]
        fg_t0 = fg_t0[keep]

    # Foreground & opposite pixel coordinates
    fg_y = torch.where(p_is_fg, y_p, y_q)
    fg_x = torch.where(p_is_fg, x_p, x_q)
    ot_y = torch.where(p_is_fg, y_q, y_p)
    ot_x = torch.where(p_is_fg, x_q, x_p)

    # Pixel centers in NDC [-1, 1]
    inv_w = 2.0 / W
    inv_h = 2.0 / H
    fg_cx = (fg_x.to(dtype) + 0.5) * inv_w - 1.0
    fg_cy = (fg_y.to(dtype) + 0.5) * inv_h - 1.0
    ot_cx = (ot_x.to(dtype) + 0.5) * inv_w - 1.0
    ot_cy = (ot_y.to(dtype) + 0.5) * inv_h - 1.0

    # Segment direction d = ot_center - fg_center: [M, 2]
    seg_dx = ot_cx - fg_cx
    seg_dy = ot_cy - fg_cy

    # Fetch 3 edges of each foreground triangle: [M, 3, 2] vertex indices
    ev = tri_edges_v[fg_t0]  # [M, 3, 2]
    va = ndc[b_i.unsqueeze(-1), ev[..., 0]]  # [M, 3, 2]
    vb = ndc[b_i.unsqueeze(-1), ev[..., 1]]  # [M, 3, 2]

    # Analytical intersection of ray fg_c + t * d with edge line va + s * (vb - va):
    # t = cross(va - fg_c, e) / cross(d, e), s = cross(va - fg_c, d) / cross(d, e)
    ex = vb[..., 0] - va[..., 0]  # [M, 3]
    ey = vb[..., 1] - va[..., 1]
    rx = va[..., 0] - fg_cx.unsqueeze(-1)
    ry = va[..., 1] - fg_cy.unsqueeze(-1)

    denom = seg_dx.unsqueeze(-1) * ey - seg_dy.unsqueeze(-1) * ex
    eps = 1e-12 if dtype == torch.float64 else 1e-7
    non_par = denom.abs() > eps
    safe_denom = torch.where(non_par, denom, torch.ones_like(denom))

    t_cand = (rx * ey - ry * ex) / safe_denom
    s_cand = (rx * seg_dy.unsqueeze(-1) - ry * seg_dx.unsqueeze(-1)) / safe_denom

    # Laine et al. (2020) dominant-axis rule:
    # Horizontal pairs (axis=1) handle steeper edges (|ey| >= |ex|);
    # Vertical pairs (axis=0) handle flatter edges (|ex| > |ey|).
    # This eliminates corner double-blending and grazing near-parallel denom spikes!
    if axis == 1:
        axis_ok = ey.abs() >= ex.abs()
    else:
        axis_ok = ex.abs() > ey.abs()

    # Valid crossing intersects segment fg->ot (tolerant around 0/1 to avoid grazing cliffs)
    s_tol = 0.05
    t_tol = 0.25
    valid_e = axis_ok & non_par & (t_cand >= -t_tol) & (t_cand <= 1.0 + t_tol) & (s_cand >= -s_tol) & (s_cand <= 1.0 + s_tol)

    # Pick the valid edge crossing closest to the pixel boundary t = 0.5 (detached index selection)
    score = torch.where(valid_e, (t_cand.detach() - 0.5).abs(), torch.full_like(t_cand, 1e9))
    best_e = score.argmin(dim=-1)  # [M]
    has_hit = valid_e.gather(1, best_e.unsqueeze(-1)).squeeze(-1)
    if not bool(has_hit.any()):
        return torch.zeros_like(color)

    # Filter to pairs with a real silhouette edge crossing
    b_i = b_i[has_hit]
    fg_y, fg_x = fg_y[has_hit], fg_x[has_hit]
    ot_y, ot_x = ot_y[has_hit], ot_x[has_hit]
    t = t_cand.gather(1, best_e.unsqueeze(-1)).squeeze(-1)[has_hit]  # differentiable in pos!

    c_fg = color[b_i, fg_y, fg_x]  # [K, C]
    c_ot = color[b_i, ot_y, ot_x]  # [K, C]

    # Exact Laine et al. (2020) coverage displacement:
    # - t in [0, 0.5): edge inside fg pixel -> move fg pixel toward c_ot by alpha = (0.5 - t)
    # - t in (0.5, 1]: edge inside ot pixel -> move ot pixel toward c_fg by alpha = (t - 0.5)
    alpha_fg = (0.5 - t).clamp(min=0.0, max=0.5).unsqueeze(-1)
    alpha_ot = (t - 0.5).clamp(min=0.0, max=0.5).unsqueeze(-1)

    delta_fg = alpha_fg * (c_ot - c_fg)
    delta_ot = alpha_ot * (c_fg - c_ot)

    delta_flat = torch.zeros((B * H * W, C), device=device, dtype=dtype)
    fg_lin = (b_i * H + fg_y) * W + fg_x
    ot_lin = (b_i * H + ot_y) * W + ot_x

    delta_flat = delta_flat.index_add(0, fg_lin, delta_fg)
    delta_flat = delta_flat.index_add(0, ot_lin, delta_ot)
    return delta_flat.view(B, H, W, C)


def antialias(
    color: Tensor,
    rast: Tensor,
    pos: Tensor,
    tri: Tensor,
    topology_hash: dict | None = None,
    pos_gradient_boost: float = 1.0,
) -> Tensor:
    """Analytical silhouette-edge antialiasing matching ``nvdiffrast.torch.antialias``.

    Args:
        color: Rendered image ``[B, H, W, C]`` (e.g. from :func:`interpolate` or :func:`texture`).
        rast: Rasterizer output ``[B, H, W, 4] = (u, v, z_ndc, tri_id)``.
        pos: Clip-space homogeneous vertices ``[B, V, 4]`` (or ``[V, 4]``).
        tri: Triangle indices ``[T, 3]``.
        topology_hash: Optional precomputed topology from :func:`antialias_construct_topology_hash`.
        pos_gradient_boost: Gradient multiplier applied to ``dL/dpos`` (default ``1.0``).

    Returns:
        Antialiased image ``[B, H, W, C]`` with analytical visibility gradients into ``pos``.
    """
    if color.dim() != 4:
        raise ValueError(f"color must have shape [B, H, W, C], got {tuple(color.shape)}")
    if rast.dim() != 4 or rast.shape[:3] != color.shape[:3] or rast.shape[-1] != 4:
        raise ValueError(f"rast must have shape [B, H, W, 4] matching color, got {tuple(rast.shape)}")
    if tri.dim() != 2 or tri.shape[1] != 3:
        raise ValueError(f"tri must have shape [T, 3], got {tuple(tri.shape)}")

    B = color.shape[0]
    device = color.device
    dtype = color.dtype

    if pos.dim() == 2:
        pos_b = pos.unsqueeze(0).expand(B, -1, -1)
    elif pos.dim() == 3 and pos.shape[0] == B:
        pos_b = pos
    elif pos.dim() == 3 and pos.shape[0] == 1:
        pos_b = pos.expand(B, -1, -1)
    else:
        raise ValueError(f"pos must have shape [B, V, 4] or [V, 4], got {tuple(pos.shape)}")
    if pos_b.shape[-1] != 4:
        raise ValueError(f"pos last dim must be 4 (x, y, z, w), got {pos_b.shape[-1]}")

    pos_b = pos_b.to(device=device, dtype=dtype)
    if topology_hash is None:
        topology_hash = antialias_construct_topology_hash(tri.to(device))

    tri_edges_v = topology_hash["tri_edges_v"].to(device)
    adj_tri = topology_hash["adj_tri"].to(device)

    # Exact perspective division by clip-space w (channel 3, NOT z!)
    w = pos_b[..., 3:4]
    eps = 1e-12 if dtype == torch.float64 else 1e-7
    safe_w = torch.where(w.abs() > eps, w, torch.full_like(w, eps))
    ndc = pos_b[..., :2] / safe_w  # [B, V, 2]

    if float(pos_gradient_boost) != 1.0 and ndc.requires_grad:
        ndc = _GradScale.apply(ndc, float(pos_gradient_boost))

    tri_id = rast[..., 3].to(torch.int64)
    z_ndc = rast[..., 2].to(dtype)

    delta_h = _process_axis_pairs(color, ndc, tri_id, z_ndc, tri_edges_v, adj_tri, axis=1)
    delta_v = _process_axis_pairs(color, ndc, tri_id, z_ndc, tri_edges_v, adj_tri, axis=0)
    return color + delta_h + delta_v
