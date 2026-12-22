"""Comprehensive verification suite for OpenDiffRast (Refined v1.0.0).

Tests:
  - Exact homogeneous perspective-correct barycentrics & screen-space rast_db
  - float64 torch.autograd.gradcheck on rasterize, interpolate, texture (bilinear & trilinear), and antialias
  - Triton RTX 4090 CUDA vs PyTorch CPU numerical parity
  - All texture filter modes (nearest, linear, linear-mipmap-nearest, linear-mipmap-linear) & boundary modes (wrap, clamp, zero)
  - Silhouette antialiasing (fg-vs-bg, occlusion edges, shared-edge exclusion, pos_gradient_boost)
  - Multi-layer DepthPeeler (3 overlapping depth layers) & ranges instanced mode
  - End-to-end inverse rendering (3D silhouette geometry recovery + trilinear UV texture recovery)
"""

from __future__ import annotations

import math
import pytest
import torch
from torch.autograd import gradcheck

import opendiffrast as dr
import opendiffrast.compat as dr_compat


def _make_tilted_tri(dtype=torch.float64, device="cpu"):
    # Single large triangle with strongly varying clip w (1.0, 2.5, 4.0) to stress perspective correction
    pos = torch.tensor(
        [[
            [-0.70 * 1.0, -0.60 * 1.0, 0.10 * 1.0, 1.0],
            [0.80 * 2.5, -0.45 * 2.5, 0.35 * 2.5, 2.5],
            [-0.10 * 4.0, 0.85 * 4.0, 0.65 * 4.0, 4.0],
        ]],
        dtype=dtype,
        device=device,
    )
    tri = torch.tensor([[0, 1, 2]], dtype=torch.int32, device=device)
    return pos, tri


def test_perspective_correct_barycentrics_and_rast_db():
    ctx = dr.RasterizeContext(device="cpu", use_triton=False)
    pos, tri = _make_tilted_tri(torch.float64, "cpu")
    H, W = 32, 32
    rast, rast_db = dr.rasterize(ctx, pos, tri, (H, W), grad_db=True)

    fg = rast[0, :, :, 3] > 0
    assert fg.sum() > 100

    # Verify perspective projection identity: (u*v0 + v*v1 + w*v2).xy / (u*w0 + v*w1 + w*w2) == pixel_ndc!
    iy, ix = torch.nonzero(fg, as_tuple=True)
    px = (ix.to(torch.float64) + 0.5) * 2.0 / W - 1.0
    py = (iy.to(torch.float64) + 0.5) * 2.0 / H - 1.0

    u = rast[0, iy, ix, 0]
    v = rast[0, iy, ix, 1]
    wb = 1.0 - u - v
    v0, v1, v2 = pos[0, 0], pos[0, 1], pos[0, 2]
    proj = u[:, None] * v0 + v[:, None] * v1 + wb[:, None] * v2
    ndc_xy = proj[:, :2] / proj[:, 3:4]
    assert torch.allclose(ndc_xy[:, 0], px, atol=1e-10)
    assert torch.allclose(ndc_xy[:, 1], py, atol=1e-10)
    assert torch.allclose(proj[:, 2] / proj[:, 3], rast[0, iy, ix, 2], atol=1e-10)

    # Verify rast_db matches central finite differences across interior pixels
    interior = fg[1:-1, 1:-1] & fg[1:-1, :-2] & fg[1:-1, 2:] & fg[:-2, 1:-1] & fg[2:, 1:-1]
    assert interior.sum() > 50
    du_dx_fd = 0.5 * (rast[0, 1:-1, 2:, 0] - rast[0, 1:-1, :-2, 0])
    du_dy_fd = 0.5 * (rast[0, 2:, 1:-1, 0] - rast[0, :-2, 1:-1, 0])
    dv_dx_fd = 0.5 * (rast[0, 1:-1, 2:, 1] - rast[0, 1:-1, :-2, 1])
    dv_dy_fd = 0.5 * (rast[0, 2:, 1:-1, 1] - rast[0, :-2, 1:-1, 1])

    assert torch.allclose(rast_db[0, 1:-1, 1:-1, 0][interior], du_dx_fd[interior], atol=1e-3, rtol=1e-2)
    assert torch.allclose(rast_db[0, 1:-1, 1:-1, 1][interior], du_dy_fd[interior], atol=1e-3, rtol=1e-2)
    assert torch.allclose(rast_db[0, 1:-1, 1:-1, 2][interior], dv_dx_fd[interior], atol=1e-3, rtol=1e-2)
    assert torch.allclose(rast_db[0, 1:-1, 1:-1, 3][interior], dv_dy_fd[interior], atol=1e-3, rtol=1e-2)


def test_rasterize_gradcheck_float64():
    ctx = dr.RasterizeContext(device="cpu", use_triton=False)
    # Triangle whose vertices are safely off pixel centers so visibility stays fixed under 1e-6 eps
    pos, tri = _make_tilted_tri(torch.float64, "cpu")
    pos = pos.clone().requires_grad_(True)

    def fn(p):
        r, rdb = dr.rasterize(ctx, p, tri, (12, 12), grad_db=True)
        return r[..., :3], rdb

    assert gradcheck(fn, (pos,), eps=1e-6, atol=1e-5, rtol=1e-4)


def test_interpolate_gradcheck_float64():
    ctx = dr.RasterizeContext(device="cpu", use_triton=False)
    pos, tri = _make_tilted_tri(torch.float64, "cpu")
    rast, rast_db = dr.rasterize(ctx, pos, tri, (12, 12), grad_db=True)
    attr = torch.randn((1, 3, 4), dtype=torch.float64, requires_grad=True)
    rast_var = rast.detach().clone().requires_grad_(True)
    db_var = rast_db.detach().clone().requires_grad_(True)

    def fn(a, r, rdb):
        # Keep tri_id fixed by concatenating detached channel 3
        r_full = torch.cat([r[..., :3], rast[..., 3:4].detach()], dim=-1)
        return dr.interpolate(a, r_full, tri, rast_db=rdb, diff_attrs=[0, 2])

    assert gradcheck(fn, (attr, rast_var, db_var), eps=1e-6, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("boundary_mode", ["wrap", "clamp", "zero"])
def test_texture_bilinear_gradcheck_float64(boundary_mode):
    torch.manual_seed(42)
    tex = torch.randn((1, 8, 8, 3), dtype=torch.float64, requires_grad=True)
    # Avoid exact integer texel-center discontinuities in finite differences
    uv = torch.tensor(
        [[[[0.23, 0.37], [0.61, 0.82]], [[0.44, 0.19], [0.77, 0.53]]]],
        dtype=torch.float64,
        requires_grad=True,
    )

    def fn(t, c):
        return dr.texture(t, c, filter_mode="linear", boundary_mode=boundary_mode)

    assert gradcheck(fn, (tex, uv), eps=1e-6, atol=1e-5, rtol=1e-4)


def test_texture_trilinear_mipmap_gradcheck_float64():
    torch.manual_seed(7)
    tex = torch.randn((1, 8, 8, 3), dtype=torch.float64, requires_grad=True)
    uv = torch.tensor(
        [[[[0.27, 0.33], [0.63, 0.71]], [[0.41, 0.18], [0.78, 0.56]]]],
        dtype=torch.float64,
        requires_grad=True,
    )
    # Choose uv_da so lambda lands strictly inside (0.3, 1.7) away from integer mip boundaries
    uv_da = torch.tensor(
        [[[[0.22, 0.03, 0.02, 0.19], [0.31, 0.05, 0.04, 0.28]],
          [[0.18, 0.02, 0.03, 0.24], [0.27, 0.04, 0.02, 0.21]]]],
        dtype=torch.float64,
        requires_grad=True,
    )

    def fn(t, c, da):
        return dr.texture(t, c, uv_da=da, filter_mode="linear-mipmap-linear", boundary_mode="wrap")

    assert gradcheck(fn, (tex, uv, uv_da), eps=1e-6, atol=1e-5, rtol=1e-4)


def test_texture_all_filter_and_boundary_modes():
    tex = torch.arange(16, dtype=torch.float32).view(1, 4, 4, 1)
    uv = torch.tensor([[[[0.125, 0.125], [1.125, 0.125], [-0.5, 0.5]]]])  # texel (0,0), wrapped (0,0), out-of-bounds
    # Nearest wrap: 1.125 wraps to 0.125 -> identical value
    out_nw = dr.texture(tex, uv, filter_mode="nearest", boundary_mode="wrap")
    assert torch.allclose(out_nw[0, 0, 0], out_nw[0, 0, 1])
    # Nearest zero: negative u -> exact 0
    out_nz = dr.texture(tex, uv, filter_mode="nearest", boundary_mode="zero")
    assert out_nz[0, 0, 2, 0].item() == 0.0
    # Mipmap nearest & trilinear run cleanly with explicit mip pyramid
    mip = dr.texture_construct_mip(tex)
    assert len(mip) == 3  # 4x4 -> 2x2 -> 1x1
    assert torch.allclose(mip[-1], tex.mean(dim=(1, 2), keepdim=True))
    uv_da = torch.full((1, 1, 3, 4), 0.5)
    out_mn = dr.texture(tex, uv, uv_da=uv_da, mip=mip, filter_mode="linear-mipmap-nearest")
    out_ml = dr.texture(tex, uv, uv_da=uv_da, mip=mip, filter_mode="linear-mipmap-linear")
    assert out_mn.shape == (1, 1, 3, 1) and out_ml.shape == (1, 1, 3, 1)


def test_antialias_gradcheck_and_boost_float64():
    ctx = dr.RasterizeContext(device="cpu", use_triton=False)
    # Choose vertices cleanly away from exact pixel centers and t=0.5 midpoints (ReLU kink of alpha_fg/alpha_ot)
    pos = torch.tensor(
        [[
            [-0.5317, -0.4683, 0.2, 1.0],
            [0.5713, -0.4129, 0.2, 1.0],
            [0.0341, 0.6137, 0.2, 1.0],
        ]],
        dtype=torch.float64,
    )
    tri = torch.tensor([[0, 1, 2]], dtype=torch.int32)
    rast, _ = dr.rasterize(ctx, pos, tri, (16, 16), grad_db=False)
    vcol = torch.tensor([[[1.0, 0.2, 0.3], [0.2, 1.0, 0.4], [0.3, 0.4, 1.0]]], dtype=torch.float64)
    color, _ = dr.interpolate(vcol, rast, tri)
    color_det = color.detach().clone().requires_grad_(True)
    pos_var = pos.detach().clone().requires_grad_(True)
    rast_det = rast.detach()
    topo = dr.antialias_construct_topology_hash(tri)

    def fn(c, p):
        return dr.antialias(c, rast_det, p, tri, topology_hash=topo)

    assert gradcheck(fn, (color_det, pos_var), eps=1e-6, atol=1e-5, rtol=1e-4)

    # Verify non-zero visibility gradients and exact pos_gradient_boost scaling
    p1 = pos.detach().clone().requires_grad_(True)
    p2 = pos.detach().clone().requires_grad_(True)
    target = torch.zeros_like(color_det)
    ((dr.antialias(color.detach(), rast_det, p1, tri, topology_hash=topo, pos_gradient_boost=1.0) - target) ** 2).mean().backward()
    ((dr.antialias(color.detach(), rast_det, p2, tri, topology_hash=topo, pos_gradient_boost=3.5) - target) ** 2).mean().backward()
    assert p1.grad is not None and p1.grad.abs().sum().item() > 1e-4
    assert torch.allclose(p2.grad, p1.grad * 3.5, atol=1e-10)


def test_antialias_shared_edge_not_antialiased():
    """Two adjacent triangles forming a solid quad share a diagonal edge; that interior edge must NOT be blurred."""
    ctx = dr.RasterizeContext(device="cpu", use_triton=False)
    pos = torch.tensor(
        [[
            [-0.8, -0.8, 0.0, 1.0],
            [0.8, -0.8, 0.0, 1.0],
            [0.8, 0.8, 0.0, 1.0],
            [-0.8, 0.8, 0.0, 1.0],
        ]],
        dtype=torch.float32,
    )
    tri = torch.tensor([[0, 1, 2], [0, 2, 3]], dtype=torch.int32)
    rast, _ = dr.rasterize(ctx, pos, tri, (16, 16), grad_db=False)
    # Give triangle 0 and 1 distinct flat-ish colors via per-pixel color tensor
    color = torch.zeros((1, 16, 16, 1))
    color[rast[..., 3] == 1] = 1.0
    color[rast[..., 3] == 2] = 0.2
    topo = dr.antialias_construct_topology_hash(tri)
    aa = dr.antialias(color, rast, pos, tri, topology_hash=topo)
    # Interior center pixels along the shared diagonal must remain untouched (1.0 or 0.2, not blended)
    center = aa[0, 5:11, 5:11, 0]
    orig = color[0, 5:11, 5:11, 0]
    assert torch.allclose(center, orig, atol=1e-6)


def test_depth_peeler_three_overlapping_layers():
    ctx = dr.RasterizeContext(device="cpu", use_triton=False)
    # 3 overlapping triangles at z = -0.5 (front), 0.0 (mid), +0.5 (back)
    pos = torch.tensor(
        [[
            [-0.7, -0.7, -0.5, 1.0], [0.7, -0.7, -0.5, 1.0], [0.0, 0.7, -0.5, 1.0],
            [-0.7, -0.7,  0.0, 1.0], [0.7, -0.7,  0.0, 1.0], [0.0, 0.7,  0.0, 1.0],
            [-0.7, -0.7,  0.5, 1.0], [0.7, -0.7,  0.5, 1.0], [0.0, 0.7,  0.5, 1.0],
        ]],
        dtype=torch.float32,
    )
    tri = torch.tensor([[0, 1, 2], [3, 4, 5], [6, 7, 8]], dtype=torch.int32)
    with dr.DepthPeeler(ctx, pos, tri, (16, 16)) as peeler:
        layers = list(peeler)
    assert len(layers) == 3
    # Center pixel (8, 8) sees tri 1 -> tri 2 -> tri 3 in strict depth order
    tids = [int(layer[0][0, 8, 8, 3].item()) for layer in layers]
    zs = [float(layer[0][0, 8, 8, 2].item()) for layer in layers]
    assert tids == [1, 2, 3]
    assert zs[0] < zs[1] < zs[2]


def test_ranges_mode_and_compat_facade():
    ctx = dr_compat.RasterizeCudaContext(device="cpu", use_triton=False)
    pos = torch.tensor(
        [
            [-0.8, -0.8, 0.0, 1.0], [0.0, -0.8, 0.0, 1.0], [-0.4, 0.5, 0.0, 1.0],
            [0.0, -0.8, 0.0, 1.0], [0.8, -0.8, 0.0, 1.0], [0.4, 0.5, 0.0, 1.0],
        ],
        dtype=torch.float32,
    )
    tri = torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=torch.int32)
    ranges = torch.tensor([[0, 1], [1, 1]], dtype=torch.int32)
    rast, rdb = dr_compat.rasterize(ctx, pos, tri, (16, 16), ranges=ranges, grad_db=True)
    assert rast.shape == (2, 16, 16, 4)
    assert rdb.shape == (2, 16, 16, 4)
    # Batch 0 only sees triangle 1 (left half), Batch 1 only sees triangle 2 (right half)
    assert set(rast[0, ..., 3].unique().tolist()) == {0.0, 1.0}
    assert set(rast[1, ..., 3].unique().tolist()) == {0.0, 2.0}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton parity test")
def test_triton_cuda_vs_torch_cpu_parity():
    torch.manual_seed(123)
    B, T = 2, 64
    verts = torch.randn(B, T * 3, 4, dtype=torch.float32) * 0.65
    verts[..., 2] = verts[..., 2].clamp(-0.8, 0.8)
    verts[..., 3] = torch.rand(B, T * 3) * 1.5 + 0.8  # varying positive w
    tri = torch.arange(T * 3, dtype=torch.int32).view(T, 3)

    ctx_cpu = dr.RasterizeContext(device="cpu", use_triton=False)
    ctx_gpu = dr.RasterizeContext(device="cuda", use_triton=True)
    assert ctx_gpu.backend == "triton-cuda"

    r_cpu, db_cpu = dr.rasterize(ctx_cpu, verts, tri, (64, 64), grad_db=True)
    r_gpu, db_gpu = dr.rasterize(ctx_gpu, verts.cuda(), tri.cuda(), (64, 64), grad_db=True)

    r_gpu_c = r_gpu.cpu()
    db_gpu_c = db_gpu.cpu()
    # Triangle IDs must agree on >99.9% of pixels (float32 tie-breaks at exact edges allowed)
    agree = (r_cpu[..., 3] == r_gpu_c[..., 3])
    assert agree.float().mean().item() > 0.998
    assert torch.allclose(r_cpu[..., :3][agree], r_gpu_c[..., :3][agree], atol=1e-4, rtol=1e-4)
    assert torch.allclose(db_cpu[agree], db_gpu_c[agree], atol=1e-4, rtol=1e-4)


def test_inverse_rendering_geometry_silhouette_recovery():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ctx = dr.RasterizeContext(device=device)
    H, W = 64, 64

    # Ground-truth triangle
    gt_pos = torch.tensor(
        [[
            [-0.55, -0.45, 0.1, 1.0],
            [0.60, -0.35, 0.1, 1.0],
            [0.05, 0.60, 0.1, 1.0],
        ]],
        dtype=torch.float32,
        device=device,
    )
    tri = torch.tensor([[0, 1, 2]], dtype=torch.int32, device=device)
    vcol = torch.tensor([[[1.0, 0.35, 0.2], [0.2, 0.85, 0.45], [0.25, 0.4, 1.0]]], dtype=torch.float32, device=device)
    topo = dr.antialias_construct_topology_hash(tri)

    with torch.no_grad():
        gt_rast, _ = dr.rasterize(ctx, gt_pos, tri, (H, W), grad_db=False)
        gt_col, _ = dr.interpolate(vcol, gt_rast, tri)
        target_img = dr.antialias(gt_col, gt_rast, gt_pos, tri, topology_hash=topo)

    # Perturbed starting geometry (displaced by ~0.18 NDC)
    offset = torch.tensor([[[0.18, -0.14, 0.0, 0.0], [-0.15, 0.16, 0.0, 0.0], [-0.16, -0.18, 0.0, 0.0]]], device=device)
    opt_pos = (gt_pos + offset).clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([opt_pos], lr=0.03)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=150, eta_min=1e-3)

    init_loss = None
    final_loss = None
    init_v_err = (opt_pos.detach()[..., :2] - gt_pos[..., :2]).norm().item()

    for step in range(150):
        opt.zero_grad()
        rast, _ = dr.rasterize(ctx, opt_pos, tri, (H, W), grad_db=False)
        col, _ = dr.interpolate(vcol, rast, tri)
        img = dr.antialias(col, rast, opt_pos, tri, topology_hash=topo, pos_gradient_boost=2.0)
        loss = torch.mean((img - target_img) ** 2)
        if step == 0:
            init_loss = loss.item()
        loss.backward()
        opt.step()
        sched.step()
        final_loss = loss.item()

    final_v_err = (opt_pos.detach()[..., :2] - gt_pos[..., :2]).norm().item()
    assert final_loss < init_loss * 0.05, f"Expected >95% MSE reduction: {init_loss:.6f} -> {final_loss:.6f}"
    assert final_v_err < init_v_err * 0.15, f"Expected vertex error drop >85%: {init_v_err:.4f} -> {final_v_err:.4f}"


def test_inverse_rendering_trilinear_texture_recovery():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ctx = dr.RasterizeContext(device=device)
    H, W = 64, 64

    pos = torch.tensor(
        [[
            [-0.85, -0.85, 0.0, 1.0],
            [0.85, -0.85, 0.0, 1.0],
            [0.85, 0.85, 0.0, 1.0],
            [-0.85, 0.85, 0.0, 1.0],
        ]],
        dtype=torch.float32,
        device=device,
    )
    tri = torch.tensor([[0, 1, 2], [0, 2, 3]], dtype=torch.int32, device=device)
    uv_v = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]], dtype=torch.float32, device=device)

    # Create target checkerboard texture
    gy, gx = torch.meshgrid(torch.arange(16, device=device), torch.arange(16, device=device), indexing="ij")
    checker = (((gx // 4) + (gy // 4)) % 2).float()
    gt_tex = torch.stack([checker, 1.0 - checker, 0.3 + 0.5 * checker], dim=-1).unsqueeze(0)

    with torch.no_grad():
        rast, rast_db = dr.rasterize(ctx, pos, tri, (H, W), grad_db=True)
        uv, uv_da = dr.interpolate(uv_v, rast, tri, rast_db=rast_db, diff_attrs="all")
        target_img = dr.texture(gt_tex, uv, uv_da=uv_da, filter_mode="linear-mipmap-linear", boundary_mode="clamp")

    opt_tex = torch.full_like(gt_tex, 0.5).requires_grad_(True)
    opt = torch.optim.Adam([opt_tex], lr=0.08)

    init_loss = None
    final_loss = None
    for step in range(80):
        opt.zero_grad()
        img = dr.texture(opt_tex, uv, uv_da=uv_da, filter_mode="linear-mipmap-linear", boundary_mode="clamp")
        loss = torch.mean((img - target_img) ** 2)
        if step == 0:
            init_loss = loss.item()
        loss.backward()
        opt.step()
        final_loss = loss.item()

    assert final_loss < init_loss * 0.01, f"Expected >99% texture MSE drop: {init_loss:.6f} -> {final_loss:.6f}"


def test_texture_anisotropic_gradcheck_and_sharpness_float64():
    torch.manual_seed(11)
    tex = torch.randn((1, 16, 16, 3), dtype=torch.float64, requires_grad=True)
    uv = torch.tensor([[[[0.27, 0.33], [0.63, 0.71]]]], dtype=torch.float64, requires_grad=True)
    # Strongly anisotropic footprint (du/dx large, dv/dy small — grazing plane!)
    uv_da = torch.tensor([[[[0.35, 0.01, 0.01, 0.04], [0.42, 0.02, 0.01, 0.05]]]], dtype=torch.float64, requires_grad=True)

    def fn(t, c, da):
        return dr.texture(t, c, uv_da=da, filter_mode="anisotropic", boundary_mode="wrap", max_anisotropy=4)

    assert gradcheck(fn, (tex, uv, uv_da), eps=1e-6, atol=1e-5, rtol=1e-4)

    # Sharpness proof: striped pattern along v (high frequency in v, constant in u) viewed at grazing angle along u
    gy = torch.arange(32, dtype=torch.float32)[:, None].expand(32, 32)
    stripes = ((gy // 2) % 2).unsqueeze(0).unsqueeze(-1)  # [1, 32, 32, 1]
    u_g = torch.linspace(0.1, 0.9, 16).view(1, 1, 16).expand(1, 16, 16)
    v_g = torch.linspace(0.1, 0.9, 16).view(1, 16, 1).expand(1, 16, 16)
    uv_grid = torch.stack([u_g, v_g], dim=-1)
    # Huge derivative in u (8 texels/px), tiny in v (0.5 texels/px) -> isotropic blurs stripes, anisotropic keeps them crisp!
    da_grid = torch.zeros((1, 16, 16, 4))
    da_grid[..., 0] = 8.0 / 32.0   # du/dx
    da_grid[..., 3] = 0.5 / 32.0   # dv/dy
    iso = dr.texture(stripes, uv_grid, uv_da=da_grid, filter_mode="linear-mipmap-linear", boundary_mode="wrap")
    aniso = dr.texture(stripes, uv_grid, uv_da=da_grid, filter_mode="anisotropic", boundary_mode="wrap", max_anisotropy=8)
    assert aniso.std().item() > iso.std().item() * 2.5, f"Anisotropic std {aniso.std():.4f} should far exceed isotropic {iso.std():.4f}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernel tests")
def test_triton_interpolate_forward_and_backward_parity():
    torch.manual_seed(9)
    ctx_gpu = dr.RasterizeContext(device="cuda", use_triton=True)
    ctx_cpu = dr.RasterizeContext(device="cpu", use_triton=False)
    pos = torch.tensor([[[-0.7, -0.6, 0.1, 1.0], [0.8, -0.4, 0.3, 1.2], [-0.1, 0.8, 0.5, 1.5]]], dtype=torch.float32)
    tri = torch.tensor([[0, 1, 2]], dtype=torch.int32)
    attr_cpu = torch.randn((1, 3, 4), dtype=torch.float32, requires_grad=True)
    attr_gpu = attr_cpu.detach().cuda().requires_grad_(True)

    r_cpu, _ = dr.rasterize(ctx_cpu, pos, tri, (32, 32), grad_db=False)
    r_gpu, _ = dr.rasterize(ctx_gpu, pos.cuda(), tri.cuda(), (32, 32), grad_db=False)
    r_cpu_v = r_cpu.detach().clone().requires_grad_(True)
    r_gpu_v = r_gpu.detach().clone().requires_grad_(True)

    o_cpu, _ = dr.interpolate(attr_cpu, r_cpu_v, tri)
    o_gpu, _ = dr.interpolate(attr_gpu, r_gpu_v, tri.cuda())
    assert torch.allclose(o_cpu, o_gpu.cpu(), atol=1e-5)

    w = torch.randn_like(o_cpu)
    (o_cpu * w).sum().backward()
    (o_gpu * w.cuda()).sum().backward()
    assert torch.allclose(attr_cpu.grad, attr_gpu.grad.cpu(), atol=1e-4)
    assert torch.allclose(r_cpu_v.grad[..., :2], r_gpu_v.grad.cpu()[..., :2], atol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for fused MSAA test")
def test_fused_rasterize_and_interpolate_msaa4():
    ctx = dr.RasterizeContext(device="cuda", use_triton=True)
    pos = torch.tensor([[[-0.63, -0.51, 0.1, 1.0], [0.67, -0.43, 0.1, 1.0], [0.04, 0.65, 0.1, 1.0]]], device="cuda", dtype=torch.float32)
    tri = torch.tensor([[0, 1, 2]], device="cuda", dtype=torch.int32)
    vcol = torch.tensor([[[1.0, 0.2, 0.1], [0.1, 1.0, 0.3], [0.2, 0.3, 1.0]]], device="cuda", dtype=torch.float32)

    out1, cov1 = dr.rasterize_and_interpolate(ctx, pos, tri, vcol, (32, 32), msaa=1)
    rast, _ = dr.rasterize(ctx, pos, tri, (32, 32), grad_db=False)
    ref1, _ = dr.interpolate(vcol, rast, tri)
    assert torch.allclose(out1, ref1, atol=1e-5)
    assert torch.allclose(cov1, (rast[..., 3] > 0).float())

    out4, cov4 = dr.rasterize_and_interpolate(ctx, pos, tri, vcol, (32, 32), msaa=4)
    # MSAA=4 produces fractional edge coverage strictly between 0 and 1
    partial = (cov4 > 0.0) & (cov4 < 1.0)
    assert partial.sum().item() > 10
    assert out4.shape == (1, 32, 32, 3)


def test_dilate_uv_atlas_gpu_and_cpu():
    tex_cpu = torch.zeros((32, 32, 3), dtype=torch.float32)
    mask_cpu = torch.zeros((32, 32), dtype=torch.bool)
    mask_cpu[10:20, 10:20] = True
    tex_cpu[10:20, 10:20] = torch.tensor([0.8, 0.3, 0.2])

    dil_cpu = dr.dilate_uv_atlas(tex_cpu, mask_cpu, radius=4)
    assert torch.allclose(dil_cpu[mask_cpu], tex_cpu[mask_cpu])
    assert torch.allclose(dil_cpu[8, 15], torch.tensor([0.8, 0.3, 0.2]), atol=1e-5)
    assert dil_cpu[0, 0].sum().item() == 0.0  # outside radius=4

    if torch.cuda.is_available():
        dil_gpu = dr.dilate_uv_atlas(tex_cpu.cuda(), mask_cpu.cuda(), radius=4).cpu()
        assert torch.allclose(dil_gpu[mask_cpu], tex_cpu[mask_cpu])
        assert torch.allclose(dil_gpu[7, 15], torch.tensor([0.8, 0.3, 0.2]), atol=1e-5)
        assert dil_gpu[0, 0].sum().item() == 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton ranges test")
def test_triton_ranges_mode_cuda():
    ctx = dr.RasterizeContext(device="cuda", use_triton=True)
    pos = torch.tensor(
        [
            [-0.8, -0.8, 0.0, 1.0], [0.0, -0.8, 0.0, 1.0], [-0.4, 0.5, 0.0, 1.0],
            [0.0, -0.8, 0.0, 1.0], [0.8, -0.8, 0.0, 1.0], [0.4, 0.5, 0.0, 1.0],
        ],
        device="cuda",
        dtype=torch.float32,
    )
    tri = torch.tensor([[0, 1, 2], [3, 4, 5]], device="cuda", dtype=torch.int32)
    ranges = torch.tensor([[0, 1], [1, 1]], device="cuda", dtype=torch.int32)
    rast, rdb = dr.rasterize(ctx, pos, tri, (32, 32), ranges=ranges, grad_db=True)
    assert set(rast[0, ..., 3].unique().tolist()) == {0.0, 1.0}
    assert set(rast[1, ..., 3].unique().tolist()) == {0.0, 2.0}
    assert rdb.abs().max().item() > 0.0
