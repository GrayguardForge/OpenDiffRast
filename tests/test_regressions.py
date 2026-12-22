"""Edge cases from the 2.1 review. No external reference library required."""
import math

import pytest
import torch

import opendiffrast as dr
import opendiffrast.compat as compat


@pytest.fixture(params=["cpu", "cuda"])
def ctx(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("Requires CUDA")
    return dr.RasterizeContext(request.param)


def square(device):
    # Corners at (.5, .5) to (6.5, 6.5) in an 8x8 target.
    p = torch.tensor([[[-.875, -.875, 0, 1], [.625, -.875, 0, 1],
                       [.625, .625, 0, 1], [-.875, .625, 0, 1]]], device=device)
    return p, torch.tensor([[0, 1, 2], [2, 3, 0]], dtype=torch.int32, device=device)


def test_snapping_shared_edge_and_winding(ctx):
    p, t = square(ctx.device)
    expected = torch.zeros(8, 8, device=p.device)
    expected[:6, :6] = 2 - torch.ones(6, 6, device=p.device).triu()
    for delta, shift in ((0., 0), (.03, 0), (.032, 1)):
        shifted = p + p.new_tensor([delta/4, 0, 0, 0])
        for faces in (t, t.flip(1)):
            r, _ = dr.rasterize(ctx, shifted, faces, 8)
            torch.testing.assert_close(r[0, ..., 3], expected.roll(shift, 1))
    with dr.DepthPeeler(ctx, p, t, 8) as peel:
        peel.rasterize_next_layer()
        assert not peel.rasterize_next_layer()[0].any()
    assert not dr.rasterize(ctx, p, t.flip(1), 8, double_sided=False)[0].any()


def test_homogeneous_scale_and_rejected_faces(ctx):
    p, t = square(ctx.device)
    p *= p.new_tensor([.5, 1., 2., .25])[None, :, None]
    r, d = dr.rasterize(ctx, p, t, (32, 64))
    assert (r[..., 3] > 0).sum() == 24*48
    for scale in (1.e-10, .001, .01, 1.e8):
        q, e = dr.rasterize(ctx, p*scale, t, (32, 64))
        torch.testing.assert_close(r, q, atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(d, e, atol=2e-6, rtol=1e-5)
    for invalid in (-p, p*0, p[:, :1].expand_as(p)):
        assert not dr.rasterize(ctx, invalid, t, 8)[0].any()


def test_tiny_face_and_depth_ties(ctx):
    p, t = square(ctx.device)
    faces = t[:1].repeat(5, 1)
    with dr.DepthPeeler(ctx, p, faces, 8) as peel:
        for index in range(1, 6):
            r, _ = peel.rasterize_next_layer()
            assert r[0, 0, 1, 3] == index
        assert not peel.rasterize_next_layer()[0].any()
    # One subpixel triangle around the first sample in a non-square buffer.
    p = p.new_tensor([[[.375, .375, 0, 1], [.75, .375, 0, 1], [.5, .75, 0, 1]]])
    p[..., :2] = p[..., :2] * p.new_tensor([2/512, 2/256]) - 1
    r, _ = dr.rasterize(ctx, p*.001, t[:1], (256, 512))
    assert r[..., 3].sum() == 1


def test_msaa_rotated_grid_and_backward(ctx):
    p, t = square(ctx.device)
    p[..., 0] -= .25 / 4
    attr = p[..., :3].contiguous()
    out, cov = dr.rasterize_and_interpolate(ctx, p, t, attr, 8, msaa=4)
    # Exactly three of the four x offsets are inside the left edge.
    assert cov[0, 2, 0] == .75
    for backend in (ctx, dr.RasterizeContext(ctx.device, use_triton=False)):
        q, a = p.clone().requires_grad_(), attr.clone().requires_grad_()
        result, coverage = dr.rasterize_and_interpolate(backend, q, t, a, 8, msaa=4)
        torch.testing.assert_close(coverage, cov)
        torch.testing.assert_close(result, out)
        result.sum().backward()
        assert q.grad.isfinite().all() and a.grad.isfinite().all()
    _, mask = dr.bake_uv(ctx, p, t, attr, 8, lambda x: x, 3, msaa=4)
    assert torch.equal(mask, cov[0] > 0)


def test_auto_bias_and_mip_levels():
    tex = torch.arange(64.).reshape(1, 8, 8, 1)
    uv = torch.full((1, 1, 1, 2), 1/16)
    da = torch.tensor([[[[.5, 0., 0., .5]]]])
    assert dr.texture(tex, uv).item() == 0
    assert dr.texture(tex, uv, da, filter_mode="linear").item() == 0
    assert dr.texture(tex, uv, da, max_mip_level=1).item() == 18.  # wrap
    for cap, expected in enumerate((0., 4.5, 13.5)):
        levels = dr.texture_construct_mip(tex, cap)
        assert len(levels) == cap+1
        for mip in (None, levels, levels[1:]):
            value = dr.texture(tex, uv, da, mip=mip, max_mip_level=cap, boundary_mode="clamp")
            assert value.item() == expected
    assert dr.texture(tex, uv, boundary_mode="clamp", mip_level_bias=1.5).item() == 9
    assert dr.texture(tex, uv, boundary_mode="clamp", mip_level_bias=1.8, filter_mode="linear-mipmap-nearest").item() == 4.5
    with pytest.raises(ValueError):
        dr.texture_construct_mip(tex, -1)


def test_anisotropy_basis_rotation_and_gradients():
    torch.manual_seed(17)
    tex = torch.rand(1, 16, 32, 1, dtype=torch.double)
    uv = torch.rand(1, 3, 4, 2, dtype=torch.double)
    for mode in ("auto", "anisotropic"):
        outputs = []
        for degrees in (0, 45, 90):
            a = math.radians(degrees)
            c, s = math.cos(a), math.sin(a)
            jac = tex.new_tensor([[6., 0], [0, 1.1]]) @ tex.new_tensor([[c, -s], [s, c]])
            da = (jac / tex.new_tensor([[32], [16]])).flatten().expand(1, 3, 4, 4)
            outputs.append(dr.texture(tex, uv, da, filter_mode=mode))
        for out in outputs[1:]:
            torch.testing.assert_close(out, outputs[0])
    for values in ([0]*4, [.125, 0., 0., .25], [.13, .1, .06, .18]):
        da = tex.new_tensor(values).expand(1, 3, 4, 4).requires_grad_()
        dr.texture(tex, uv, da, filter_mode="anisotropic").sum().backward()
        assert da.grad.isfinite().all()


def test_cube_faces_seams_invalid_and_mip(ctx):
    cube = torch.arange(6., device=ctx.device).view(1, 6, 1, 1, 1).expand(1, 6, 4, 4, 1)
    d = torch.eye(3, device=ctx.device)
    dirs = torch.stack((d, -d), 1).reshape(1, 1, 6, 3)
    levels = dr.texture_construct_mip(cube, 1, cube_mode=True)
    assert levels[-1].shape == (1, 6, 2, 2, 1)
    out = dr.texture(cube, dirs, boundary_mode="cube", mip=levels, mip_level_bias=1.)
    torch.testing.assert_close(out.flatten(), torch.arange(6., device=ctx.device))
    dirs = cube.new_tensor([[[[1, 0, 1], [1, 1, 1], [0, 0, 0]]]])
    dirs.requires_grad_()
    result = dr.texture(cube, dirs, boundary_mode="cube")
    torch.testing.assert_close(result.flatten(), cube.new_tensor([2, 2, 0]))
    result.sum().backward()
    assert dirs.grad.isfinite().all() and not dirs.grad[..., 2:, :].any()
    nan_dir = cube.new_tensor([[[[1, 0, 1], [0, 0, 0], [float("nan"), 0, 0]]]])
    nan_out = dr.texture(cube, nan_dir, boundary_mode="cube").flatten()
    torch.testing.assert_close(nan_out[:2], cube.new_tensor([2, 0]))
    assert nan_out[2].isnan()


def test_cube_gradcheck_with_derivatives():
    tex = torch.rand(1, 6, 4, 4, 1, dtype=torch.double, requires_grad=True)
    d = tex.new_tensor([[[[1., .32, .91]]]], requires_grad=True)
    da = tex.new_tensor([[[[.1, .03, .25, .05, .6, .5]]]], requires_grad=True)
    assert torch.autograd.gradcheck(lambda t, x, a: dr.texture(t, x, a, boundary_mode="cube"),
                                    (tex, d, da), fast_mode=True)


def test_compatibility_api():
    p, t = square("cpu")
    ctx = compat.RasterizeGLContext(mode="manual", device="cpu")
    ctx.set_context()
    r, d = compat.rasterize(glctx=ctx, pos=p.requires_grad_(), tri=t, resolution=8, grad_db=False)
    assert d.shape == r.shape and not d.requires_grad and r.requires_grad
    assert compat.interpolate(p, r, t)[1].shape == (1, 8, 8, 0)
    with compat.DepthPeeler(glctx=ctx, pos=p, tri=t, resolution=8, grad_db=False) as peel:
        torch.testing.assert_close(peel.rasterize_next_layer()[1], d)
    ctx.release_context()
    initial = compat.get_log_level()
    try:
        dr.set_log_level(2)
        assert compat.get_log_level() == 2
    finally:
        compat.set_log_level(initial)


def test_clip_before_snap_and_retain_input_ids(ctx):
    # In pixel space the lower edge runs from (0,0) to (8.1,2.2).
    # Clipping first gives a snapped endpoint of (8, 2.1875), so (5.5,1.5)
    # is outside. Snapping the original edge first incorrectly includes it.
    p = torch.tensor([[-1., -1., 0., 1.], [1.025, -.45, 0., 1.], [-1., 1., 0., 1.]],
                     device=ctx.device)
    t = torch.tensor([[0, 2, 1], [0, 1, 2]], dtype=torch.int32, device=ctx.device)
    ranges = torch.tensor([[0, 1], [1, 1]], dtype=torch.int32)
    r, _ = dr.rasterize(ctx, p, t, 8, ranges=ranges)
    assert (r[:, 1, 5, 3] == 0).all()
    torch.testing.assert_close(r[:, 2, 5, 3], p.new_tensor([1, 2]))
    with dr.DepthPeeler(ctx, p[None], t[1:], 8) as peel:
        first = peel.rasterize_next_layer()[0]
        assert not peel.rasterize_next_layer()[0].any()
    _, mask = dr.bake_uv(ctx, p[None], t[1:], p[None, :, :3], 8, lambda q: q, 3)
    assert torch.equal(mask, first[0, ..., 3] > 0)


def test_snapped_depth_order_and_continuous_output(ctx):
    # The sloped triangle's continuous depth at (1.5, 1.5) is .1475.
    # Its snapped depth is .15, so the flat triangle at .149 wins.
    p = torch.tensor([[-.99375, -1., 0., 1.], [.50625, -1., .6, 1.],
                      [-.99375, .5, 0., 1.]], device=ctx.device)
    p = p.repeat(2, 1)
    p[3:, 2] = .149
    t = torch.arange(6, device=ctx.device, dtype=torch.int32).view(2, 3)
    with dr.DepthPeeler(ctx, p[None], t, 8) as peel:
        first, second, empty = [peel.rasterize_next_layer()[0] for _ in range(3)]
    torch.testing.assert_close(first[0, 1, 1, 2:], p.new_tensor([.149, 2.]))
    torch.testing.assert_close(second[0, 1, 1, 2:], p.new_tensor([.1475, 1.]))
    assert not empty.any()
    out, _ = dr.rasterize_and_interpolate(ctx, p[None], t, p[:, 2:3], 8)
    torch.testing.assert_close(out[0, 1, 1, 0], first[0, 1, 1, 2])


def test_clipped_batch_gradients_and_rotated_samples(ctx):
    p = torch.tensor([[[-1.6, -.4, -.1, 1.], [.7, -1., .2, 1.], [.4, .9, -.1, .8]],
                      [[-.5, -.3, -1.5, 1.], [.6, -.5, .7, .8], [-.2, .7, .1, 1.]]],
                     device=ctx.device)
    t = torch.tensor([[0, 1, 2]], device=ctx.device, dtype=torch.int32)
    attrs = torch.eye(3, device=ctx.device)
    out, cov = dr.rasterize_and_interpolate(ctx, p, t, attrs, (12, 16), msaa=4)
    q = p.clone().requires_grad_()
    values, mask = dr.rasterize_and_interpolate(ctx, q, t, attrs, (12, 16), msaa=4)
    torch.testing.assert_close(mask, cov)
    torch.testing.assert_close(values, out, rtol=1e-5, atol=2e-6)
    values[..., 0].sum().backward()
    assert q.grad.isfinite().all() and (q.grad.abs().sum((1, 2)) > 0).all()
    for i in range(len(p)):
        single = dr.rasterize_and_interpolate(ctx, p[i:i+1], t, attrs, (12, 16), msaa=4)
        torch.testing.assert_close(out[i], single[0][0])
        torch.testing.assert_close(cov[i], single[1][0])


def test_nan_inf_and_extreme_derivative_texture():
    torch.manual_seed(0)
    tex = torch.rand(1, 16, 16, 3)
    uv = torch.rand(1, 2, 2, 2)
    nan = float("nan")
    inf = float("inf")

    # All-NaN uv_da must return a NaN tensor (never int 0) across mip/anisotropic modes.
    all_nan_da = torch.full((1, 2, 2, 4), nan)
    for mode in ("auto", "linear-mipmap-nearest", "linear-mipmap-linear", "anisotropic"):
        out = dr.texture(tex, uv, all_nan_da, filter_mode=mode)
        assert isinstance(out, torch.Tensor) and out.shape == (1, 2, 2, 3)
        assert out.isnan().all()

    # Single NaN uv propagates NaN in BOTH nearest and linear without affecting neighbors.
    bad_uv = uv.clone()
    bad_uv[0, 0, 0, 0] = nan
    for bmode in ("wrap", "clamp", "zero"):
        for fmode in ("nearest", "linear"):
            out = dr.texture(tex, bad_uv, filter_mode=fmode, boundary_mode=bmode)
            assert out[0, 0, 0].isnan().all()
            assert out[0, 0, 1].isfinite().all() and out[0, 1].isfinite().all()

    # Single NaN uv_da only affects that pixel; Inf uv_da clamps cleanly to coarsest mip.
    da_one = torch.full((1, 2, 2, 4), 0.05)
    da_one[0, 0, 0, 0] = nan
    da_one[0, 0, 1, 0] = inf
    for mode in ("linear-mipmap-linear", "anisotropic"):
        out = dr.texture(tex, uv, da_one, filter_mode=mode)
        assert out[0, 0, 0].isnan().all()
        assert out[0, 0, 1].isfinite().all() and out[0, 1].isfinite().all()

    # Extreme finite grazing derivatives (1e25) must not overflow float32 to NaN.
    huge_da = torch.tensor([[[[1e25, 0.0, 0.0, 1e-2]]]], dtype=torch.float32)
    for mode in ("linear-mipmap-linear", "anisotropic"):
        out = dr.texture(tex, uv[:, :1, :1], huge_da, filter_mode=mode)
        assert out.isfinite().all()

    # Opt-in check_finite raises ValueError immediately.
    with pytest.raises(ValueError, match="uv"):
        dr.texture(tex, bad_uv, check_finite=True)
    with pytest.raises(ValueError, match="uv_da"):
        dr.texture(tex, uv, da_one, check_finite=True)


def test_per_triangle_scale_and_nonfinite_safety(ctx):
    full = torch.tensor([[[-1., -1., 0., 1.], [3., -1., 0., 1.], [-1., 3., 0., 1.]]], device=ctx.device)
    tri1 = torch.tensor([[0, 1, 2]], dtype=torch.int32, device=ctx.device)
    tri2 = torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=torch.int32, device=ctx.device)

    # Huge finite coords (1e30, w=1) still cover all 32x32 pixels.
    huge = torch.tensor([[[-1e30, -1e30, 0., 1.], [1e30, -1e30, 0., 1.], [0., 1e30, 0., 1.]]], device=ctx.device)
    r_huge, _ = dr.rasterize(ctx, huge, tri1, (32, 32))
    assert int((r_huge[..., 3] > 0).sum()) == 1024

    # One far vertex (w=1e20) or NaN/Inf vertex in a 2nd triangle must not break triangle 1.
    for extra in (
        torch.tensor([[[0., 0., 0., 1e20]] * 3], device=ctx.device),
        torch.tensor([[[float("nan"), 0., 0., 1.], [0., 0., 0., 1.], [0., 1., 0., 1.]]], device=ctx.device),
        torch.tensor([[[0., 0., 0., float("inf")], [1., 0., 0., 1.], [0., 1., 0., 1.]]], device=ctx.device),
    ):
        r, db = dr.rasterize(ctx, torch.cat([full, extra], 1), tri2, (32, 32))
        assert int((r[..., 3] == 1).sum()) == 1024
        assert r.isfinite().all() and db.isfinite().all()

    strict_ctx = dr.RasterizeContext(ctx.device, check_finite=True)
    bad_pos = full.clone()
    bad_pos[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="pos"):
        dr.rasterize(strict_ctx, bad_pos, tri1, (8, 8))


def test_large_triangle_cpu_speed_and_hybrid_parity(ctx):
    import time

    # Mix large full-screen triangles with small triangles and verify CPU vs CUDA parity.
    full = torch.tensor([[[-1., -1., 0.5, 1.], [3., -1., 0.5, 1.], [-1., 3., 0.5, 1.]]], device=ctx.device)
    small = torch.tensor([[[-.1, -.1, 0.2, 1.], [.1, -.1, 0.2, 1.], [0., .1, 0.2, 1.]]], device=ctx.device)
    pos = torch.cat([full, small], 1)
    tri = torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=torch.int32, device=ctx.device)
    r, db = dr.rasterize(ctx, pos, tri, (64, 64))
    assert (r[..., 3] == 1).any() and (r[..., 3] == 2).any()
    if ctx.device.type == "cuda":
        r_cpu, db_cpu = dr.rasterize(dr.RasterizeContext("cpu"), pos.cpu(), tri.cpu(), (64, 64))
        torch.testing.assert_close(r.cpu(), r_cpu, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(db.cpu(), db_cpu, atol=1e-5, rtol=1e-5)
    else:
        # 100 overlapping full-screen triangles at 512x512 should complete well under 4s on CPU.
        verts = full.repeat(1, 100, 1).clone()
        verts[0, :, 2] = torch.linspace(0.9, 0.1, 300)
        faces = torch.arange(300, dtype=torch.int32).view(100, 3)
        t0 = time.perf_counter()
        out, _ = dr.rasterize(ctx, verts, faces, (512, 512), grad_db=False)
        elapsed = time.perf_counter() - t0
        assert (out[..., 3] == 100).all()
        assert elapsed < 4.0, f"Large-triangle CPU rasterization too slow: {elapsed:.2f}s"
