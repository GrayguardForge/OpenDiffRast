"""Numerical and recovery checks for UV baking, independent of model runtimes."""
from unittest.mock import patch

import pytest
import torch

import opendiffrast as dr
from opendiffrast import compat

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
devices = ["cpu", pytest.param("cuda", marks=cuda)]


def seam(device):
    # The shared diagonal in UV space separates two distant surfaces.
    clip = torch.tensor([[[-1., -1, 0, 1], [1, -1, 0, 1],
                          [1, 1, 0, 1], [-1, 1, 0, 1]]], device=device).repeat(1, 2, 1)
    faces = torch.tensor([[0, 1, 2], [6, 7, 4]], device=device, dtype=torch.int32)
    xyz = torch.ones_like(clip[..., :3])
    xyz[:, :4] = -1
    return clip, faces, xyz


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("samples", [1, 4])
def test_shade_before_resolving(device, samples):
    ctx = dr.RasterizeContext(device)
    clip, faces, xyz = seam(device)

    def material(points):
        # Sampling at the mean position would return zero on the diagonal.
        assert (points.abs() > .999).all()
        return torch.cat((points.square(), points), dim=-1)

    atlas, mask = dr.bake_uv(ctx, clip, faces, xyz, 64, material, 6, msaa=samples)
    assert compat.bake_uv is dr.bake_uv
    assert mask.all() and atlas.shape == (64, 64, 6)
    torch.testing.assert_close(atlas[..., :3], torch.ones_like(atlas[..., :3]))
    if samples == 4:
        torch.testing.assert_close(atlas[32, 32, 3:], torch.zeros_like(atlas[32, 32, 3:]))
    if device == "cuda":
        assert ctx.use_triton


@pytest.mark.parametrize("device", devices)
def test_partial_coverage_and_padding(device):
    ctx = dr.RasterizeContext(device)
    clip, faces, xyz = seam(device)
    atlas, mask = dr.bake_uv(ctx, clip, faces[:1], xyz, 33,
                             lambda points: points.unsqueeze(0), 3, msaa=4)
    assert mask.any() and not mask.all()
    torch.testing.assert_close(atlas, -torch.ones_like(atlas))


@pytest.mark.parametrize("device", devices)
def test_flood_and_radius(device):
    mask = torch.zeros((2, 80, 80), dtype=torch.bool, device=device)
    mask[0, 40, 40] = True
    tex = mask.unsqueeze(-1).float()
    for radius in (0, None):
        out = dr.dilate_uv_atlas(tex, mask, radius=radius)
        assert out[0].sum() == 6400 and not out[1].any()
    assert dr.dilate_uv_atlas(tex, mask, radius=2).sum() == 13
    assert tex.sum() == 1
    with pytest.raises(ValueError, match="Mask"):
        dr.dilate_uv_atlas(tex, mask[0])


@cuda
def test_kernel_failure_keeps_sampler_on_device():
    ctx = dr.RasterizeContext("cuda")
    assert ctx.use_triton
    with patch("opendiffrast.bake.rasterize_and_interpolate", side_effect=OSError("compiler")):
        with pytest.warns(RuntimeWarning, match="CPU UV"):
            atlas, mask = dr.bake_uv(ctx, *seam("cuda"), 32, lambda p: p.square(), 3, 4)
    assert atlas.is_cuda and mask.all() and not ctx.use_triton
    torch.testing.assert_close(atlas, torch.ones_like(atlas))


def test_invalid_bake_inputs_and_callback():
    ctx = dr.RasterizeContext("cpu")
    clip, faces, xyz = seam("cpu")
    for tri in (faces + 10, faces - 1, faces.float(), faces[:0]):
        with pytest.raises(ValueError):
            dr.bake_uv(ctx, clip, tri, xyz, 8, lambda p: p, 3)
    with pytest.raises(ValueError, match="per sample"):
        dr.bake_uv(ctx, clip, faces, xyz, 8, lambda p: p.T, 3)
    with pytest.raises(ValueError, match="No texels"):
        dr.bake_uv(ctx, clip, faces * 0, xyz, 8, lambda p: p, 3)
    with pytest.raises(ValueError, match="Non-finite"):
        dr.bake_uv(ctx, clip, faces, xyz * float("nan"), 8, lambda p: p, 3)
