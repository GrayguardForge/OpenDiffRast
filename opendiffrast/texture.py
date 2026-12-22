"""Differentiable texture and cubemap sampling with principal-axis filtering."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from .context import default_check_finite
from .cube import project, sample_cube

_VALID_FILTERS = ("auto", "nearest", "linear", "linear-mipmap-nearest", "linear-mipmap-linear", "anisotropic")
_VALID_BOUNDARIES = ("wrap", "clamp", "zero", "cube")


def texture_construct_mip(tex: Tensor, max_mip_level: int | None = None, cube_mode: bool = False) -> list[Tensor]:
    """Construct a differentiable 2x2 box-filtered mipmap pyramid.

    Args:
        tex: Base texture ``[B, Ht, Wt, C]``.
        max_mip_level: Optional highest level index (0 means base only).
            If ``None``, downsamples until ``1x1``.

    Returns:
        List of tensors ``[level_0, level_1, ...]`` each ``[B, H_l, W_l, C]``.
    """
    if cube_mode:
        if tex.ndim != 5 or tex.shape[1] != 6 or tex.shape[2] != tex.shape[3]:
            raise ValueError("Cube textures must have shape [B,6,N,N,C]")
        flat = texture_construct_mip(tex.flatten(0, 1), max_mip_level)
        return [level.unflatten(0, (tex.shape[0], 6)) for level in flat]
    if tex.dim() != 4 or tex.shape[-1] < 1:
        raise ValueError(f"tex must have shape [B, Ht, Wt, C], got {tuple(tex.shape)}")
    if max_mip_level is not None and max_mip_level < 0:
        raise ValueError(f"max_mip_level must be >= 0, got {max_mip_level}")

    levels = [tex]
    cur = tex
    while True:
        if max_mip_level is not None and len(levels) > max_mip_level:
            break
        _, h, w, _ = cur.shape
        if h <= 1 and w <= 1:
            break
        nh = max(1, h // 2)
        nw = max(1, w // 2)
        # Differentiable area/box downsample in NCHW layout (handles both even and odd dims cleanly)
        nchw = cur.permute(0, 3, 1, 2)
        if h % 2 == 0 and w % 2 == 0:
            down = F.avg_pool2d(nchw, kernel_size=2, stride=2)
        else:
            down = F.adaptive_avg_pool2d(nchw, output_size=(nh, nw))
        cur = down.permute(0, 2, 3, 1).contiguous()
        levels.append(cur)
    return levels


def _sample_level(
    tex: Tensor,
    u: Tensor,
    v: Tensor,
    nearest: bool,
    boundary_mode: str,
) -> Tensor:
    """Sample a single texture level `[B, Ht, Wt, C]` at UV `[B, H, W]` in `[0, 1]`."""
    B_t, Ht, Wt, C = tex.shape
    B, H, W = u.shape
    if B_t == 1 and B > 1:
        tex = tex.expand(B, Ht, Wt, C)
    elif B_t != B:
        raise ValueError(f"Texture batch {B_t} does not match UV batch {B}")

    nan_uv = ~(u.isfinite() & v.isfinite()) if boundary_mode == "wrap" else (u.isnan() | v.isnan())
    u_s = torch.where(nan_uv, 0.0, u)
    v_s = torch.where(nan_uv, 0.0, v)

    # Convert normalized UV in [0, 1] -> continuous texel-center coordinates
    if boundary_mode == "wrap":
        u_norm = u_s - torch.floor(u_s)
        v_norm = v_s - torch.floor(v_s)
        pu = u_norm * Wt - 0.5
        pv = v_norm * Ht - 0.5
    elif boundary_mode == "clamp":
        pu = (u_s.clamp(0.0, 1.0) * Wt - 0.5).clamp(0.0, float(Wt - 1))
        pv = (v_s.clamp(0.0, 1.0) * Ht - 0.5).clamp(0.0, float(Ht - 1))
    else:  # zero
        pu = u_s * Wt - 0.5
        pv = v_s * Ht - 0.5

    b_idx = torch.arange(B, device=tex.device, dtype=torch.int64).view(B, 1, 1)

    if nearest:
        ui = torch.floor(pu + 0.5).to(torch.int64)
        vi = torch.floor(pv + 0.5).to(torch.int64)
        if boundary_mode == "wrap":
            ui = torch.remainder(ui, Wt)
            vi = torch.remainder(vi, Ht)
            res = tex[b_idx, vi, ui]
        elif boundary_mode == "clamp":
            ui = ui.clamp(0, Wt - 1)
            vi = vi.clamp(0, Ht - 1)
            res = tex[b_idx, vi, ui]
        else:
            in_u = (ui >= 0) & (ui < Wt)
            in_v = (vi >= 0) & (vi < Ht)
            valid = (in_u & in_v).unsqueeze(-1).to(tex.dtype)
            res = tex[b_idx, vi.clamp(0, Ht - 1), ui.clamp(0, Wt - 1)] * valid
        return torch.where(nan_uv[..., None], float("nan"), res)

    u0_f = torch.floor(pu)
    v0_f = torch.floor(pv)
    fu = (pu - u0_f).unsqueeze(-1)
    fv = (pv - v0_f).unsqueeze(-1)

    u0 = u0_f.to(torch.int64)
    v0 = v0_f.to(torch.int64)
    u1 = u0 + 1
    v1 = v0 + 1

    if boundary_mode == "wrap":
        u0i = torch.remainder(u0, Wt)
        u1i = torch.remainder(u1, Wt)
        v0i = torch.remainder(v0, Ht)
        v1i = torch.remainder(v1, Ht)
        t00 = tex[b_idx, v0i, u0i]
        t10 = tex[b_idx, v0i, u1i]
        t01 = tex[b_idx, v1i, u0i]
        t11 = tex[b_idx, v1i, u1i]
    elif boundary_mode == "clamp":
        u0i = u0.clamp(0, Wt - 1)
        u1i = u1.clamp(0, Wt - 1)
        v0i = v0.clamp(0, Ht - 1)
        v1i = v1.clamp(0, Ht - 1)
        t00 = tex[b_idx, v0i, u0i]
        t10 = tex[b_idx, v0i, u1i]
        t01 = tex[b_idx, v1i, u0i]
        t11 = tex[b_idx, v1i, u1i]
    else:  # zero border: out-of-bounds texels contribute exact 0.0
        def _fetch_zero(ui: Tensor, vi: Tensor) -> Tensor:
            m = ((ui >= 0) & (ui < Wt) & (vi >= 0) & (vi < Ht)).unsqueeze(-1).to(tex.dtype)
            return tex[b_idx, vi.clamp(0, Ht - 1), ui.clamp(0, Wt - 1)] * m

        t00 = _fetch_zero(u0, v0)
        t10 = _fetch_zero(u1, v0)
        t01 = _fetch_zero(u0, v1)
        t11 = _fetch_zero(u1, v1)

    top = t00 * (1.0 - fu) + t10 * fu
    bot = t01 * (1.0 - fu) + t11 * fu
    res = top * (1.0 - fv) + bot * fv
    return torch.where(nan_uv[..., None], float("nan"), res)


def _footprint(da, h, w):
    """Singular values of the texel Jacobian and its major texture-space axis."""
    ux, uy, vx, vy = da.unbind(-1)
    ux, uy, vx, vy = ux*w, uy*w, vx*h, vy*h
    # Scale per-pixel by a power of two before squaring to prevent float32 overflow
    # (ux^2 -> inf -> inf - inf = nan) on extreme finite grazing derivatives.
    peak = torch.stack((ux.abs(), uy.abs(), vx.abs(), vy.abs()), -1).amax(-1)
    finite_peak = torch.where(peak.isfinite() & (peak > 0), peak, torch.ones_like(peak))
    _, exp = torch.frexp(finite_peak.detach())
    exp = exp.clamp(-120, 120)
    inv_scale = torch.ldexp(torch.ones_like(peak), -exp)
    sux, suy, svx, svy = ux*inv_scale, uy*inv_scale, vx*inv_scale, vy*inv_scale
    a, b, c = sux*sux + suy*suy, sux*svx + suy*svy, svx*svx + svy*svy
    gap = torch.linalg.vector_norm(torch.stack((a-c, 2*b), -1), dim=-1)
    major_s = ((a+c+gap)*.5).clamp_min(torch.finfo(da.dtype).tiny).sqrt()
    minor_s = (sux*svy - suy*svx).abs() / major_s
    scale = torch.ldexp(torch.ones_like(peak), exp)
    major = major_s * scale
    minor = minor_s * scale
    # Inf derivatives (e.g. grazing slivers) clamp to the coarsest mip; NaNs propagate.
    is_inf = da.isinf().any(-1) & ~da.isnan().any(-1)
    major = torch.where(is_inf, float("inf"), major)
    minor = torch.where(is_inf, float("inf"), minor)
    # An isotropic footprint has no preferred direction. Avoid atan2(0, 0).
    angle = .5 * torch.atan2(torch.where(gap > 0, 2*b, 0.), torch.where(gap > 0, a-c, 1.))
    return major, minor, angle


def _mipmap(levels, sample, u, v, lod, nearest=False):
    lod_nan = lod.isnan()
    safe_lod = torch.where(lod_nan, 0.0, lod).clamp(0, len(levels)-1)
    if nearest:
        # Observed nvdiffrast 0.4.0 behavior for fractional LOD.
        safe_lod = safe_lod.floor()
    base = safe_lod.floor()
    out = torch.zeros((*u.shape, levels[0].shape[-1]), device=u.device, dtype=levels[0].dtype)
    for index, level in enumerate(levels):
        active = (~lod_nan) & ((base == index) | (base+1 == index))
        if bool(active.any()):
            weight = torch.where(base == index, 1-(safe_lod-base), safe_lod-base)
            contrib = sample(level, u, v, False) * weight[..., None]
            out = torch.where(active[..., None], out + contrib, out)
    return torch.where(lod_nan[..., None], float("nan"), out)


def texture(
    tex: Tensor,
    uv: Tensor,
    uv_da: Tensor | None = None,
    mip_level_bias: float | Tensor | None = None,
    mip: list[Tensor] | None = None,
    filter_mode: str = "auto",
    boundary_mode: str = "wrap",
    max_mip_level: int | None = None,
    max_anisotropy: int = 8,
    *,
    check_finite: bool | None = None,
) -> Tensor:
    """Sample 2D [B,H,W,C] or cube [B,6,N,N,C] textures.

    Auto uses trilinear mipmapping with derivatives or bias, bilinear otherwise.
    Supply UV pairs or cube directions and two screen derivatives per component.
    max_mip_level is inclusive. Custom mip lists may omit the base texture.
    Anisotropic mode uses up to eight trilinear taps along the major axis.
    """
    if filter_mode not in _VALID_FILTERS or boundary_mode not in _VALID_BOUNDARIES:
        raise ValueError(f"Unknown filter or boundary: {filter_mode}, {boundary_mode}")
    cube = boundary_mode == "cube"
    dims = 3 if cube else 2
    if tex.ndim != 4 + cube or min(tex.shape) < 1 or tex.shape[0] not in (1, uv.shape[0]):
        raise ValueError("Invalid texture shape or batch")
    if cube and (tex.shape[1] != 6 or tex.shape[2] != tex.shape[3]):
        raise ValueError("Expected six square cubemap faces")
    if uv.ndim != 4 or uv.shape[-1] != dims:
        raise ValueError(f"Expected coordinates [B,H,W,{dims}]")
    if max_mip_level is not None and max_mip_level < 0:
        raise ValueError("max_mip_level must be nonnegative")
    strict = default_check_finite() if check_finite is None else bool(check_finite)
    if strict:
        if not tex.isfinite().all():
            raise ValueError("Non-finite values in tex")
        if not uv.isfinite().all():
            raise ValueError("Non-finite values in uv")
        if uv_da is not None and not uv_da.isfinite().all():
            raise ValueError("Non-finite values in uv_da")
        if isinstance(mip_level_bias, Tensor) and not mip_level_bias.isfinite().all():
            raise ValueError("Non-finite values in mip_level_bias")
        elif isinstance(mip_level_bias, (int, float)) and not torch.isfinite(torch.tensor(mip_level_bias)):
            raise ValueError("Non-finite values in mip_level_bias")
        if mip is not None and any(not level.isfinite().all() for level in mip):
            raise ValueError("Non-finite values in mip")
    if filter_mode == "auto":
        has_lod = uv_da is not None or mip_level_bias is not None
        filter_mode = "linear-mipmap-linear" if has_lod else "linear"
    uv = uv.to(tex)
    if uv_da is not None:
        if uv_da.shape != (*uv.shape[:-1], 2*dims):
            raise ValueError(f"Expected derivatives [B,H,W,{2*dims}]")
        uv_da = uv_da.to(tex)
    if cube:
        face, uv, uv_da, valid, bad_dir = project(uv, uv_da)

    def sample(level, u, v, nearest):
        if cube:
            value = sample_cube(level, face, u, v, nearest)
            value = torch.where(valid[..., None], value, 0.)
            return torch.where(bad_dir[..., None], float("nan"), value)
        return _sample_level(level, u, v, nearest, boundary_mode)

    u, v = uv.unbind(-1)
    if filter_mode in ("linear", "nearest") or max_mip_level == 0:
        return sample(tex, u, v, filter_mode == "nearest")
    if mip is None:
        levels = texture_construct_mip(tex, max_mip_level, cube)
    else:
        levels = list(mip)
        if levels and levels[0].shape == tex.shape:
            levels.pop(0)
        levels = [tex] + levels
        if max_mip_level is not None:
            levels = levels[:max_mip_level+1]
        for prev, level in zip(levels, levels[1:]):
            shape = (*prev.shape[:-3], *(max(1, n//2) for n in prev.shape[-3:-1]), tex.shape[-1])
            if level.shape != shape:
                raise ValueError(f"Expected mip shape {shape}")
    if len(levels) == 1:
        return sample(tex, u, v, False)
    bias = 0. if mip_level_bias is None else mip_level_bias
    if isinstance(bias, Tensor):
        bias = bias.to(tex)
    if uv_da is None:
        lod = torch.zeros_like(u) + bias
    else:
        h, w = tex.shape[-3:-1]
        major, minor, angle = _footprint(uv_da, h, w)
        if filter_mode == "anisotropic":
            taps = min(8, max(1, int(max_anisotropy)))
            width = torch.maximum(minor, major / taps)
            lod = width.log2() + bias
            span = torch.where(major.isfinite(), (major-width).clamp_min(0), 0.0)
            du, dv = span*angle.cos()/w, span*angle.sin()/h
            out = torch.zeros((*u.shape, tex.shape[-1]), device=tex.device, dtype=tex.dtype)
            for k in range(taps):
                t = k / max(1, taps-1) - .5
                out = out + _mipmap(levels, sample, u+t*du, v+t*dv, lod)
            return out / taps
        lod = major.log2() + bias
    return _mipmap(levels, sample, u, v, lod, filter_mode == "linear-mipmap-nearest")
