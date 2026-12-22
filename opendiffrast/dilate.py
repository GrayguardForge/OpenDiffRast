"""UV gutter padding by GPU jump flooding or nearest CPU seed."""

from __future__ import annotations

import torch
from torch import Tensor


def _has_triton() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        import triton  # noqa: F401
        return True
    except Exception:
        return False


if _has_triton():
    import triton
    import triton.language as tl

    @triton.jit
    def _jfa_init_kernel(mask_ptr, seed_ptr, H: tl.constexpr, W: tl.constexpr, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        idx = pid * BLOCK + tl.arange(0, BLOCK)
        m = idx < (H * W)
        valid = tl.load(mask_ptr + idx, mask=m, other=0) != 0
        seed = tl.where(valid, idx.to(tl.int32), -1)
        tl.store(seed_ptr + idx, seed, mask=m)

    @triton.jit
    def _jfa_step_kernel(
        seed_in_ptr,
        seed_out_ptr,
        H: tl.constexpr,
        W: tl.constexpr,
        STEP: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        idx = pid * BLOCK + tl.arange(0, BLOCK)
        m = idx < (H * W)
        y = idx // W
        x = idx - y * W

        best_seed = tl.load(seed_in_ptr + idx, mask=m, other=-1)
        has_best = best_seed >= 0
        by = tl.where(has_best, best_seed // W, 0)
        bx = tl.where(has_best, best_seed - by * W, 0)
        best_d2 = tl.where(has_best, (x - bx) * (x - bx) + (y - by) * (y - by), 2147483647)

        for dy_i in tl.static_range(-1, 2):
            for dx_i in tl.static_range(-1, 2):
                if dy_i != 0 or dx_i != 0:
                    ny = y + dy_i * STEP
                    nx = x + dx_i * STEP
                    in_b = m & (ny >= 0) & (ny < H) & (nx >= 0) & (nx < W)
                    n_idx = ny * W + nx
                    cand = tl.load(seed_in_ptr + n_idx, mask=in_b, other=-1)
                    ok = in_b & (cand >= 0)
                    cy = tl.where(ok, cand // W, 0)
                    cx = tl.where(ok, cand - cy * W, 0)
                    d2 = (x - cx) * (x - cx) + (y - cy) * (y - cy)
                    better = ok & (d2 < best_d2)
                    best_d2 = tl.where(better, d2, best_d2)
                    best_seed = tl.where(better, cand, best_seed)

        tl.store(seed_out_ptr + idx, best_seed, mask=m)


@torch.no_grad()
def dilate_uv_atlas(tex: Tensor, mask: Tensor, radius: int = 8, *, use_triton=True) -> Tensor:
    """Dilate valid UV island texels into empty gutters without blending different seed colours.

    Args:
        tex: Texture atlas ``[H, W, C]`` or ``[B, H, W, C]`` (any numeric dtype).
        mask: Boolean (or numeric > 0) valid-texel mask ``[H, W]`` or ``[B, H, W]``.
        radius: Maximum gutter dilation radius in pixels (e.g. ``8`` or ``16``,
            or ``None`` / ``<= 0`` to flood the entire image).

    Returns:
        Dilated texture tensor with exact same shape and dtype as ``tex``.
    """
    squeeze = tex.dim() == 3
    if squeeze:
        tex_b = tex.unsqueeze(0)
        mask_b = mask.unsqueeze(0)
    elif tex.dim() == 4:
        tex_b = tex
        mask_b = mask
    else:
        raise ValueError(f"tex must be [H, W, C] or [B, H, W, C], got {tuple(tex.shape)}")

    B, H, W, C = tex_b.shape
    if mask_b.shape != (B, H, W) or mask_b.device != tex.device:
        raise ValueError("Mask must match texture dimensions and device")
    tex_b = tex_b.contiguous()
    mask_bool = (mask_b > 0) if mask_b.dtype != torch.bool else mask_b
    if bool(mask_bool.all()) or not bool(mask_bool.any()):
        return tex.clone()

    device = tex_b.device
    max_r = max(H, W) if (radius is None or radius <= 0) else int(radius)
    # Highest power of 2 <= max_r (minimum 1)
    p = 1
    while p * 2 <= max_r:
        p *= 2

    if use_triton and device.type == "cuda" and _has_triton():
        out = tex_b.clone()
        BLOCK = 256
        grid = (triton.cdiv(H * W, BLOCK),)
        seed_a = torch.empty((H * W,), device=device, dtype=torch.int32)
        seed_b = torch.empty((H * W,), device=device, dtype=torch.int32)

        for b in range(B):
            m_flat = mask_bool[b].contiguous().view(-1)
            _jfa_init_kernel[grid](m_flat, seed_a, H=H, W=W, BLOCK=BLOCK)
            step = p
            src, dst = seed_a, seed_b
            while step >= 1:
                _jfa_step_kernel[grid](src, dst, H=H, W=W, STEP=step, BLOCK=BLOCK)
                src, dst = dst, src
                step //= 2
            # One extra local pass reduces jump-flood approximation errors.
            _jfa_step_kernel[grid](src, dst, H=H, W=W, STEP=1, BLOCK=BLOCK)
            final_seed = dst

            valid_seed = final_seed >= 0
            fill = (~m_flat) & valid_seed
            if bool(fill.any()):
                if radius is not None and radius > 0:
                    fill_idx = torch.nonzero(fill, as_tuple=False).squeeze(-1)
                    s_idx = final_seed[fill_idx].long()
                    fy, fx = fill_idx // W, fill_idx % W
                    sy, sx = s_idx // W, s_idx % W
                    within = ((fx - sx) ** 2 + (fy - sy) ** 2) <= (radius * radius)
                    fill_idx = fill_idx[within]
                    s_idx = s_idx[within]
                else:
                    fill_idx = torch.nonzero(fill, as_tuple=False).squeeze(-1)
                    s_idx = final_seed[fill_idx].long()
                flat_out = out[b].view(H * W, C)
                flat_out[fill_idx] = flat_out[s_idx]
        return out[0] if squeeze else out

    # Exact nearest seed. Bound peak memory to one image, even for batches.
    from scipy.ndimage import distance_transform_edt
    import numpy as np
    out = tex_b.clone()
    for b in range(B):
        valid = mask_bool[b].cpu().numpy()
        if not valid.any() or valid.all():
            continue
        y, x = distance_transform_edt(~valid, return_distances=False, return_indices=True)
        if radius is not None and radius > 0:
            outside = (y - np.arange(H, dtype=np.int32)[:, None])**2 + (
                x - np.arange(W, dtype=np.int32)[None, :])**2 > radius**2
            y[outside], x[outside] = np.nonzero(outside)
        indices = torch.as_tensor(y * W + x, device=device, dtype=torch.long)
        out[b].view(-1, C).copy_(tex_b[b].view(-1, C).index_select(0, indices.flatten()))
    return out[0] if squeeze else out
