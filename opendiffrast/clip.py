"""Homogeneous frustum clipping for visibility. All tensors stay on the input device."""
import torch


def needs_clipping(pos):
    w = pos[..., 3]
    return bool(((pos[..., :3].abs().amax(-1) > w) | (w <= 0) | ~pos.isfinite().all(-1)).any())


@torch.no_grad()
def clip_faces(faces):
    """Return NDC triangles and source rows, retaining original winding.

    Only crossing triangles enter the Sutherland-Hodgman pass. Each of six
    planes adds at most one vertex to a convex polygon. Process the closing
    edge first to keep the fan origin stable when vertex zero is outside.
    """
    finite = faces.isfinite().all(-1).all(-1)
    w = faces[..., 3:]
    inside = finite & ((faces[..., :3].abs() <= w).all(-1) & (w[..., 0] > 0)).all(-1)
    reject = (~finite) | ((faces[..., :3] > w).all(1) | (faces[..., :3] < -w).all(1)).any(-1)
    whole = inside.nonzero().flatten()
    crossing = (~inside & ~reject).nonzero().flatten()
    triangles, origins = [faces[whole]], [whole]
    if crossing.numel():
        # Compact each polygon by sorting its (intersection, endpoint) slots
        # into emitted and unused slots without reordering emitted vertices.
        poly = faces[crossing].double()
        counts = crossing.new_full(crossing.shape, 3)
        for axis in range(3):
            for sign in (1, -1):
                n = poly.shape[1]
                col = torch.arange(n, device=faces.device)[None, :]
                live = col < counts[:, None]
                prev = (col - 1) % counts[:, None].clamp_min(1)
                a = poly.gather(1, prev[..., None].expand(-1, -1, 4))
                b = poly
                da = a[..., 3] + sign*a[..., axis]
                db = b[..., 3] + sign*b[..., axis]
                cut = ((da < 0) & (db > 0)) | ((da > 0) & (db < 0))
                t = da / torch.where(cut, da-db, 1.)
                intersection = torch.lerp(a, b, t[..., None])
                intersection[..., axis] = -sign * intersection[..., 3]
                candidates = torch.stack((intersection, b), 2).flatten(1, 2)
                emit = torch.stack((cut & live, (db >= 0) & live), 2).flatten(1, 2)
                counts = emit.sum(1)
                slots = torch.arange(2*n, device=faces.device)
                indices = (slots + (~emit).long()*(2*n)).sort(1).indices[:, :n+1]
                poly = candidates.gather(1, indices[..., None].expand(-1, -1, 4))
        row, k = (torch.arange(1, 8, device=faces.device) < counts[:, None]-1).nonzero(as_tuple=True)
        fan = torch.stack((poly[row, 0], poly[row, k+1], poly[row, k+2]), 1)
        triangles.append(fan.to(faces.dtype))
        origins.append(crossing[row])
    result = torch.cat(triangles)
    source = torch.cat(origins)
    valid = (result[..., 3] > 0).all(1) & result.isfinite().all((1, 2))
    result = result[valid]
    return (result[..., :3] * result[..., 3:].reciprocal()).contiguous(), source[valid]
