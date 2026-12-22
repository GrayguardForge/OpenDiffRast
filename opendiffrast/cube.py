"""OpenGL face order. Each frame maps a world direction to (s, t, major)."""
import torch


_FRAMES = (
    ((0, 0, -1), (0, -1, 0), (1, 0, 0)),
    ((0, 0, 1), (0, -1, 0), (-1, 0, 0)),
    ((1, 0, 0), (0, 0, 1), (0, 1, 0)),
    ((1, 0, 0), (0, 0, -1), (0, -1, 0)),
    ((1, 0, 0), (0, -1, 0), (0, 0, 1)),
    ((-1, 0, 0), (0, -1, 0), (0, 0, -1)),
)


def _face(d):
    axis = d.abs().argmax(-1)
    return 2 * axis + (d.gather(-1, axis[..., None]).squeeze(-1) < 0).long()


def project(direction, da):
    bad = ~direction.isfinite().all(-1)
    valid = (~bad) & (direction.abs().amax(-1) > 0)
    d = torch.where(valid[..., None], direction, direction.new_tensor([1, 0, 0]))
    face = _face(d)
    frame = d.new_tensor(_FRAMES)[face]
    local = (frame * d[..., None, :]).sum(-1)
    depth = local[..., 2:]
    ratio = local[..., :2] / depth
    if da is not None:
        jac = da.unflatten(-1, (3, 2))
        local_da = (frame[..., None] * jac[..., None, :, :]).sum(-2)
        deriv = local_da[..., :2, :] - ratio[..., None] * local_da[..., 2:, :]
        da = (deriv * (.5 / depth[..., None])).flatten(-2)
    return face, (ratio + 1) * .5, da, valid, bad


def sample_cube(tex, face, u, v, nearest):
    """Use oriented adjacent texels across seams and a three-face corner mean."""
    n = tex.shape[2]
    batch = torch.arange(u.shape[0], device=u.device)[:, None, None]
    if tex.shape[0] == 1:
        batch = 0
    if nearest:
        return tex[batch, face, (v*n).long().clamp(0, n-1), (u*n).long().clamp(0, n-1)]

    frames = tex.new_tensor(_FRAMES)
    source = frames[face]

    def neighbor(x, y):
        p = torch.stack(((2*x+1)/n-1, (2*y+1)/n-1, torch.ones_like(u)), -1)
        direction = (source * p[..., None]).sum(-2)
        target = _face(direction)
        coords = (frames[target] * direction[..., None, :]).sum(-1)
        ij = ((coords[..., :2]/coords[..., 2:]+1)*(n/2)).long().clamp(0, n-1)
        return tex[batch, target, ij[..., 1], ij[..., 0]]

    def fetch(x, y):
        cx, cy = x.clamp(0, n-1), y.clamp(0, n-1)
        center = tex[batch, face, cy, cx]
        across_x, across_y = neighbor(x, cy), neighbor(cx, y)
        corner = (center + across_x + across_y) / 3
        return torch.where((x != cx)[..., None],
                           torch.where((y != cy)[..., None], corner, across_x),
                           torch.where((y != cy)[..., None], across_y, center))

    x, y = u*n-.5, v*n-.5
    i, j = x.floor().long(), y.floor().long()
    fx, fy = (x-i)[..., None], (y-j)[..., None]
    return torch.lerp(torch.lerp(fetch(i, j), fetch(i+1, j), fx),
                      torch.lerp(fetch(i, j+1), fetch(i+1, j+1), fx), fy)
