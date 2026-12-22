"""Coverage, interpolation, gradients and analytic footprint stress scenes."""
import math
import torch

if __package__:
    from .benchmark import forward, make_synthetic_uv_atlas, od, parser, reference, report, save
else:
    from benchmark import forward, make_synthetic_uv_atlas, od, parser, reference, report, save


def sharpness(device, angle, samples=16):
    """Rotate the screen basis while holding the 8 by 1 texel footprint fixed."""
    size = 256
    x = torch.arange(size, device=device, dtype=torch.float32)
    y, x = torch.meshgrid(x, x, indexing="ij")
    tex = (.5 + .25*torch.sin(x*math.pi/2) + .25*torch.cos(y*math.pi/2))[None, ..., None]
    u = torch.arange(64, device=device, dtype=torch.float32)
    uv = torch.stack(torch.meshgrid(u*3.93, u*4.11, indexing="ij"), -1)[None] / size
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    da = uv.new_tensor([8*c, -8*s, s, c]).expand(*uv.shape[:-1], 4)/size
    # Uniform midpoint integration of the bilinear base, independent of mip/LOD code.
    offsets = (torch.arange(samples, device=device)+.5)/samples - .5
    ref = 0.
    for off in offsets:
        grid = uv[:, None] + torch.stack((8*offsets, off.expand_as(offsets)), -1)[None, :, None, None]/size
        values = od.texture(tex, grid.flatten(0, 1), filter_mode="linear")
        ref = ref + values.mean(0, keepdim=True)/samples

    def psnr(mode):
        value = od.texture(tex, uv, da, filter_mode=mode)
        mse = (value - ref).square().mean().item()
        return -10 * math.log10(max(mse, 1e-30))

    return dict(trilinear_db=psnr("linear-mipmap-linear"), anisotropic_db=psnr("anisotropic"))


def parity(a, b):
    """Include disagreements in the counts, restrict error norms to shared IDs."""
    ra, da, va = a
    rb, db, vb = b
    ia, ib = ra[..., 3], rb[..., 3]
    same = (ia == ib) & (ia != 0)

    def error(x, y):
        if not same.any():
            return None
        return ((x-y).abs() * same[..., None]).amax().item()

    return dict(pixels=ia.numel(), coverage_disagreements=((ia>0) != (ib>0)).sum().item(),
                id_disagreements=(ia != ib).sum().item(), shared_foreground=same.sum().item(),
                max_abs_uvz=error(ra[..., :3], rb[..., :3]), max_abs_db=error(da, db),
                max_abs_attr=error(va, vb))


def overlap_scene(device, seed=713, *, clip_depth=False):
    """Deterministic overlapping triangles with varying w and viewport clipping."""
    gen = torch.Generator().manual_seed(seed)
    centers = torch.rand(512, 1, 2, generator=gen) * 2 - 1
    xy = centers + torch.randn(512, 3, 2, generator=gen) * .14
    z = torch.rand(512, 3, 1, generator=gen)
    z = (2*z - 1)*1.3 if clip_depth else z*1.8 - .9
    w = torch.rand(512, 3, 1, generator=gen)*1.5 + .5
    pos = torch.cat((xy*w, z*w, w), -1).reshape(1, -1, 4)
    tri = torch.arange(512*3, dtype=torch.int32).reshape(-1, 3)
    attr = torch.rand(1, 512*3, 3, generator=gen)
    return pos.to(device), tri.to(device), attr.to(device)


def gradient_scene(lib, ctx, tex):
    pos = tex.new_tensor([[[-.78, -.72, .2, .9], [.91, -.64, -.2, 1.1], [.08, .72, .12, .95]]])
    uv = tex.new_tensor([[[.02, .1], [.9, .03], [.39, .94]]])
    tri = torch.tensor([[0, 1, 2]], device=tex.device, dtype=torch.int32)
    variables = [t.detach().requires_grad_() for t in (pos, uv, tex)]
    rast, db = lib.rasterize(ctx, variables[0], tri, [64, 64])
    coords, da = lib.interpolate(variables[1], rast, tri, rast_db=db, diff_attrs="all")
    image = lib.texture(variables[2], coords, da)
    # Compare gradients away from visibility changes on this static triangle.
    mask = (rast[..., :2].amin(-1) > .03) & (rast[..., :2].sum(-1) < .97)
    return torch.autograd.grad(image[mask].square().mean(), variables)


def compare_gradients(a, b):
    return {key: dict(cosine=torch.cosine_similarity(x.double().flatten(), y.double().flatten(), 0).item(),
                      max_abs=(x-y).abs().max().item())
            for key, x, y in zip(("pos", "uv", "tex"), a, b)}


def main():
    ap = parser()
    ap.description = __doc__
    args = ap.parse_args()
    data = report(args)
    device = args.device
    ctx = od.RasterizeContext(device)
    mesh = make_synthetic_uv_atlas(args.triangles, device)
    if args.compare_nvidia:
        other, nc = reference(device)
    else:
        other, nc = od, od.RasterizeContext("cpu", use_triton=False)
    data["reference"] = "nvdiffrast" if args.compare_nvidia else "OpenDiffRast CPU float64"

    def compare(scene, r):
        if args.compare_nvidia:
            ref = forward(other, nc, scene, r)
        else:
            p, t, a = scene
            cpu_scene = (p.cpu().double(), t.cpu(), a.cpu().double())
            ref = tuple(v.to(device) for v in forward(other, nc, cpu_scene, r))
        return parity(forward(od, ctx, scene, r), ref)

    for r in args.resolutions:
        data["results"][r] = compare(mesh, r)
    p, t, a = overlap_scene(device)
    data["perspective_overlap_512"] = compare((p, t, a), 512)
    inside = (p[0, :, :2].abs() <= p[0, :, 3:]).reshape(-1, 6).all(1)
    data["perspective_inside_512"] = compare((p, t[inside], a), 512)
    data["perspective_crossing_512"] = compare((p, t[~inside], a), 512)
    if args.compare_nvidia:
        # Additional scenes include near/far clipping. Report all differences,
        # including pixels that only one implementation considers covered.
        data["extra_visibility"] = []
        for seed in range(6):
            pos, tri, _ = overlap_scene(device, seed, clip_depth=seed == 5)
            for size in ([512, 512], [256, 384]):
                ids = od.rasterize(ctx, pos, tri, size)[0][..., 3]
                ref = other.rasterize(nc, pos, tri, size)[0][..., 3]
                data["extra_visibility"].append(dict(
                    seed=seed, resolution=size, clip_depth=seed == 5,
                    coverage_disagreements=((ids > 0) != (ref > 0)).sum().item(),
                    id_disagreements=(ids != ref).sum().item()))
    tex = torch.rand(1, 128, 128, 3, device=device)
    ref_tex = tex if args.compare_nvidia else tex.cpu().double()
    ref_grad = [v.to(device) for v in gradient_scene(other, nc, ref_tex)]
    data["gradients"] = compare_gradients(gradient_scene(od, ctx, tex), ref_grad)
    data["screen_rotation_degrees"] = {a: sharpness(device, a) for a in (0, 22.5, 45, 90)}
    if args.compare_nvidia:
        cube = torch.rand(1, 6, 16, 16, 3, device=device)
        directions = torch.randn(1, 64, 64, 3, device=device)
        da = torch.randn(1, 64, 64, 6, device=device)*.2
        data["cube_max_abs"] = {}
        for mode in ("nearest", "linear", "auto", "linear-mipmap-nearest"):
            def render(lib):
                return lib.texture(cube, directions, da, filter_mode=mode, boundary_mode="cube")
            data["cube_max_abs"][mode] = (render(od)-render(other)).abs().max().item()
    save(data, args.output)


if __name__ == "__main__":
    main()
