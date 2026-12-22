"""``nvdiffrast.torch`` compatibility shim (Apache-2.0)."""

from .antialias import antialias, antialias_construct_topology_hash
from .bake import bake_uv
from .context import get_log_level, set_log_level, RasterizeContext, RasterizeCudaContext, RasterizeGLContext
from .depth_peel import DepthPeeler as _DepthPeeler
from .dilate import dilate_uv_atlas
from .interpolate import interpolate as _interpolate
from .rasterize import rasterize as _rasterize, rasterize_and_interpolate
from .texture import texture, texture_construct_mip

__all__ = [
    "get_log_level",
    "set_log_level",
    "RasterizeContext",
    "RasterizeCudaContext",
    "RasterizeGLContext",
    "DepthPeeler",
    "rasterize",
    "rasterize_and_interpolate",
    "bake_uv",
    "interpolate",
    "texture",
    "texture_construct_mip",
    "antialias",
    "antialias_construct_topology_hash",
    "dilate_uv_atlas",
]


def _db(ctx, db, grad_db):
    if not getattr(ctx, "output_db", True):
        return db[..., :0]
    return db if grad_db else db.detach()


def rasterize(glctx, pos, tri, resolution, ranges=None, grad_db=True, **kwargs):
    """Keep the forward derivative buffer when disabling derivative gradients."""
    rast, db = _rasterize(glctx, pos, tri, resolution, ranges, True, **kwargs)
    return rast, _db(glctx, db, grad_db)


def interpolate(attr, rast, tri, rast_db=None, diff_attrs=None):
    if diff_attrs is not None and len(diff_attrs) == 0:
        diff_attrs = None
    out, da = _interpolate(attr, rast, tri, rast_db, diff_attrs)
    return out, out[..., :0] if da is None else da


class DepthPeeler(_DepthPeeler):
    def __init__(self, glctx, pos, tri, resolution, ranges=None, grad_db=True, **kwargs):
        super().__init__(glctx, pos, tri, resolution, ranges, True, **kwargs)
        self._db_grad = grad_db

    def rasterize_next_layer(self):
        rast, db = super().rasterize_next_layer()
        return rast, _db(self.ctx, db, self._db_grad)
