"""Drop-in ``nvdiffrast.torch`` compatibility shim + OpenDiffRast v2.0 extensions (Apache-2.0)."""

from .antialias import antialias, antialias_construct_topology_hash
from .bake import bake_uv
from .context import RasterizeContext, RasterizeCudaContext, RasterizeGLContext
from .depth_peel import DepthPeeler
from .dilate import dilate_uv_atlas
from .interpolate import interpolate
from .rasterize import rasterize, rasterize_and_interpolate
from .texture import texture, texture_construct_mip

__all__ = [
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
