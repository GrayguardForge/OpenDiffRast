"""OpenDiffRast v2.0 — Clean-room Apache-2.0 commercial differentiable rasterizer."""

from .antialias import antialias, antialias_construct_topology_hash
from .context import RasterizeContext, RasterizeCudaContext, RasterizeGLContext
from .depth_peel import DepthPeeler
from .dilate import dilate_uv_atlas
from .interpolate import interpolate
from .rasterize import rasterize, rasterize_and_interpolate
from .texture import texture, texture_construct_mip

__version__ = "2.0.0"

__all__ = [
    "__version__",
    "RasterizeContext",
    "RasterizeCudaContext",
    "RasterizeGLContext",
    "DepthPeeler",
    "rasterize",
    "rasterize_and_interpolate",
    "interpolate",
    "texture",
    "texture_construct_mip",
    "antialias",
    "antialias_construct_topology_hash",
    "dilate_uv_atlas",
]
