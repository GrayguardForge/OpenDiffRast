"""Multi-layer differentiable depth peeling for order-independent transparency (Apache-2.0)."""

from __future__ import annotations

import torch
from torch import Tensor

from .context import RasterizeContext
from .rasterize import _parse_resolution, rasterize


class DepthPeeler:
    """Front-to-back differentiable depth peeler matching ``nvdiffrast.torch.DepthPeeler``.

    Supports both ``with DepthPeeler(...) as peeler: rast, rast_db = peeler.rasterize_next_layer()``
    (exact ``nvdiffrast`` API) AND Python iteration ``for rast, rast_db in peeler:``.
    """

    def __init__(
        self,
        ctx: RasterizeContext,
        pos: Tensor,
        tri: Tensor,
        resolution,
        ranges: Tensor | None = None,
        grad_db: bool = True,
        max_layers: int = 32,
        double_sided: bool = True,
    ):
        self.ctx = ctx
        self.pos = pos
        self.tri = tri
        self.resolution = _parse_resolution(resolution)
        self.ranges = ranges
        self.grad_db = grad_db
        self.max_layers = int(max_layers)
        self.double_sided = double_sided

        self._min_depth: Tensor | None = None
        self._prev_tri: Tensor | None = None
        self._layer_idx = 0

    def __enter__(self) -> "DepthPeeler":
        self._min_depth = None
        self._prev_tri = None
        self._layer_idx = 0
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        self._min_depth = None
        self._prev_tri = None
        return False

    def rasterize_next_layer(self) -> tuple[Tensor, Tensor | None]:
        """Rasterize and return the next depth-peeled ``(rast, rast_db)`` layer."""
        rast, rast_db = rasterize(
            self.ctx,
            self.pos,
            self.tri,
            self.resolution,
            ranges=self.ranges,
            grad_db=self.grad_db,
            double_sided=self.double_sided,
            min_depth=self._min_depth,
            prev_tri=self._prev_tri,
        )
        fg = rast[..., 3] > 0
        cur_z = rast[..., 2].detach()
        cur_t = rast[..., 3].detach().to(torch.int64)

        if self._min_depth is None:
            # Pixels that had no hit in layer 0 stay at +2.0 so they remain empty in subsequent layers
            self._min_depth = torch.where(fg, cur_z, torch.full_like(cur_z, 2.0))
            self._prev_tri = torch.where(fg, cur_t, torch.zeros_like(cur_t))
        else:
            self._min_depth = torch.where(fg, cur_z, torch.full_like(cur_z, 2.0))
            self._prev_tri = torch.where(fg, cur_t, self._prev_tri)

        self._layer_idx += 1
        return rast, rast_db

    def __iter__(self):
        self._min_depth = None
        self._prev_tri = None
        self._layer_idx = 0
        while self._layer_idx < self.max_layers:
            rast, rast_db = self.rasterize_next_layer()
            if not bool((rast[..., 3] > 0).any()):
                break
            yield rast, rast_db
