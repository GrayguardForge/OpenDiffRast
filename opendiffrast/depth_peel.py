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
        # The depth used to select the winner can differ from the returned
        # continuous depth, especially for narrow triangles near an intersection.
        batch = len(self.ranges) if self.ranges is not None else len(self.pos)
        depth = self.pos.new_empty((batch, *self.resolution), device=self.ctx.device)
        rast, rast_db = rasterize(
            self.ctx,
            self.pos,
            self.tri,
            self.resolution,
            ranges=self.ranges,
            grad_db=self.grad_db,
            double_sided=self.double_sided,
            _visibility_depth=depth,
            min_depth=self._min_depth,
            prev_tri=self._prev_tri,
        )
        self._min_depth = depth
        self._prev_tri = rast[..., 3].detach().to(torch.int64)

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
