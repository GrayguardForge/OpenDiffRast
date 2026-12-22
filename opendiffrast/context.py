"""Execution context for OpenDiffRast (clean-room Apache-2.0)."""

from __future__ import annotations

import logging
import torch


def get_log_level():
    """Return the OpenDiffRast logging threshold (info, warning, error, fatal)."""
    return _LOG_LEVEL


def set_log_level(level):
    global _LOG_LEVEL
    if not isinstance(level, int) or not 0 <= level <= 3:
        raise ValueError("Expected a log level from 0 to 3")
    _LOG_LEVEL = level
    logging.getLogger("opendiffrast").setLevel((logging.INFO, logging.WARNING,
                                               logging.ERROR, logging.CRITICAL)[level])


set_log_level(1)


def _triton_available() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        import triton  # noqa: F401
        return True
    except Exception:
        return False


class RasterizeContext:
    """Device and backend configuration context for OpenDiffRast.

    Accepts ``nvdiffrast.torch`` context arguments while
    running headless without any OpenGL/EGL dependency.

    Args:
        device: Target PyTorch device (``"cuda"``, ``"cpu"``, ``torch.device(...)``).
            Defaults to ``"cuda"`` when available, otherwise ``"cpu"``.
        use_triton: Whether to enable the fused tiled Triton GPU rasterizer
            when running ``float32`` tensors on CUDA. Defaults to ``True``.
    """

    def __init__(self, device: str | torch.device | int | None = None, use_triton: bool = True):
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device("cuda", device) if isinstance(device, int) else torch.device(device)
        self.use_triton = self.device.type == "cuda" and bool(use_triton) and _triton_available()

    @property
    def backend(self) -> str:
        if self.device.type == "cuda" and self.use_triton:
            return "triton-cuda"
        return f"torch-{self.device.type}"

    def __repr__(self) -> str:
        return f"RasterizeContext(device={self.device!r}, backend={self.backend!r})"


class RasterizeCudaContext(RasterizeContext):
    """Headless alias matching ``nvdiffrast.torch.RasterizeCudaContext``."""

    def __init__(self, device: str | torch.device | int | None = None, use_triton: bool = True):
        super().__init__(device=device, use_triton=use_triton)


class RasterizeGLContext(RasterizeContext):
    """Headless alias matching ``nvdiffrast.torch.RasterizeGLContext`` (headless, no OpenGL needed)."""

    def __init__(self, output_db: bool = True, mode: str = "automatic", device: str | torch.device | None = None, use_triton: bool = True):
        self.output_db = output_db
        self.mode = mode
        super().__init__(device=device, use_triton=use_triton)

    def set_context(self):
        """Headless compatibility hook. No GL context is acquired."""

    def release_context(self):
        """Headless compatibility hook. No GL context is held."""
