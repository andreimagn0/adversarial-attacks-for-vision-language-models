"""Shared image-space contract for preprocessing defenses."""

from typing import Protocol

import torch
from torch import Tensor


class Defense(Protocol):
    """Transform floating RGB batches in [0, 1], preserving shape/dtype/device."""

    def defend(self, x: Tensor) -> Tensor:
        """Return a defended image batch without changing the caller's tensor."""
        ...


def _validate_image_batch(x: Tensor) -> None:
    """Validate the common pixel-space contract without changing the input."""
    if not isinstance(x, Tensor):
        raise TypeError("x must be a torch.Tensor")
    if x.layout != torch.strided:
        raise TypeError("x must be a strided tensor")
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise TypeError("x must have a supported floating-point dtype")
    if x.ndim != 4 or x.shape[1] != 3 or any(size <= 0 for size in x.shape):
        raise ValueError("x must have shape (B, 3, H, W) with positive dimensions")
    values = x.detach()
    if not torch.isfinite(values).all().item():
        raise ValueError("x must contain only finite values")
    if ((values < 0) | (values > 1)).any().item():
        raise ValueError("x values must be in [0, 1]")
