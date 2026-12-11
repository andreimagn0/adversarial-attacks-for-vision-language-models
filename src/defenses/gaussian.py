"""Differentiable, per-channel Gaussian blur in image pixel space."""

import math

import torch
from torch import Tensor
from torch.nn import functional as F

from .base import _validate_image_batch


class GaussianBlurDefense:
    """Blur RGB batches while retaining gradients through the actual transform.

    Experiment sigmas are 0.5, 1.0 (default), and 1.5. The Gaussian radius is
    ceil(3*sigma), giving odd kernel sizes 5, 7, and 11 respectively. Normalized
    separable kernels operate independently on each image/channel. Replicate
    padding preserves dimensions and supports even one-pixel image axes.

    Inputs follow the shared Defense contract: finite, strided (B,3,H,W)
    floating tensors in [0,1], with positive dimensions. Float16/bfloat16 use
    float32 working precision; float64 retains its precision. Computation stays
    on the input device with autocast disabled, then restores the original dtype.
    A final clamp removes numerical overshoot outside [0,1]. No input quantization,
    detached image path, or surrogate backward pass is used.
    """

    # Runner defense name (``defense`` field of result rows) and whether a
    # gradient flows through defend(); detaching ones need BPDA (#27).
    name = "gaussian_blur"
    differentiable = True

    def __init__(self, sigma: float = 1.0) -> None:
        if isinstance(sigma, bool) or not isinstance(sigma, (int, float)):
            raise TypeError("sigma must be a Python int or float")
        if sigma not in (0.5, 1.0, 1.5):
            raise ValueError("sigma must be one of 0.5, 1.0, or 1.5")
        self.sigma = float(sigma)
        self.kernel_size = 2 * math.ceil(3 * self.sigma) + 1

    def defend(self, x: Tensor) -> Tensor:
        """Return a blurred batch with the same shape, dtype, and device."""
        _validate_image_batch(x)
        working_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        radius = self.kernel_size // 2
        with torch.autocast(device_type=x.device.type, enabled=False):
            pixels = x.to(dtype=working_dtype)
            coordinates = torch.arange(
                -radius, radius + 1, dtype=working_dtype, device=x.device
            )
            kernel = torch.exp(-0.5 * (coordinates / self.sigma).square())
            kernel = kernel / kernel.sum()
            horizontal = kernel.reshape(1, 1, 1, -1).repeat(3, 1, 1, 1)
            vertical = kernel.reshape(1, 1, -1, 1).repeat(3, 1, 1, 1)
            result = F.conv2d(
                F.pad(pixels, (radius, radius, 0, 0), mode="replicate"),
                horizontal, groups=3,
            )
            result = F.conv2d(
                F.pad(result, (0, 0, radius, radius), mode="replicate"),
                vertical, groups=3,
            )
            return result.clamp(0, 1).to(dtype=x.dtype)

    def __call__(self, x: Tensor) -> Tensor:
        return self.defend(x)
