"""Discrete bit-depth reduction in image pixel space."""

import torch
from torch import Tensor

from .base import _validate_image_batch


class BitDepthDefense:
    """Quantize each channel to 2**bits levels, including zero and one.

    Experiment bit depths are 3, 4 (default), and 5. Quantization is
    round(x*(2**bits-1))/(2**bits-1), using nearest rounding with ties to even.
    Float16/bfloat16 inputs use float32 working precision; float64 retains its
    precision. Input shape, dtype and device are preserved without mutation.

    Inputs follow the shared finite floating RGB (B,3,H,W) contract in [0,1].
    This real discrete transform returns detached pixels; adaptive attacks must
    supply BPDA separately rather than assuming a useful gradient through round.
    """

    # Runner defense name (``defense`` field of result rows) and whether a
    # gradient flows through defend(); detaching ones need BPDA (#27).
    name = "bit_depth"
    differentiable = False

    def __init__(self, bits: int = 4) -> None:
        if isinstance(bits, bool) or not isinstance(bits, int):
            raise TypeError("bits must be a Python integer")
        if bits not in (3, 4, 5):
            raise ValueError("bits must be one of 3, 4, or 5")
        self.bits = bits

    def defend(self, x: Tensor) -> Tensor:
        """Return quantized pixels with no fabricated gradient connection."""
        _validate_image_batch(x)
        working_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        levels = 2**self.bits - 1
        pixels = x.detach().to(dtype=working_dtype)
        result = pixels.mul(levels).round().div_(levels)
        return result.to(dtype=x.dtype)

    def __call__(self, x: Tensor) -> Tensor:
        return self.defend(x)
