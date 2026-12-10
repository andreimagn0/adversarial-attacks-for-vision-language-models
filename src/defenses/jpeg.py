"""Real, nondifferentiable RGB JPEG compression in pixel space."""

from io import BytesIO

import numpy as np
import torch
from PIL import Image
from torch import Tensor


class JPEGDefense:
    """Apply JPEG to a batch before model-specific image preprocessing.

    Inputs must be finite, strided RGB tensors shaped (B, 3, H, W), with
    positive dimensions and values in [0, 1]. Float16, bfloat16, float32 and
    float64 are supported; output shape, dtype and device match the input.

    Pixels are rounded to the nearest uint8 value (ties to even). Low-precision
    inputs are promoted to float32 for conversion; float64 retains its precision.
    Pillow encodes RGB JPEG with 4:2:0 chroma subsampling. Quality defaults to
    75; project experiments use 50, 75 and 90. Valid qualities are integers 1–100.

    JPEG runs on CPU, including transfers for accelerator inputs. The returned
    tensor is detached: this is the real forward defense, not a differentiable
    approximation. Adaptive attacks must supply BPDA separately.
    """

    # Runner defense name (``defense`` field of result rows) and whether a
    # gradient flows through defend(); detaching ones need BPDA (#27).
    name = "jpeg"
    differentiable = False

    def __init__(self, quality: int = 75) -> None:
        if isinstance(quality, bool) or not isinstance(quality, int):
            raise TypeError("quality must be an integer")
        if not 1 <= quality <= 100:
            raise ValueError("quality must be between 1 and 100")
        self.quality = quality

    def defend(self, x: Tensor) -> Tensor:
        """Compress each image independently without mutating or resizing it."""
        if not isinstance(x, Tensor):
            raise TypeError("x must be a torch.Tensor")
        if x.layout != torch.strided:
            raise TypeError("x must be a strided tensor")
        if x.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            raise TypeError("x must have a supported floating-point dtype")
        if x.ndim != 4 or x.shape[1] != 3 or any(size <= 0 for size in x.shape):
            raise ValueError("x must have shape (B, 3, H, W) with positive dimensions")

        # Validate the original pixels before quantization; invalid values must
        # not silently become apparently valid uint8 pixels.
        working_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        pixels = x.detach().to(device="cpu", dtype=working_dtype)
        if not torch.isfinite(pixels).all().item():
            raise ValueError("x must contain only finite values")
        if ((pixels < 0) | (pixels > 1)).any().item():
            raise ValueError("x values must be in [0, 1]")

        encoded_pixels = pixels.mul(255).round().to(torch.uint8)
        decoded_images = []
        for image_pixels in encoded_pixels:
            rgb = image_pixels.permute(1, 2, 0).contiguous().numpy()
            with Image.fromarray(rgb) as image, BytesIO() as buffer:
                image.save(
                    buffer,
                    format="JPEG",
                    quality=self.quality,
                    subsampling=2,
                    optimize=False,
                    progressive=False,
                )
                buffer.seek(0)
                with Image.open(buffer) as decoded:
                    with decoded.convert("RGB") as decoded_rgb:
                        # Own the decoded bytes after the Pillow image closes.
                        array = np.array(decoded_rgb, dtype=np.uint8, copy=True)
            decoded_images.append(torch.from_numpy(array).permute(2, 0, 1))

        # Divide in the working precision before casting back (especially bf16).
        result = torch.stack(decoded_images).to(dtype=working_dtype).div_(255)
        return result.to(device=x.device, dtype=x.dtype)

    def __call__(self, x: Tensor) -> Tensor:
        return self.defend(x)
