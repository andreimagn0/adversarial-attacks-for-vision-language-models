"""Random resizing and padding defense in image pixel space (Xie et al., 2018)."""

from __future__ import annotations

from typing import Optional, Tuple, Union

import torch
from torch import Tensor
from torch.nn import functional as F

from .base import _validate_image_batch


class RandomResizePadDefense:
    """Randomly rescale and pad/crop RGB batches back to target dimensions.

    Following Xie et al. (2018), each image is rescaled by a random factor in
    ``scale_range`` (default ``(0.9, 1.1)``) using bilinear interpolation, then
    randomly padded (when smaller than target) or randomly cropped (when larger
    than target) back to ``target_size`` (defaulting to the input ``(H, W)``,
    e.g., ``(336, 336)``).

    The transform is differentiable with respect to ``x`` (useful for EOT
    adaptive attacks) and uses a dedicated CPU ``torch.Generator`` when ``seed``
    is provided so it is reproducible without mutating global RNG state.
    """

    # Runner defense name (``defense`` field of result rows) and whether a
    # gradient flows through defend(); detaching ones need BPDA (#27).
    name = "random_resize_pad"
    differentiable = True

    def __init__(
        self,
        scale_range: Tuple[float, float] = (0.9, 1.1),
        target_size: Optional[Union[int, Tuple[int, int]]] = None,
        pad_value: float = 0.0,
        seed: Optional[int] = None,
    ) -> None:
        if (
            not isinstance(scale_range, (tuple, list))
            or len(scale_range) != 2
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in scale_range)
        ):
            raise TypeError("scale_range must be a (min_scale, max_scale) pair of numbers")
        scale_min, scale_max = float(scale_range[0]), float(scale_range[1])
        if scale_min <= 0.0 or scale_max < scale_min:
            raise ValueError("scale_range must satisfy 0 < min_scale <= max_scale")
        self.scale_range = (scale_min, scale_max)

        if target_size is None:
            self.target_size: Optional[Tuple[int, int]] = None
        elif isinstance(target_size, int) and not isinstance(target_size, bool):
            if target_size <= 0:
                raise ValueError("target_size must be positive")
            self.target_size = (target_size, target_size)
        elif (
            isinstance(target_size, (tuple, list))
            and len(target_size) == 2
            and all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in target_size)
        ):
            self.target_size = (target_size[0], target_size[1])
        else:
            raise ValueError("target_size must be None, a positive int, or a (H, W) tuple")

        if isinstance(pad_value, bool) or not isinstance(pad_value, (int, float)):
            raise TypeError("pad_value must be a number in [0, 1]")
        self.pad_value = float(pad_value)
        if not (0.0 <= self.pad_value <= 1.0):
            raise ValueError("pad_value must be in [0, 1]")

        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise TypeError("seed must be an integer or None")
        self.seed = seed
        self._generator: Optional[torch.Generator] = None
        self.reset_seed(seed)

    def reset_seed(self, seed: Optional[int] = None) -> None:
        """Reset the internal RNG generator (uses ``self.seed`` if ``seed`` is None)."""
        effective_seed = self.seed if seed is None else seed
        if effective_seed is None:
            self._generator = None
        else:
            if isinstance(effective_seed, bool) or not isinstance(effective_seed, int):
                raise TypeError("seed must be an integer or None")
            gen = torch.Generator(device="cpu")
            gen.manual_seed(effective_seed)
            self._generator = gen

    def _rand_float(self, low: float, high: float) -> float:
        if low == high:
            return low
        u = float(torch.rand((), generator=self._generator, device="cpu").item())
        return low + (high - low) * u

    def _rand_int(self, high_inclusive: int) -> int:
        if high_inclusive <= 0:
            return 0
        return int(
            torch.randint(0, high_inclusive + 1, (), generator=self._generator, device="cpu").item()
        )

    def defend(self, x: Tensor) -> Tensor:
        """Return a randomly resized and padded/cropped batch in [0, 1]."""
        _validate_image_batch(x)
        _, _, in_h, in_w = x.shape
        target_h, target_w = self.target_size if self.target_size is not None else (in_h, in_w)
        working_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32

        outputs = []
        with torch.autocast(device_type=x.device.type, enabled=False):
            pixels = x.to(dtype=working_dtype)
            for idx in range(pixels.shape[0]):
                scale = self._rand_float(self.scale_range[0], self.scale_range[1])
                new_h = max(1, int(round(target_h * scale)))
                new_w = max(1, int(round(target_w * scale)))

                item = pixels[idx : idx + 1]
                if (new_h, new_w) != (in_h, in_w):
                    item = F.interpolate(
                        item,
                        size=(new_h, new_w),
                        mode="bilinear",
                        align_corners=False,
                    )

                # Random crop if scaled larger than target_size.
                if new_h > target_h:
                    top = self._rand_int(new_h - target_h)
                    item = item[:, :, top : top + target_h, :]
                    new_h = target_h
                if new_w > target_w:
                    left = self._rand_int(new_w - target_w)
                    item = item[:, :, :, left : left + target_w]
                    new_w = target_w

                # Random pad if smaller than target_size.
                pad_h = target_h - new_h
                pad_w = target_w - new_w
                if pad_h > 0 or pad_w > 0:
                    pad_top = self._rand_int(pad_h)
                    pad_bottom = pad_h - pad_top
                    pad_left = self._rand_int(pad_w)
                    pad_right = pad_w - pad_left
                    item = F.pad(
                        item,
                        (pad_left, pad_right, pad_top, pad_bottom),
                        mode="constant",
                        value=self.pad_value,
                    )

                outputs.append(item)

            result = torch.cat(outputs, dim=0)
            return result.clamp(0.0, 1.0).to(dtype=x.dtype)

    def __call__(self, x: Tensor) -> Tensor:
        return self.defend(x)
