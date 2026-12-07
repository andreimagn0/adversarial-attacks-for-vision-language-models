"""Differentiable preprocessing: [0, 1] pixel space -> model inputs.

Contract: images are float tensors ``(B, 3, H, W)`` in [0, 1]. Epsilon budgets
live in this space; normalization here never redefines them. Everything between
``x`` and the model inputs (``to_qwen_inputs``, ``to_clip_inputs``) is plain
torch so gradients reach ``x``. PIL/NumPy are used only in the offline helpers
(``canonicalize``, ``save_adv_png``, ``load_png``), never on the gradient path.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence, Tuple, Union

import numpy as np
import torch
from PIL import Image

PATCH, TEMPORAL, MERGE = 14, 2, 2  # Qwen2.5-VL vision patchify constants

Stats = Union[torch.Tensor, Sequence[float]]


def canonicalize(pil_image: Image.Image, side: int = 336) -> torch.Tensor:
    """Offline, non-differentiable: PIL image -> uint8 tensor ``(3, side, side)``.

    Converts to RGB, resizes the **shortest side** to ``side`` with PIL BICUBIC
    (aspect ratio kept, long side **truncated**), then **center crops** to
    ``side x side``. An image that is already ``side x side`` is not resampled.
    This is the only place resizing happens. It reproduces LLaVA's HF
    ``CLIPImageProcessorPil`` pixel for pixel; the default torchvision-backed
    processor differs by at most a couple of 8-bit levels. Rounding the long side
    instead shifts the resample grid and changes most pixels of many images.
    """
    img = pil_image.convert("RGB")
    width, height = img.size
    if (width, height) != (side, side):
        long_side = side * max(width, height) // min(width, height)
        new_w, new_h = (side, long_side) if width <= height else (long_side, side)
        img = img.resize((new_w, new_h), Image.BICUBIC)
        left, top = (new_w - side) // 2, (new_h - side) // 2
        img = img.crop((left, top, left + side, top + side))
    arr = np.asarray(img, dtype=np.uint8).copy()
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def _stat(v: Stats, x: torch.Tensor) -> torch.Tensor:
    """mean/std -> float tensor of shape (1, 3, 1, 1) on x's device/dtype."""
    t = torch.as_tensor(v, dtype=x.dtype, device=x.device)
    return t.reshape(1, 3, 1, 1)


def _normalize(x: torch.Tensor, mean: Stats, std: Stats) -> torch.Tensor:
    if x.ndim != 4 or x.shape[1] != 3:
        raise ValueError(f"expected x of shape (B,3,H,W), got {tuple(x.shape)}")
    if not x.is_floating_point():
        # Integer input would truncate mean/std to zero and pass silently.
        raise TypeError(f"expected floating x in [0,1], got {x.dtype}; divide uint8 by 255")
    if x.dtype in (torch.float16, torch.bfloat16):
        x = x.float()  # normalize in float32; the caller casts to the model dtype
    return (x - _stat(mean, x)) / _stat(std, x)


def to_clip_inputs(x: torch.Tensor, mean: Stats, std: Stats) -> torch.Tensor:
    """x ``(B,3,H,W)`` in [0,1] -> normalized ``pixel_values (B,3,H,W)``.

    Output is float32 for float16/bfloat16/float32 input, float64 for float64.

    Normalization only; no resize (a 336x336 input needs none for CLIP-L/336).
    mean/std come from the processor config (caller reads them).
    """
    return _normalize(x, mean, std)


def to_qwen_inputs(
    x: torch.Tensor, mean: Stats, std: Stats
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Batched differentiable Qwen2-VL/Qwen2.5-VL patchify.

    x: ``(B,3,H,W)`` float in [0,1]; H and W must be multiples of 28 (no resize).
    Normalizes, repeats to temporal dim 2 (single image), cuts 14px patches,
    groups into 2x2 merge blocks, same permute as HF ``Qwen2VLImageProcessor``.
    Returns ``pixel_values (B*gh*gw, 3*2*14*14)`` (float32, or float64 for
    float64 input; cast to the model dtype at the call site) and
    ``image_grid_thw (B,3)`` int64 = ``[1, H/14, W/14]`` per image. No resize
    happens here: canonical 336x336 images already have Qwen's pinned
    ``min_pixels = max_pixels = 336*336`` resolution.
    """
    b, c, h, w = x.shape
    if h % (PATCH * MERGE) or w % (PATCH * MERGE):
        raise ValueError(f"H,W must be multiples of 28, got {h}x{w}")
    x = _normalize(x, mean, std)
    x = x.unsqueeze(1).repeat(1, TEMPORAL, 1, 1, 1)  # (B,2,C,H,W)
    gh, gw = h // PATCH, w // PATCH
    x = x.reshape(b, TEMPORAL, c, gh // MERGE, MERGE, PATCH, gw // MERGE, MERGE, PATCH)
    # (B, gh/m, gw/m, m, m, C, T, P, P) -- per-image order matches the single-image version
    x = x.permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
    pixel_values = x.reshape(b * gh * gw, c * TEMPORAL * PATCH * PATCH)
    grid_thw = torch.tensor([[1, gh, gw]] * b, dtype=torch.long, device=x.device)
    return pixel_values, grid_thw


def save_adv_png(x: torch.Tensor, path: Union[str, Path]) -> None:
    """Quantize ``x`` (``(3,H,W)`` or ``(1,3,H,W)``, [0,1]) to uint8 and save as PNG.

    Uses ``round(clamp(x,0,1) * 255)``; this is the 8-bit path attacked images are
    evaluated through. Not differentiable.
    """
    if x.ndim == 4:
        if x.shape[0] != 1:
            raise ValueError("save_adv_png takes one image; got a batch")
        x = x[0]
    if x.dtype in (torch.float16, torch.bfloat16):
        x = x.float()
    arr = (x.detach().clamp(0, 1).cpu() * 255).round().to(torch.uint8)
    Image.fromarray(arr.permute(1, 2, 0).numpy(), mode="RGB").save(str(path), format="PNG")


def load_png(path: Union[str, Path]) -> torch.Tensor:
    """Load a PNG as float32 ``(3,H,W)`` in [0,1] (uint8 / 255)."""
    with Image.open(path) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.uint8).copy()
    return torch.from_numpy(arr).permute(2, 0, 1).float().div(255)


def check_linf(x_adv_loaded: torch.Tensor, x_clean: torch.Tensor, eps: float) -> float:
    """Max ``|x_adv_loaded - x_clean|`` in 1/255 units.

    ``eps`` is in [0,1] space (e.g. ``4/255``). Returns the measured value; the
    caller asserts ``<= eps*255`` (a tiny float tolerance is applied by tests).
    ``eps`` is accepted for symmetry/validation only and must be >= 0.
    """
    if eps < 0:
        raise ValueError("eps must be >= 0")
    return float((x_adv_loaded.float() - x_clean.float()).abs().max() * 255.0)
