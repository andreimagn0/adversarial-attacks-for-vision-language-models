"""Shared VQA answering contract for the Qwen and LLaVA wrappers.

Both wrappers expose ``answer(image, question) -> str`` with the same prompt
instruction, input contract, and greedy decoding, so eval/attack/defense code
can swap models by name (see ``src.models.load_model``).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import Tensor

SIDE = 336
INSTRUCTION = "Answer the question using a single word or phrase."
MAX_NEW_TOKENS = 10
DEFAULT_SEED = 0

ImageInput = Image.Image | Tensor


def question_text(question: str) -> str:
    """User text shared by both models: the question plus the short-answer instruction."""
    return f"{question}\n{INSTRUCTION}"


def canonical_image(image: Image.Image) -> Image.Image:
    """Shortest-side bicubic resize to 336, then center crop to 336x336.

    Interim stand-in for the canonical 336x336 image from #12. Images that are
    already 336x336 are returned unchanged (RGB-converted).
    """
    image = image.convert("RGB")
    width, height = image.size
    if (width, height) == (SIDE, SIDE):
        return image
    scale = SIDE / min(width, height)
    new_w = SIDE if width <= height else max(SIDE, round(width * scale))
    new_h = SIDE if height <= width else max(SIDE, round(height * scale))
    image = image.resize((new_w, new_h), Image.BICUBIC)
    left = (new_w - SIDE) // 2
    top = (new_h - SIDE) // 2
    return image.crop((left, top, left + SIDE, top + SIDE))


def prepare_image(image: ImageInput) -> Tensor:
    """Return a CPU float32 tensor (3, 336, 336) in [0, 1].

    PIL images of any size are canonicalized with :func:`canonical_image`.
    Tensors must already be 336x336 floats in [0, 1], shaped (3, 336, 336) or
    (1, 3, 336, 336) so a single-image batch from ``src.defenses`` can go in
    directly. Tensor values are used as-is: no 8-bit round trip.
    """
    if isinstance(image, Image.Image):
        pixels = np.asarray(canonical_image(image), dtype=np.uint8)
        return torch.from_numpy(pixels.copy()).permute(2, 0, 1).float().div_(255)

    if not isinstance(image, Tensor):
        raise TypeError("image must be a PIL.Image.Image or a torch.Tensor")
    if not image.is_floating_point():
        raise TypeError("image tensor must be floating point with values in [0, 1]")
    if image.ndim == 4 and image.shape[0] == 1:
        image = image[0]
    if tuple(image.shape) != (3, SIDE, SIDE):
        raise ValueError(
            f"image tensor must have shape (3, {SIDE}, {SIDE}) or (1, 3, {SIDE}, {SIDE}), "
            f"got {tuple(image.shape)}"
        )
    pixels = image.detach().to(device="cpu", dtype=torch.float32)
    if not torch.isfinite(pixels).all().item():
        raise ValueError("image tensor must contain only finite values")
    if ((pixels < 0) | (pixels > 1)).any().item():
        raise ValueError("image tensor values must be in [0, 1]")
    return pixels.contiguous()


class VLMWrapper:
    """Inference-only VQA wrapper around a loaded HF model and processor.

    ``answer`` runs greedy decoding (``max_new_tokens=10``) under
    ``torch.inference_mode()`` and requires the model to be in ``eval()`` mode.
    Attack code (#14) may switch the same model to ``train()`` to enable
    gradient checkpointing; it must call ``model.eval()`` before answering.
    """

    name: str = ""
    model_id: str = ""

    def __init__(self, model: Any, processor: Any) -> None:
        self.model = model
        self.processor = processor

    @property
    def device(self) -> torch.device:
        return self.model.device

    def build_inputs(self, pixels: Tensor, question: str) -> Any:
        """Return processor outputs (a ``BatchFeature``) for one image/question."""
        raise NotImplementedError

    def answer(self, image: ImageInput, question: str) -> str:
        if self.model.training:
            raise RuntimeError(
                "generate must run in eval mode; call model.eval() after any attack "
                "code that switched the model to train() for gradient checkpointing"
            )
        inputs = self.build_inputs(prepare_image(image), question)
        inputs = inputs.to(self.device, dtype=self.model.dtype)
        tokenizer = self.processor.tokenizer
        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=MAX_NEW_TOKENS,
                # Clear sampling defaults from the hub generation_config so greedy
                # decoding does not warn about unused sampling flags.
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None
                else tokenizer.eos_token_id,
            )
        new_tokens = output[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r}, model_id={self.model_id!r})"
