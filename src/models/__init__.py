"""VQA model wrappers behind one ``load_model(name)`` entry point.

Names match the ``model`` field in the results JSONL schema (#10, #11) and the
experiment configs (#24). Load one model per process: Qwen bf16 and LLaVA 4-bit
do not fit together on a 10 GB MIG slice.

    from src.models import load_model
    vlm = load_model("qwen2.5-vl-3b")
    vlm.answer(image, "What color is the bus?")  # -> "red"
"""

from __future__ import annotations

from .base import INSTRUCTION, MAX_NEW_TOKENS, SIDE, VLMWrapper, canonical_image, prepare_image
from .llava import LlavaVL, load_llava
from .qwen import Qwen7B4BitVL, Qwen7BVL, QwenVL, load_qwen, load_qwen_7b, load_qwen_7b_4bit

_LOADERS = {
    QwenVL.name: load_qwen,
    Qwen7BVL.name: load_qwen_7b,
    Qwen7B4BitVL.name: load_qwen_7b_4bit,
    LlavaVL.name: load_llava,
}
MODEL_NAMES = tuple(_LOADERS)


def load_model(name: str, device: str = "cuda:0", seed: int = 0) -> VLMWrapper:
    """Load a wrapper by its config name (see ``MODEL_NAMES``)."""
    try:
        loader = _LOADERS[name]
    except KeyError:
        raise ValueError(f"unknown model {name!r}; expected one of {MODEL_NAMES}") from None
    return loader(device=device, seed=seed)


__all__ = [
    "INSTRUCTION",
    "MAX_NEW_TOKENS",
    "MODEL_NAMES",
    "SIDE",
    "LlavaVL",
    "Qwen7B4BitVL",
    "Qwen7BVL",
    "QwenVL",
    "VLMWrapper",
    "canonical_image",
    "load_llava",
    "load_model",
    "load_qwen",
    "load_qwen_7b",
    "load_qwen_7b_4bit",
    "prepare_image",
]
