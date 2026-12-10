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
from .qwen import QwenVL, load_qwen

_LOADERS = {
    QwenVL.name: load_qwen,
    LlavaVL.name: load_llava,
}
MODEL_NAMES = tuple(_LOADERS)


def load_model(
    name: str, device: str = "cuda:0", seed: int = 0, revision: str | None = None
) -> VLMWrapper:
    """Load a wrapper by its config name: ``qwen2.5-vl-3b`` or ``llava-1.5-7b-4bit``.

    ``revision`` pins a Hugging Face commit; ``None`` loads the default branch.
    """
    try:
        loader = _LOADERS[name]
    except KeyError:
        raise ValueError(f"unknown model {name!r}; expected one of {MODEL_NAMES}") from None
    return loader(device=device, seed=seed, revision=revision)


__all__ = [
    "INSTRUCTION",
    "MAX_NEW_TOKENS",
    "MODEL_NAMES",
    "SIDE",
    "LlavaVL",
    "QwenVL",
    "VLMWrapper",
    "canonical_image",
    "load_llava",
    "load_model",
    "load_qwen",
    "prepare_image",
]
