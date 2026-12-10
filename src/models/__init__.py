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


def resolve_model_revisions(name, *, revision=None, processor_revision=None):
    """Resolve model and processor refs to immutable HF snapshot commits.

    Resolve before constructing a run identity, then pass both returned commits
    to ``load_model``. Re-resolving a moved branch produces a different identity
    instead of silently appending predictions from another checkpoint.
    """
    from pathlib import Path
    import re
    from huggingface_hub import hf_hub_download

    if name not in _LOADERS:
        raise ValueError(f"unknown model {name!r}")
    model_id = {cls.name: cls.model_id for cls in (QwenVL, Qwen7BVL, Qwen7B4BitVL, LlavaVL)}[name]

    def resolve(ref):
        if ref and re.fullmatch(r"[0-9a-fA-F]{40}", ref):
            return ref.lower()
        cached = Path(hf_hub_download(model_id, "config.json", revision=ref))
        parts = cached.parts
        try:
            commit = parts[parts.index("snapshots") + 1]
        except (ValueError, IndexError) as exc:
            raise RuntimeError("HF download did not identify an immutable snapshot") from exc
        if not re.fullmatch(r"[0-9a-fA-F]{40}", commit):
            raise RuntimeError("HF snapshot revision must be an immutable commit")
        return commit.lower()

    model_revision = resolve(revision)
    return {"model_id": model_id, "revision": model_revision,
            "processor_revision": resolve(processor_revision) if processor_revision else model_revision}


_LOADERS = {
    QwenVL.name: load_qwen,
    Qwen7BVL.name: load_qwen_7b,
    Qwen7B4BitVL.name: load_qwen_7b_4bit,
    LlavaVL.name: load_llava,
}
MODEL_NAMES = tuple(_LOADERS)


def load_model(name: str, device: str = "cuda:0", seed: int = 0, *,
               revision: str | None = None, processor_revision: str | None = None) -> VLMWrapper:
    """Load a wrapper by its config name: ``qwen2.5-vl-3b`` or ``llava-1.5-7b-4bit``."""
    try:
        loader = _LOADERS[name]
    except KeyError:
        raise ValueError(f"unknown model {name!r}; expected one of {MODEL_NAMES}") from None
    kwargs = {}
    if revision is not None:
        kwargs["revision"] = revision
    if processor_revision is not None:
        kwargs["processor_revision"] = processor_revision
    return loader(device=device, seed=seed, **kwargs)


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
    "resolve_model_revisions",
    "load_qwen",
    "load_qwen_7b",
    "load_qwen_7b_4bit",
    "prepare_image",
]
