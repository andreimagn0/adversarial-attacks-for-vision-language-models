"""LLaVA-1.5-7B in 4-bit NF4: transfer and defense-evaluation target (inference only).

The language model is NF4 with bf16 compute (the A100 supports bf16). The CLIP
ViT-L/14-336 vision tower and the multimodal projector are kept unquantized so
LLaVA's encoder is exactly the CLIP surrogate used in the gray-box setting
(#21). ``lm_head`` is also kept unquantized: passing an explicit
``llm_int8_skip_modules`` replaces transformers' default skip list, which would
otherwise leave ``lm_head`` in bf16.

bitsandbytes is Linux/CUDA only. Never backprop through this model.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from .base import DEFAULT_SEED, SIDE, VLMWrapper, question_text

MODEL_ID = "llava-hf/llava-1.5-7b-hf"
NAME = "llava-1.5-7b-4bit"
# Full module paths: transformers 5 matches skip patterns from the start of the
# module name (or as a suffix), and LLaVA's modules live under ``model.``. The bare
# names "vision_tower" / "multi_modal_projector" would match nothing below them, so
# CLIP's Linear layers would be quantized. Checked in tests/test_models.py.
SKIP_MODULES = ["model.vision_tower", "model.multi_modal_projector", "lm_head"]


def llava_prompt(question: str) -> str:
    return f"USER: <image>\n{question_text(question)} ASSISTANT:"


class LlavaVL(VLMWrapper):
    name = NAME
    model_id = MODEL_ID

    def build_inputs(self, pixels: Tensor, question: str) -> Any:
        # The image is already 336x336 in [0, 1]: skip the CLIP processor's
        # rescale, shortest-side resize, and center crop.
        inputs = self.processor(
            images=[pixels], text=[llava_prompt(question)], return_tensors="pt",
            do_rescale=False, do_resize=False, do_center_crop=False,
        )
        shape = tuple(inputs["pixel_values"].shape)
        if shape != (1, 3, SIDE, SIDE):
            raise RuntimeError(f"expected pixel_values shape (1, 3, {SIDE}, {SIDE}), got {shape}")
        return inputs


def load_llava(device: str = "cuda:0", seed: int = DEFAULT_SEED, *,
               revision: str | None = None, processor_revision: str | None = None) -> LlavaVL:
    """Load LLaVA-1.5-7B with an NF4 language model, frozen and in eval mode."""
    from transformers import (
        AutoProcessor,
        BitsAndBytesConfig,
        LlavaForConditionalGeneration,
        set_seed,
    )

    set_seed(seed)
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        llm_int8_skip_modules=SKIP_MODULES,
    )
    processor_kwargs = {"revision": processor_revision or revision} if processor_revision or revision else {}
    model_kwargs = {"revision": revision} if revision else {}
    processor = AutoProcessor.from_pretrained(MODEL_ID, **processor_kwargs)
    model = LlavaForConditionalGeneration.from_pretrained(
        MODEL_ID,
        quantization_config=quantization_config,
        dtype=torch.bfloat16,  # unquantized modules (vision tower, projector, lm_head)
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,  # team default from #2; a no-op in transformers 5
        device_map=device,
        **model_kwargs,
    )
    model.requires_grad_(False)
    model.eval()
    return LlavaVL(model, processor)
