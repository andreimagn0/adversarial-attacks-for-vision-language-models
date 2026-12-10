"""Qwen2.5-VL-3B-Instruct in bf16: the primary white-box attack target.

Loading config is the one that passed the #2 smoke test
(``scripts/smoke_qwen_memory.py``): bf16, sdpa attention, processor pinned to
``min_pixels = max_pixels = 336*336`` so every image becomes a 24x24 patch grid
(144 visual tokens after the 2x2 merge).

The returned model is frozen and in ``eval()``. Attack code (#14) may enable
gradient checkpointing and ``train()`` on the same model, but ``answer`` /
``generate`` must run in ``eval()``. The differentiable patchify path is
``src.models.preprocess.to_qwen_inputs`` (#12).
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from .base import DEFAULT_SEED, SIDE, VLMWrapper, question_text

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
NAME = "qwen2.5-vl-3b"
EXPECTED_GRID_THW = [[1, SIDE // 14, SIDE // 14]]  # [[1, 24, 24]]


class QwenVL(VLMWrapper):
    name = NAME
    model_id = MODEL_ID

    def build_inputs(self, pixels: Tensor, question: str) -> Any:
        messages = [{"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": question_text(question)},
        ]}]
        prompt = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        # The image is already 336x336 in [0, 1]: skip rescaling and resizing so
        # the pixels reach the model unchanged (matching #12's torch path).
        inputs = self.processor(
            text=[prompt], images=[pixels], return_tensors="pt",
            do_rescale=False, do_resize=False,
        )
        grid = inputs["image_grid_thw"].tolist()
        if grid != EXPECTED_GRID_THW:
            raise RuntimeError(f"expected image_grid_thw {EXPECTED_GRID_THW}, got {grid}")
        return inputs


def load_qwen(device: str = "cuda:0", seed: int = DEFAULT_SEED, *,
               revision: str | None = None, processor_revision: str | None = None) -> QwenVL:
    """Load Qwen2.5-VL-3B (bf16, sdpa) frozen and in eval mode."""
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, set_seed
    from transformers.image_processing_utils import SizeDict

    set_seed(seed)
    processor_kwargs = {"revision": processor_revision or revision} if processor_revision or revision else {}
    model_kwargs = {"revision": revision} if revision else {}
    processor = AutoProcessor.from_pretrained(MODEL_ID, **processor_kwargs)
    # Pin min_pixels = max_pixels = 336*336. Passing min_pixels/max_pixels to
    # from_pretrained (as the smoke script does) also works, but transformers 5.23
    # forwards them to every processor call and emits a FutureWarning each time.
    processor.image_processor.size = SizeDict(
        shortest_edge=SIDE * SIDE, longest_edge=SIDE * SIDE
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,  # team default from #2; a no-op in transformers 5
        device_map=device,
        **model_kwargs,
    )
    model.requires_grad_(False)
    model.eval()
    return QwenVL(model, processor)
