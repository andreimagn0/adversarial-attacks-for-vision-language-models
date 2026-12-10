"""Attack objectives for Qwen2.5-VL-3B (white-box target), issue #14.

SIGN CONVENTION (#15-#17 depend on this): :func:`loss_fn` returns an attack
**objective to MAXIMIZE** in both modes, and its gradient, so FGSM/BIM/PGD
always *ascend* (``x + step * grad.sign()``):

* ``"untargeted"``: ``+CE(answer tokens)``, where ``answer`` is the model's own
  clean prediction, exactly as generated (see :func:`untargeted_label`).
  Ascending pushes the model away from the answer it would actually give.
* ``"targeted"``: ``-CE(answer tokens + <|im_end|>)``, where ``answer`` is the
  target string (see :data:`TARGET_STRING`). Ascending *minimizes* that CE.

CE is teacher-forced: the model sees ``prompt + answer + <|im_end|>``, the
prompt is masked with ``-100`` and the mean cross-entropy is taken over the
scored tokens. ``<|im_end|>`` is scored **only in targeted mode**, so the target
is said and then the turn ends. Untargeted mode masks it: otherwise the
objective could rise just by making the model keep talking after a correct
answer.

Why the clean prediction, not the human answer (PR #52 review point 1): the
human label from :func:`most_common_answer` is normalized (lowercased, articles
and punctuation dropped). If Qwen answers ``"Dog"``, the CE of ``"dog"`` scores
different token ids, so ascending it can leave the real answer untouched. The
clean prediction is the token sequence the model actually produces. Untargeted
ASR only counts clean-correct examples, and for those the clean prediction is
already a correct answer. ``scripts/check_untargeted_labels.py`` measures the
gap between the two labels on the dev split.

Gradient path: ``x`` -> :func:`src.models.preprocess.to_qwen_inputs` -> model.
The processor is only called with a blank placeholder image to build token ids;
its ``pixel_values`` are discarded. Nothing here loads weights.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import torch
from PIL import Image
from torch import Tensor

from src.eval.vqa_metric import normalize_answer
from src.models.base import question_text
from src.models.preprocess import MERGE, PATCH, to_qwen_inputs

# Chosen by the owner. Log it in each targeted row's ``target`` field: examples
# whose clean prediction already equals it are excluded from targeted ASR by
# ``scripts/aggregate.py``.
TARGET_STRING = "banana"

END_OF_TURN = "<|im_end|>"
IGNORE_INDEX = -100
MODES = ("untargeted", "targeted")


def most_common_answer(human_answers: Sequence[str]) -> str:
    """Mode of the normalized human answers (VQAv2 gives 10 per question).

    Not the untargeted label any more (see :func:`untargeted_label`); kept as its
    fallback when the clean prediction is empty.

    Normalizes with :func:`src.eval.vqa_metric.normalize_answer`, the same
    normalizer the scorer uses. Returns the **normalized** string; ties go to the
    answer that occurs first. Answers that normalize to the empty string are
    ignored, including a lone article such as ``"A"`` (the official script drops
    articles).

    Raises ``TypeError`` for a bare string and ``ValueError`` if no non-empty
    answer remains.
    """
    if isinstance(human_answers, str):
        raise TypeError("human_answers must be a sequence of strings, not one string")
    normalized = [n for n in map(normalize_answer, human_answers) if n]
    if not normalized:
        raise ValueError("human_answers contains no non-empty answer")
    # Counter keeps first-insertion order and most_common sorts stably.
    return Counter(normalized).most_common(1)[0][0]


def untargeted_label(
    vlm: Any,
    image: Any,
    question: str,
    human_answers: Optional[Sequence[str]] = None,
) -> str:
    """The untargeted ``answer`` for :func:`loss_fn`: the model's clean prediction.

    Runs ``vlm.answer(image, question)``, the same greedy decoding and prompt as
    evaluation, and returns the text **raw** (only the wrapper's ``.strip()``):
    no lowercasing or VQA normalization, so its tokens are the ones the model
    generates. Call it once per example before the attack loop, not per step.

    Args:
        vlm: a loaded wrapper (``src.models.load_model("qwen2.5-vl-3b")``).
            Pass ``vlm.model`` / ``vlm.processor`` to :func:`loss_fn`.
        image: the exact clean image the attack starts from, e.g. the
            ``(1,3,336,336)`` tensor in [0,1]. For an adaptive attack on a
            defended pipeline, pass the *defended* clean image, so the label is
            what the defended model answers.
        question: the VQA question, without the answering instruction.
        human_answers: optional VQA answers. If the clean prediction is empty,
            :func:`most_common_answer` of these is returned instead.

    The model is put in ``eval()`` for generation (the wrapper requires it) and
    its previous mode is restored afterwards, even on error.

    Raises ``ValueError`` if the prediction is empty and no usable
    ``human_answers`` are given.
    """
    model = vlm.model
    was_training = model.training
    try:
        model.eval()
        prediction = vlm.answer(image, question).strip()
    finally:
        model.train(was_training)
    if prediction:
        return prediction
    if human_answers is None:
        raise ValueError(
            "clean prediction is empty; pass human_answers to fall back to "
            "most_common_answer"
        )
    return most_common_answer(human_answers)


def _build_inputs(
    processor: Any, question: str, answer: str, height: int, width: int, score_end: bool
) -> Tuple[Dict[str, Any], Tensor]:
    """Processor outputs for ``prompt + answer + <|im_end|>`` and masked labels.

    ``height``/``width`` size the blank placeholder image. Returns
    ``(inputs, labels)``: ``inputs`` holds every processor output (including the
    placeholder's ``pixel_values``, which the caller must replace) and ``labels``
    is int64 ``(1, L)`` with ``-100`` on the prompt tokens and, unless
    ``score_end``, on the closing ``<|im_end|>``.

    Raises ``ValueError`` if the tokens of ``prompt + answer`` do not extend the
    prompt's token ids, or ``<|im_end|>`` does not add exactly one token to them.
    """
    messages = [{"role": "user", "content": [
        {"type": "image"},
        {"type": "text", "text": question_text(question)},  # shared with eval (#8)
    ]}]
    prompt = processor.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False
    )
    image = Image.new("RGB", (width, height))

    def encode(text: str) -> Any:
        return processor(text=[text], images=[image], return_tensors="pt")

    prompt_ids = encode(prompt)["input_ids"]
    answered_ids = encode(prompt + answer)["input_ids"]
    inputs = dict(encode(prompt + answer + END_OF_TURN).items())
    full_ids = inputs["input_ids"]
    n_prompt, n_answered = prompt_ids.shape[1], answered_ids.shape[1]
    if n_answered <= n_prompt or not torch.equal(answered_ids[:, :n_prompt], prompt_ids):
        raise ValueError(
            "tokenizer boundary check failed: the tokens of prompt + answer do not "
            f"start with the {n_prompt} prompt tokens, so labels cannot be masked"
        )
    if full_ids.shape[1] != n_answered + 1 or not torch.equal(
        full_ids[:, :n_answered], answered_ids
    ):
        raise ValueError(
            f"tokenizer boundary check failed: {END_OF_TURN} does not add exactly one "
            "token after prompt + answer"
        )
    labels = full_ids.clone()
    labels[:, :n_prompt] = IGNORE_INDEX
    if not score_end:
        labels[:, n_answered:] = IGNORE_INDEX
    return inputs, labels


def _check_arguments(model: Any, x: Tensor, answer: str, mode: str) -> None:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if not answer.strip():
        raise ValueError("answer must be a non-empty string")
    if x.ndim != 4 or x.shape[0] != 1 or x.shape[1] != 3:
        raise ValueError(f"expected x of shape (1,3,H,W), got {tuple(x.shape)}")
    if not x.is_floating_point():
        raise TypeError(f"expected floating x in [0,1], got {x.dtype}")
    if not x.requires_grad:
        raise ValueError("x must have requires_grad=True")
    low, high = x.detach().aminmax()
    if not (low.item() >= 0 and high.item() <= 1):  # also rejects NaN
        raise ValueError("x values must be finite and in [0,1]")
    if any(p.requires_grad for p in model.parameters()):
        raise ValueError("model parameters must be frozen: call model.requires_grad_(False)")


def loss_fn(
    model: Any,
    processor: Any,
    x: Tensor,
    question: str,
    answer: str,
    mode: str,
    *,
    defense: Optional[Callable[[Tensor], Tensor]] = None,
) -> Tuple[float, Tensor]:
    """Attack objective to **maximize** and its gradient w.r.t. the image.

    Args:
        model: loaded ``Qwen2_5_VLForConditionalGeneration`` with all parameters
            frozen. Not loaded here.
        processor: its processor, configured so an ``H x W`` image is not
            resized (``min_pixels = max_pixels = 336*336`` for 336x336 input).
        x: floating tensor ``(1,3,H,W)`` in [0,1] pixel space with
            ``requires_grad=True``; H and W multiples of 28.
        question: the VQA question, without the answering instruction.
        answer: the model's raw clean prediction from :func:`untargeted_label`
            (``"untargeted"``) or the target string (``"targeted"``).
        mode: ``"untargeted"`` or ``"targeted"``; see the module docstring.
        defense: optional callable ``(1,3,H,W) -> (1,3,H,W)`` applied in ``[0,1]``
            pixel space before :func:`to_qwen_inputs`. Its output must keep a
            gradient path to ``x``: wrap defenses that detach (JPEG, bit depth)
            in :class:`src.attacks.bpda.BPDADefense`.

    Returns:
        ``(loss, grad)``: ``loss`` is a Python float, ``+CE`` (untargeted) or
        ``-CE`` (targeted); ``grad`` is ``d loss / d x`` with ``x``'s shape,
        dtype and device. ``x.grad`` and parameter ``.grad`` are not touched.

    Side effects: gradient checkpointing (non-reentrant) is switched on if it is
    off, and stays on. HF only checkpoints in training mode, so the model is put
    in ``train()`` for this call (Qwen2.5-VL has no active dropout) and its
    previous mode is restored afterwards, even on error. If checkpointing was
    already on, it must be non-reentrant, or ``torch.autograd.grad`` fails.

    Raises ``ValueError``/``TypeError`` on invalid arguments, on a tokenizer
    boundary mismatch, if the processor's image grid or image placeholder
    count does not match ``x``, or if ``defense`` changes the image's shape,
    dtype or device, leaves [0, 1], or cuts the gradient path to ``x``.
    """
    _check_arguments(model, x, answer, mode)
    height, width = x.shape[-2:]
    image_processor = processor.image_processor

    with torch.enable_grad():
        model_in = x
        if defense is not None:
            name = type(getattr(defense, "__self__", defense)).__name__
            model_in = defense(x)
            if (
                not isinstance(model_in, Tensor)
                or (model_in.shape, model_in.dtype, model_in.device)
                != (x.shape, x.dtype, x.device)
            ):
                raise ValueError(
                    f"defense {name} must return a tensor with the shape, dtype and "
                    f"device of x ({tuple(x.shape)}, {x.dtype}, {x.device})"
                )
            if not model_in.requires_grad:
                raise ValueError(
                    f"defense {name} cut the gradient path to x; "
                    "wrap non-differentiable defenses (JPEG, bit depth) in BPDADefense"
                )
            low, high = model_in.detach().aminmax()
            if not (low.item() >= 0 and high.item() <= 1):
                raise ValueError(f"defense {name} returned values outside [0, 1]")
        pixel_values, grid_thw = to_qwen_inputs(
            model_in, image_processor.image_mean, image_processor.image_std
        )
        inputs, labels = _build_inputs(
            processor, question, answer, height, width, score_end=mode == "targeted"
        )

        expected_grid = grid_thw.tolist()
        processor_grid = inputs["image_grid_thw"].tolist()
        if processor_grid != expected_grid:
            raise ValueError(
                f"processor image_grid_thw {processor_grid} does not match x "
                f"({height}x{width} -> {expected_grid}); the processor would resize it"
            )
        expected_tokens = (height // (PATCH * MERGE)) * (width // (PATCH * MERGE))
        found_tokens = int((inputs["input_ids"] == model.config.image_token_id).sum())
        if found_tokens != expected_tokens:
            raise ValueError(
                f"expected {expected_tokens} image placeholder tokens for x, "
                f"found {found_tokens}"
            )

        device = model.device
        inputs = {
            key: value.to(device) if isinstance(value, Tensor) else value
            for key, value in inputs.items()
        }
        inputs["pixel_values"] = pixel_values.to(device=device, dtype=model.dtype)
        inputs["image_grid_thw"] = grid_thw.to(device)

        was_training = model.training
        try:
            # HF's current name for gradient checkpointing; the gradient_*
            # spellings are removed in transformers v6.
            if not model.is_activation_checkpointing:
                model.activation_checkpointing_enable(
                    activation_checkpointing_kwargs={"use_reentrant": False}
                )
            model.train()
            ce = model(**inputs, labels=labels.to(device), use_cache=False).loss
            objective = ce if mode == "untargeted" else -ce
            # Inside the try: checkpointed layers are recomputed during backward.
            (grad,) = torch.autograd.grad(objective, x, allow_unused=True)
        finally:
            model.train(was_training)
        if grad is None:  # only possible with a defense that ignores x
            raise ValueError(
                f"defense {type(getattr(defense, '__self__', defense)).__name__} "
                "output does not depend on x; "
                "no gradient reaches the image"
            )

    return float(objective.item()), grad.detach()
