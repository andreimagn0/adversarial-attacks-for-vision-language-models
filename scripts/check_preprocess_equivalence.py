"""Issue #12 equivalence check: stock processor path vs differentiable wrapper path.

For each example the canonical 336x336 image goes into the model twice, with the
same prompt tokens:
  (a) the stock HF image processor (PIL image, its own resize/rescale/normalize);
  (b) the torch path used by attacks (``to_qwen_inputs`` / ``to_clip_inputs``).
It reports the largest ``pixel_values`` difference and whether the greedy answers
are identical.

Needs the #8 wrappers (``src.models.load_model``) and a GPU. Until the #3 dev
split lands, examples are the first N rows of VQA v2 val, streamed from the
Hugging Face Hub (same stand-in as ``scripts/check_models.py``). Run one model
per process, from the repo root:

    uv run python -m scripts.check_preprocess_equivalence --model qwen2.5-vl-3b
    uv run python -m scripts.check_preprocess_equivalence --model llava-1.5-7b-4bit
"""

import argparse

import torch
from PIL import Image

from src.models.preprocess import canonicalize, to_clip_inputs, to_qwen_inputs

MODELS = ("qwen2.5-vl-3b", "llava-1.5-7b-4bit")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--dataset", default="lmms-lab/VQAv2")
    ap.add_argument("--split", default="validation")
    args = ap.parse_args()

    from datasets import load_dataset

    try:
        from src.models import MAX_NEW_TOKENS, load_model
    except ImportError as e:
        raise SystemExit("needs the #8 model wrappers (src.models.load_model)") from e

    assert torch.cuda.is_available(), "No CUDA device visible"
    vlm = load_model(args.model)
    ip = vlm.processor.image_processor
    tokenizer = vlm.processor.tokenizer
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    def answer(inputs):
        with torch.inference_mode():
            out = vlm.model.generate(
                **inputs, do_sample=False, max_new_tokens=MAX_NEW_TOKENS,
                temperature=None, top_p=None, top_k=None, pad_token_id=pad_id,
            )
        new = out[:, inputs["input_ids"].shape[1]:]
        return vlm.processor.batch_decode(new, skip_special_tokens=True)[0].strip()

    agree = total = 0
    worst = 0.0
    rows = load_dataset(args.dataset, split=args.split, streaming=True)
    for row in rows.take(args.n):
        u8 = canonicalize(row["image"])
        x = u8.float().div(255)
        stock = ip(images=[Image.fromarray(u8.permute(1, 2, 0).numpy())], return_tensors="pt")
        if args.model.startswith("qwen"):
            wrapped, grid = to_qwen_inputs(x[None], ip.image_mean, ip.image_std)
            assert grid.tolist() == stock["image_grid_thw"].tolist(), "grid mismatch"
        else:
            wrapped = to_clip_inputs(x[None], ip.image_mean, ip.image_std)
        worst = max(worst, (wrapped - stock["pixel_values"].float()).abs().max().item())

        base = dict(vlm.build_inputs(x, row["question"]).to(vlm.device, dtype=vlm.model.dtype))
        like = base["pixel_values"]
        a, b = (
            answer(dict(base, pixel_values=pv.to(device=like.device, dtype=like.dtype)))
            for pv in (stock["pixel_values"], wrapped)
        )
        agree += a == b
        total += 1
        if a != b:
            print(f"MISMATCH qid={row['question_id']}: processor {a!r} vs wrapper {b!r}")

    print(f"===== #12 equivalence: {args.model} =====")
    print(f"Examples: {total} from {args.dataset}:{args.split} (first rows, streamed)")
    print(f"Max |pixel_values| difference: {worst:.2e}")
    print(f"Identical answers: {agree}/{total}")


if __name__ == "__main__":
    main()
