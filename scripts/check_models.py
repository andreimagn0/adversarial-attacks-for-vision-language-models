"""Issue #8 sanity check: run one model wrapper on a few VQA v2 val examples.

Prints each answer next to the VQA majority answer, flags empty answers, prompt
echo, and long answers, and reports generate peak memory and median seconds per
example (excluding the first, warm-up example). Run one model per process.

Until the #3 dev split lands, examples are the first N rows of VQA v2 val,
streamed from the Hugging Face Hub (no full download). This is not the #3 split.

Usage (from the repo root, on a GPU session):
    uv run python -m scripts.check_models --model qwen2.5-vl-3b
    uv run python -m scripts.check_models --model llava-1.5-7b-4bit --n 10

Consecutive VQA v2 rows share images (several questions per image).
"""

import argparse
import statistics
import time

import torch

from src.models import MODEL_NAMES, load_model

ECHO_MARKERS = ("answer the question", "single word or phrase", "user:", "assistant", "<image>")


def gb(nbytes: int) -> float:
    return nbytes / 1024**3


def stream_examples(dataset: str, split: str, n: int):
    from datasets import load_dataset

    rows = load_dataset(dataset, split=split, streaming=True)
    for row in rows.take(n):
        yield row


def flags(answer: str, question: str) -> list[str]:
    out = []
    low = answer.lower()
    if not answer:
        out.append("EMPTY")
    if any(m in low for m in ECHO_MARKERS) or question.lower() in low:
        out.append("ECHO")
    if len(answer.split()) > 5:
        out.append("LONG")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=MODEL_NAMES)
    ap.add_argument("--n", type=int, default=10, help="number of examples")
    ap.add_argument("--dataset", default="lmms-lab/VQAv2")
    ap.add_argument("--split", default="validation")
    args = ap.parse_args()

    assert torch.cuda.is_available(), "No CUDA device visible"
    print(f"torch {torch.__version__} | {torch.cuda.get_device_name(0)} | "
          f"total VRAM {gb(torch.cuda.get_device_properties(0).total_memory):.2f} GB")

    vlm = load_model(args.model)
    torch.cuda.synchronize()
    print(f"loaded {vlm!r}: allocated {gb(torch.cuda.memory_allocated()):.2f} GB")
    torch.cuda.reset_peak_memory_stats()

    times, flagged = [], 0
    for i, ex in enumerate(stream_examples(args.dataset, args.split, args.n)):
        question = ex["question"]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        answer = vlm.answer(ex["image"], question)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        f = flags(answer, question)
        flagged += bool(f)
        print(f"[{i:02d}] qid={ex['question_id']} | {question!r} -> {answer!r} "
              f"(gt {ex['multiple_choice_answer']!r}) {times[-1]:.2f}s {' '.join(f)}")

    peak = gb(torch.cuda.max_memory_allocated())
    steady = times[1:] if len(times) > 1 else times
    print(f"\n===== RESULTS: {args.model} (paste into issue #8) =====")
    print(f"GPU: {torch.cuda.get_device_name(0)} | torch {torch.__version__}")
    print(f"Examples: {len(times)} from {args.dataset}:{args.split} (first rows, streamed)")
    print(f"Peak memory generate (max_memory_allocated): {peak:.2f} GB")
    print(f"Seconds per example: {statistics.median(steady):.2f} s (median, excl. warm-up)")
    print(f"Flagged answers (empty/echo/long): {flagged}/{len(times)}")


if __name__ == "__main__":
    main()
