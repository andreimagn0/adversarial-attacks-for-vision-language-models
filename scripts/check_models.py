"""Issue #8 sanity check: run one model wrapper on a few VQA v2 val examples.

Prints each answer next to the VQA majority answer and its VQA accuracy, flags
empty answers, prompt echo, and long answers, and reports generate peak memory
and median seconds per example (excluding the first, warm-up example). Run one
model per process.

Examples are the first N of the committed #3 manifest split (default: 10 ``dev``
examples of ``data/subset_vqav2.json``); fetch the images first with
``scripts/prepare_vqav2_subset.py --download-images``.

Usage (from the repo root, on a GPU session):
    uv run python -m scripts.check_models --model qwen2.5-vl-3b
    uv run python -m scripts.check_models --model llava-1.5-7b-4bit --n 50
"""

import argparse
from collections import Counter
import statistics
import time

import torch

from src.eval import load_vqav2_subset
from src.eval.vqa_metric import vqa_accuracy
from src.models import MODEL_NAMES, load_model

ECHO_MARKERS = ("answer the question", "single word or phrase", "user:", "assistant", "<image>")


def gb(nbytes: int) -> float:
    return nbytes / 1024**3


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


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="#8: run one model wrapper on the committed VQA v2 subset."
    )
    ap.add_argument("--model", required=True, choices=MODEL_NAMES)
    ap.add_argument("--manifest", default="data/subset_vqav2.json",
                    help="subset manifest (default: data/subset_vqav2.json)")
    ap.add_argument("--split", default="dev", choices=("dev", "eval"),
                    help="manifest split (default: dev)")
    ap.add_argument("--images-dir", default="data/images/val2014",
                    help="COCO val2014 images (default: data/images/val2014)")
    ap.add_argument("--n", type=int, default=10,
                    help="first N examples of the split (default: 10)")
    return ap.parse_args(argv)


def load_examples(args):
    """Open the manifest split and fail before any model loads if images are missing."""
    subset = load_vqav2_subset(args.manifest, args.images_dir, split=args.split, limit=args.n)
    missing = subset.missing_images()
    if missing:
        raise SystemExit(
            f"{len(missing)} image(s) missing from {args.images_dir} (first: {missing[0]}). "
            "Run: uv run python scripts/prepare_vqav2_subset.py --download-images"
        )
    return subset


def main(argv=None):
    args = parse_args(argv)
    subset = load_examples(args)

    assert torch.cuda.is_available(), "No CUDA device visible"
    print(f"torch {torch.__version__} | {torch.cuda.get_device_name(0)} | "
          f"total VRAM {gb(torch.cuda.get_device_properties(0).total_memory):.2f} GB")

    vlm = load_model(args.model)
    torch.cuda.synchronize()
    print(f"loaded {vlm!r}: allocated {gb(torch.cuda.memory_allocated()):.2f} GB")
    torch.cuda.reset_peak_memory_stats()

    times, accs, flagged = [], [], 0
    for i in range(len(subset)):
        image, question, answers = subset[i]
        qid = subset.get_metadata(i).question_id
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        answer = vlm.answer(image, question)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        accs.append(vqa_accuracy(answer, answers))
        f = flags(answer, question)
        flagged += bool(f)
        majority = Counter(answers).most_common(1)[0][0]
        print(f"[{i:02d}] qid={qid} | {question!r} -> {answer!r} "
              f"(gt {majority!r}, acc {accs[-1]:.2f}) {times[-1]:.2f}s {' '.join(f)}")

    peak = gb(torch.cuda.max_memory_allocated())
    steady = times[1:] if len(times) > 1 else times
    print(f"\n===== RESULTS: {args.model} (paste into issue #8) =====")
    print(f"GPU: {torch.cuda.get_device_name(0)} | torch {torch.__version__}")
    print(f"Examples: {len(times)} from {args.manifest} split={args.split}")
    print(f"Mean VQA accuracy: {statistics.mean(accs):.3f} (sanity check, not a reported number)")
    print(f"Peak memory generate (max_memory_allocated): {peak:.2f} GB")
    print(f"Seconds per example: {statistics.median(steady):.2f} s (median, excl. warm-up)")
    print(f"Flagged answers (empty/echo/long): {flagged}/{len(times)}")


if __name__ == "__main__":
    main()
