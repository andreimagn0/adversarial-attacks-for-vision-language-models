"""Issue #11: clean VQA accuracy and latency (no attack, no defense).

Runs one model on the fixed VQA v2 subset and appends one #10 result row per
example to a JSONL file. Load one model per process.

Timing follows the #23 rules (PR #54 ``measure_clean_condition``): ``--warmup``
untimed ``answer()`` calls on the first pending example, then for each example
``--repetitions`` (default 5) timed calls of ``synchronize()``, start timer,
``answer()``, ``synchronize()``, stop timer. ``latency_ms`` is their median and
the first measured prediction is scored. Image loading and canonicalization
happen before the timer; scoring and file I/O happen after it. Use the same
repetition count as any defended run the baseline is compared against.

The committed ``results/baseline/clean_*.jsonl`` files predate ``--repetitions``
and were timed with a single call per example (``--repetitions 1``). Their
accuracy is unaffected; re-run them before pairing their latency with
median-of-5 defended rows. Write the re-run to a fresh ``--output`` (or move the
old file away first): those files are the default output, and resuming into
them skips every ID. Rows do not record the repetition count, so never resume a
file with a different ``--repetitions`` than it was started with.

Resumable: if the output file exists, example IDs already in it are skipped.
The script refuses to append to a file holding rows from another model, seed,
or condition, or IDs outside the chosen split.

Usage (from the repo root, on a GPU session):
    uv run python -m scripts.run_clean_baseline --model qwen2.5-vl-3b --split dev --n 5 --output /tmp/smoke.jsonl
    uv run python -m scripts.run_clean_baseline --model qwen2.5-vl-3b
    uv run python -m scripts.run_clean_baseline --model llava-1.5-7b-4bit
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
import math
from pathlib import Path
import statistics
import time
from typing import Any, Optional

import torch
from PIL import Image

from scripts.check_models import ECHO_MARKERS
from src.eval import ResultRow, VQAExample, append_result, load_results, load_subset_manifest
from src.eval.vqa_metric import vqa_accuracy
from src.models import MODEL_NAMES
from src.models.preprocess import canonicalize

# Must match the vision_encoder values in tests/test_eval_and_aggregate.py.
VISION_ENCODERS = {
    "qwen2.5-vl-3b": "qwen2.5-vl",
    "qwen2.5-vl-7b": "qwen2.5-vl",
    "qwen2.5-vl-7b-4bit": "qwen2.5-vl",
    "llava-1.5-7b-4bit": "clip-vit-l-336",
}

DEFAULT_MANIFEST = "data/subset_vqav2.json"
DEFAULT_IMAGES_DIR = "data/images/val2014"


def clean_condition() -> dict[str, Any]:
    """Fixed fields of every clean, undefended row (CLAUDE.md conventions)."""
    return dict(attack="none", eps=0.0, steps=0, defense="none",
                defense_params={}, adaptive=False, target_hit=None)


def default_output(model: str) -> Path:
    return Path("results/baseline") / f"clean_{model}.jsonl"


def load_image_tensor(path: str | Path) -> torch.Tensor:
    """Image file -> canonical float tensor ``(1, 3, 336, 336)`` in [0, 1]."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Missing image {path}. Run scripts/prepare_vqav2_subset.py --download-images."
        )
    with Image.open(path) as img:
        return canonicalize(img).float().div(255)[None]


def existing_example_ids(
    path: str | Path,
    *,
    model: str,
    vision_encoder: str,
    seed: int,
    allowed_ids: Optional[Iterable[str]] = None,
) -> set[str]:
    """Return example IDs already in ``path``, refusing files we must not append to.

    Raises ``ValueError`` if a row belongs to another model, encoder, seed, or a
    non-clean condition, if an ID repeats, or if an ID is not in ``allowed_ids``
    (e.g. dev rows in an eval file).
    """
    path = Path(path)
    if not path.exists():
        return set()
    allowed = None if allowed_ids is None else set(allowed_ids)
    expected = dict(model=model, vision_encoder=vision_encoder, seed=seed, **clean_condition())
    seen: set[str] = set()
    for row in load_results([path]):
        data = row.to_dict()
        mismatched = {k: data[k] for k, v in expected.items() if data[k] != v}
        if mismatched:
            raise ValueError(
                f"{path} has a row for example {row.example_id} that does not match this "
                f"run ({mismatched} vs {model}/{vision_encoder}/seed {seed}, clean). "
                "Use a different --output."
            )
        if row.example_id in seen:
            raise ValueError(f"{path} has duplicate example_id {row.example_id!r}")
        if allowed is not None and row.example_id not in allowed:
            raise ValueError(
                f"{path} has example_id {row.example_id!r}, which is not in the selected "
                "split. Use a different --output."
            )
        seen.add(row.example_id)
    return seen


def run_clean_baseline(
    examples: Sequence[VQAExample],
    predict: Callable[[torch.Tensor, str], str],
    *,
    load_image: Callable[[VQAExample], torch.Tensor],
    model: str,
    vision_encoder: str,
    seed: int,
    output: str | Path,
    synchronize: Callable[[], None],
    score: Callable[[str, Sequence[str]], float] = vqa_accuracy,
    warmup: int = 3,
    repetitions: int = 5,
    clock: Callable[[], float] = time.perf_counter,
    skip_ids: Iterable[str] = (),
) -> list[dict[str, Any]]:
    """Time and score each example not in ``skip_ids``; append and return new rows.

    ``predict`` is the wrapper's ``answer``. Rows are appended as they are
    produced, so a killed run keeps everything finished so far.
    """
    if type(warmup) is not int or warmup < 1:
        raise ValueError("warmup must be a positive integer")
    if type(repetitions) is not int or repetitions < 1:
        raise ValueError("repetitions must be a positive integer")
    skip = set(skip_ids)
    pending = [ex for ex in examples if str(ex.question_id) not in skip]
    if not pending:
        return []

    def run(image: torch.Tensor, question: str) -> str:
        prediction = predict(image, question)
        if not isinstance(prediction, str):
            raise ValueError("prediction must be a string")
        return prediction

    # Exclude first-use initialization (CUDA kernels, caches) from timings.
    first_image = load_image(pending[0])
    for _ in range(warmup):
        run(first_image, pending[0].question)
    synchronize()

    rows = []
    for i, ex in enumerate(pending):
        image = first_image if i == 0 else load_image(ex)
        # CUDA runs asynchronously: sync on both sides so the timer covers this
        # example's inference and nothing queued before it.
        latencies = []
        prediction = None
        for _ in range(repetitions):
            synchronize()
            start = clock()
            measured = run(image, ex.question)
            synchronize()
            latencies.append((clock() - start) * 1000)
            if prediction is None:
                prediction = measured
        latency_ms = statistics.median(latencies)
        # Scoring and I/O are evaluation overhead, kept outside the timer.
        record = ResultRow(example_id=str(ex.question_id), model=model,
                           vision_encoder=vision_encoder, prediction=prediction,
                           vqa_acc=float(score(prediction, ex.answers)),
                           latency_ms=latency_ms, seed=seed, **clean_condition())
        append_result(output, record)
        rows.append(record.to_dict())
    return rows


def answer_flags(prediction: str, question: str) -> list[str]:
    """``EMPTY`` and/or ``ECHO`` (prompt text or the question in the answer)."""
    out = []
    low = prediction.lower()
    if not prediction.strip():
        out.append("EMPTY")
    question = question.strip().lower()
    if any(m in low for m in ECHO_MARKERS) or (question and question in low):
        out.append("ECHO")
    return out


@dataclass(frozen=True)
class BaselineSummary:
    n: int
    mean_vqa_acc: float
    median_latency_ms: float
    p90_latency_ms: float
    flagged: dict[str, list[str]]  # example_id -> flags


def summarize(rows: Sequence[Any], questions: dict[str, str]) -> BaselineSummary:
    """Summarize ``ResultRow``s (or dicts) from one baseline file."""
    if not rows:
        raise ValueError("no rows to summarize")
    rows = [r.to_dict() if hasattr(r, "to_dict") else r for r in rows]
    latencies = sorted(r["latency_ms"] for r in rows)
    # Nearest-rank p90: an observed latency, no interpolation.
    p90 = latencies[max(0, math.ceil(0.9 * len(latencies)) - 1)]
    flagged = {}
    for r in rows:
        f = answer_flags(r["prediction"], questions.get(r["example_id"], ""))
        if f:
            flagged[r["example_id"]] = f
    return BaselineSummary(
        n=len(rows),
        mean_vqa_acc=statistics.fmean(r["vqa_acc"] for r in rows),
        median_latency_ms=statistics.median(latencies),
        p90_latency_ms=p90,
        flagged=flagged,
    )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Clean VQA accuracy and latency (no attack, no defense) for one model.",
    )
    ap.add_argument("--model", required=True, choices=MODEL_NAMES)
    ap.add_argument("--split", default="eval", choices=("dev", "eval"),
                    help="subset split (default: eval; use dev for debugging)")
    ap.add_argument("--n", type=int, default=None,
                    help="only the first N examples of the split (default: all)")
    ap.add_argument("--seed", type=int, default=0,
                    help="seed passed to load_model and written to each row (default: 0)")
    ap.add_argument("--output", type=Path, default=None,
                    help="JSONL output (default: results/baseline/clean_<model>.jsonl)")
    ap.add_argument("--warmup", type=int, default=3,
                    help="untimed answer() calls on the first example (default: 3)")
    ap.add_argument("--repetitions", type=int, default=5,
                    help="timed answer() calls per example; latency_ms is their median (default: 5)")
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST)
    ap.add_argument("--images-dir", default=DEFAULT_IMAGES_DIR)
    args = ap.parse_args(argv)
    if args.n is not None and args.n < 1:
        ap.error("--n must be positive")
    if args.warmup < 1:
        ap.error("--warmup must be positive")
    if args.repetitions < 1:
        ap.error("--repetitions must be positive")
    if args.output is None:
        args.output = default_output(args.model)
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    vision_encoder = VISION_ENCODERS[args.model]
    split_examples = load_subset_manifest(args.manifest, split=args.split)
    examples = split_examples[: args.n] if args.n else split_examples
    images_dir = Path(args.images_dir)

    # Fail before loading weights if the file cannot be resumed or images are missing.
    done = existing_example_ids(
        args.output, model=args.model, vision_encoder=vision_encoder, seed=args.seed,
        allowed_ids=[str(ex.question_id) for ex in split_examples],
    )
    missing = [ex.image_filename for ex in examples if not (images_dir / ex.image_filename).exists()]
    if missing:
        raise SystemExit(
            f"{len(missing)} images missing from {images_dir} (e.g. {missing[0]}). "
            "Run: uv run python scripts/prepare_vqav2_subset.py --download-images"
        )

    import transformers

    from src.models import load_model

    assert torch.cuda.is_available(), "No CUDA device visible"
    print(f"torch {torch.__version__} | transformers {transformers.__version__} | "
          f"{torch.cuda.get_device_name(0)}")
    pending = sum(str(ex.question_id) not in done for ex in examples)
    print(f"{args.model} on {args.split}: {len(examples)} examples, {len(done)} already in "
          f"{args.output}, {pending} to run")

    if pending:
        vlm = load_model(args.model, seed=args.seed)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        new_rows = run_clean_baseline(
            examples,
            vlm.answer,
            load_image=lambda ex: load_image_tensor(images_dir / ex.image_filename),
            model=args.model,
            vision_encoder=vision_encoder,
            seed=args.seed,
            output=args.output,
            synchronize=torch.cuda.synchronize,
            warmup=args.warmup,
            repetitions=args.repetitions,
            skip_ids=done,
        )
        print(f"wrote {len(new_rows)} rows")
        peak = f"{torch.cuda.max_memory_allocated() / 1024**3:.2f} GB"
    else:
        peak = "n/a (nothing run in this process)"

    rows = load_results([args.output])
    summary = summarize(rows, {str(ex.question_id): ex.question for ex in split_examples})
    print(f"\n===== CLEAN BASELINE: {args.model} =====")
    print(f"GPU: {torch.cuda.get_device_name(0)} | torch {torch.__version__} | "
          f"transformers {transformers.__version__}")
    print(f"File: {args.output} | split {args.split} | seed {args.seed}")
    print(f"N: {summary.n} rows in file (expected {len(examples)})")
    print(f"Mean VQA accuracy: {summary.mean_vqa_acc:.4f}")
    print(f"Latency: median {summary.median_latency_ms:.1f} ms | p90 {summary.p90_latency_ms:.1f} ms")
    print(f"Peak GPU memory during inference (max_memory_allocated): {peak}")
    print(f"Flagged predictions (empty/echo): {len(summary.flagged)}/{summary.n}")
    for example_id, f in summary.flagged.items():
        print(f"  {example_id}: {' '.join(f)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
