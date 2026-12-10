"""Evaluate Qwen2.5-VL-7B-Instruct on clean+defense or transferred adversarial VQA v2 images.

For the undefended clean baseline (``--attack none --defense none``), use
``scripts/run_clean_baseline.py --model qwen2.5-vl-7b`` (or ``qwen2.5-vl-7b-4bit``).

Requires ~24 GB VRAM for bf16 (weights alone are ~16.6 GB), or pass
``--four-bit`` for 4-bit NF4 LLM inference with the vision tower kept in bf16.
Latency follows #23 rules: ``--warmup`` (default 3) untimed runs on the first
pending example, then the median of ``--repetitions`` (default 5) synchronized
repetitions per example (defense + inference timed together), scoring the first
measured prediction. Use the same ``--repetitions`` as the clean baseline it is
compared against. Transfer runs whose latency is not analyzed may pass
``--repetitions 1`` to cut compute roughly fivefold.

Rows are appended to ``--output`` as each example finishes. Re-running the same
command resumes: example IDs already in the file are skipped. The script refuses
to append to a file that holds rows from a different condition or split. Rows do
not record ``--warmup``/``--repetitions``, so resume with the same values.

``random_resize_pad`` is reseeded before each example's first timed call with a
seed derived from ``--seed`` and the question ID, so the scored transform does
not depend on warm-up/repetition counts or on where a resumed run restarted.
The default ``--seed`` is 0, matching ``run_clean_baseline.py``, so defended
rows pair with the clean baseline in ``src/eval/defense_costs.analyze_costs``.

Usage (from repository root, on a GPU node):
    # Clean + JPEG defense on eval split:
    python3 scripts/eval_qwen7b.py --defense jpeg --defense-param quality=75 \\
        --output results/qwen7b_clean_jpeg75.jsonl

    # Transfer evaluation on saved spectral/ensemble PNGs with JPEG defense:
    python3 scripts/eval_qwen7b.py --adv-dir results/adv_spectral --attack clip_spectral \\
        --eps 0.031372549 --steps 50 --vision-encoder openai/clip-vit-large-patch14-336 \\
        --defense jpeg --defense-param quality=75 --output results/qwen7b_spectral_jpeg.jsonl
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path
from statistics import median
import sys
import time
from typing import Any, Optional, Sequence

from PIL import Image
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.defenses import (
    BitDepthDefense,
    Defense,
    GaussianBlurDefense,
    JPEGDefense,
    RandomResizePadDefense,
)
from src.eval import (
    ResultRow,
    VQAv2Subset,
    append_result,
    load_results,
    load_vqav2_subset,
)
from src.eval.vqa_metric import normalize_answer, vqa_accuracy
from src.models.base import SIDE, VLMWrapper, prepare_image
from src.models.qwen import NAME_7B, NAME_7B_4BIT, load_qwen_7b, load_qwen_7b_4bit

WARMUP_RUNS = 3
TIMED_REPETITIONS = 5

_ALLOWED_DEFENSE_KEYS: dict[str, set[str]] = {
    "none": set(),
    "jpeg": {"quality"},
    "gaussian_blur": {"sigma"},
    "bit_depth": {"bits"},
    "random_resize_pad": {"scale_min", "scale_max", "target_size"},
}

# Row fields that identify one run condition; a resumed file must match all of them.
_CONDITION_FIELDS = (
    "model", "vision_encoder", "attack", "eps", "steps", "defense",
    "defense_params", "adaptive", "seed", "target",
)


def _require_int_param(params: dict[str, Any], key: str, default: int) -> int:
    if key not in params:
        return default
    val = params[key]
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"Defense parameter {key!r} must be an integer, got {val!r}")
    return val


def build_defense(
    name: str,
    params: dict[str, Any],
    seed: int,
) -> tuple[Optional[Defense], dict[str, Any]]:
    """Instantiate a pixel-space defense and return ``(defense, effective_params)``."""
    if name not in _ALLOWED_DEFENSE_KEYS:
        raise ValueError(f"Unsupported defense: {name!r}")

    unknown = sorted(set(params) - _ALLOWED_DEFENSE_KEYS[name])
    if unknown:
        raise ValueError(
            f"Unsupported defense_params for {name!r}: {', '.join(unknown)}"
        )

    if name == "none":
        return None, {}
    if name == "jpeg":
        quality = _require_int_param(params, "quality", 75)
        return JPEGDefense(quality=quality), {"quality": quality}
    if name == "gaussian_blur":
        val = params.get("sigma", 1.0)
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(f"Defense parameter 'sigma' must be numeric, got {val!r}")
        sigma = float(val)
        return GaussianBlurDefense(sigma=sigma), {"sigma": sigma}
    if name == "bit_depth":
        bits = _require_int_param(params, "bits", 4)
        return BitDepthDefense(bits=bits), {"bits": bits}

    scale_min_val = params.get("scale_min", 0.9)
    scale_max_val = params.get("scale_max", 1.1)
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in (scale_min_val, scale_max_val)):
        raise ValueError("scale_min and scale_max must be numeric")
    scale_min = float(scale_min_val)
    scale_max = float(scale_max_val)
    target_size = _require_int_param(params, "target_size", SIDE)
    if target_size != SIDE:
        # The wrappers only accept SIDE x SIDE tensors; fail before loading weights.
        raise ValueError(f"random_resize_pad target_size must be {SIDE}, got {target_size}")
    defense = RandomResizePadDefense(
        scale_range=(scale_min, scale_max),
        target_size=target_size,
        seed=seed,
    )
    return defense, {
        "scale_min": scale_min,
        "scale_max": scale_max,
        "target_size": target_size,
    }


def parse_defense_params(raw_items: Sequence[str]) -> dict[str, Any]:
    """Parse ``key=value`` strings into typed defense parameter values."""
    parsed: dict[str, Any] = {}
    for item in raw_items:
        if "=" not in item:
            raise ValueError(f"Expected key=value for --defense-param, got {item!r}")
        key, raw_val = item.split("=", 1)
        key = key.strip()
        raw_val = raw_val.strip()
        try:
            parsed[key] = int(raw_val)
            continue
        except ValueError:
            pass
        try:
            parsed[key] = float(raw_val)
            continue
        except ValueError:
            parsed[key] = raw_val
    return parsed


def validate_run(
    *,
    attack: str,
    eps: float,
    steps: int,
    defense_name: str,
    target_str: Optional[str],
    adv_dir: Optional[Path],
    warmup: int,
    repetitions: int,
    model_name: str,
) -> None:
    """Reject run configurations that would log misleading rows."""
    if attack == "none" and defense_name == "none":
        raise ValueError(
            "Undefended clean baseline (--attack none --defense none) belongs in "
            "scripts/run_clean_baseline.py --model " + model_name
        )
    if adv_dir is not None and attack == "none":
        raise ValueError("--adv-dir requires a non-'none' --attack label")
    if adv_dir is None and attack != "none":
        raise ValueError("A non-'none' --attack requires --adv-dir")
    if attack != "none" and (eps <= 0.0 or steps <= 0):
        raise ValueError("Adversarial runs require --eps > 0 and --steps > 0")
    if attack == "none" and (eps != 0.0 or steps != 0):
        raise ValueError("Clean runs (--attack none) require --eps 0 and --steps 0")
    if attack == "none" and target_str is not None:
        # Clean rows must have target_hit=None (src/eval/defense_costs.py rejects others).
        raise ValueError("--target is only valid for adversarial runs")
    if adv_dir is not None and not adv_dir.is_dir():
        raise FileNotFoundError(f"--adv-dir {adv_dir} is not a directory")
    if type(warmup) is not int or warmup < 1:
        raise ValueError("warmup must be a positive integer")
    if type(repetitions) is not int or repetitions < 1:
        raise ValueError("repetitions must be a positive integer")


def run_condition(
    *,
    model: str,
    vision_encoder: str,
    attack: str,
    eps: float,
    steps: int,
    defense_name: str,
    effective_params: dict[str, Any],
    seed: int,
    target_str: Optional[str],
) -> dict[str, Any]:
    """The row fields shared by every example of one run (see ``_CONDITION_FIELDS``)."""
    return dict(
        model=model, vision_encoder=vision_encoder, attack=attack, eps=eps,
        steps=steps, defense=defense_name, defense_params=effective_params,
        adaptive=False, seed=seed, target=target_str,
    )


def existing_example_ids(
    path: Path,
    expected: dict[str, Any],
    allowed_ids: Optional[set[str]] = None,
) -> set[str]:
    """Return example IDs already in ``path``.

    Raises if any row is from another condition, repeats an ID, or (with
    ``allowed_ids``) has an ID outside the selected split.
    """
    if not path.exists():
        return set()
    seen: set[str] = set()
    for row in load_results([path]):
        data = row.to_dict()
        mismatched = {k: data.get(k) for k in _CONDITION_FIELDS if data.get(k) != expected[k]}
        if mismatched:
            raise ValueError(
                f"{path} has a row for example {row.example_id} from a different condition "
                f"({mismatched}). Use a different --output."
            )
        if row.example_id in seen:
            raise ValueError(f"{path} has duplicate example_id {row.example_id!r}")
        if allowed_ids is not None and row.example_id not in allowed_ids:
            raise ValueError(
                f"{path} has example_id {row.example_id!r}, which is not in the selected "
                "split. Use a different --output."
            )
        seen.add(row.example_id)
    return seen


def split_ids(dataset: VQAv2Subset) -> set[str]:
    """All question IDs of the loaded split, as row ``example_id`` strings."""
    return {str(dataset.get_metadata(i).question_id) for i in range(len(dataset))}


def example_seed(seed: int, question_id: int) -> int:
    """Per-example RNG seed for stochastic defenses; unique for question IDs < 1e10."""
    return seed * 10**10 + question_id


def _resolve_adv_image(adv_dir: Path, question_id: int) -> Path:
    path = adv_dir / f"{question_id}.png"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing adversarial PNG {path} for question_id={question_id}"
        )
    return path


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def evaluate_subset(
    wrapper: VLMWrapper,
    dataset: VQAv2Subset,
    *,
    attack: str = "none",
    eps: float = 0.0,
    steps: int = 0,
    vision_encoder: str = "qwen2.5-vl",
    defense_name: str = "none",
    defense_params: Optional[dict[str, Any]] = None,
    target_str: Optional[str] = None,
    adv_dir: Optional[Path] = None,
    seed: int = 0,
    max_examples: Optional[int] = None,
    warmup: int = WARMUP_RUNS,
    repetitions: int = TIMED_REPETITIONS,
    output: Optional[Path] = None,
    synchronize: Callable[[], None] = _sync,
) -> list[ResultRow]:
    """Run Qwen2.5-VL-7B evaluation across a VQA v2 subset and return the new ResultRows.

    With ``output``, each row is appended as soon as it is produced and example
    IDs already in the file are skipped, so a killed run can be resumed.
    """
    validate_run(
        attack=attack, eps=eps, steps=steps, defense_name=defense_name,
        target_str=target_str, adv_dir=adv_dir, warmup=warmup,
        repetitions=repetitions, model_name=wrapper.name,
    )
    defense, effective_params = build_defense(
        defense_name, dict(defense_params or {}), seed=seed
    )
    condition = run_condition(
        model=wrapper.name, vision_encoder=vision_encoder, attack=attack, eps=eps,
        steps=steps, defense_name=defense_name, effective_params=effective_params,
        seed=seed, target_str=target_str,
    )
    done = (
        existing_example_ids(output, condition, split_ids(dataset))
        if output is not None
        else set()
    )

    limit = len(dataset) if max_examples is None else min(len(dataset), max_examples)
    pending = [
        idx for idx in range(limit)
        if str(dataset.get_metadata(idx).question_id) not in done
    ]
    if not pending:
        return []

    def _load(idx: int) -> tuple[torch.Tensor, str, list[str]]:
        meta = dataset.get_metadata(idx)
        if adv_dir is None:
            image, question, answers = dataset[idx]
        else:
            # Evaluate the saved adversarial pixels; the clean image is not needed.
            with Image.open(_resolve_adv_image(adv_dir, meta.question_id)) as adv_img:
                image = adv_img.convert("RGB")
            question, answers = meta.question, list(meta.answers)
        return prepare_image(image).unsqueeze(0), question, answers  # (1, 3, 336, 336)

    def _run_once(pixels: torch.Tensor, question: str) -> str:
        x_in = pixels if defense is None else defense.defend(pixels)
        return wrapper.answer(x_in, question)

    # Warm-up on the first pending example (matching src/eval/defense_costs.py).
    first = _load(pending[0])
    for _ in range(warmup):
        _run_once(first[0], first[1])
    synchronize()

    norm_target = normalize_answer(target_str) if target_str is not None else None
    rows: list[ResultRow] = []

    for i, idx in enumerate(pending):
        pixels, question, answers = first if i == 0 else _load(idx)
        question_id = dataset.get_metadata(idx).question_id
        if isinstance(defense, RandomResizePadDefense):
            # Fix the scored (first timed) draw per example; outside the timer.
            defense.reset_seed(example_seed(seed, question_id))
        latencies: list[float] = []
        first_prediction: Optional[str] = None
        for _ in range(repetitions):
            synchronize()
            t0 = time.perf_counter()
            pred = _run_once(pixels, question)
            synchronize()
            latencies.append((time.perf_counter() - t0) * 1000.0)
            if first_prediction is None:
                first_prediction = pred

        assert first_prediction is not None
        acc = vqa_accuracy(first_prediction, answers)
        target_hit = (
            normalize_answer(first_prediction) == norm_target
            if norm_target is not None
            else None
        )
        row = ResultRow(
            example_id=str(question_id),
            prediction=first_prediction,
            vqa_acc=acc,
            target_hit=target_hit,
            latency_ms=float(median(latencies)),
            **condition,
        )
        if output is not None:
            append_result(output, row)
        rows.append(row)
    return rows


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Qwen2.5-VL-7B-Instruct on clean+defense or transferred VQA v2 images."
    )
    parser.add_argument("--manifest", default="data/subset_vqav2.json")
    parser.add_argument("--images-dir", default="data/images/val2014")
    parser.add_argument("--split", choices=("dev", "eval"), default="eval")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--four-bit", action="store_true")
    parser.add_argument("--attack", default="none")
    parser.add_argument("--eps", type=float, default=0.0)
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--vision-encoder", default="qwen2.5-vl")
    parser.add_argument(
        "--defense",
        choices=("none", "jpeg", "gaussian_blur", "bit_depth", "random_resize_pad"),
        default="none",
    )
    parser.add_argument("--defense-param", action="append", default=[])
    parser.add_argument("--target", default=None)
    parser.add_argument("--adv-dir", default=None)
    parser.add_argument("--seed", type=int, default=0,
                        help="run seed written to each row (default: 0, as run_clean_baseline.py)")
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=WARMUP_RUNS,
                        help=f"untimed runs on the first pending example (default: {WARMUP_RUNS})")
    parser.add_argument("--repetitions", type=int, default=TIMED_REPETITIONS,
                        help=f"timed runs per example; latency is their median (default: {TIMED_REPETITIONS})")
    parser.add_argument("--output", required=True, type=Path,
                        help="JSONL output; rows are appended and existing IDs are skipped")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    params = parse_defense_params(args.defense_param)
    adv_dir = Path(args.adv_dir) if args.adv_dir else None
    model_name = NAME_7B_4BIT if args.four_bit else NAME_7B

    # Fail on bad arguments before spending minutes loading 7B weights.
    validate_run(
        attack=args.attack, eps=args.eps, steps=args.steps, defense_name=args.defense,
        target_str=args.target, adv_dir=adv_dir, warmup=args.warmup,
        repetitions=args.repetitions, model_name=model_name,
    )
    _, effective_params = build_defense(args.defense, dict(params), seed=args.seed)
    dataset = load_vqav2_subset(args.manifest, args.images_dir, split=args.split)
    existing_example_ids(args.output, run_condition(
        model=model_name, vision_encoder=args.vision_encoder, attack=args.attack,
        eps=args.eps, steps=args.steps, defense_name=args.defense,
        effective_params=effective_params, seed=args.seed, target_str=args.target,
    ), split_ids(dataset))
    wrapper = (
        load_qwen_7b_4bit(device=args.device, seed=args.seed)
        if args.four_bit
        else load_qwen_7b(device=args.device, seed=args.seed)
    )
    rows = evaluate_subset(
        wrapper,
        dataset,
        attack=args.attack,
        eps=args.eps,
        steps=args.steps,
        vision_encoder=args.vision_encoder,
        defense_name=args.defense,
        defense_params=params,
        target_str=args.target,
        adv_dir=adv_dir,
        seed=args.seed,
        max_examples=args.max_examples,
        warmup=args.warmup,
        repetitions=args.repetitions,
        output=args.output,
    )
    print(f"Appended {len(rows)} rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
