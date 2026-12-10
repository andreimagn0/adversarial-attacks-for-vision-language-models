"""Evaluate Qwen2.5-VL-7B-Instruct on clean+defense or transferred adversarial VQA v2 images.

For the undefended clean baseline (``--attack none --defense none``), use
``scripts/run_clean_baseline.py --model qwen2.5-vl-7b`` (or ``qwen2.5-vl-7b-4bit``).

Requires ~24 GB VRAM for bf16 (weights alone are ~16.6 GB), or pass
``--four-bit`` for 4-bit NF4 LLM inference with the vision tower kept in bf16.
Latency follows #23 rules: 3 warm-up runs followed by the median of 5
synchronized repetitions per example (defense + inference timed together),
scoring the first measured prediction.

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
from src.eval import ResultRow, VQAv2Subset, load_vqav2_subset, write_results
from src.eval.vqa_metric import normalize_answer, vqa_accuracy
from src.models.base import VLMWrapper, prepare_image
from src.models.qwen import load_qwen_7b, load_qwen_7b_4bit

WARMUP_RUNS = 3
TIMED_REPETITIONS = 5

_ALLOWED_DEFENSE_KEYS: dict[str, set[str]] = {
    "none": set(),
    "jpeg": {"quality"},
    "gaussian_blur": {"sigma"},
    "bit_depth": {"bits"},
    "random_resize_pad": {"scale_min", "scale_max", "target_size"},
}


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
    target_size = _require_int_param(params, "target_size", 336)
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
    seed: int = 42,
    max_examples: Optional[int] = None,
    warmup: int = WARMUP_RUNS,
    repetitions: int = TIMED_REPETITIONS,
) -> list[ResultRow]:
    """Run Qwen2.5-VL-7B evaluation across a VQA v2 subset and return ResultRows."""
    if attack == "none" and defense_name == "none":
        raise ValueError(
            "Undefended clean baseline (--attack none --defense none) belongs in "
            "scripts/run_clean_baseline.py --model " + wrapper.name
        )
    if adv_dir is not None and attack == "none":
        raise ValueError("--adv-dir requires a non-'none' --attack label")
    if adv_dir is None and attack != "none":
        raise ValueError("A non-'none' --attack requires --adv-dir")
    if attack != "none" and (eps <= 0.0 or steps <= 0):
        raise ValueError("Adversarial runs require --eps > 0 and --steps > 0")

    defense, effective_params = build_defense(
        defense_name, dict(defense_params or {}), seed=seed
    )
    limit = len(dataset) if max_examples is None else min(len(dataset), max_examples)
    if limit == 0:
        return []

    def _run_once(pixels: torch.Tensor, question: str) -> str:
        x_in = pixels if defense is None else defense.defend(pixels)
        return wrapper.answer(x_in, question)

    # 3 warm-up runs on the first example (matching src/eval/defense_costs.py).
    first_img, first_q, _ = dataset[0]
    first_pixels = prepare_image(first_img).unsqueeze(0)
    for _ in range(warmup):
        _run_once(first_pixels, first_q)
    _sync()

    norm_target = normalize_answer(target_str) if target_str is not None else None
    rows: list[ResultRow] = []

    for idx in range(limit):
        meta = dataset.get_metadata(idx)
        image, question, answers = dataset[idx]
        if adv_dir is not None:
            adv_path = _resolve_adv_image(adv_dir, meta.question_id)
            with Image.open(adv_path) as adv_img:
                image = adv_img.convert("RGB")

        pixels = prepare_image(image).unsqueeze(0)  # (1, 3, 336, 336) in [0, 1]
        latencies: list[float] = []
        first_prediction: Optional[str] = None
        for _ in range(repetitions):
            _sync()
            t0 = time.perf_counter()
            pred = _run_once(pixels, question)
            _sync()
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
        rows.append(
            ResultRow(
                example_id=str(meta.question_id),
                model=wrapper.name,
                vision_encoder=vision_encoder,
                attack=attack,
                eps=eps,
                steps=steps,
                defense=defense_name,
                defense_params=effective_params,
                adaptive=False,
                prediction=first_prediction,
                vqa_acc=acc,
                target_hit=target_hit,
                latency_ms=float(median(latencies)),
                seed=seed,
                target=target_str,
            )
        )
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
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument("--output", default="results/qwen7b.jsonl")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    params = parse_defense_params(args.defense_param)
    dataset = load_vqav2_subset(args.manifest, args.images_dir, split=args.split)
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
        adv_dir=Path(args.adv_dir) if args.adv_dir else None,
        seed=args.seed,
        max_examples=args.max_examples,
    )
    count = write_results(args.output, rows)
    print(f"Wrote {count} rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
