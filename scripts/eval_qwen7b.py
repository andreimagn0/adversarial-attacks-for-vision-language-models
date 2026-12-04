"""Evaluate Qwen2.5-VL-7B-Instruct on clean or transferred adversarial VQA v2 images.

Usage (from repository root, on a GPU node with >=16 GB VRAM or 4-bit mode):
    # Clean baseline on eval split:
    python3 scripts/eval_qwen7b.py --output results/qwen7b_clean.jsonl

    # Transfer evaluation on saved spectral/ensemble PNGs with JPEG defense:
    python3 scripts/eval_qwen7b.py --adv-dir results/adv_spectral --attack clip_spectral \\
        --eps 0.031372549 --steps 50 --vision-encoder openai/clip-vit-large-patch14-336 \\
        --defense jpeg --defense-param quality=75 --output results/qwen7b_spectral_jpeg.jsonl
"""

from __future__ import annotations

import argparse
from pathlib import Path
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
from src.models.qwen import load_qwen_7b


def build_defense(
    name: str,
    params: dict[str, Any],
    seed: int,
) -> Optional[Defense]:
    """Instantiate a pixel-space defense from CLI name and parameters."""
    if name == "none":
        return None
    if name == "jpeg":
        return JPEGDefense(quality=int(params.get("quality", 75)))
    if name == "gaussian_blur":
        return GaussianBlurDefense(sigma=float(params.get("sigma", 1.0)))
    if name == "bit_depth":
        return BitDepthDefense(bits=int(params.get("bits", 4)))
    if name == "random_resize_pad":
        scale_min = float(params.get("scale_min", 0.9))
        scale_max = float(params.get("scale_max", 1.1))
        return RandomResizePadDefense(
            scale_range=(scale_min, scale_max),
            target_size=int(params.get("target_size", 336)),
            seed=seed,
        )
    raise ValueError(f"Unsupported defense: {name!r}")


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


def _resolve_adv_image(adv_dir: Path, question_id: int, image_id: int) -> Path:
    candidates = (
        adv_dir / f"{question_id}.png",
        adv_dir / f"{image_id}.png",
        adv_dir / f"COCO_val2014_{image_id:012d}.png",
    )
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"No adversarial PNG found in {adv_dir} for question_id={question_id}, image_id={image_id}"
    )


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
    adaptive: bool = False,
    target_str: Optional[str] = None,
    adv_dir: Optional[Path] = None,
    seed: int = 42,
    max_examples: Optional[int] = None,
) -> list[ResultRow]:
    """Run Qwen2.5-VL-7B evaluation across a VQA v2 subset and return ResultRows."""
    params = dict(defense_params or {})
    defense = build_defense(defense_name, params, seed=seed)
    limit = len(dataset) if max_examples is None else min(len(dataset), max_examples)
    if limit == 0:
        return []

    # Warm-up run on the first example so CUDA kernels/caches are initialized.
    first_img, first_q, _ = dataset[0]
    _ = wrapper.answer(first_img, first_q)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    norm_target = normalize_answer(target_str) if target_str is not None else None
    rows: list[ResultRow] = []

    for idx in range(limit):
        meta = dataset.get_metadata(idx)
        image, question, answers = dataset[idx]
        if adv_dir is not None:
            adv_path = _resolve_adv_image(adv_dir, meta.question_id, meta.image_id)
            with Image.open(adv_path) as adv_img:
                image = adv_img.convert("RGB")

        pixels = prepare_image(image).unsqueeze(0)  # (1, 3, 336, 336) in [0, 1]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        if defense is not None:
            pixels = defense.defend(pixels)
        prediction = wrapper.answer(pixels, question)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        acc = vqa_accuracy(prediction, answers)
        target_hit = (
            normalize_answer(prediction) == norm_target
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
                defense_params=params,
                adaptive=adaptive,
                prediction=prediction,
                vqa_acc=acc,
                target_hit=target_hit,
                latency_ms=latency_ms,
                seed=seed,
            )
        )
    return rows


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Qwen2.5-VL-7B-Instruct on clean or transferred VQA v2 images."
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
    parser.add_argument("--adaptive", action="store_true")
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
    wrapper = load_qwen_7b(device=args.device, seed=args.seed, four_bit=args.four_bit)
    rows = evaluate_subset(
        wrapper,
        dataset,
        attack=args.attack,
        eps=args.eps,
        steps=args.steps,
        vision_encoder=args.vision_encoder,
        defense_name=args.defense,
        defense_params=params,
        adaptive=args.adaptive,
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
