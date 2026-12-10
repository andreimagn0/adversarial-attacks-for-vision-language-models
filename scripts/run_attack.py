"""Run a gradient attack on Qwen2.5-VL-3B over the VQA v2 subset (issues #15-#17).

1. Clean pass: answer every example. These rows are the ASR baseline, and each
   prediction is reused as the untargeted attack label.
2. Attack pass, per eps and example: craft the image, save it as a PNG, reload
   it, check the eps budget, then answer and score. The model only ever sees the
   8-bit PNG, i.e. the image that would really be delivered.

One result row is appended per image, so a killed run loses at most the current
image. Rerun the same command to resume. Any error stops the run: skipping
failed examples would bias the accuracy.

Output, in results/attacks/<split>/<model>/:
    clean.jsonl, fgsm_eps8.jsonl, ...      one row per example
    images/fgsm_eps8/<question_id>.png     adversarial images
    losses/fgsm_eps8.ndjson                objective at every step, per example
    summary.csv                            accuracy and ASR per condition

Usage (from the repo root, on a GPU session):
    uv run python scripts/prepare_vqav2_subset.py --download-images   # once
    uv run python -m scripts.run_attack --n 5          # smoke test
    uv run python -m scripts.run_attack                # dev, FGSM, eps 2 4 8
    uv run python -m scripts.run_attack --mode targeted
    uv run python -m scripts.run_attack --attack bim   # Kurakin steps: 2/5/10
    uv run python -m scripts.run_attack --attack bim --eps 8 --steps 20 --alpha 0.5
    uv run python -m scripts.run_attack --attack pgd   # 20 steps, alpha 2.5*eps/steps

No defense is applied here; the defense grid belongs to #24.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import time
from typing import Any, Iterable, Optional, Sequence

import torch
from PIL import Image
from torch import Tensor

from scripts.aggregate import aggregate_rows, discover_jsonl_files, write_summary_csv
from src.attacks import BIM, FGSM, PGD, TARGET_STRING, Attack, most_common_answer
from src.attacks.losses import MODES
from src.eval import ResultRow, VQAExample, append_result, load_results, load_subset_manifest
from src.eval.vqa_metric import normalize_answer, vqa_accuracy
from src.models.preprocess import canonicalize, check_linf, load_png, save_adv_png

# Same identifiers as the clean baseline (#11). loss_fn only supports Qwen.
MODEL = "qwen2.5-vl-3b"
VISION_ENCODER = "qwen2.5-vl"

ATTACKS = {"fgsm": FGSM, "bim": BIM, "pgd": PGD}
# Attacks that take --steps and --alpha.
ITERATIVE_ATTACKS = {"bim", "pgd"}
# Attacks with a random start, which take the run's --seed.
SEEDED_ATTACKS = {"pgd"}

LINF_TOLERANCE = 1e-3  # float error, in 1/255 units


def clean_condition(seed: int) -> dict[str, Any]:
    """Row fields shared by every clean row."""
    return dict(
        model=MODEL, vision_encoder=VISION_ENCODER, attack="none", eps=0.0, steps=0,
        defense="none", defense_params={}, adaptive=False, seed=seed, target=None,
    )


def attack_condition(attack: Attack, seed: int) -> dict[str, Any]:
    """Row fields shared by every row of one attack condition.

    Targeted runs get their own attack name: the aggregator does not group by
    mode, so sharing a name would mix the two.

    Rows here are always logged as undefended and non-adaptive, so an attack
    built with a ``defense`` is refused: its rows and PNGs would land in the
    same files as the plain attack. Defended and adaptive runs go through the
    #24 runner (``src.eval.runner``), which records the defense fields.
    """
    if getattr(attack, "defense", None) is not None:
        raise ValueError(
            f"{type(attack).__name__} has a defense; run_attack logs defense='none', "
            "adaptive=False. Use the #24 runner for defended or adaptive attacks."
        )
    targeted = attack.mode == "targeted"
    return {
        **clean_condition(seed),
        "attack": f"{attack.name}_targeted" if targeted else attack.name,
        "eps": attack.eps,
        "steps": attack.steps,
        "target": TARGET_STRING if targeted else None,
    }


def condition_name(condition: dict[str, Any]) -> str:
    """File stem for a condition, e.g. ``clean`` or ``fgsm_eps8``."""
    if condition["attack"] == "none":
        return "clean"
    return f"{condition['attack']}_eps{condition['eps'] * 255:g}"


def load_done(
    path: Path, condition: dict[str, Any], allowed_ids: Iterable[str]
) -> dict[str, ResultRow]:
    """Rows already in ``path`` by example ID; refuses rows from another run."""
    if not path.exists():
        return {}
    allowed = set(allowed_ids)
    done: dict[str, ResultRow] = {}
    for row in load_results([path]):
        data = row.to_dict()
        wrong = {k: data[k] for k, v in condition.items() if data[k] != v}
        if wrong:
            raise ValueError(f"{path}: example {row.example_id} is from another run: {wrong}")
        if row.example_id in done:
            raise ValueError(f"{path}: duplicate example {row.example_id}")
        if row.example_id not in allowed:
            raise ValueError(f"{path}: example {row.example_id} is not in this split")
        done[row.example_id] = row
    return done


def load_clean_image(images_dir: Path, ex: VQAExample) -> Tensor:
    """Canonical ``(1, 3, 336, 336)`` float image in [0, 1], on the CPU."""
    with Image.open(images_dir / ex.image_filename) as img:
        return canonicalize(img).float().div(255)[None]


def synchronize() -> None:
    """Wait for queued GPU work so timers measure what they enclose."""
    if torch.cuda.is_initialized():
        torch.cuda.synchronize()


def answer_and_log(
    vlm: Any, image: Tensor, ex: VQAExample, condition: dict[str, Any], path: Path
) -> ResultRow:
    """Time the answer, score it, and append one row. Only ``answer`` is timed."""
    synchronize()
    start = time.perf_counter()
    prediction = vlm.answer(image, ex.question)
    synchronize()
    latency_ms = (time.perf_counter() - start) * 1000

    target = condition["target"]
    row = ResultRow(
        **condition,
        example_id=str(ex.question_id),
        prediction=prediction,
        vqa_acc=vqa_accuracy(prediction, ex.answers),
        target_hit=(
            None if target is None
            else normalize_answer(prediction) == normalize_answer(target)
        ),
        latency_ms=latency_ms,
    )
    append_result(path, row)
    return row


def run_clean(
    vlm: Any, examples: Sequence[VQAExample], images_dir: Path, out_dir: Path, seed: int,
    allowed_ids: Iterable[str],
) -> dict[str, ResultRow]:
    """Answer the clean images that have no row yet; return all clean rows by ID."""
    condition = clean_condition(seed)
    path = out_dir / "clean.jsonl"
    rows = load_done(path, condition, allowed_ids)
    for i, ex in enumerate(examples, start=1):
        eid = str(ex.question_id)
        if eid in rows:
            continue
        rows[eid] = answer_and_log(vlm, load_clean_image(images_dir, ex), ex, condition, path)
        print(f"[clean {i}/{len(examples)}] {eid} {ex.question!r} -> "
              f"{rows[eid].prediction!r} (acc {rows[eid].vqa_acc:.2f})", flush=True)
    return rows


def log_losses(path: Path, example_id: str, losses: Sequence[float]) -> None:
    """Append the objective at every gradient step of one example (debugging, #16).

    A sidecar to the results JSONL, so the ResultRow schema stays the same. It is
    written after the result row; an interrupted run can at most miss one entry.
    The ``.ndjson`` extension keeps it out of ``discover_jsonl_files``, which
    reads every ``*.jsonl`` under a folder as result rows.

    Each value is measured before its step, so the last one is not the objective
    of the returned image.
    """
    with path.open("a") as f:
        f.write(json.dumps({"example_id": example_id, "losses": list(losses)}) + "\n")


def run_attack(
    attack: Attack, examples: Sequence[VQAExample], clean: dict[str, ResultRow],
    images_dir: Path, out_dir: Path, seed: int, allowed_ids: Iterable[str],
) -> list[float]:
    """Attack the examples that have no row yet; return seconds to craft each image."""
    condition = attack_condition(attack, seed)
    name = condition_name(condition)
    path = out_dir / f"{name}.jsonl"
    png_dir = out_dir / "images" / name
    png_dir.mkdir(parents=True, exist_ok=True)
    loss_dir = out_dir / "losses"
    loss_dir.mkdir(parents=True, exist_ok=True)
    done = load_done(path, condition, allowed_ids)
    if not done:  # fresh start: drop losses left over from an earlier run
        (loss_dir / f"{name}.ndjson").unlink(missing_ok=True)

    craft_seconds = []
    for i, ex in enumerate(examples, start=1):
        eid = str(ex.question_id)
        if eid in done:
            continue
        x = load_clean_image(images_dir, ex)
        if attack.mode == "targeted":
            label = TARGET_STRING
        else:
            # Same label as attack.label(), without answering again for each eps.
            label = clean[eid].prediction.strip() or most_common_answer(ex.answers)

        synchronize()
        start = time.perf_counter()
        x_adv = attack.run(x.to(attack.vlm.device), ex.question, label)
        synchronize()
        craft_seconds.append(time.perf_counter() - start)

        png = png_dir / f"{eid}.png"
        save_adv_png(x_adv, png)
        x_png = load_png(png)
        linf = check_linf(x_png, x[0], attack.eps)
        if linf > attack.eps * 255 + LINF_TOLERANCE:
            raise RuntimeError(
                f"{png}: perturbation {linf:.3f}/255 exceeds eps {attack.eps * 255:g}/255"
            )
        row = answer_and_log(attack.vlm, x_png, ex, condition, path)
        log_losses(loss_dir / f"{name}.ndjson", eid, attack.losses)
        loss_info = (f", loss {attack.losses[0]:.3f} -> {attack.losses[-1]:.3f}"
                     if attack.losses else "")
        print(f"[{name} {i}/{len(examples)}] {eid} {ex.question!r}: "
              f"{clean[eid].prediction!r} -> {row.prediction!r} "
              f"(acc {clean[eid].vqa_acc:.2f} -> {row.vqa_acc:.2f}{loss_info})", flush=True)
    return craft_seconds


def summarize(out_dir: Path, ids: Iterable[str]) -> None:
    """Aggregate the rows in ``out_dir`` for examples ``ids``; write and print summary.csv.

    With ``--n``, the folder may hold rows from a longer run; those are left out.
    """
    ids = set(ids)
    rows = load_results(discover_jsonl_files([out_dir]))
    summaries = aggregate_rows([row for row in rows if row.example_id in ids])
    write_summary_csv(summaries, out_dir / "summary.csv")
    print(f"\n{'attack':<16} {'eps':>7} {'n':>4} {'accuracy':>9} "
          f"{'untargeted ASR':>18} {'targeted ASR':>18}")
    for s in summaries:
        cells = []
        for kind in ("untargeted", "targeted"):
            asr = s[f"{kind}_asr"]
            cells.append(
                f"{float(asr):.3f} ({s[f'{kind}_asr_num']}/{s[f'{kind}_asr_denom']})"
                if asr else "-"
            )
        print(f"{s['attack']:<16} {s['eps'] * 255:>3g}/255 {s['n_examples']:>4} "
              f"{float(s['accuracy']):>9.4f} {cells[0]:>18} {cells[1]:>18}")
    print(f"\nWrote {out_dir / 'summary.csv'}")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run a gradient attack on the VQA v2 subset.")
    ap.add_argument("--attack", default="fgsm", choices=sorted(ATTACKS))
    ap.add_argument("--mode", default="untargeted", choices=MODES)
    ap.add_argument("--eps", type=int, nargs="+", default=[2, 4, 8],
                    help="L-inf budgets in 1/255 units (default: 2 4 8); "
                         "0 is a sanity check that should match the clean answers")
    ap.add_argument("--steps", type=int, default=None,
                    help="iterative attacks: steps for every eps (default: pgd 20; "
                         "bim floor(min(eps+4, 1.25 eps)), scaled up if --alpha is below 1)")
    ap.add_argument("--alpha", type=float, default=None,
                    help="iterative attacks: step size in 1/255 units "
                         "(default: bim 1; pgd 2.5*eps/steps)")
    ap.add_argument("--split", default="dev", choices=("dev", "eval"))
    ap.add_argument("--n", type=int, default=None, help="only the first N examples")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=3, help="untimed answers before the run")
    ap.add_argument("--manifest", default="data/subset_vqav2.json")
    ap.add_argument("--images-dir", type=Path, default=Path("data/images/val2014"))
    ap.add_argument("--output-dir", type=Path, default=None,
                    help=f"default: results/attacks/<split>/{MODEL}")
    args = ap.parse_args(argv)
    if any(not 0 <= e <= 255 for e in args.eps):
        ap.error("--eps values must be whole numbers from 0 to 255")
    if args.n is not None and args.n < 1:
        ap.error("--n must be positive")
    if args.warmup < 0:
        ap.error("--warmup must not be negative")
    if args.attack not in ITERATIVE_ATTACKS:
        for flag in ("steps", "alpha"):
            if getattr(args, flag) is not None:
                ap.error(f"--{flag} only applies to {', '.join(sorted(ITERATIVE_ATTACKS))}")
    if args.steps is not None and args.steps < 1:
        ap.error("--steps must be at least 1")
    if args.alpha is not None and not 0 < args.alpha <= 255:
        ap.error("--alpha must be in (0, 255]")
    args.eps = sorted(set(args.eps))
    if args.output_dir is None:
        args.output_dir = Path("results/attacks") / args.split / MODEL
    return args


def attack_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    """Constructor arguments beyond eps and mode: the flags given, plus any seed."""
    kwargs: dict[str, Any] = {}
    if args.steps is not None:
        kwargs["steps"] = args.steps
    if args.alpha is not None:
        kwargs["alpha"] = args.alpha / 255
    if args.attack in SEEDED_ATTACKS:
        kwargs["seed"] = args.seed
    return kwargs


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    out_dir, images_dir = args.output_dir, args.images_dir
    split = load_subset_manifest(args.manifest, split=args.split)
    allowed_ids = {str(ex.question_id) for ex in split}
    examples = split[: args.n]

    # Check everything we can before spending time loading the model.
    missing = [ex.image_filename for ex in examples
               if not (images_dir / ex.image_filename).exists()]
    if missing:
        raise SystemExit(
            f"{len(missing)} images missing from {images_dir} (e.g. {missing[0]}). Run: "
            "uv run python scripts/prepare_vqav2_subset.py --download-images"
        )
    attacks = [ATTACKS[args.attack](None, eps=e / 255, mode=args.mode, **attack_kwargs(args))
               for e in args.eps]
    pending = 0
    for condition in [clean_condition(args.seed)] + [
        attack_condition(a, args.seed) for a in attacks
    ]:
        name = condition_name(condition)
        done = load_done(out_dir / f"{name}.jsonl", condition, allowed_ids)
        todo = sum(str(ex.question_id) not in done for ex in examples)
        print(f"{name}: {todo} of {len(examples)} examples to run")
        pending += todo

    if pending:
        from src.models import load_model

        if not torch.cuda.is_available():
            raise SystemExit("No CUDA device visible")
        vlm = load_model(MODEL, seed=args.seed)
        print(f"{MODEL} on {torch.cuda.get_device_name(0)}, split {args.split}", flush=True)
        first = load_clean_image(images_dir, examples[0])
        for _ in range(args.warmup):
            vlm.answer(first, examples[0].question)
        torch.cuda.reset_peak_memory_stats()

        clean = run_clean(vlm, examples, images_dir, out_dir, args.seed, allowed_ids)
        for attack in attacks:
            attack.vlm = vlm
            craft_seconds = run_attack(
                attack, examples, clean, images_dir, out_dir, args.seed, allowed_ids
            )
            if craft_seconds:  # per eps: the step count, and so the cost, differs
                print(f"\nMedian time to craft one image at eps {attack.eps * 255:g}/255 "
                      f"({attack.steps} steps): {statistics.median(craft_seconds):.2f} s")
        print(f"Peak GPU memory: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB")

    summarize(out_dir, {str(ex.question_id) for ex in examples})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
