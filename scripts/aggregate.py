"""Aggregate per-example experiment JSONL files into a summary CSV.

Usage (from repository root):
    python3 scripts/aggregate.py results/ -o results/summary.csv
    python3 scripts/aggregate.py results/clean.jsonl results/pgd.jsonl -o results/summary.csv
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from pathlib import Path
import sys
from typing import Any, Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.eval import ConditionMetrics, ResultRow, load_results, summarize_condition

SUMMARY_COLUMNS: tuple[str, ...] = (
    "model",
    "vision_encoder",
    "attack",
    "eps",
    "steps",
    "defense",
    "defense_params",
    "adaptive",
    "seed",
    "n_examples",
    "accuracy",
    "untargeted_asr",
    "untargeted_asr_num",
    "untargeted_asr_denom",
    "correct_rule",
    "targeted_asr",
    "targeted_asr_num",
    "targeted_asr_denom",
    "median_latency_ms",
    "mean_latency_ms",
)

ConditionKey = tuple[str, str, str, float, int, str, str, bool, int]


def _condition_key(row: ResultRow) -> ConditionKey:
    return (
        row.model,
        row.vision_encoder,
        row.attack,
        row.eps,
        row.steps,
        row.defense,
        row.defense_params_key(),
        row.adaptive,
        row.seed,
    )


def discover_jsonl_files(inputs: Sequence[str | Path]) -> list[Path]:
    """Expand file and directory inputs into a sorted list of ``.jsonl`` paths."""
    files: list[Path] = []
    for raw in inputs:
        path = Path(raw)
        if not path.exists():
            raise FileNotFoundError(f"Input path does not exist: {path}")
        if path.is_dir():
            files.extend(sorted(path.rglob("*.jsonl")))
        elif path.is_file():
            files.append(path)
        else:
            raise ValueError(f"Unsupported input path: {path}")
    # Deduplicate while preserving deterministic order.
    seen: set[Path] = set()
    unique: list[Path] = []
    for path in files:
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(path)
    return unique


def _build_clean_baselines(
    grouped: dict[ConditionKey, list[ResultRow]],
    clean_attack: str,
    clean_defense: str,
) -> tuple[dict[tuple[str, int], dict[str, float]], dict[str, list[dict[str, float]]]]:
    by_model_seed: dict[tuple[str, int], dict[str, float]] = {}
    by_model: dict[str, list[dict[str, float]]] = defaultdict(list)

    for key, rows in grouped.items():
        model, _, attack, _, _, defense, _, _, seed = key
        if attack == clean_attack and defense == clean_defense:
            acc_map = {row.example_id: row.vqa_acc for row in rows}
            by_model_seed[(model, seed)] = acc_map
            by_model[model].append(acc_map)

    return by_model_seed, by_model


def _lookup_clean_baseline(
    model: str,
    seed: int,
    by_model_seed: dict[tuple[str, int], dict[str, float]],
    by_model: dict[str, list[dict[str, float]]],
) -> Optional[dict[str, float]]:
    if (model, seed) in by_model_seed:
        return by_model_seed[(model, seed)]
    candidates = by_model.get(model, [])
    if len(candidates) == 1:
        return candidates[0]
    return None


def _fmt_float(value: Optional[float]) -> str:
    if value is None:
        return ""
    return f"{value:.6f}"


def _fmt_int(value: Optional[int]) -> str:
    if value is None:
        return ""
    return str(value)


def aggregate_rows(
    rows: Sequence[ResultRow],
    *,
    correct_threshold: float = 1.0,
    clean_attack: str = "none",
    clean_defense: str = "none",
) -> list[dict[str, Any]]:
    """Aggregate validated ``ResultRow`` records into summary dictionaries."""
    grouped: dict[ConditionKey, list[ResultRow]] = defaultdict(list)
    seen_examples: dict[ConditionKey, set[str]] = defaultdict(set)

    for row in rows:
        key = _condition_key(row)
        if row.example_id in seen_examples[key]:
            raise ValueError(
                f"Duplicate example_id {row.example_id!r} in condition {key}"
            )
        seen_examples[key].add(row.example_id)
        grouped[key].append(row)

    by_model_seed, by_model = _build_clean_baselines(
        grouped, clean_attack=clean_attack, clean_defense=clean_defense
    )

    summaries: list[dict[str, Any]] = []
    for key in sorted(grouped.keys()):
        (
            model,
            vision_encoder,
            attack,
            eps,
            steps,
            defense,
            defense_params_json,
            adaptive,
            seed,
        ) = key
        cond_rows = grouped[key]
        is_attack = attack != clean_attack
        clean_acc_by_id = (
            _lookup_clean_baseline(model, seed, by_model_seed, by_model)
            if is_attack
            else None
        )
        attack_acc_by_id = {r.example_id: r.vqa_acc for r in cond_rows}

        metrics: ConditionMetrics = summarize_condition(
            vqa_accs=[r.vqa_acc for r in cond_rows],
            latencies_ms=[r.latency_ms for r in cond_rows],
            target_hits=[r.target_hit for r in cond_rows],
            is_attack=is_attack,
            attack_acc_by_id=attack_acc_by_id,
            clean_acc_by_id=clean_acc_by_id,
            correct_threshold=correct_threshold,
        )

        summaries.append(
            {
                "model": model,
                "vision_encoder": vision_encoder,
                "attack": attack,
                "eps": eps,
                "steps": steps,
                "defense": defense,
                "defense_params": defense_params_json,
                "adaptive": adaptive,
                "seed": seed,
                "n_examples": metrics.n_examples,
                "accuracy": _fmt_float(metrics.accuracy),
                "untargeted_asr": _fmt_float(metrics.untargeted_asr),
                "untargeted_asr_num": _fmt_int(metrics.untargeted_asr_num),
                "untargeted_asr_denom": _fmt_int(metrics.untargeted_asr_denom),
                "correct_rule": metrics.correct_rule,
                "targeted_asr": _fmt_float(metrics.targeted_asr),
                "targeted_asr_num": _fmt_int(metrics.targeted_asr_num),
                "targeted_asr_denom": _fmt_int(metrics.targeted_asr_denom),
                "median_latency_ms": _fmt_float(metrics.median_latency_ms),
                "mean_latency_ms": _fmt_float(metrics.mean_latency_ms),
            }
        )

    return summaries


def write_summary_csv(
    summaries: Sequence[dict[str, Any]],
    output: str | Path,
) -> None:
    """Write aggregated summary rows to a CSV file or stdout (``-``)."""
    if str(output) == "-":
        writer = csv.DictWriter(sys.stdout, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerows(summaries)
        return

    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerows(summaries)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate per-example experiment JSONL files into a summary CSV."
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="Input .jsonl files or directories containing .jsonl files.",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="results/summary.csv",
        help="Output CSV path, or '-' for stdout (default: results/summary.csv).",
    )
    parser.add_argument(
        "--correct-threshold",
        type=float,
        default=1.0,
        help="Minimum vqa_acc considered correct for untargeted ASR (default: 1.0).",
    )
    parser.add_argument(
        "--clean-attack",
        default="none",
        help="Attack label identifying clean baseline rows (default: none).",
    )
    parser.add_argument(
        "--clean-defense",
        default="none",
        help="Defense label identifying undefended baseline rows (default: none).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    files = discover_jsonl_files(args.inputs)
    if not files:
        print("Error: no .jsonl files found in inputs.", file=sys.stderr)
        return 1

    rows = load_results(files)
    if not rows:
        print("Error: input .jsonl files contained no result rows.", file=sys.stderr)
        return 1

    summaries = aggregate_rows(
        rows,
        correct_threshold=args.correct_threshold,
        clean_attack=args.clean_attack,
        clean_defense=args.clean_defense,
    )
    write_summary_csv(summaries, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
