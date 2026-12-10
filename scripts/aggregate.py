"""Aggregate per-example experiment JSONL files into a summary CSV.

Usage (from repository root), one run directory at a time:
    python3 scripts/aggregate.py results/transfer/ -o results/transfer/summary.csv
    python3 scripts/aggregate.py results/baseline/clean_qwen2.5-vl-3b.jsonl -o results/baseline/summary.csv
    python3 scripts/aggregate.py results/transfer/ -o results/transfer/summary.csv \\
        --seed-avg-output results/transfer/summary_seed_avg.csv

Different run directories repeat some clean conditions, so aggregating all of
``results/`` together fails on duplicate rows.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from pathlib import Path
import statistics
import sys
from typing import Any, Optional, Sequence
import warnings

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.eval import ConditionMetrics, ResultRow, load_results, summarize_condition
from src.eval.vqa_metric import normalize_answer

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
    "baseline",
    "correct_rule",
    "targeted_asr",
    "targeted_asr_num",
    "targeted_asr_denom",
    "targeted_excluded", # counts if clean prediction == target after VQA normalization
    "median_latency_ms",
    "mean_latency_ms",
)

# Columns that identify a condition independent of seed.
_SEEDLESS_KEY_COLUMNS: tuple[str, ...] = (
    "model",
    "vision_encoder",
    "attack",
    "eps",
    "steps",
    "defense",
    "defense_params",
    "adaptive",
)

# Per-seed metrics that get a mean and sample std across seeds.
_AVERAGED_METRICS: tuple[str, ...] = (
    "accuracy",
    "untargeted_asr",
    "targeted_asr",
    "median_latency_ms",
    "mean_latency_ms",
)

SEED_AVG_COLUMNS: tuple[str, ...] = (
    *_SEEDLESS_KEY_COLUMNS,
    "n_seeds",
    "seeds",
    "n_examples",
    "baseline",
    "correct_rule",
    "targeted_excluded",
    *(f"{m}_{stat}" for m in _AVERAGED_METRICS for stat in ("mean", "std")),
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


# (model, defense, defense_params_json, seed) -> {example_id: clean ResultRow}
BaselineKey = tuple[str, str, str, int]
CleanRun = dict[str, ResultRow]
Baselines = dict[BaselineKey, CleanRun]

# Values of the summary CSV "baseline" column.
BASELINE_MATCHED = "matched_defense"
BASELINE_UNDEFENDED = "undefended_fallback"


def _build_clean_baselines(
    grouped: dict[ConditionKey, list[ResultRow]],
    clean_attack: str,
) -> Baselines:
    """Index every clean run (any defense) by model, defense, params and seed."""
    baselines: Baselines = {}

    for key, rows in grouped.items():
        model, _, attack, _, _, defense, defense_params_json, _, seed = key
        if attack != clean_attack:
            continue
        baseline_key = (model, defense, defense_params_json, seed)

        # raise error if baseline key already exists (e.g. two clean runs that
        # differ only in vision_encoder, eps/steps logging, or adaptive)
        if baseline_key in baselines:
            raise ValueError(
                f"Ambiguous clean baselines for {model!r}, defense {defense!r} "
                f"{defense_params_json}, seed {seed}"
            )
        baselines[baseline_key] = {row.example_id: row for row in rows}

    return baselines


def _find_baseline(
    baselines: Baselines,
    model: str,
    defense: str,
    defense_params_json: Optional[str],
    seed: int,
) -> Optional[CleanRun]:
    """Same-seed match first, else the only seed available for that clean run.

    ``defense_params_json=None`` matches any params for ``defense``.
    """
    candidates = {
        key: run
        for key, run in baselines.items()
        if key[0] == model
        and key[1] == defense
        and (defense_params_json is None or key[2] == defense_params_json)
    }
    same_seed = [run for key, run in candidates.items() if key[3] == seed]
    if len(same_seed) == 1:
        return same_seed[0]
    if len(candidates) == 1:
        return next(iter(candidates.values()))
    return None


def _lookup_clean_baseline(
    model: str,
    defense: str,
    defense_params_json: str,
    seed: int,
    baselines: Baselines,
    clean_defense: str,
) -> tuple[Optional[CleanRun], str]:
    """Return ``(clean run, baseline label)`` for an attack condition.

    Untargeted ASR should only count flips caused by the attack, so an attack
    run under defense D is compared to the clean run under the same D (same
    params). If that clean run is missing, fall back to the undefended clean
    run and warn, since the defense's own clean-accuracy cost then gets
    counted as attack success.
    """
    matched = _find_baseline(baselines, model, defense, defense_params_json, seed)
    if matched is not None:
        return matched, BASELINE_MATCHED

    if defense != clean_defense:
        undefended = _find_baseline(baselines, model, clean_defense, None, seed)
        if undefended is not None:
            warnings.warn(
                f"No clean run for {model!r} with defense {defense!r} "
                f"{defense_params_json} (seed {seed}); using the undefended clean "
                "run as the untargeted ASR baseline, which overstates ASR.",
                stacklevel=2,
            )
            return undefended, BASELINE_UNDEFENDED

    warnings.warn(
        f"No clean baseline found for {model!r}, defense {defense!r} "
        f"{defense_params_json}, seed {seed}; untargeted ASR left empty and no "
        "targeted ASR exclusions applied.",
        stacklevel=2,
    )
    return None, ""


def _targeted_hits(
    cond_rows: Sequence[ResultRow],
    clean_run: Optional[CleanRun],
) -> tuple[list[Optional[bool]], Optional[int]]:
    """``target_hit`` per row, with already-on-target examples set to ``None``.

    An example is excluded when its clean prediction (from ``clean_run``) equals
    the row's ``target`` after VQA normalization: the model already gave the
    target answer, so a hit is not caused by the attack. Returns ``(hits,
    n_excluded)``; ``n_excluded`` is ``None`` when no row is targeted.
    """
    targeted = [r for r in cond_rows if r.target_hit is not None]
    if not targeted:
        return [r.target_hit for r in cond_rows], None

    missing = sum(r.target is None for r in targeted)
    if missing:
        warnings.warn(
            f"{missing} targeted row(s) have no 'target' field, so examples whose "
            "clean prediction already equals the target cannot be excluded from "
            "targeted ASR. Log the target string in each targeted row.",
            stacklevel=3,
        )

    hits: list[Optional[bool]] = []
    excluded = 0
    for row in cond_rows:
        hit = row.target_hit
        clean = clean_run.get(row.example_id) if clean_run is not None else None
        if (
            hit is not None
            and row.target is not None
            and clean is not None
            and normalize_answer(clean.prediction) == normalize_answer(row.target)
        ):
            hit = None
            excluded += 1
        hits.append(hit)
    return hits, excluded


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

    baselines = _build_clean_baselines(grouped, clean_attack=clean_attack)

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
        clean_run: Optional[CleanRun] = None
        baseline = ""
        if is_attack:
            clean_run, baseline = _lookup_clean_baseline(
                model,
                defense,
                defense_params_json,
                seed,
                baselines,
                clean_defense=clean_defense,
            )
        clean_acc_by_id = (
            {eid: r.vqa_acc for eid, r in clean_run.items()} if clean_run is not None else None
        )
        attack_acc_by_id = {r.example_id: r.vqa_acc for r in cond_rows}
        target_hits, targeted_excluded = _targeted_hits(cond_rows, clean_run)

        metrics: ConditionMetrics = summarize_condition(
            vqa_accs=[r.vqa_acc for r in cond_rows],
            latencies_ms=[r.latency_ms for r in cond_rows],
            target_hits=target_hits,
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
                "baseline": baseline,
                "correct_rule": metrics.correct_rule,
                "targeted_asr": _fmt_float(metrics.targeted_asr),
                "targeted_asr_num": _fmt_int(metrics.targeted_asr_num),
                "targeted_asr_denom": _fmt_int(metrics.targeted_asr_denom),
                "targeted_excluded": _fmt_int(targeted_excluded),
                "median_latency_ms": _fmt_float(metrics.median_latency_ms),
                "mean_latency_ms": _fmt_float(metrics.mean_latency_ms),
            }
        )

    return summaries


def _join_unique(values: Sequence[Any]) -> str:
    unique = sorted({str(v) for v in values if str(v) != ""})
    return ";".join(unique)


def average_over_seeds(summaries: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collapse per-seed summary rows into one row per condition.

    Each metric gets a mean and a sample std (empty with fewer than two seeds).
    Seeds where a metric is empty (e.g. no targeted ASR) are skipped for that
    metric. Columns that should be constant across seeds (``n_examples``,
    ``baseline``, ``correct_rule``, ``targeted_excluded``) are ``;``-joined if they differ, so a
    partial run or a fallback baseline on one seed stays visible.
    """
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in summaries:
        grouped[tuple(row[c] for c in _SEEDLESS_KEY_COLUMNS)].append(row)

    averaged: list[dict[str, Any]] = []
    for key in sorted(grouped.keys()):
        rows = grouped[key]
        out: dict[str, Any] = dict(zip(_SEEDLESS_KEY_COLUMNS, key))
        seeds = sorted(int(r["seed"]) for r in rows)
        out["n_seeds"] = len(seeds)
        out["seeds"] = ";".join(str(s) for s in seeds)
        out["n_examples"] = _join_unique([r["n_examples"] for r in rows])
        out["baseline"] = _join_unique([r["baseline"] for r in rows])
        out["correct_rule"] = _join_unique([r["correct_rule"] for r in rows])
        out["targeted_excluded"] = _join_unique([r["targeted_excluded"] for r in rows])

        for metric in _AVERAGED_METRICS:
            values = [float(r[metric]) for r in rows if r[metric] != ""]
            mean = statistics.fmean(values) if values else None
            std = statistics.stdev(values) if len(values) >= 2 else None
            out[f"{metric}_mean"] = _fmt_float(mean)
            out[f"{metric}_std"] = _fmt_float(std)

        averaged.append(out)

    return averaged


def write_summary_csv(
    summaries: Sequence[dict[str, Any]],
    output: str | Path,
    columns: Sequence[str] = SUMMARY_COLUMNS,
) -> None:
    """Write aggregated summary rows to a CSV file or stdout (``-``)."""
    if str(output) == "-":
        writer = csv.DictWriter(sys.stdout, fieldnames=columns)
        writer.writeheader()
        writer.writerows(summaries)
        return

    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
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
        help=(
            "Defense label of the undefended clean run, used as a fallback "
            "untargeted ASR baseline when no clean run with the attack's own "
            "defense exists (default: none)."
        ),
    )
    parser.add_argument(
        "--seed-avg-output",
        default=None,
        help=(
            "Also write a CSV with one row per condition, averaging metrics "
            "across seeds (mean and std). The per-seed CSV is still written."
        ),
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
    if args.seed_avg_output:
        write_summary_csv(
            average_over_seeds(summaries), args.seed_avg_output, columns=SEED_AVG_COLUMNS
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
