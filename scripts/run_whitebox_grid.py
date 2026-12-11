"""Expand and execute configs/whitebox_grid.yaml through the #24 runner (#29).

Usage (from repository root, on a GPU node):
    python3 scripts/run_whitebox_grid.py --config configs/whitebox_grid.yaml \\
        --output-dir results/whitebox

Each expanded config runs in its own directory under ``--output-dir``; rerun
the same command to resume after an interruption. Adaptive attacks run as one
config per defense family (BPDA, gradient, EOT). The run identity pins the model
commits and the source hashes of the code that crafts, predicts and scores
(``whitebox_backend.SOURCE_GLOBS``): after changing any of that code, or if the
hub moves an unpinned revision, the runner refuses to resume, and the grid must
be rerun into a new ``--output-dir``. ``summary.csv`` aggregates only the
expanded configs' rows, after checking that none is missing. A config that fails
(e.g. out of memory) is reported and the others still run; the script then exits
1 without writing a summary.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import traceback
from typing import Any, Optional, Sequence

import yaml

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.aggregate import aggregate_rows, write_summary_csv
from src.eval import load_results
from src.eval.runner import run, validate_config
from src.eval.runner import canonical
from src.eval.dataset import load_subset_manifest
from src.eval.whitebox_backend import (
    ADAPTIVE_FAMILIES,
    FAMILY_PARAMS,
    build_defense,
    create as create_backend,
    source_sha256,
)


GRID_KEYS = {
    "model", "vision_encoder", "backend", "provenance", "subset", "seed", "defenses",
    "standard_attacks", "adaptive_attack", "model_revision", "processor_revision",
}


def pinned_provenance(grid: dict[str, Any]) -> str:
    """Run provenance: the grid label, immutable model commits and source hashes.

    Resolves the model (and processor) revision to a commit once, so the backend
    loads exactly that checkpoint. If the hub moves or a source file changes, the
    provenance changes and the runner refuses to resume into the old directory.
    """
    from src.models import resolve_model_revisions

    checkpoint = resolve_model_revisions(
        grid["model"],
        revision=grid.get("model_revision"),
        processor_revision=grid.get("processor_revision"),
    )
    from importlib.metadata import version

    return canonical({
        "label": grid["provenance"],
        "checkpoint": checkpoint,
        "source_sha256": source_sha256(),
        # Installed versions, in case the environment does not match uv.lock.
        "packages": {name: version(name) for name in ("torch", "transformers", "pillow")},
    })


def _steps_per_eps(atk: dict[str, Any]) -> list[int]:
    steps = atk["steps"]
    if isinstance(steps, list):
        if len(steps) != len(atk["eps_list"]):
            raise ValueError(f"{atk['name']}: steps list must match eps_list")
        return [int(s) for s in steps]
    return [int(steps)] * len(atk["eps_list"])


def expand_grid_configs(
    grid: dict[str, Any], provenance: Optional[str] = None
) -> list[tuple[str, dict[str, Any]]]:
    """Expand ``configs/whitebox_grid.yaml`` into validated runner configs.

    ``provenance`` defaults to the YAML label (enough for ``--dry-run`` and
    tests); real runs pass :func:`pinned_provenance`.
    """
    unknown = set(grid) - GRID_KEYS
    if unknown:  # e.g. a misspelled model_revision would silently pin the hub's main
        raise ValueError(f"unknown grid keys {sorted(unknown)}; expected {sorted(GRID_KEYS)}")
    for defense in grid["defenses"]:
        build_defense(defense, seed=0)  # fail on a bad defense entry before any run
    base = {
        "model": grid["model"],
        "vision_encoder": grid["vision_encoder"],
        "backend": grid["backend"],
        "provenance": grid["provenance"] if provenance is None else provenance,
        "subset": grid["subset"],
        "seed": grid["seed"],
        "defenses": grid["defenses"],
    }
    configs: list[tuple[str, dict[str, Any]]] = []

    # 1. Clean baseline + clean accuracy/latency per defense
    clean_cfg = {
        **base,
        "adaptive": False,
        "attack": {"name": "none", "eps": 0.0, "steps": 0, "params": {}},
    }
    validate_config(clean_cfg)
    configs.append(("clean", clean_cfg))

    # 2. Standard (non-adaptive) attacks across eps x all defenses
    for atk in grid.get("standard_attacks", []):
        for eps, steps in zip(atk["eps_list"], _steps_per_eps(atk)):
            eps_tag = int(round(float(eps) * 255))
            run_name = f"{atk['name']}_eps{eps_tag}_std"
            cfg = {
                **base,
                "adaptive": False,
                "attack": {
                    "name": atk["name"],
                    "eps": float(eps),
                    "steps": steps,
                    "params": dict(atk.get("params", {})),
                },
            }
            validate_config(cfg)
            configs.append((run_name, cfg))

    # 3. Adaptive attacks over defended conditions only, one config per family
    #    (BPDA #27, gradient, EOT #28): each has its own run directory, and a
    #    failure in one does not stop the others (see main()).
    adaptive_atk = grid.get("adaptive_attack")
    if adaptive_atk is not None:
        eps_tag = int(round(float(adaptive_atk["eps"]) * 255))
        families: dict[str, list[dict[str, Any]]] = {}
        for defense in grid["defenses"]:
            if defense["name"] == "none":
                continue
            if defense["name"] not in ADAPTIVE_FAMILIES:
                raise ValueError(f"No adaptive attack for defense {defense['name']!r}")
            families.setdefault(ADAPTIVE_FAMILIES[defense["name"]], []).append(defense)
        shared = dict(adaptive_atk.get("params", {}))
        unknown = set(shared) - set().union(*FAMILY_PARAMS.values())
        if unknown:
            raise ValueError(f"unknown adaptive_attack params {sorted(unknown)}")
        for family, defenses in families.items():
            cfg = {
                **base,
                "defenses": defenses,
                "adaptive": True,
                "attack": {
                    "name": adaptive_atk["name"],
                    "eps": float(adaptive_atk["eps"]),
                    "steps": int(adaptive_atk["steps"]),
                    # Each family gets only the params its attack uses (e.g.
                    # eot_samples goes to EOT only), so its row identity is exact.
                    "params": {k: v for k, v in shared.items() if k in FAMILY_PARAMS[family]},
                },
            }
            validate_config(cfg)
            configs.append((f"{adaptive_atk['name']}_eps{eps_tag}_adaptive_{family}", cfg))

    names = [name for name, _ in configs]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:  # two configs would share a run directory
        raise ValueError(f"duplicate run names {duplicates}; e.g. one attack listed twice "
                         "at the same eps with different steps")
    return configs


def expected_rows(configs: list[tuple[str, dict[str, Any]]], n_examples: int) -> int:
    """Rows a complete grid writes: one per example per defense, per config."""
    return n_examples * sum(len(cfg["defenses"]) for _, cfg in configs)


def collect_rows(
    configs: list[tuple[str, dict[str, Any]]], out_root: Path, example_ids: set[str]
) -> list[Any]:
    """Rows of the expanded configs only, after checking none are missing.

    Reads ``out_root/<run_name>/results.jsonl`` for each config, so stale run
    directories from another grid are not aggregated. Raises ``ValueError``
    unless every (config, defense) has exactly one row for each example.
    """
    from src.eval.runner import canonical as key

    rows, problems = [], []
    for run_name, cfg in configs:
        path = out_root / run_name / "results.jsonl"
        found = load_results([path]) if path.exists() else []
        by_defense: dict[str, list[str]] = {}
        for row in found:
            by_defense.setdefault(
                key({"name": row.defense, "params": row.defense_params}), []
            ).append(row.example_id)
        for defense in cfg["defenses"]:
            ids = by_defense.pop(key(defense), [])
            missing = example_ids - set(ids)
            extra = len(ids) - len(set(ids)) + len(set(ids) - example_ids)
            if missing or extra:
                problems.append(
                    f"{run_name} {key(defense)}: {len(missing)} missing, {extra} unexpected"
                )
        for condition in by_defense:
            problems.append(f"{run_name}: rows for unexpected defense {condition}")
        rows.extend(found)
    if problems:
        raise ValueError("incomplete grid, not aggregating:\n  " + "\n  ".join(problems))
    # With no problem above, rows == expected_rows(configs, len(example_ids)).
    return rows


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/whitebox_grid.yaml")
    parser.add_argument("--output-dir", default="results/whitebox")
    parser.add_argument("--split", choices=("eval", "dev"), default="eval")
    parser.add_argument(
        "--only",
        nargs="+",
        default=None,
        help="Optional subset of expanded run names to execute (skips full-grid summary).",
    )
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def _filter_configs(
    configs: list[tuple[str, dict[str, Any]]],
    only: Optional[Sequence[str]],
) -> list[tuple[str, dict[str, Any]]]:
    if not only:
        return configs
    by_name = {name: cfg for name, cfg in configs}
    unknown = [name for name in only if name not in by_name]
    if unknown:
        raise ValueError(f"unknown --only run name(s): {unknown}; expected subset of {list(by_name)}")
    selected = set(only)
    return [(name, cfg) for name, cfg in configs if name in selected]


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    grid = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.dry_run:
        configs = _filter_configs(expand_grid_configs(grid), args.only)
        for run_name, cfg in configs:
            print(
                f"{run_name}: attack={cfg['attack']['name']} eps={cfg['attack']['eps']} "
                f"steps={cfg['attack']['steps']} adaptive={cfg['adaptive']} "
                f"defenses={len(cfg['defenses'])}"
            )
        per_example = expected_rows(configs, 1)
        try:
            n = len(load_subset_manifest(grid["subset"], split=args.split))
            print(f"Expected rows: {per_example} per example x {n} examples = {per_example * n}")
        except (OSError, ValueError):
            print(f"Expected rows: {per_example} per example (subset manifest not readable)")
        return 0

    all_configs = expand_grid_configs(grid, provenance=pinned_provenance(grid))
    configs = _filter_configs(all_configs, args.only)
    out_root = Path(args.output_dir)
    backend = create_backend(configs[0][1], split=args.split)
    failed = []
    for run_name, cfg in configs:
        run_dir = out_root / run_name
        try:
            written = run(cfg, backend, run_dir, warmup=args.warmup)
        except Exception:  # e.g. CUDA OOM: finish the other configs, then report
            traceback.print_exc()
            failed.append(run_name)
            continue
        print(f"[{run_name}] wrote {written} rows to {run_dir / 'results.jsonl'}")
    if failed:
        print(f"Failed: {', '.join(failed)}. Fix and rerun the same command to resume; "
              "summary.csv not written.", file=sys.stderr)
        return 1

    if args.only:
        print("Partial --only run complete; skipping full-grid summary.csv.")
        return 0

    example_ids = {e["example_id"] for e in backend.examples(configs[0][1])}
    rows = collect_rows(configs, out_root, example_ids)
    summaries = aggregate_rows(rows)
    summary_path = out_root / "summary.csv"
    write_summary_csv(summaries, summary_path)
    print(f"Wrote aggregated summary ({len(summaries)} conditions) to {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
