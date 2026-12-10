"""Expand and execute configs/whitebox_grid.yaml through the #24 runner (#29).

Usage (from repository root, on a GPU node):
    python3 scripts/run_whitebox_grid.py --config configs/whitebox_grid.yaml \\
        --output-dir results/whitebox

Each expanded config runs in its own directory under ``--output-dir`` and is
resumable. Adaptive attacks are split by defense family (BPDA, gradient, EOT),
so a family whose attack is not merged yet (EOT, #28) is reported and skipped
without blocking the others. ``summary.csv`` is written from every row present,
and the script exits 1 if any config was skipped.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any, Optional, Sequence

import yaml

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.aggregate import aggregate_rows, discover_jsonl_files, write_summary_csv
from src.eval import load_results
from src.eval.runner import run, validate_config
from src.eval.runner import canonical
from src.eval.whitebox_backend import (
    ADAPTIVE_FAMILIES,
    build_defense,
    create as create_backend,
    source_sha256,
)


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
    return canonical({
        "label": grid["provenance"],
        "checkpoint": checkpoint,
        "source_sha256": source_sha256(),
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
    #    (BPDA #27, gradient, EOT #28) so a missing attack does not block the rest.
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
        for family, defenses in families.items():
            cfg = {
                **base,
                "defenses": defenses,
                "adaptive": True,
                "attack": {
                    "name": adaptive_atk["name"],
                    "eps": float(adaptive_atk["eps"]),
                    "steps": int(adaptive_atk["steps"]),
                    "params": dict(adaptive_atk.get("params", {})),
                },
            }
            validate_config(cfg)
            configs.append((f"{adaptive_atk['name']}_eps{eps_tag}_adaptive_{family}", cfg))

    return configs


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/whitebox_grid.yaml")
    parser.add_argument("--output-dir", default="results/whitebox")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    grid = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.dry_run:
        configs = expand_grid_configs(grid)
        for run_name, cfg in configs:
            print(
                f"{run_name}: attack={cfg['attack']['name']} eps={cfg['attack']['eps']} "
                f"adaptive={cfg['adaptive']} defenses={len(cfg['defenses'])}"
            )
        return 0

    configs = expand_grid_configs(grid, provenance=pinned_provenance(grid))
    out_root = Path(args.output_dir)
    backend = create_backend(configs[0][1])
    skipped = []
    for run_name, cfg in configs:
        run_dir = out_root / run_name
        try:
            written = run(cfg, backend, run_dir, warmup=args.warmup)
        except NotImplementedError as exc:  # an attack whose PR has not merged (EOT, #28)
            print(f"[{run_name}] skipped: {exc}", file=sys.stderr)
            skipped.append(run_name)
            continue
        print(f"[{run_name}] wrote {written} rows to {run_dir / 'results.jsonl'}")

    jsonl_files = discover_jsonl_files([out_root])
    rows = load_results(jsonl_files)
    summaries = aggregate_rows(rows)
    summary_path = out_root / "summary.csv"
    write_summary_csv(summaries, summary_path)
    print(f"Wrote aggregated summary ({len(summaries)} conditions) to {summary_path}")
    if skipped:
        print(f"Incomplete: skipped {', '.join(skipped)}; rerun after they can run",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
