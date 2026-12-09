"""Expand and execute configs/transfer_grid.yaml through the #24 runner (#30).

Usage (from repository root, on a GPU node once #21/#27/#28 are merged):
    python3 scripts/run_transfer_grid.py --config configs/transfer_grid.yaml \\
        --output-dir results/transfer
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
from src.eval.transfer_backend import create as create_backend


def expand_transfer_configs(grid: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Expand ``configs/transfer_grid.yaml`` into validated runner configs."""
    configs: list[tuple[str, dict[str, Any]]] = []

    for model in grid["models"]:
        base = {
            "model": model,
            "backend": grid["backend"],
            "provenance": grid["provenance"],
            "subset": grid["subset"],
            "seed": grid["seed"],
            "defenses": grid["defenses"],
        }

        # 1. Clean baseline + clean accuracy/latency per defense
        clean_cfg = {
            **base,
            "vision_encoder": "none",
            "adaptive": False,
            "attack": {"name": "none", "eps": 0.0, "steps": 0, "params": {}},
        }
        validate_config(clean_cfg)
        configs.append((f"{model}__clean", clean_cfg))

        # 2. Standard transfer attacks across defenses
        for idx, atk in enumerate(grid.get("standard_attacks", [])):
            for eps in atk["eps_list"]:
                eps_tag = int(round(float(eps) * 255))
                run_name = f"{model}__{atk['name']}_{idx}_eps{eps_tag}_std"
                cfg = {
                    **base,
                    "vision_encoder": atk["vision_encoder"],
                    "adaptive": False,
                    "attack": {
                        "name": atk["name"],
                        "eps": float(eps),
                        "steps": int(atk["steps"]),
                        "params": dict(atk.get("params", {})),
                    },
                }
                validate_config(cfg)
                configs.append((run_name, cfg))

        # 3. Adaptive transfer attacks (BPDA #27, EOT #28) over defended conditions
        adaptive_defenses = [d for d in grid["defenses"] if d["name"] != "none"]
        if adaptive_defenses:
            for idx, atk in enumerate(grid.get("adaptive_attacks", [])):
                eps_tag = int(round(float(atk["eps"]) * 255))
                run_name = f"{model}__{atk['name']}_{idx}_eps{eps_tag}_adaptive"
                cfg = {
                    **base,
                    "defenses": adaptive_defenses,
                    "vision_encoder": atk["vision_encoder"],
                    "adaptive": True,
                    "attack": {
                        "name": atk["name"],
                        "eps": float(atk["eps"]),
                        "steps": int(atk["steps"]),
                        "params": dict(atk.get("params", {})),
                    },
                }
                validate_config(cfg)
                configs.append((run_name, cfg))

    return configs


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/transfer_grid.yaml")
    parser.add_argument("--output-dir", default="results/transfer")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    grid = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    configs = expand_transfer_configs(grid)

    if args.dry_run:
        for run_name, cfg in configs:
            print(
                f"{run_name}: model={cfg['model']} attack={cfg['attack']['name']} "
                f"eps={cfg['attack']['eps']} adaptive={cfg['adaptive']} defenses={len(cfg['defenses'])}"
            )
        return 0

    out_root = Path(args.output_dir)
    # Load one model per process group to stay within 10 GB MIG VRAM.
    backends_by_model: dict[str, Any] = {}
    for run_name, cfg in configs:
        model = cfg["model"]
        if model not in backends_by_model:
            backends_by_model.clear()
            backends_by_model[model] = create_backend(cfg)
        run_dir = out_root / run_name
        written = run(cfg, backends_by_model[model], run_dir, warmup=args.warmup)
        print(f"[{run_name}] wrote {written} rows to {run_dir / 'results.jsonl'}")

    jsonl_files = discover_jsonl_files([out_root])
    rows = load_results(jsonl_files)
    summaries = aggregate_rows(rows)
    summary_path = out_root / "summary.csv"
    write_summary_csv(summaries, summary_path)
    print(f"Wrote aggregated summary ({len(summaries)} conditions) to {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
