"""Expand and execute configs/transfer_grid.yaml through the #24 runner (#30).

Usage (from repository root, on a GPU node):
    python3 scripts/run_transfer_grid.py --config configs/transfer_grid.yaml \\
        --output-dir results/transfer

Every expanded config is checked before any model loads. A run that fails
(e.g. CUDA OOM) is reported and the remaining runs continue; rerunning the
same command resumes. ``summary.csv`` is written only when every run is
complete, from this grid's run directories alone.
"""

from __future__ import annotations

import argparse
import gc
import importlib
from pathlib import Path
import sys
import traceback
from typing import Any, Callable, Optional, Sequence

import yaml

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.aggregate import aggregate_rows, write_summary_csv
from scripts.run_whitebox_grid import collect_rows
from src.eval.dataset import load_subset_manifest
from src.eval.runner import run, validate_config
from src.eval.transfer_backend import check_config


def load_factory(spec: str) -> Callable[[dict[str, Any]], Any]:
    """Resolve a ``module:function`` backend factory, as named in the grid YAML."""
    module_name, sep, attr = spec.partition(":")
    if not sep or not module_name or not attr:
        raise ValueError(f"backend must be 'module:function', got {spec!r}")
    factory = getattr(importlib.import_module(module_name), attr, None)
    if not callable(factory):
        raise ValueError(f"backend {spec!r} is not a callable factory")
    return factory


def expand_transfer_configs(grid: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Expand ``configs/transfer_grid.yaml`` into validated runner configs."""
    configs: list[tuple[str, dict[str, Any]]] = []

    def add(run_name: str, cfg: dict[str, Any]) -> None:
        validate_config(cfg)
        check_config(cfg)
        configs.append((run_name, cfg))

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
        add(f"{model}__clean", {
            **base,
            "vision_encoder": "none",
            "adaptive": False,
            "attack": {"name": "none", "eps": 0.0, "steps": 0, "params": {}},
        })

        # 2. Standard transfer attacks across defenses
        for idx, atk in enumerate(grid.get("standard_attacks", [])):
            for eps in atk["eps_list"]:
                eps_tag = int(round(float(eps) * 255))
                add(f"{model}__{atk['name']}_{idx}_eps{eps_tag}_std", {
                    **base,
                    "vision_encoder": atk["vision_encoder"],
                    "adaptive": False,
                    "attack": {
                        "name": atk["name"],
                        "eps": float(eps),
                        "steps": int(atk["steps"]),
                        "params": dict(atk.get("params", {})),
                    },
                })

        # 3. Adaptive transfer attacks (BPDA #27, EOT #28) over defended conditions
        adaptive_defenses = [d for d in grid["defenses"] if d["name"] != "none"]
        if adaptive_defenses:
            for idx, atk in enumerate(grid.get("adaptive_attacks", [])):
                eps_tag = int(round(float(atk["eps"]) * 255))
                add(f"{model}__{atk['name']}_{idx}_eps{eps_tag}_adaptive", {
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
                })

    names = [name for name, _ in configs]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:  # two configs would share a run directory
        raise ValueError(f"duplicate run names {duplicates}")
    return configs


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/transfer_grid.yaml")
    parser.add_argument("--output-dir", default="results/transfer")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def _release_gpu() -> None:
    gc.collect()
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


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

    create_backend = load_factory(grid["backend"])
    out_root = Path(args.output_dir)
    failed: list[str] = []
    # One model at a time to stay within 10 GB MIG VRAM.
    backend, backend_model = None, None
    for run_name, cfg in configs:
        model = cfg["model"]
        if model != backend_model:
            backend, backend_model = None, model
            _release_gpu()
            try:
                backend = create_backend(cfg)
            except Exception:
                traceback.print_exc()
        if backend is None:
            failed.append(run_name)
            continue
        run_dir = out_root / run_name
        try:
            written = run(cfg, backend, run_dir, warmup=args.warmup)
        except Exception:  # e.g. CUDA OOM: finish the other runs, then report
            traceback.print_exc()
            failed.append(run_name)
            continue
        print(f"[{run_name}] wrote {written} rows to {run_dir / 'results.jsonl'}")
    backend = None
    _release_gpu()

    if failed:
        print(f"Failed: {', '.join(failed)}. Fix and rerun the same command to resume; "
              "summary.csv not written.", file=sys.stderr)
        return 1

    example_ids = {str(e.question_id) for e in load_subset_manifest(grid["subset"], split="eval")}
    rows = collect_rows(configs, out_root, example_ids)
    summaries = aggregate_rows(rows)
    summary_path = out_root / "summary.csv"
    write_summary_csv(summaries, summary_path)
    print(f"Wrote aggregated summary ({len(summaries)} conditions) to {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
