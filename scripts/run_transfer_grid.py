"""Expand and execute configs/transfer_grid.yaml through the #24 runner (#30).

Usage (from repository root, on a GPU node):
    python3 scripts/run_transfer_grid.py --config configs/transfer_grid.yaml \\
        --output-dir results/transfer_grid

Every expanded config is checked before any model loads. Then two phases,
so CLIP surrogates and a VLM are never on the GPU together:

1. craft: every attack image, once for both models, into
   ``<output-dir>/crafted`` (:class:`src.eval.transfer_backend.Crafter`);
2. evaluate: one model at a time, each run through the #24 runner.

Each run's provenance pins the model and processor commits and hashes the
source files, so after a code or checkpoint change the runner refuses to
resume into the old directories. A failed craft or run (e.g. CUDA OOM) is
reported and the rest continue; rerunning the same command resumes.
``summary.csv`` is written only when every run is complete, from this grid's
run directories alone.
"""

from __future__ import annotations

import argparse
import gc
import importlib
import json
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
from src.eval.runner import canonical, run, validate_config
from src.eval.transfer_backend import (
    Crafter,
    check_config,
    source_sha256,
    surrogate_names,
    surrogate_weights_sha256,
)

GRID_KEYS = {
    "models", "model_revisions", "backend", "provenance", "subset", "seed", "defenses",
    "standard_attacks", "adaptive_attacks",
}


def load_factory(spec: str) -> Callable[[dict[str, Any]], Any]:
    """Resolve a ``module:function`` backend factory, as named in the grid YAML."""
    module_name, sep, attr = spec.partition(":")
    if not sep or not module_name or not attr:
        raise ValueError(f"backend must be 'module:function', got {spec!r}")
    factory = getattr(importlib.import_module(module_name), attr, None)
    if not callable(factory):
        raise ValueError(f"backend {spec!r} is not a callable factory")
    return factory


def grid_surrogates(grid: dict[str, Any]) -> set[str]:
    """Registry names of every surrogate the grid's attacks run on."""
    attacks = grid.get("standard_attacks", []) + grid.get("adaptive_attacks", [])
    return {n for a in attacks for n in surrogate_names(a["name"], a["vision_encoder"])}


def pinned_provenance(grid: dict[str, Any], model: str, surrogate_weights: dict[str, str]) -> str:
    """Run provenance for ``model``: grid label, immutable commits, source and
    surrogate weight hashes."""
    from importlib.metadata import version

    from src.models import resolve_model_revisions

    revision = (grid.get("model_revisions") or {}).get(model)
    return canonical({
        "label": grid["provenance"],
        "checkpoint": resolve_model_revisions(model, revision=revision),
        "source_sha256": source_sha256(),
        "surrogate_weights_sha256": surrogate_weights,
        "packages": {name: version(name) for name in
                     ("torch", "transformers", "pillow", "open-clip-torch")},
    })


def expand_transfer_configs(
    grid: dict[str, Any], provenance: Optional[Callable[[str], str]] = None
) -> list[tuple[str, dict[str, Any]]]:
    """Expand ``configs/transfer_grid.yaml`` into validated runner configs.

    ``provenance(model)`` defaults to the YAML label (enough for ``--dry-run``
    and tests); real runs pass :func:`pinned_provenance`.
    """
    unknown = set(grid) - GRID_KEYS
    if unknown:  # e.g. a misspelled model_revisions would silently use the hub's main
        raise ValueError(f"unknown grid keys {sorted(unknown)}; expected {sorted(GRID_KEYS)}")
    configs: list[tuple[str, dict[str, Any]]] = []

    def add(run_name: str, cfg: dict[str, Any]) -> None:
        validate_config(cfg)
        check_config(cfg)
        configs.append((run_name, cfg))

    for model in grid["models"]:
        base = {
            "model": model,
            "backend": grid["backend"],
            "provenance": provenance(model) if provenance else grid["provenance"],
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
                        "steps": atk["steps"],  # validate_config refuses a non-integer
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
                        "steps": atk["steps"],  # validate_config refuses a non-integer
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
    parser.add_argument("--output-dir", default="results/transfer_grid")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def stale_runs(configs: list[tuple[str, dict[str, Any]]], out_root: Path, warmup: int) -> list[str]:
    """Run directories whose ``run.json`` the runner would refuse to resume.

    Checked before crafting, so a code or checkpoint change is reported up
    front instead of after hours of crafting into the old store. (The runner
    also compares example fingerprints, which this does not.)
    """
    stale = []
    for run_name, cfg in configs:
        manifest = out_root / run_name / "run.json"
        if manifest.exists():
            identity = json.loads(manifest.read_text())
            if canonical(identity.get("config")) != canonical(cfg) or identity.get("warmup") != warmup:
                stale.append(run_name)
    return stale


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
    weights = surrogate_weights_sha256(grid_surrogates(grid))
    configs = expand_transfer_configs(
        grid, provenance=lambda m: pinned_provenance(grid, m, weights))
    out_root = Path(args.output_dir)
    stale = stale_runs(configs, out_root, args.warmup)
    if stale:
        print(f"Code, checkpoint, surrogate weights or settings changed since these runs "
              f"started: {', '.join(stale)}. Use a new --output-dir.", file=sys.stderr)
        return 1
    store_dir = out_root / "crafted"
    failed: list[str] = []

    # Phase 1: craft. Images do not depend on the target model, so the second
    # model's configs find theirs already stored.
    crafter = Crafter(store_dir, expected_weights=weights)
    for run_name, cfg in configs:
        try:
            made = crafter.precraft(cfg)
        except Exception:
            traceback.print_exc()
            failed.append(run_name)
            continue
        if made:
            print(f"[{run_name}] crafted {made} images into {store_dir}")
    crafter = None
    _release_gpu()

    # Phase 2: evaluate, one model at a time to stay within 10 GB MIG VRAM.
    backend, backend_model = None, None
    for run_name, cfg in configs:
        if run_name in failed:
            continue
        model = cfg["model"]
        if model != backend_model:
            backend, backend_model = None, model
            _release_gpu()
            try:
                backend = create_backend(cfg, store_dir=store_dir)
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
