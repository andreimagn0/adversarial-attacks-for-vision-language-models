"""Run one YAML experiment with an explicitly supplied trusted backend."""
from __future__ import annotations

import argparse
import importlib
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eval.runner import run


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--warmup", type=int, default=1)
    args = parser.parse_args(argv)
    try:
        import yaml
    except ImportError as exc:
        raise SystemExit("PyYAML is required; install the declared project dependencies") from exc
    from src.eval.runner import validate_config
    # YAML supplies data only; Python objects are never constructed by the parser.
    config = yaml.safe_load(Path(args.config).read_text())
    if not isinstance(config, dict):
        parser.error("config must be a YAML mapping")
    validate_config(config)
    module, separator, factory = config["backend"].partition(":")
    if not separator or not module or not factory:
        parser.error("backend must be a trusted Python module:factory")
    # The factory is an explicit trusted extension point while course model and
    # attack adapters are pending. Importing it runs Python, so config files must
    # name a module the experiment owner trusts.
    backend = getattr(importlib.import_module(module), factory)(config)
    count = run(config, backend, args.output_dir, warmup=args.warmup)
    print(f"Wrote {count} new rows to {Path(args.output_dir) / 'results.jsonl'}")


if __name__ == "__main__":
    main()
