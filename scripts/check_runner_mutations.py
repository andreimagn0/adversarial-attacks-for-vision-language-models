"""Run explicit isolated runner mutations; this is not a project-wide score."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

MUTATIONS = [
    ("accept nonfinite measurements", "not math.isfinite(value)", "False"),
    ("accept boolean run seed", 'type(config["seed"]) is not int or config["seed"] < 0', 'config["seed"] < 0'),
    ("ignore config when resuming", 'canonical(json.loads(manifest.read_text())) != canonical(identity)', 'json.loads(manifest.read_text())["examples"] != identity["examples"]'),
    ("compare resume identities as Python objects", 'canonical(json.loads(manifest.read_text())) != canonical(identity)', 'json.loads(manifest.read_text()) != identity'),
    ("ignore sample fingerprints", '{k: e[k] for k in ("example_id", "fingerprint")}', '{"example_id": e["example_id"]}'),
    ("ignore warmup in identity", '"warmup": warmup,', '"warmup": 0,'),
    ("rerun completed conditions", 'if key in done:\n                    continue', 'if False:\n                    continue'),
    ("accept duplicate rows", 'if key in done:\n            raise ValueError("duplicate result row")', 'if False:\n            raise ValueError("duplicate result row")'),
    ("discard complete final JSON", 'raise ValueError("complete final JSON row lacks a newline; inspect before resuming")', 'pass'),
    ("treat carriage returns as row delimiters", 'data.split(b"\\n")', 'data.replace(b"\\r", b"\\n").split(b"\\n")'),
    ("omit target from new results", '                    row["target"] = target', '                    pass'),
    ("skip target backfill on resume", '            lines[index] = canonical(row).encode()', '            pass'),
    ("fail on interrupted UTF8", 'except (json.JSONDecodeError, UnicodeDecodeError):', 'except json.JSONDecodeError:'),
    ("ignore cache checksums", 'if not image_path.exists() or json.loads(checksum.read_text()) != {"sha256": hashlib.sha256(image_path.read_bytes()).hexdigest()}:', 'if False:'),
    ("skip published PNG validation", '                backend.validate_png(image_path, example, config["attack"])', '                pass'),
    ("skip prepublication validation", '                    backend.validate_png(temporary, example, config["attack"])', '                    pass'),
    ("infer from unsaved image", 'image = backend.load_png(image_path)', 'image = image'),
    ("share adaptive artifact", 'defense if config["adaptive"] else None])', 'None])'),
    ("omit defense from adaptive craft", 'defense if config["adaptive"] else None, seed)', 'None, seed)'),
    ("omit run seed from derived seed", 'digest([config["seed"], example["example_id"]])', 'digest([example["example_id"]])'),
    ("omit per-example seed", 'digest([config["seed"], example["example_id"]])', 'digest([config["seed"]])'),
    ("omit warmups", 'for _ in range(warmup):', 'for _ in range(0):'),
    ("time presynchronization", 'backend.synchronize()\n                start = clock()', 'start = clock()\n                backend.synchronize()'),
    ("omit postsynchronization", 'prediction = backend.predict(image, example, defense, seed)\n                backend.synchronize()', 'prediction = backend.predict(image, example, defense, seed)'),
    ("report seconds as milliseconds", 'latency_ms = (clock() - start) * 1000', 'latency_ms = clock() - start'),
    ("omit result flush", 'handle.write(canonical(row) + "\\n")\n                    handle.flush()', 'handle.write(canonical(row) + "\\n")'),
    ("omit result fsync", 'handle.flush()\n                    os.fsync(handle.fileno())', 'handle.flush()'),
    ("allow boolean result steps", 'type(row["steps"]) is not int', 'not isinstance(row["steps"], int)'),
    ("allow numeric adaptive alias", 'type(row["adaptive"]) is not bool', 'False'),
    ("allow boolean result seed", 'type(row["seed"]) is not int', 'not isinstance(row["seed"], int)'),
    ("allow target success on clean", 'if row["attack"] == "none" and row["target_hit"] is not None:', 'if False:'),
    ("omit exclusive writer lock", 'fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)', 'pass'),
    ("count nonadaptive generation per defense", '(defenses if adaptive else 1)', 'defenses'),
    ("omit EOT multiplier", '* steps * eot_samples * step_seconds', '* steps * step_seconds'),
    ("omit defense inference multiplier", 'examples * defenses * inference_seconds', 'examples * inference_seconds'),
    ("convert minutes instead of hours", ') / 3600', ') / 60'),
]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("/tmp/runner-mutations.json"))
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    source_path = Path("src/eval/runner.py")
    original = (root / source_path).read_text()
    command = [sys.executable, "-W", "error", "-m", "unittest", "tests.test_runner"]
    baseline = subprocess.run(command, cwd=root, capture_output=True, text=True, timeout=30)
    if baseline.returncode or "Ran 0 tests" in baseline.stderr or "Ran " not in baseline.stderr:
        raise SystemExit("Baseline tests must pass:\n" + baseline.stdout + baseline.stderr)
    results = []
    for name, before, after in MUTATIONS:
        if original.count(before) != 1:
            raise SystemExit(f"{name}: expected one source mutation site")
        changed = original.replace(before, after, 1)
        row = dict(name=name, before=before, after=after)
        try:
            compile(changed, str(source_path), "exec")
        except SyntaxError as exc:
            results.append(row | dict(status="invalid", reason=str(exc)))
            continue
        with tempfile.TemporaryDirectory(prefix="runner-mutant-") as temporary:
            checkout = Path(temporary) / "repo"
            # Copy only code/tests: no data, results, environment or Git history.
            for directory in ("src", "tests", "scripts"):
                shutil.copytree(root / directory, checkout / directory,
                                ignore=shutil.ignore_patterns("__pycache__"))
            (checkout / source_path).write_text(changed)
            try:
                result = subprocess.run(command, cwd=checkout, capture_output=True, text=True, timeout=30)
                log = result.stdout + result.stderr
                status = "survived" if result.returncode == 0 else "killed"
                if "Failed to import test module" in log or "Ran 0 tests" in log:
                    status = "invalid"
                row.update(status=status, log=log)
            except subprocess.TimeoutExpired:
                row.update(status="timeout")
        results.append(row)
    counts = {status: sum(row["status"] == status for row in results)
              for status in ("killed", "survived", "invalid", "timeout")}
    args.output.write_text(json.dumps(dict(
        scope="Explicit semantic runner mutations only; not a whole-project score.",
        source_sha256=hashlib.sha256(original.encode()).hexdigest(),
        command=command, baseline=baseline.stderr, counts=counts, mutations=results,
    ), indent=2) + "\n")
    print(json.dumps(counts), f"report: {args.output}")
    return int(any(counts[status] for status in ("survived", "invalid", "timeout")))


if __name__ == "__main__":
    raise SystemExit(main())
