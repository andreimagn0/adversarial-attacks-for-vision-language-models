"""Run explicit semantic mutations in disposable copies, never the checkout.

This campaign targets #23 decisions and timing, not a whole-project score.
Run with the same Python used for tests; --report saves source hashes and logs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

CORE = "src/eval/defense_costs.py"
CLI = "scripts/report_defense_costs.py"
# Each replacement must identify exactly one site on the tested source version.
MUTATIONS = [
    ("accuracy percentage units", CORE, "drop = (base_acc - accuracy) * 100", "drop = (base_acc - accuracy)"),
    ("accuracy loss direction", CORE, "drop = (base_acc - accuracy) * 100", "drop = (accuracy - base_acc) * 100"),
    ("inclusive loss budget", CORE, "round(drop, 10) <= max_drop_pp", "round(drop, 10) < max_drop_pp"),
    ("paired latency estimator", CORE, "median(samples[i][1] - baseline[i][1] for i in ids)", "median(samples[i][1] for i in ids) - median(baseline[i][1] for i in ids)"),
    ("soft baseline average", CORE, "base_acc = mean(baseline[i][0] for i in ids)", "base_acc = max(baseline[i][0] for i in ids)"),
    ("all-example defended average", CORE, "accuracy = mean(samples[i][0] for i in ids)", "accuracy = max(samples[i][0] for i in ids)"),
    ("expected grid completeness", CORE, "if set(conditions) != allowed:", "if False:"),
    ("paired IDs", CORE, "if set(samples) != set(baseline):", "if False:"),
    ("duplicate protection", CORE, "if example_id in groups[group][key]:", "if False:"),
    ("eligible candidates only", CORE, "if eligible:\n                candidates", "if True:\n                candidates"),
    ("selection limit", CORE, ")))[:keep]", ")))") ,
    ("latency ranking", CORE, 'r["added_latency_ms"], r["accuracy_drop_pp"]', '-r["added_latency_ms"], r["accuracy_drop_pp"]'),
    ("accuracy ranking tie", CORE, 'r["added_latency_ms"], r["accuracy_drop_pp"]', 'r["added_latency_ms"], -r["accuracy_drop_pp"]'),
    ("parameter canonicalization", CORE, 'json.dumps(params, sort_keys=True, separators=(",", ":"), allow_nan=False)', 'json.dumps(params, sort_keys=False, separators=(",", ":"), allow_nan=False)'),
    ("seed group separation", CORE, 'group = (row["model"], row["vision_encoder"], row["seed"])', 'group = (row["model"], row["vision_encoder"], 0)'),
    ("encoder group separation", CORE, 'group = (row["model"], row["vision_encoder"], row["seed"])', 'group = (row["model"], "", row["seed"])'),
    ("model group separation", CORE, 'group = (row["model"], row["vision_encoder"], row["seed"])', 'group = ("model", row["vision_encoder"], row["seed"])'),
    ("warmup count", CORE, "for _ in range(warmup):", "for _ in range(warmup - 1):"),
    ("timing milliseconds", CORE, '(clock() - start) * 1000, "latency_ms"', '(clock() - start), "latency_ms"'),
    ("end synchronization", CORE, "prediction = run(sample)\n        synchronize()\n        elapsed", "prediction = run(sample)\n        elapsed"),
    ("score ground truth", CORE, "score(prediction, sample[3])", "score(prediction, sample[2])"),
    ("first measured sample", CORE, "for sample in chain((first,), iterator):", "for sample in iterator:"),
    ("defense application", CORE, "predict(image if defense is None else defense(image), question)", "predict(image, question)"),
    ("CLI loss default", CLI, '"--max-drop-pp", type=float, default=3.0', '"--max-drop-pp", type=float, default=30.0'),
    ("CLI keep default", CLI, 'choices=(1, 2), default=2', 'choices=(1, 2), default=1'),
    ("Markdown accuracy units", CLI, "100 * row['accuracy']", "row['accuracy']"),
]

# Executed, surviving mutation reviewed against the public rejection contract.
# Later checks reject an absent setting through unequal IDs; an absent baseline
# produces StatisticsError (a ValueError). The upfront guard improves diagnostics
# but removing it cannot make an incomplete grid produce a report.
EQUIVALENT = {
    "expected grid completeness": "Redundant guard: later pairing/empty-baseline checks still reject every incomplete grid with ValueError.",
}
EQUIVALENT_SOURCE_SHA256 = "af54c55759acb62751204f75df0f971d6a6e87d89a916bc0a054ef352d4417b4"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    command = [sys.executable, "-m", "unittest", "tests.test_defense_costs", "-q"]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    baseline = subprocess.run(command, cwd=root, env=env, capture_output=True, text=True, timeout=60)
    if baseline.returncode or "Ran 0 tests" in baseline.stderr or "Ran " not in baseline.stderr:
        raise SystemExit("Baseline must pass actual tests:\n" + baseline.stdout + baseline.stderr)
    results = []
    for name, filename, before, after in MUTATIONS:
        source = (root / filename).read_text()
        if source.count(before) != 1:
            raise SystemExit(f"Mutation {name!r} no longer has exactly one source site")
        changed = source.replace(before, after, 1)
        item = dict(name=name, file=filename, before=before, after=after,
                    source_sha256=hashlib.sha256(source.encode()).hexdigest())
        try:
            compile(changed, filename, "exec")
        except SyntaxError as exc:
            item.update(status="invalid", log=str(exc))
            results.append(item)
            continue
        with tempfile.TemporaryDirectory(prefix="defense-cost-mutant-") as tmp:
            checkout = Path(tmp)
            for part in ("src", "tests", "scripts"):
                shutil.copytree(root / part, checkout / part,
                                ignore=shutil.ignore_patterns("__pycache__"))
            (checkout / filename).write_text(changed)
            try:
                run = subprocess.run(command, cwd=checkout, env=env, capture_output=True, text=True, timeout=60)
                log = run.stdout + run.stderr
                status = "survived" if run.returncode == 0 else "killed"
                if "Failed to import test module" in log or "Ran 0 tests" in log:
                    status = "invalid"
                item.update(status=status, returncode=run.returncode, log=log)
                if (status == "survived" and name in EQUIVALENT
                        and item["source_sha256"] == EQUIVALENT_SOURCE_SHA256):
                    item["equivalence_review"] = EQUIVALENT[name]
            except subprocess.TimeoutExpired:
                item.update(status="timeout")
        results.append(item)
    counts = {s: sum(r["status"] == s for r in results)
              for s in ("killed", "survived", "invalid", "timeout")}
    counts["equivalent_survivors"] = sum("equivalence_review" in r for r in results)
    report = dict(scope="Explicit #23 semantic mutations only; not a whole-project mutation score.",
                  command=command, baseline=baseline.stdout + baseline.stderr,
                  counts=counts, mutations=results)
    if args.report:
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(counts, sort_keys=True))
    return int(counts["survived"] > counts["equivalent_survivors"]
               or counts["invalid"] > 0 or counts["timeout"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
