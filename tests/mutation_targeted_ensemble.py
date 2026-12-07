"""Run explicit targeted-attack mutations in disposable source copies."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time


def run_campaign(root, python, test_args, mutations, output, timeout=60):
    root = Path(root)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    command = [str(python), "-m", "unittest", *test_args]
    baseline = subprocess.run(command, cwd=root, env=env, capture_output=True, text=True, timeout=timeout)
    if baseline.returncode or "Ran 0 tests" in baseline.stderr or "Ran " not in baseline.stderr:
        raise RuntimeError("Mutation baseline must run passing tests:\n" + baseline.stdout + baseline.stderr)
    results = []
    for mutation in mutations:
        source = root / mutation["file"]
        original = source.read_text()
        if original.count(mutation["before"]) != 1:
            raise ValueError(f"{mutation['name']}: expected exactly one mutation site")
        altered = original.replace(mutation["before"], mutation["after"], 1)
        row = {k: mutation[k] for k in ("name", "file", "before", "after")}
        row["source_sha256"] = hashlib.sha256(original.encode()).hexdigest()
        try:
            compile(altered, str(source), "exec")
        except SyntaxError as exc:
            row.update(status="invalid", reason=str(exc))
            results.append(row)
            continue
        with tempfile.TemporaryDirectory(prefix="m2-mutant-") as tmp:
            checkout = Path(tmp) / "repo"
            for directory in ("src", "tests"):
                shutil.copytree(root / directory, checkout / directory,
                                ignore=shutil.ignore_patterns("__pycache__"))
            (checkout / mutation["file"]).write_text(altered)
            start = time.monotonic()
            try:
                run = subprocess.run(command, cwd=checkout, env=env, capture_output=True, text=True, timeout=timeout)
                log = run.stdout + run.stderr
                status = "survived" if run.returncode == 0 else "killed"
                if "Failed to import test module" in log or "Ran 0 tests" in log:
                    status = "invalid"
                row.update(status=status, returncode=run.returncode, log=log)
            except subprocess.TimeoutExpired:
                row.update(status="timeout")
            row["seconds"] = round(time.monotonic() - start, 3)
        results.append(row)
    report = {
        "command": command,
        "baseline": baseline.stdout + baseline.stderr,
        "scope": "Explicit semantic mutations only; not a whole-project mutation score.",
        "counts": {status: sum(r["status"] == status for r in results) for status in ("killed", "survived", "invalid", "timeout")},
        "mutations": results,
    }
    Path(output).write_text(json.dumps(report, indent=2) + "\n")
    return report


file = 'src/attacks/targeted_ensemble.py'
sites = [
('reverse ascent', 'adversarial + self.step_size * gradient.sign()', 'adversarial - self.step_size * gradient.sign()'),
('ignore second surrogate', 'for name in self.encoders:\n                    leaf', 'for name in list(self.encoders)[:1]:\n                    leaf'),
('skip all optimization', 'for _ in range(self.steps):', 'for _ in range(0):'),
('one step only', 'for _ in range(self.steps):', 'for _ in range(1):'),
('ignore requested step size', 'self.step_size * gradient.sign()', 'self.eps * gradient.sign()'),
('omit projection', 'torch.maximum(lower, torch.minimum(upper,\n                    adversarial + self.step_size * gradient.sign())).detach()', '(adversarial + self.step_size * gradient.sign()).detach()'),
('reverse lower bound', '(original - self.eps).clamp(0, 1)', '(original + self.eps).clamp(0, 1)'),
('expand perturbation budget', '(original + self.eps).clamp(0, 1)', '(original + 2 * self.eps).clamp(0, 1)'),
('reuse first target for all surrogates', 'self.targets[name].to(device=features.device, dtype=features.dtype)', 'next(iter(self.targets.values())).to(device=features.device, dtype=features.dtype)'),
('replace cosine by dot product', 'F.cosine_similarity(features, target, dim=-1).mean()', '(features * target).sum(dim=-1).mean()'),
('do not snapshot targets', '_features(target, batch).detach().clone()', '_features(target, batch).detach()'),
('reuse input storage', 'original = x.detach().clone()', 'original = x.detach()'),
('disable target dimension check', 'target.shape[1] != features.shape[1]', 'False'),
('permit nondifferentiable output', 'if not score.requires_grad:', 'if False:'),
('remove PNG budget projection', 'torch.maximum(lo, torch.minimum(hi, (adversarial.detach().double() * 255).round()))', '(adversarial.detach().double() * 255).round()'),
('return unsaved adversarial pixels', 'return decoded', 'return adversarial.detach().clone()'),
('disable impossible PNG check', 'if (lo > hi).any():', 'if False:'),
('wrong PNG channel layout', 'pixels[0].permute(1, 2, 0)', 'pixels[0].permute(2, 1, 0)'),
('permit mismatched encoder targets', 'set(encoders) != set(targets)', 'False'),
('permit invalid epsilon', 'not 0 <= eps <= 1', 'False'),
('allow collapsed image batch', 'if features.shape[0] != len(x):', 'if False:'),
('sum gradient equivalence', 'gradient.add_(grad / len(self.encoders))', 'gradient.add_(grad)'),
]
mutations = [dict(name=n,file=file,before=b,after=a) for n,b,a in sites]


if __name__ == "__main__":
    import argparse
    import sys
    parser = argparse.ArgumentParser(description="Run explicit isolated targeted-attack source mutations.")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = run_campaign(Path(__file__).resolve().parents[1], sys.executable,
                          ["tests.test_targeted_ensemble"], mutations, args.output)
    report["equivalent_survivors"] = {"sum gradient equivalence":
        "Multiplying the ensemble mean gradient by a positive constant leaves its sign unchanged algebraically."}
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["counts"], sort_keys=True))
    unexpected = [m["name"] for m in report["mutations"]
                  if m["status"] != "killed" and not (m["status"] == "survived" and m["name"] in report["equivalent_survivors"])]
    if unexpected:
        print("Unexpected mutation outcomes: " + ", ".join(unexpected), file=sys.stderr)
        raise SystemExit(1)
