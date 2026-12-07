"""Single-writer experiment orchestration; model/attack adapters are explicit.

The backend owns canonical pixels, PNG serialization and perturbation validation.
The runner owns durable progress, condition identity and non-adaptive image reuse.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Protocol

from .logging import OPTIONAL_RESULT_FIELDS, RESULT_FIELDS

_REQUIRED_FIELDS = frozenset(RESULT_FIELDS)
_ALLOWED_FIELDS = _REQUIRED_FIELDS.union(OPTIONAL_RESULT_FIELDS)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def _number(value, name, minimum=0):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < minimum):
        raise ValueError(f"{name} must be finite and >= {minimum}")


def validate_config(config):
    """Validate a single model/attack with a defense grid (no implicit defaults)."""
    required = {"model", "vision_encoder", "attack", "defenses", "adaptive", "seed", "subset", "backend", "provenance"}
    if not isinstance(config, dict) or set(config) != required:
        raise ValueError(f"config keys must be {sorted(required)}")
    for key in ("model", "subset", "backend", "provenance"):
        if not isinstance(config[key], str) or not config[key].strip():
            raise ValueError(f"{key} must be a nonempty string")
    if not isinstance(config["vision_encoder"], str):
        raise ValueError("vision_encoder must be a string")
    if not isinstance(config["adaptive"], bool):
        raise ValueError("adaptive must be boolean")
    if type(config["seed"]) is not int or config["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer")
    attack = config["attack"]
    if not isinstance(attack, dict) or set(attack) != {"name", "eps", "steps", "params"}:
        raise ValueError("attack needs name, eps, steps and params")
    if not isinstance(attack["name"], str) or not attack["name"]:
        raise ValueError("attack name must be nonempty")
    _number(attack["eps"], "eps")
    if attack["eps"] > 1 or type(attack["steps"]) is not int or attack["steps"] < 0 or not isinstance(attack["params"], dict):
        raise ValueError("invalid attack eps, steps or params")
    if attack["name"] == "none" and (attack["eps"] != 0 or attack["steps"] != 0 or config["adaptive"] or attack["params"]):
        raise ValueError("clean attack requires eps=steps=0, params={} and adaptive=false")
    target = attack["params"].get("target")
    if target is not None and (not isinstance(target, str) or not target.strip()):
        raise ValueError("attack target must be a nonempty string or null")
    defenses = config["defenses"]
    if not isinstance(defenses, list) or not defenses:
        raise ValueError("defenses must be a nonempty list")
    for defense in defenses:
        if (not isinstance(defense, dict) or set(defense) != {"name", "params"}
                or not isinstance(defense["name"], str) or not defense["name"]
                or not isinstance(defense["params"], dict)):
            raise ValueError("each defense needs name and params")
        if defense["name"] == "none" and defense["params"]:
            raise ValueError("no-defense params must be empty")
    if len({canonical(d) for d in defenses}) != len(defenses):
        raise ValueError("duplicate defense condition")
    canonical(config)


class Backend(Protocol):
    """Trusted Python adapter. No model or attack adapter is shipped on main yet.

    examples(config) returns a list of {example_id: str, fingerprint: str, ...}.
    fingerprint must hash canonical image bytes, question, answers and split.
    provenance config must identify adapter code, preprocessing and model revision.
    validate_png MUST check decoded RGB shape/range, clean identity and the epsilon
    budget against this example, including when reusing a cached PNG.
    predict returns text; score returns vqa_acc and target_hit outside timing.
    """
    def examples(self, config): ...
    def craft(self, example, attack, defense, seed): ...
    def save_png(self, image, path): ...
    def validate_png(self, path, example, attack): ...
    def load_png(self, path): ...
    def synchronize(self): ...
    def predict(self, image, example, defense, seed): ...
    def score(self, prediction, example): ...


def _atomic_write(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _atomic_json(path, value):
    # An interrupted write must leave the previous manifest or checksum intact.
    _atomic_write(path, (canonical(value) + "\n").encode())


@contextmanager
def _single_writer(directory):
    import fcntl
    with (directory / ".lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("another writer owns this run directory") from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _read_progress(path, config, examples, target):
    """Recover only an unterminated final append; validate every complete row."""
    if not path.exists():
        return set()
    data = path.read_bytes()
    # JSONL records end at LF. A CR anywhere else must never trigger truncation.
    *lines, tail = data.split(b"\n")
    done = set()
    backfilled = False
    ids = {e["example_id"] for e in examples}
    defenses = {canonical(d) for d in config["defenses"]}
    expected = {
        "model": config["model"],
        "vision_encoder": config["vision_encoder"],
        "attack": config["attack"]["name"],
        "eps": config["attack"]["eps"],
        "steps": config["attack"]["steps"],
        "adaptive": config["adaptive"],
        "seed": config["seed"],
    }
    for index, line in enumerate(lines):
        row = json.loads(line)
        _validate_result(row)
        condition = canonical({"name": row["defense"], "params": row["defense_params"]})
        if any(row.get(k) != v for k, v in expected.items()) or row["example_id"] not in ids or condition not in defenses:
            raise ValueError("existing row belongs to a different run")
        if "target" in row and row["target"] != target:
            raise ValueError("existing row target does not match the run")
        if target is not None and "target" not in row:
            # The caller has already matched the config to the saved manifest.
            row["target"] = target
            lines[index] = canonical(row).encode()
            backfilled = True
        key = (row["example_id"], condition)
        if key in done:
            raise ValueError("duplicate result row")
        done.add(key)
    if tail:
        # A killed append can split either JSON syntax or a UTF-8 character.
        try:
            json.loads(tail)
        except (json.JSONDecodeError, UnicodeDecodeError):
            pass
        else:
            raise ValueError("complete final JSON row lacks a newline; inspect before resuming")
    if backfilled:
        # Replace progress only after validating every complete row and the tail.
        _atomic_write(path, b"\n".join(lines) + b"\n")
    elif tail:
        with path.open("r+b") as handle:
            handle.truncate(len(data) - len(tail))
            handle.flush()
            os.fsync(handle.fileno())
    return done


def _validate_result(row):
    if (not isinstance(row, dict) or not _REQUIRED_FIELDS <= row.keys() <= _ALLOWED_FIELDS
            or not isinstance(row["prediction"], str)):
        raise ValueError("invalid result schema or prediction")
    for name in ("example_id", "model", "attack", "defense"):
        if not isinstance(row[name], str) or not row[name].strip():
            raise ValueError(f"invalid result {name}")
    if not isinstance(row["vision_encoder"], str) or not isinstance(row["defense_params"], dict):
        raise ValueError("invalid result encoder or defense parameters")
    if type(row["adaptive"]) is not bool or type(row["steps"]) is not int or row["steps"] < 0 or type(row["seed"]) is not int:
        raise ValueError("invalid result adaptive, steps or seed")
    _number(row["eps"], "eps")
    canonical(row["defense_params"])
    _number(row["vqa_acc"], "vqa_acc")
    if row["vqa_acc"] > 1 or (row["target_hit"] is not None and type(row["target_hit"]) is not bool):
        raise ValueError("invalid score or target_hit")
    if row["attack"] == "none" and row["target_hit"] is not None:
        raise ValueError("clean results require target_hit=None")
    target = row.get("target")
    if target is not None and (row["attack"] == "none" or not isinstance(target, str) or not target.strip()):
        raise ValueError("invalid result target")
    _number(row["latency_ms"], "latency_ms")


def run(config, backend: Backend, directory, *, clock=time.perf_counter, warmup=1):
    """Append each result durably; reuse validated PNGs across defenses/restarts.

    directory must be private to one config. Same example-derived seed is used
    for craft and inference independently of ordering/resume. A model is loaded
    once by the caller, not once per condition. Backend handles RNG isolation.
    """
    validate_config(config)
    target = config["attack"]["params"].get("target")
    if type(warmup) is not int or warmup < 0:
        raise ValueError("warmup must be a nonnegative integer")
    examples = backend.examples(config)
    if not isinstance(examples, list) or not examples:
        raise ValueError("backend must return a nonempty example list")
    for e in examples:
        if any(not isinstance(e.get(k), str) or not e[k] for k in ("example_id", "fingerprint")):
            raise ValueError("examples need nonempty string IDs and content fingerprints")
    if len({e["example_id"] for e in examples}) != len(examples):
        raise ValueError("duplicate example IDs")
    # Config provenance and data hashes prevent resume from mixing model, target,
    # preprocessing or subset revisions. Warmup and runner version also affect
    # measurement behavior, so changing either starts a different run.
    identity = {"runner_version": 1, "warmup": warmup, "config": config, "examples": [{k: e[k] for k in ("example_id", "fingerprint")} for e in examples]}
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with _single_writer(directory):
        manifest = directory / "run.json"
        results = directory / "results.jsonl"
        if manifest.exists():
            # Use the same serialization as artifact keys, where 75 and 75.0 differ.
            if canonical(json.loads(manifest.read_text())) != canonical(identity):
                raise ValueError("run identity changed; use a new output directory")
        elif results.exists():
            raise ValueError("results exist without a run identity")
        else:
            _atomic_json(manifest, identity)
        done = _read_progress(results, config, examples, target)
        cache = directory / "images"
        cache.mkdir(exist_ok=True)
        count = 0
        warmed = set()
        for example in examples:
            # Derive randomness from the example rather than its loop position:
            # skipping completed work after a restart must not change the attack.
            seed = int(digest([config["seed"], example["example_id"]])[:8], 16)
            for defense in config["defenses"]:
                condition = canonical(defense)
                key = (example["example_id"], condition)
                if key in done:
                    continue
                # Standard attacks reuse one saved image across all defenses.
                # Adaptive attacks know the defense, so each needs its own image.
                artifact = digest([digest(identity), example["example_id"], defense if config["adaptive"] else None])
                image_path = cache / (artifact + ".png")
                checksum = cache / (artifact + ".json")
                if checksum.exists():
                    # The checksum catches changed bytes; it does not prove that
                    # those pixels obey the attack budget. Decode validation below
                    # checks that separate contract against the clean example.
                    if not image_path.exists() or json.loads(checksum.read_text()) != {"sha256": hashlib.sha256(image_path.read_bytes()).hexdigest()}:
                        raise ValueError("cached image checksum mismatch")
                else:
                    image = backend.craft(example, config["attack"], defense if config["adaptive"] else None, seed)
                    temporary = cache / (artifact + ".tmp.png")
                    backend.save_png(image, temporary)
                    backend.validate_png(temporary, example, config["attack"])
                    with temporary.open("rb") as handle:
                        os.fsync(handle.fileno())
                    # Expose only a complete, validated PNG. Write its checksum
                    # last so an interrupted publication is regenerated on resume.
                    os.replace(temporary, image_path)
                    _atomic_json(checksum, {"sha256": hashlib.sha256(image_path.read_bytes()).hexdigest()})
                backend.validate_png(image_path, example, config["attack"])
                image = backend.load_png(image_path)
                if condition not in warmed:
                    for _ in range(warmup):
                        backend.predict(image, example, defense, seed)
                    warmed.add(condition)
                # Wait around inference because GPU calls return before the GPU
                # finishes. Include defense work, but keep answer scoring outside
                # the timer so metric implementation does not distort latency.
                backend.synchronize()
                start = clock()
                prediction = backend.predict(image, example, defense, seed)
                backend.synchronize()
                latency_ms = (clock() - start) * 1000
                score, hit = backend.score(prediction, example)
                row = {
                    "example_id": example["example_id"],
                    "model": config["model"],
                    "vision_encoder": config["vision_encoder"],
                    "attack": config["attack"]["name"],
                    "eps": config["attack"]["eps"],
                    "steps": config["attack"]["steps"],
                    "defense": defense["name"],
                    "defense_params": defense["params"],
                    "adaptive": config["adaptive"],
                    "prediction": prediction,
                    "vqa_acc": score,
                    "target_hit": hit,
                    "latency_ms": latency_ms,
                    "seed": config["seed"],
                }
                if target is not None:
                    row["target"] = target
                _validate_result(row)
                with results.open("a") as handle:
                    # Persist each completed example before marking it done:
                    # a dead notebook session should lose at most its current row.
                    handle.write(canonical(row) + "\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                done.add(key)
                count += 1
        return count


def estimate_hours(*, examples, defenses, steps, eot_samples, step_seconds, inference_seconds, adaptive, attack=True):
    """Estimate generation + evaluation GPU hours from measured seconds.

    step_seconds is one forward/backward sample (not an EOT-averaged step).
    inference_seconds includes preprocessing defense + answer generation.
    Excludes loading, warmup and disk I/O; callers must budget those separately.
    """
    for key, value in (("examples", examples), ("defenses", defenses), ("eot_samples", eot_samples)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{key} must be a positive integer")
    if type(steps) is not int or steps < 0 or type(adaptive) is not bool or type(attack) is not bool:
        raise ValueError("invalid steps/adaptive/attack")
    _number(step_seconds, "step_seconds")
    _number(inference_seconds, "inference_seconds")
    # EOT evaluates several samples per gradient step. Nonadaptive generation is
    # paid once; only adaptive attacks repeat it for every defense configuration.
    generation = examples * (defenses if adaptive else 1) * steps * eot_samples * step_seconds if attack else 0
    return (generation + examples * defenses * inference_seconds) / 3600
