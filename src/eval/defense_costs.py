"""Paired clean-defense measurements; consumes the #10 JSONL field names."""

from __future__ import annotations

from collections import defaultdict
from itertools import chain
import json
import math
from statistics import mean, median, quantiles
from time import perf_counter


def _number(value, name, low=None, high=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if low is not None and value < low or high is not None and value > high:
        raise ValueError(f"{name} out of range")
    return float(value)


def _setting(name, params):
    if not isinstance(name, str) or not name.strip() or not isinstance(params, dict):
        raise ValueError("setting needs a defense name and parameter object")
    return name, json.dumps(params, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _example_id(value):
    if type(value) is int:
        value = str(value)
    if not isinstance(value, str) or not value.strip():
        raise ValueError("example_id must be a nonempty string or integer")
    return value


def _metadata(model, vision_encoder, seed):
    if not isinstance(model, str) or not model.strip() or not isinstance(vision_encoder, str) or type(seed) is not int:
        raise ValueError("invalid model, vision_encoder, or seed")


def analyze_costs(rows, expected_settings, *, max_drop_pp=3.0, keep=2):
    """Compare exact paired example sets per model/encoder/seed.

    All expected settings must be present for every baseline group. A setting
    must meet the accuracy budget on every reported seed. Choose up to ``keep``
    settings per model/encoder/defense by lowest worst-seed accuracy drop,
    with canonical parameters as the final tie-break.
    """
    max_drop_pp = _number(max_drop_pp, "max_drop_pp", 0, 100)
    if type(keep) is not int or keep not in (1, 2):
        raise ValueError("keep must be 1 or 2")
    baseline_key = _setting("none", {})
    expected = [_setting(s["defense"], s["defense_params"]) for s in expected_settings]
    if not expected or len(set(expected)) != len(expected) or any(k[0] == "none" for k in expected):
        raise ValueError("expected settings must be nonempty, unique defenses other than none")
    allowed = set(expected) | {baseline_key}
    groups = defaultdict(lambda: defaultdict(dict))
    for raw in rows:
        row = raw.to_dict() if hasattr(raw, "to_dict") else raw
        if (row["attack"] != "none" or _number(row["eps"], "eps", 0) != 0
                or type(row["steps"]) is not int or row["steps"] != 0 or row["adaptive"] is not False):
            raise ValueError("only clean, non-adaptive results are accepted")
        if row["target_hit"] is not None:
            raise ValueError("clean rows must not contain target hits")
        # A defense's cost is relative to its own model and random run. Pooling
        # these groups could hide a loss on one model behind another's gain.
        group = (row["model"], row["vision_encoder"], row["seed"])
        _metadata(*group)
        if not isinstance(row["prediction"], str):
            raise ValueError("prediction must be a string")
        key = _setting(row["defense"], row["defense_params"])
        if key not in allowed:
            raise ValueError(f"unexpected defense setting: {key}")
        example_id = _example_id(row["example_id"])
        if example_id in groups[group][key]:
            raise ValueError(f"duplicate example {example_id}")
        groups[group][key][example_id] = (
            _number(row["vqa_acc"], "vqa_acc", 0, 1),
            _number(row["latency_ms"], "latency_ms", 0),
        )
    if not groups:
        raise ValueError("no clean results")
    report = []
    by_setting = defaultdict(list)
    for (model, encoder, seed), conditions in sorted(groups.items()):
        if set(conditions) != allowed:
            raise ValueError(f"missing baseline or expected setting for {model}/{encoder}/{seed}")
        baseline = conditions[baseline_key]
        ids = sorted(baseline)
        # Clean accuracy includes every example and preserves partial VQA credit.
        # Filtering to baseline-correct examples would answer an ASR question.
        base_acc = mean(baseline[i][0] for i in ids)
        base_latency = median(baseline[i][1] for i in ids)
        for key in sorted(expected):
            samples = conditions[key]
            # Exact pairing prevents a missing or easier subset from making a
            # defense appear more accurate or faster than its baseline.
            if set(samples) != set(baseline):
                raise ValueError(f"example IDs do not match baseline for {model}/{key}")
            accuracy = mean(samples[i][0] for i in ids)
            drop = (base_acc - accuracy) * 100
            # Round only the comparison boundary: binary floating-point must not
            # turn an exact 3 percentage-point drop into an ineligible setting.
            eligible = round(drop, 10) <= max_drop_pp
            # Subtract times for the same example before taking the median:
            # different questions can have very different inference costs.
            added_latencies = [samples[i][1] - baseline[i][1] for i in ids]
            q1, _, q3 = quantiles(added_latencies, method="inclusive") if len(ids) > 1 else (0, 0, 0)
            item = dict(model=model, vision_encoder=encoder, seed=seed,
                        defense=key[0], defense_params=json.loads(key[1]),
                        n=len(ids), baseline_accuracy=base_acc, accuracy=accuracy,
                        accuracy_drop_pp=drop, baseline_latency_ms=base_latency,
                        latency_ms=median(samples[i][1] for i in ids),
                        added_latency_ms=median(added_latencies),
                        added_latency_iqr_ms=q3 - q1,
                        eligible=eligible, selected=False)
            report.append(item)
            by_setting[model, encoder, key[0], key[1]].append(item)

    candidates = defaultdict(list)
    for (model, encoder, name, params), measurements in by_setting.items():
        ranked = candidates[model, encoder, name]
        if all(r["eligible"] for r in measurements):
            worst_drop = max(round(r["accuracy_drop_pp"], 10) for r in measurements)
            ranked.append((worst_drop, params))

    selections = []
    for (model, encoder, name), ranked in sorted(candidates.items()):
        chosen = sorted(ranked)[:keep]
        for _, params in chosen:
            for item in by_setting[model, encoder, name, params]:
                item["selected"] = True
        selections.append(dict(model=model, vision_encoder=encoder, defense=name,
                               settings=[json.loads(params) for _, params in chosen]))
    return report, selections


def measure_clean_condition(samples, predict, score, *, model, vision_encoder,
                            defense_name, defense_params, seed, synchronize,
                            defense=None, warmup=3, repetitions=5, clock=perf_counter):
    """Yield #10 rows for already canonical samples (id, image, question, answers).

    ``predict(image, question)`` uses the shared model's ``answer`` method;
    ``score(prediction, answers)`` is the project's agreed VQA metric. Defense
    and inference are timed together, synchronized on both ends. Loading,
    image preparation, scoring, and warm-up are excluded. Supply a CUDA device
    synchronization callback for GPU work, or ``lambda: None`` on CPU. The
    Each row reports the median of repetitions timed calls and scores the first
    measured prediction. The caller must construct seedable stochastic defenses
    and record the seed, repetition count, and RNG policy with run artifacts.
    """
    if type(warmup) is not int or warmup < 1:
        raise ValueError("warmup must be a positive integer")
    if type(repetitions) is not int or repetitions < 1:
        raise ValueError("repetitions must be a positive integer")
    _metadata(model, vision_encoder, seed)
    key = _setting(defense_name, defense_params)
    if (key == _setting("none", {})) != (defense is None) or (defense_name == "none" and defense_params):
        raise ValueError("none/{} baseline requires no defense; other conditions require a defense")
    iterator = iter(samples)
    first = next(iterator, None)
    if first is None:
        raise ValueError("samples must not be empty")

    def run(sample):
        _, image, question, _ = sample
        _example_id(sample[0])
        prediction = predict(image if defense is None else defense(image), question)
        if not isinstance(prediction, str):
            raise ValueError("prediction must be a string")
        return prediction

    # Exclude first-use initialization from steady-state inference costs.
    for _ in range(warmup):
        run(first)
    synchronize()
    for sample in chain((first,), iterator):
        # CUDA launches asynchronously. Waiting on both sides charges the
        # defense and inference their actual work, without previous GPU work.
        latencies = []
        for repetition in range(repetitions):
            synchronize()
            start = clock()
            measured_prediction = run(sample)
            synchronize()
            elapsed = _number((clock() - start) * 1000, "latency_ms", 0)
            latencies.append(elapsed)
            if repetition == 0:
                prediction = measured_prediction
        # Score after stopping the timer: answer matching is evaluation overhead,
        # not latency that a user pays for the model and preprocessing defense.
        yield dict(example_id=_example_id(sample[0]), model=model, vision_encoder=vision_encoder,
                   attack="none", eps=0.0, steps=0, defense=defense_name,
                   defense_params=dict(defense_params), adaptive=False,
                   prediction=prediction, vqa_acc=_number(score(prediction, sample[3]), "vqa_acc", 0, 1),
                   target_hit=None, latency_ms=median(latencies), seed=seed)
