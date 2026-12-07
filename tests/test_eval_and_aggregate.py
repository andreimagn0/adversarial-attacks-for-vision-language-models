"""Tests for ASR metrics, JSONL results logging, and scripts/aggregate.py."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import warnings

from scripts.aggregate import aggregate_rows, average_over_seeds
from src.eval import (
    OPTIONAL_RESULT_FIELDS,
    RESULT_FIELDS,
    ResultRow,
    append_result,
    compute_targeted_asr,
    compute_untargeted_asr,
    load_results,
    write_results,
)


def _make_row(**overrides) -> ResultRow:
    base = {
        "example_id": "ex_1",
        "model": "Qwen/Qwen2.5-VL-3B-Instruct",
        "vision_encoder": "qwen2.5-vl",
        "attack": "none",
        "eps": 0.0,
        "steps": 0,
        "defense": "none",
        "defense_params": {},
        "adaptive": False,
        "prediction": "cat",
        "vqa_acc": 1.0,
        "target_hit": None,
        "latency_ms": 12.5,
        "seed": 42,
    }
    base.update(overrides)
    return ResultRow(**base)


class EvalMetricsTests(unittest.TestCase):
    def test_untargeted_asr_uses_clean_correct_denominator(self):
        clean = {"1": 1.0, "2": 1.0, "3": 0.333333, "4": 0.0}
        attacked = {"1": 0.0, "2": 1.0, "3": 0.0, "4": 0.0}
        asr, num, denom = compute_untargeted_asr(attacked, clean, correct_threshold=1.0)
        self.assertEqual(denom, 2)
        self.assertEqual(num, 1)
        self.assertAlmostEqual(asr, 0.5)

    def test_untargeted_asr_custom_threshold_and_zero_denom(self):
        clean = {"1": 0.666667, "2": 0.0}
        attacked = {"1": 0.0, "2": 0.0}
        asr, num, denom = compute_untargeted_asr(attacked, clean, correct_threshold=0.5)
        self.assertEqual((num, denom), (1, 1))
        self.assertAlmostEqual(asr, 1.0)

        asr_zero, num_zero, denom_zero = compute_untargeted_asr(
            {"1": 0.0}, {"1": 0.0}, correct_threshold=1.0
        )
        self.assertIsNone(asr_zero)
        self.assertEqual((num_zero, denom_zero), (0, 0))

    def test_targeted_asr_handles_none_and_booleans(self):
        self.assertEqual(compute_targeted_asr([None, None]), (None, None, None))
        asr, num, denom = compute_targeted_asr([True, False, True, None])
        self.assertEqual((num, denom), (2, 3))
        self.assertAlmostEqual(asr, 2 / 3)


class ResultLoggingTests(unittest.TestCase):
    def test_schema_fields_and_round_trip(self):
        self.assertEqual(
            RESULT_FIELDS,
            (
                "example_id",
                "model",
                "vision_encoder",
                "attack",
                "eps",
                "steps",
                "defense",
                "defense_params",
                "adaptive",
                "prediction",
                "vqa_acc",
                "target_hit",
                "latency_ms",
                "seed",
            ),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "nested" / "results.jsonl"
            row1 = _make_row(example_id=101, defense="jpeg", defense_params={"quality": 75})
            row2 = _make_row(example_id="102", attack="pgd", eps=8 / 255, steps=20, target_hit=True)
            write_results(path, [row1])
            append_result(path, row2.to_dict())

            loaded = load_results([path])
            self.assertEqual(len(loaded), 2)
            self.assertEqual(loaded[0].example_id, "101")
            self.assertEqual(loaded[0].defense_params, {"quality": 75})
            self.assertTrue(loaded[1].target_hit)

    def test_optional_target_field(self):
        self.assertEqual(OPTIONAL_RESULT_FIELDS, ("target",))
        row = _make_row(attack="pgd_targeted", target_hit=True, target="banana")
        self.assertEqual(ResultRow.from_dict(json.loads(row.to_json())), row)
        self.assertIsNone(_make_row().target)
        # Rows written before the field existed still load, with target None.
        legacy = {k: v for k, v in _make_row().to_dict().items() if k != "target"}
        self.assertIsNone(ResultRow.from_dict(legacy).target)
        for bad in ("", "  ", 3):
            with self.assertRaises(ValueError):
                _make_row(target=bad)

    def test_validation_rejects_bad_rows(self):
        with self.assertRaises(ValueError):
            _make_row(vqa_acc=1.2)
        with self.assertRaises(ValueError):
            _make_row(eps=-0.1)
        with self.assertRaises(ValueError):
            _make_row(steps=-1)
        with self.assertRaises(ValueError):
            _make_row(adaptive="yes")
        with self.assertRaises(ValueError):
            _make_row(defense_params=["bad"])
        with self.assertRaises(ValueError):
            ResultRow.from_dict({"example_id": "1"})

    def test_load_results_reports_file_and_line_on_error(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "bad.jsonl"
            path.write_text(_make_row().to_json() + "\n{bad json\n", encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                load_results([path])
            self.assertIn("bad.jsonl:2:", str(ctx.exception))


class AggregateTests(unittest.TestCase):
    def test_aggregate_rows_computes_clean_untargeted_and_targeted(self):
        rows = [
            # Clean baseline: 2 of 3 clean-correct
            _make_row(example_id="1", vqa_acc=1.0, latency_ms=10.0),
            _make_row(example_id="2", vqa_acc=1.0, latency_ms=20.0),
            _make_row(example_id="3", vqa_acc=0.0, latency_ms=30.0),
            # Clean + JPEG defense (not an attack -> untargeted_asr is empty)
            _make_row(
                example_id="1",
                defense="jpeg",
                defense_params={"quality": 75},
                vqa_acc=1.0,
                latency_ms=15.0,
            ),
            _make_row(
                example_id="2",
                defense="jpeg",
                defense_params={"quality": 75},
                vqa_acc=0.0,
                latency_ms=25.0,
            ),
            _make_row(
                example_id="3",
                defense="jpeg",
                defense_params={"quality": 75},
                vqa_acc=0.0,
                latency_ms=35.0,
            ),
            # Untargeted PGD attack: flips example 1 (1 of 2 clean-correct)
            _make_row(
                example_id="1",
                attack="pgd",
                eps=8 / 255,
                steps=20,
                vqa_acc=0.0,
                latency_ms=12.0,
            ),
            _make_row(
                example_id="2",
                attack="pgd",
                eps=8 / 255,
                steps=20,
                vqa_acc=1.0,
                latency_ms=14.0,
            ),
            _make_row(
                example_id="3",
                attack="pgd",
                eps=8 / 255,
                steps=20,
                vqa_acc=0.0,
                latency_ms=16.0,
            ),
            # Targeted PGD attack: 2 of 3 hit target, 2 of 2 clean-correct flipped
            _make_row(
                example_id="1",
                attack="pgd_targeted",
                eps=8 / 255,
                steps=20,
                vqa_acc=0.0,
                target="banana",
                target_hit=True,
                latency_ms=11.0,
            ),
            _make_row(
                example_id="2",
                attack="pgd_targeted",
                eps=8 / 255,
                steps=20,
                vqa_acc=0.0,
                target="banana",
                target_hit=True,
                latency_ms=13.0,
            ),
            _make_row(
                example_id="3",
                attack="pgd_targeted",
                eps=8 / 255,
                steps=20,
                vqa_acc=0.0,
                target="banana",
                target_hit=False,
                latency_ms=15.0,
            ),
        ]

        summaries = aggregate_rows(rows)
        by_key = {(s["attack"], s["defense"]): s for s in summaries}

        clean = by_key[("none", "none")]
        self.assertEqual(clean["n_examples"], 3)
        self.assertAlmostEqual(float(clean["accuracy"]), 2 / 3, places=5)
        self.assertEqual(clean["untargeted_asr"], "")
        self.assertEqual(clean["targeted_asr"], "")
        self.assertAlmostEqual(float(clean["median_latency_ms"]), 20.0, places=5)

        clean_jpeg = by_key[("none", "jpeg")]
        self.assertEqual(clean_jpeg["defense_params"], '{"quality":75}')
        self.assertAlmostEqual(float(clean_jpeg["accuracy"]), 1 / 3, places=5)
        self.assertEqual(clean_jpeg["untargeted_asr"], "")

        pgd = by_key[("pgd", "none")]
        self.assertAlmostEqual(float(pgd["accuracy"]), 1 / 3, places=5)
        self.assertAlmostEqual(float(pgd["untargeted_asr"]), 0.5, places=5)
        self.assertEqual(pgd["untargeted_asr_num"], "1")
        self.assertEqual(pgd["untargeted_asr_denom"], "2")
        self.assertEqual(pgd["correct_rule"], "vqa_acc >= 1")
        self.assertEqual(pgd["targeted_asr"], "")

        pgd_t = by_key[("pgd_targeted", "none")]
        self.assertAlmostEqual(float(pgd_t["accuracy"]), 0.0, places=5)
        self.assertAlmostEqual(float(pgd_t["untargeted_asr"]), 1.0, places=5)
        self.assertAlmostEqual(float(pgd_t["targeted_asr"]), 2 / 3, places=5)
        self.assertEqual(pgd_t["targeted_asr_num"], "2")
        self.assertEqual(pgd_t["targeted_asr_denom"], "3")
        self.assertEqual(pgd_t["targeted_excluded"], "0")
        self.assertEqual(pgd["targeted_excluded"], "")
        self.assertEqual(clean["targeted_excluded"], "")

    def test_duplicate_example_in_condition_raises(self):
        rows = [_make_row(example_id="1"), _make_row(example_id="1")]
        with self.assertRaises(ValueError):
            aggregate_rows(rows)

    def test_cli_end_to_end(self):
        repo_root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            jsonl_dir = tmp / "runs"
            write_results(
                jsonl_dir / "clean.jsonl",
                [_make_row(example_id="1", vqa_acc=1.0), _make_row(example_id="2", vqa_acc=0.0)],
            )
            write_results(
                jsonl_dir / "fgsm.jsonl",
                [
                    _make_row(example_id="1", attack="fgsm", eps=4 / 255, steps=1, vqa_acc=0.0),
                    _make_row(example_id="2", attack="fgsm", eps=4 / 255, steps=1, vqa_acc=0.0),
                ],
            )
            out_csv = tmp / "summary.csv"
            proc = subprocess.run(
                [sys.executable, "scripts/aggregate.py", str(jsonl_dir), "-o", str(out_csv)],
                cwd=repo_root,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertTrue(out_csv.exists())
            with out_csv.open("r", encoding="utf-8", newline="") as handle:
                parsed = list(csv.DictReader(handle))
            self.assertEqual(len(parsed), 2)
            fgsm_row = next(r for r in parsed if r["attack"] == "fgsm")
            self.assertAlmostEqual(float(fgsm_row["untargeted_asr"]), 1.0, places=5)
            self.assertEqual(fgsm_row["untargeted_asr_denom"], "1")


def _rows(accs, **overrides) -> list[ResultRow]:
    """One row per example: ``accs`` maps example_id -> vqa_acc."""
    return [_make_row(example_id=eid, vqa_acc=acc, **overrides) for eid, acc in accs.items()]


_JPEG = {"defense": "jpeg", "defense_params": {"quality": 50}}
_PGD = {"attack": "pgd", "eps": 8 / 255, "steps": 20}


class CleanBaselineTests(unittest.TestCase):
    def test_defended_attack_uses_clean_run_with_same_defense(self):
        rows = (
            _rows({"1": 1.0, "2": 1.0})  # clean, no defense: both correct
            + _rows({"1": 1.0, "2": 0.0}, **_JPEG)  # clean + JPEG: JPEG alone breaks 2
            + _rows({"1": 1.0, "2": 0.0}, **_JPEG, **_PGD)  # PGD + JPEG: no extra flips
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # matched baseline must not warn
            summaries = aggregate_rows(rows)
        pgd_jpeg = next(s for s in summaries if s["attack"] == "pgd")
        # Against the undefended run this would be 1/2; the JPEG clean run gives 0/1.
        self.assertEqual(pgd_jpeg["untargeted_asr_num"], "0")
        self.assertEqual(pgd_jpeg["untargeted_asr_denom"], "1")
        self.assertEqual(pgd_jpeg["baseline"], "matched_defense")

    def test_defense_params_must_match(self):
        rows = (
            _rows({"1": 1.0, "2": 1.0})
            + _rows({"1": 1.0, "2": 0.0}, defense="jpeg", defense_params={"quality": 90})
            + _rows({"1": 1.0, "2": 0.0}, **_JPEG, **_PGD)  # quality 50, no clean q=50 run
        )
        with self.assertWarns(UserWarning):
            summaries = aggregate_rows(rows)
        pgd_jpeg = next(s for s in summaries if s["attack"] == "pgd")
        self.assertEqual(pgd_jpeg["baseline"], "undefended_fallback")

    def test_falls_back_to_undefended_clean_run_with_warning(self):
        rows = _rows({"1": 1.0, "2": 1.0}) + _rows({"1": 1.0, "2": 0.0}, **_JPEG, **_PGD)
        with self.assertWarns(UserWarning):
            summaries = aggregate_rows(rows)
        pgd_jpeg = next(s for s in summaries if s["attack"] == "pgd")
        self.assertEqual(pgd_jpeg["untargeted_asr_num"], "1")
        self.assertEqual(pgd_jpeg["untargeted_asr_denom"], "2")
        self.assertEqual(pgd_jpeg["baseline"], "undefended_fallback")

    def test_undefended_attack_uses_undefended_clean_run(self):
        rows = _rows({"1": 1.0, "2": 1.0}) + _rows({"1": 0.0, "2": 1.0}, **_PGD)
        pgd = next(s for s in aggregate_rows(rows) if s["attack"] == "pgd")
        self.assertEqual(pgd["baseline"], "matched_defense")
        self.assertEqual(pgd["untargeted_asr_num"], "1")

    def test_missing_baseline_warns_and_leaves_asr_empty(self):
        rows = (
            _rows({"1": 1.0}, seed=0)
            + _rows({"1": 1.0}, seed=1)
            + _rows({"1": 0.0}, seed=7, **_PGD)  # no clean run at seed 7, two candidates
        )
        with self.assertWarns(UserWarning):
            summaries = aggregate_rows(rows)
        pgd = next(s for s in summaries if s["attack"] == "pgd")
        self.assertEqual(pgd["untargeted_asr"], "")
        self.assertEqual(pgd["baseline"], "")

    def test_single_clean_seed_is_reused_for_all_attack_seeds(self):
        rows = _rows({"1": 1.0}, seed=0)
        for seed in (1, 2, 3):
            rows += _rows({"1": 0.0}, seed=seed, **_PGD)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            summaries = aggregate_rows(rows)
        for s in summaries:
            if s["attack"] == "pgd":
                self.assertEqual(s["untargeted_asr_num"], "1")
                self.assertEqual(s["baseline"], "matched_defense")

    def test_ambiguous_clean_baselines_raise(self):
        rows = _rows({"1": 1.0}) + _rows({"1": 1.0}, vision_encoder="clip-vit-l-336")
        with self.assertRaises(ValueError):
            aggregate_rows(rows)


_TGT = {"attack": "pgd_targeted", "eps": 8 / 255, "steps": 20, "target": "banana"}


def _clean(preds, **overrides) -> list[ResultRow]:
    """Clean rows: ``preds`` maps example_id -> clean prediction."""
    return [_make_row(example_id=eid, prediction=p, **overrides) for eid, p in preds.items()]


def _targeted(hits, **overrides) -> list[ResultRow]:
    """Targeted attack rows: ``hits`` maps example_id -> target_hit."""
    fields = {**_TGT, **overrides}
    return [
        _make_row(example_id=eid, vqa_acc=0.0, target_hit=hit, prediction="banana", **fields)
        for eid, hit in hits.items()
    ]


class TargetedExclusionTests(unittest.TestCase):
    def _summary(self, rows, attack="pgd_targeted"):
        return next(s for s in aggregate_rows(rows) if s["attack"] == attack)

    def test_clean_prediction_equal_to_target_is_excluded(self):
        # Example 1 already answers the target ("Banana." normalizes to "banana").
        rows = _clean({"1": "Banana.", "2": "cat", "3": "dog"}) + _targeted(
            {"1": True, "2": True, "3": False}
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            summary = self._summary(rows)
        self.assertEqual(summary["targeted_excluded"], "1")
        self.assertEqual(summary["targeted_asr_num"], "1")
        self.assertEqual(summary["targeted_asr_denom"], "2")
        self.assertAlmostEqual(float(summary["targeted_asr"]), 0.5, places=5)

    def test_all_examples_excluded_leaves_asr_empty(self):
        rows = _clean({"1": "banana"}) + _targeted({"1": True})
        summary = self._summary(rows)
        self.assertEqual(summary["targeted_asr"], "")
        self.assertEqual(summary["targeted_excluded"], "1")

    def test_uses_clean_run_with_same_defense(self):
        # Undefended, the model already says "banana"; under JPEG it says "apple",
        # so under JPEG the hit counts.
        rows = (
            _clean({"1": "banana"})
            + _clean({"1": "apple"}, **_JPEG)
            + _targeted({"1": True}, **_JPEG)
        )
        summary = self._summary(rows)
        self.assertEqual(summary["targeted_excluded"], "0")
        self.assertEqual(summary["targeted_asr_num"], "1")
        self.assertEqual(summary["targeted_asr_denom"], "1")

    def test_missing_target_warns_and_excludes_nothing(self):
        rows = _clean({"1": "banana", "2": "cat"}) + _targeted(
            {"1": True, "2": False}, target=None
        )
        with self.assertWarnsRegex(UserWarning, "no 'target' field"):
            summary = self._summary(rows)
        self.assertEqual(summary["targeted_excluded"], "0")
        self.assertEqual(summary["targeted_asr_denom"], "2")

    def test_missing_baseline_excludes_nothing(self):
        rows = _clean({"1": "banana"}, seed=0) + _clean({"1": "banana"}, seed=1) + _targeted(
            {"1": True}, seed=7
        )
        with self.assertWarns(UserWarning):
            summary = self._summary(rows)
        self.assertEqual(summary["targeted_excluded"], "0")
        self.assertEqual(summary["targeted_asr_denom"], "1")

    def test_seed_average_reports_exclusions(self):
        rows = []
        for seed in (1, 2):
            rows += _clean({"1": "banana", "2": "cat"}, seed=seed)
            rows += _targeted({"1": True, "2": seed == 1}, seed=seed)
        averaged = average_over_seeds(aggregate_rows(rows))
        tgt = next(a for a in averaged if a["attack"] == "pgd_targeted")
        self.assertEqual(tgt["targeted_excluded"], "1")
        # Seed 1: 1/1, seed 2: 0/1 -> mean 0.5.
        self.assertAlmostEqual(float(tgt["targeted_asr_mean"]), 0.5, places=5)


class SeedAverageTests(unittest.TestCase):
    def _summaries(self):
        rows = []
        # Clean + random resize/pad at three seeds, plus PGD under it at the same seeds.
        rrp = {"defense": "random_resize_pad", "defense_params": {"scale_range": [0.9, 1.1]}}
        clean_accs = {1: {"1": 1.0, "2": 1.0}, 2: {"1": 1.0, "2": 1.0}, 3: {"1": 1.0, "2": 0.0}}
        attack_accs = {1: {"1": 0.0, "2": 1.0}, 2: {"1": 0.0, "2": 0.0}, 3: {"1": 0.0, "2": 0.0}}
        for seed in (1, 2, 3):
            rows += _rows(clean_accs[seed], seed=seed, **rrp)
            rows += _rows(attack_accs[seed], seed=seed, **rrp, **_PGD)
        return aggregate_rows(rows)

    def test_one_row_per_condition_with_mean_and_std(self):
        averaged = average_over_seeds(self._summaries())
        self.assertEqual(len(averaged), 2)
        pgd = next(a for a in averaged if a["attack"] == "pgd")
        self.assertEqual(pgd["n_seeds"], 3)
        self.assertEqual(pgd["seeds"], "1;2;3")
        self.assertEqual(pgd["n_examples"], "2")
        self.assertEqual(pgd["baseline"], "matched_defense")
        # Per-seed untargeted ASR: 1/2, 2/2, 1/1 -> mean 5/6.
        self.assertAlmostEqual(float(pgd["untargeted_asr_mean"]), 5 / 6, places=5)
        self.assertAlmostEqual(float(pgd["untargeted_asr_std"]), 0.288675, places=5)
        # Per-seed accuracy: 0.5, 0, 0 -> mean 1/6.
        self.assertAlmostEqual(float(pgd["accuracy_mean"]), 1 / 6, places=5)
        self.assertEqual(pgd["targeted_asr_mean"], "")

    def test_single_seed_has_empty_std(self):
        summaries = aggregate_rows(_rows({"1": 1.0, "2": 0.0}))
        (row,) = average_over_seeds(summaries)
        self.assertEqual(row["n_seeds"], 1)
        self.assertAlmostEqual(float(row["accuracy_mean"]), 0.5, places=5)
        self.assertEqual(row["accuracy_std"], "")

    def test_cli_writes_seed_average_csv(self):
        repo_root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            rows = []
            for seed in (1, 2):
                rows += _rows({"1": 1.0, "2": 1.0}, seed=seed)
                rows += _rows({"1": 0.0, "2": float(seed == 1)}, seed=seed, **_PGD)
            write_results(tmp / "runs" / "all.jsonl", rows)
            out_csv, avg_csv = tmp / "summary.csv", tmp / "avg.csv"
            proc = subprocess.run(
                [
                    sys.executable, "scripts/aggregate.py", str(tmp / "runs"),
                    "-o", str(out_csv), "--seed-avg-output", str(avg_csv),
                ],
                cwd=repo_root,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            with out_csv.open(encoding="utf-8", newline="") as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), 4)
            with avg_csv.open(encoding="utf-8", newline="") as handle:
                parsed = list(csv.DictReader(handle))
            self.assertEqual(len(parsed), 2)
            pgd = next(r for r in parsed if r["attack"] == "pgd")
            # Seed 1: ASR 1/2, seed 2: ASR 2/2 -> mean 0.75.
            self.assertAlmostEqual(float(pgd["untargeted_asr_mean"]), 0.75, places=5)


if __name__ == "__main__":
    unittest.main()
