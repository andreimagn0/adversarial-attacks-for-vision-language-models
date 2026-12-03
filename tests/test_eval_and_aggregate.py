"""Tests for ASR metrics, JSONL results logging, and scripts/aggregate.py."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scripts.aggregate import aggregate_rows
from src.eval import (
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
                target_hit=True,
                latency_ms=11.0,
            ),
            _make_row(
                example_id="2",
                attack="pgd_targeted",
                eps=8 / 255,
                steps=20,
                vqa_acc=0.0,
                target_hit=True,
                latency_ms=13.0,
            ),
            _make_row(
                example_id="3",
                attack="pgd_targeted",
                eps=8 / 255,
                steps=20,
                vqa_acc=0.0,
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


if __name__ == "__main__":
    unittest.main()
