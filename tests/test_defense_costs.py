import copy
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from src.eval.defense_costs import analyze_costs, measure_clean_condition


SETTINGS = [{"defense": "jpeg", "defense_params": {"quality": q}} for q in (50, 75, 90)]


def fixture():
    rows = []
    # Paired differences [10, 10, -70] have median 10, while the difference
    # of the condition medians is -30. This distinguishes the estimators.
    for name, params, scores, times in [
        ("none", {}, [1, .5, 0], [10, 50, 100]),
        ("jpeg", {"quality": 50}, [.91, .5, 0], [20, 60, 30]),
        ("jpeg", {"quality": 75}, [.94, .5, 0], [40, 80, 130]),
        ("jpeg", {"quality": 90}, [.8, .5, 0], [5, 45, 95]),
    ]:
        for i, (acc, latency) in enumerate(zip(scores, times)):
            rows.append(dict(example_id=str(i), model="qwen", vision_encoder="vit", seed=0,
                             defense=name, defense_params=params, attack="none", eps=0,
                             steps=0, adaptive=False, target_hit=None, vqa_acc=acc,
                             latency_ms=latency, prediction="answer"))
    return rows


class CostTests(unittest.TestCase):
    def test_paired_soft_accuracy_latency_and_budget(self):
        report, selected = analyze_costs(reversed(fixture()), SETTINGS)
        q50, q75, q90 = report
        self.assertEqual(q50["n"], 3)
        self.assertEqual(q50["baseline_accuracy"], .5)
        self.assertAlmostEqual(q50["accuracy"], .47)
        self.assertAlmostEqual(q50["accuracy_drop_pp"], 3)
        self.assertEqual(q50["added_latency_ms"], 10)
        self.assertEqual(q50["added_latency_iqr_ms"], 40)
        self.assertEqual(q50["latency_ms"], 30)
        self.assertEqual([r["eligible"] for r in report], [True, True, False])
        self.assertEqual(selected[0]["settings"], [{"quality": 75}, {"quality": 50}])
        self.assertEqual([r["selected"] for r in report], [True, True, False])

    def test_keep_one_and_no_eligible_setting(self):
        _, picked = analyze_costs(fixture(), SETTINGS, keep=1)
        self.assertEqual(picked[0]["settings"], [{"quality": 75}])
        report, picked = analyze_costs(fixture(), SETTINGS, max_drop_pp=0)
        self.assertEqual(picked[0]["settings"], [])
        self.assertFalse(any(r["selected"] for r in report))

    def test_group_models_encoders_seeds_separately(self):
        original = fixture()
        for field, value in [("model", "llava"), ("vision_encoder", "other"), ("seed", 42)]:
            rows = copy.deepcopy(original)
            for row in rows:
                row[field] = value
            report, picked = analyze_costs(original + rows, SETTINGS)
            self.assertEqual(len(report), 6)
            self.assertEqual(len(picked), 1 if field == "seed" else 2)

    def test_setting_must_pass_on_every_seed(self):
        second_seed = fixture()
        for row in second_seed:
            row["seed"] = 1
            if row["defense_params"] == {"quality": 50} and row["example_id"] == "0":
                row["vqa_acc"] = .90
        report, picked = analyze_costs(fixture() + second_seed, SETTINGS)
        self.assertEqual(picked, [
            {"model": "qwen", "vision_encoder": "vit", "defense": "jpeg",
             "settings": [{"quality": 75}]},
        ])
        self.assertEqual([(r["seed"], r["eligible"], r["selected"]) for r in report
                          if r["defense_params"] == {"quality": 50}],
                         [(0, True, False), (1, False, False)])

    def test_missing_whole_setting_reports_incomplete_grid(self):
        rows = [r for r in fixture() if r["defense_params"] != {"quality": 90}]
        with self.assertRaisesRegex(ValueError, "missing baseline or expected setting"):
            analyze_costs(rows, SETTINGS)

    def test_reject_incomplete_duplicate_mismatched_and_dirty_results(self):
        bad_cases = [[], fixture()[1:], fixture()[:-1], fixture() + [fixture()[0]]]
        # Missing one row and missing an entire expected condition are distinct:
        # the latter must fail even though all remaining conditions are complete.
        bad_cases.append([r for r in fixture() if r["defense_params"] != {"quality": 90}])
        bad_cases.append([r for r in fixture() if r["defense"] != "none"])
        changed = fixture(); changed[-1]["example_id"] = "wrong"; bad_cases.append(changed)
        for field, value in [("attack", "pgd"), ("eps", .1), ("steps", 1),
                             ("adaptive", True), ("target_hit", False),
                             ("vqa_acc", float("nan")), ("vqa_acc", 1.1),
                             ("latency_ms", -1), ("seed", True), ("example_id", True),
                             ("defense", "unknown"), ("model", ""), ("eps", False),
                             ("steps", False), ("steps", 0.0), ("prediction", None)]:
            changed = fixture(); changed[-1][field] = value; bad_cases.append(changed)
        for rows in bad_cases:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                analyze_costs(rows, SETTINGS)

    def test_reject_invalid_grid_and_options(self):
        for settings in [[], SETTINGS + SETTINGS[:1], [{"defense": "none", "defense_params": {}}]]:
            with self.assertRaises(ValueError): analyze_costs(fixture(), settings)
        for kwargs in [dict(keep=0), dict(keep=3), dict(keep=True), dict(max_drop_pp=-1), dict(max_drop_pp=float("inf"))]:
            with self.assertRaises(ValueError): analyze_costs(fixture(), SETTINGS, **kwargs)

    def test_parameter_order_and_integer_ids(self):
        rows = fixture()
        for row in rows: row["example_id"] = int(row["example_id"])
        self.assertEqual(len(analyze_costs(rows, SETTINGS)[0]), 3)

    def test_selects_each_defense_by_accuracy_regardless_of_latency(self):
        rows = fixture()
        # JPEG 75 takes longer than JPEG 50, but has a smaller accuracy loss.
        blur = [{**row, "defense": "blur", "defense_params": {"sigma": 1.0},
                 "vqa_acc": 1.0, "latency_ms": row["latency_ms"] + 2}
                for row in fixture() if row["defense"] == "none"]
        settings = SETTINGS + [{"defense": "blur", "defense_params": {"sigma": 1.0}}]
        report, picked = analyze_costs(rows + blur, settings, keep=1)
        choices = {r["defense"]: r["settings"] for r in picked}
        self.assertEqual(choices, {"blur": [{"sigma": 1.0}], "jpeg": [{"quality": 75}]})
        improved = next(r for r in report if r["defense"] == "blur")
        self.assertEqual(improved["accuracy_drop_pp"], -50)
        self.assertTrue(improved["eligible"])
        self.assertTrue(improved["selected"])

    def test_canonical_parameters_and_deterministic_final_tie_break(self):
        rows = [r for r in fixture() if r["defense"] == "none"]
        settings = [
            {"defense": "blur", "defense_params": {"sigma": sigma, "mode": "fixed"}}
            for sigma in (1.5, 0.5, 1.0)
        ]
        for setting in settings:
            # Input order differs from expected-settings order and key order.
            params = {"mode": "fixed", "sigma": setting["defense_params"]["sigma"]}
            rows.extend({**r, "defense": "blur", "defense_params": params,
                         "latency_ms": r["latency_ms"] + 1} for r in rows[:3])
        report, picked = analyze_costs(reversed(rows), settings, keep=2)
        self.assertEqual(picked[0]["settings"], [
            {"mode": "fixed", "sigma": 0.5}, {"mode": "fixed", "sigma": 1.0},
        ])
        self.assertEqual(sum(r["selected"] for r in report), 2)


class MeasurementTests(unittest.TestCase):
    def test_warmup_sync_timing_scoring_and_first_sample(self):
        events = []
        def defense(x): events.append("defend"); return x + 1
        def predict(x, q): events.append(("predict", x, q)); return str(x)
        def score(p, a):
            self.assertEqual(a, [p])
            events.append("score")
            return .5
        def sync(): events.append("sync")
        times = iter([1, 1.02, 2, 2.04])
        def clock(): events.append("clock"); return next(times)
        rows = list(measure_clean_condition(iter([("a", 1, "q", ["2"]), ("b", 3, "r", ["4"])]), predict, score,
                    model="m", vision_encoder="v", seed=7, defense_name="blur", defense_params={"sigma": 1},
                    defense=defense, synchronize=sync, warmup=2, repetitions=1, clock=clock))
        self.assertEqual([r["example_id"] for r in rows], ["a", "b"])
        self.assertEqual([r["prediction"] for r in rows], ["2", "4"])
        self.assertAlmostEqual(rows[0]["latency_ms"], 20)
        self.assertAlmostEqual(rows[1]["latency_ms"], 40)
        self.assertEqual([r["vqa_acc"] for r in rows], [.5, .5])
        self.assertEqual(rows[0]["seed"], 7)
        self.assertEqual(events[:5], ["defend", ("predict", 2, "q"), "defend", ("predict", 2, "q"), "sync"])
        self.assertEqual(events[5:12], ["sync", "clock", "defend", ("predict", 2, "q"), "sync", "clock", "score"])
        self.assertEqual(set(rows[0]), {"example_id", "model", "vision_encoder", "attack", "eps", "steps", "defense", "defense_params", "adaptive", "prediction", "vqa_acc", "target_hit", "latency_ms", "seed"})
        self.assertEqual((rows[0]["attack"], rows[0]["eps"], rows[0]["steps"], rows[0]["adaptive"], rows[0]["target_hit"]), ("none", 0, 0, False, None))

    def test_baseline_and_invalid_measurement_setup(self):
        kwargs = dict(model="m", vision_encoder="v", seed=0, defense_name="none", defense_params={}, synchronize=lambda: None)
        samples = [(1, 1, "q", ["a"])]
        rows = list(measure_clean_condition(samples, lambda x, q: "a", lambda p, a: 1, **kwargs))
        self.assertEqual(rows[0]["defense"], "none")
        for repetitions in (0, -1, True, 1.5, "5", None):
            with self.subTest(repetitions=repetitions), self.assertRaisesRegex(ValueError, "repetitions"):
                list(measure_clean_condition(samples, lambda x, q: "a", lambda p, a: 1,
                                             repetitions=repetitions, **kwargs))
        for changes in [dict(warmup=0), dict(defense=lambda x: x), dict(defense_name="jpeg"), dict(defense_params={"x": 1})]:
            with self.assertRaises(ValueError): list(measure_clean_condition(samples, lambda x, q: "a", lambda p, a: 1, **(kwargs | changes)))
        with self.assertRaises(ValueError): list(measure_clean_condition([], lambda x,q: "a", lambda p,a: 1, **kwargs))
        for changes in [dict(model=""), dict(seed=True), dict(vision_encoder=None)]:
            with self.assertRaises(ValueError): list(measure_clean_condition(samples, lambda x,q: "a", lambda p,a: 1, **(kwargs | changes)))
        for bad_id in [True, None, ""]:
            with self.assertRaises(ValueError): list(measure_clean_condition([(bad_id, 1, "q", ["a"])], lambda x,q: "a", lambda p,a: 1, **kwargs))
        with self.assertRaises(ValueError): list(measure_clean_condition(samples, lambda x,q: None, lambda p,a: 1, **kwargs))


    def test_default_repetitions_median_and_first_prediction(self):
        events = []
        predictions = iter(["warmup", "first", "second", "third", "fourth", "fifth"])
        durations = [1, 100, 3, 2, 4]
        ticks = iter(value for start, duration in zip(range(0, 1000, 200), durations)
                     for value in (start, start + duration))

        def predict(image, question):
            events.append("predict")
            return next(predictions)

        def score(prediction, answers):
            events.append("score")
            self.assertEqual(prediction, "first")
            self.assertEqual(answers, ["first"])
            return .75

        def clock():
            events.append("clock")
            return next(ticks)

        rows = list(measure_clean_condition(
            [("a", 1, "q", ["first"])], predict, score,
            model="m", vision_encoder="v", seed=0,
            defense_name="none", defense_params={}, warmup=1,
            synchronize=lambda: events.append("sync"), clock=clock,
        ))
        self.assertEqual(rows[0]["latency_ms"], 3000)
        self.assertEqual(rows[0]["prediction"], "first")
        self.assertEqual(rows[0]["vqa_acc"], .75)
        self.assertEqual(events, ["predict", "sync"] +
                         ["sync", "clock", "predict", "sync", "clock"] * 5 + ["score"])


class CLITests(unittest.TestCase):
    def test_report_and_selection_artifacts_and_invalid_input(self):
        script = Path(__file__).resolve().parents[1] / "scripts/report_defense_costs.py"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            results = root / "rows.jsonl"; settings = root / "settings.json"; output = root / "out"
            results.write_text("\n".join(json.dumps(r) for r in fixture()))
            settings.write_text(json.dumps(SETTINGS))
            args = [sys.executable, str(script), str(results), "--settings", str(settings), "--output-dir", str(output)]
            subprocess.run(args, check=True, capture_output=True)
            selected = json.loads((output / "selected_defense_settings.json").read_text())
            self.assertEqual(selected["groups"][0]["settings"], [{"quality": 75}, {"quality": 50}])
            self.assertEqual((selected["max_drop_pp"], selected["keep"]), (3.0, 2))
            self.assertIn("3.000", (output / "defense_costs.md").read_text())
            self.assertIn("47.00%", (output / "defense_costs.md").read_text())
            self.assertIn("accuracy_drop_pp", (output / "defense_costs.csv").read_text())
            with (output / "defense_costs.csv").open() as handle:
                csv_rows = list(csv.DictReader(handle))
            self.assertAlmostEqual(float(csv_rows[0]["accuracy"]), .47)
            self.assertEqual(float(csv_rows[0]["added_latency_ms"]), 10)
            self.assertEqual(json.loads(csv_rows[0]["defense_params"]), {"quality": 50})
            results.write_text("{broken")
            failed = subprocess.run(args, capture_output=True, text=True)
            self.assertEqual(failed.returncode, 2)
            self.assertIn("rows.jsonl:1", failed.stderr)
            row = fixture()[0]
            del row["attack"]
            results.write_text("\n" + json.dumps(row))
            failed = subprocess.run(args, capture_output=True, text=True)
            self.assertEqual(failed.returncode, 2)
            self.assertIn("rows.jsonl:2: missing required fields: attack", failed.stderr)


if __name__ == "__main__": unittest.main()
