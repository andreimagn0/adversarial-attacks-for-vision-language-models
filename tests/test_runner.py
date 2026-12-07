import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from src.eval.runner import estimate_hours, run, validate_config


def config():
    return {"model": "test", "vision_encoder": "test-encoder", "backend": "test:create", "provenance": "adapter-abc-preprocess-v1", "subset": "fixture.json", "seed": 42, "adaptive": False, "attack": {"name": "pgd", "eps": 8/255, "steps": 30, "params": {"target": "banana"}}, "defenses": [{"name": "none", "params": {}}, {"name": "jpeg", "params": {"quality": 75}}]}


class Backend:
    """Opaque image double; validation proves the runner never trusts its cache."""
    def __init__(self):
        self.samples = [{"example_id": "question-a", "fingerprint": "image-question-answers-a"}, {"example_id": "question-b", "fingerprint": "image-question-answers-b"}]
        self.crafted = []
        self.validated = []
        self.calls = []
        self.predicted = []
        self.fail_at = None

    def examples(self, config):
        return self.samples

    def craft(self, example, attack, defense, seed):
        self.crafted.append((example["example_id"], defense, seed))
        return b"PNG:" + example["example_id"].encode()

    def save_png(self, image, path):
        path.write_bytes(image)

    def validate_png(self, path, example, attack):
        self.validated.append(path)
        if path.read_bytes() != b"PNG:" + example["example_id"].encode():
            raise ValueError("invalid pixel identity/budget")

    def load_png(self, path):
        self.calls.append("load")
        return path.read_bytes()

    def synchronize(self):
        self.calls.append("sync")

    def predict(self, image, example, defense, seed):
        self.calls.append("predict")
        self.predicted.append((example["example_id"], defense["name"], seed, image))
        if self.fail_at == len(self.predicted):
            raise RuntimeError("simulated dead session")
        return "banana"

    def score(self, prediction, example):
        self.calls.append("score")
        return 0.75, True


class TestRunner(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.backend = Backend()
        self.config = config()
        self.ticks = iter(range(1000))

    def execute(self, **kwargs):
        return run(self.config, self.backend, self.directory, clock=lambda: next(self.ticks), warmup=0, **kwargs)

    def rows(self):
        return [json.loads(line) for line in (self.directory / "results.jsonl").read_text().splitlines()]

    def test_nonadaptive_reuses_saved_pixels_and_writes_schema(self):
        self.assertEqual(self.execute(), 4)
        self.assertEqual(len(self.backend.crafted), 2)
        self.assertTrue(all(defense is None for _, defense, _ in self.backend.crafted))
        rows = self.rows()
        self.assertEqual(len(rows), 4)
        self.assertEqual(len(rows[0]), 15)
        self.assertTrue(all(row["target"] == "banana" for row in rows))
        self.assertEqual([r["defense"] for r in rows], ["none", "jpeg", "none", "jpeg"])
        self.assertTrue(all(r["latency_ms"] == 1000 for r in rows))
        self.assertTrue(all(r["seed"] == 42 and r["vqa_acc"] == 0.75 and r["target_hit"] is True for r in rows))
        self.assertEqual(len(self.backend.validated), 6)
        self.assertEqual(self.backend.calls[:6], ["load", "sync", "predict", "sync", "score", "load"])
        self.assertEqual(self.backend.predicted[0][3], b"PNG:question-a")
        self.assertEqual(self.backend.predicted[0][2], self.backend.predicted[1][2])
        self.assertNotEqual(self.backend.predicted[0][2], self.backend.predicted[2][2])
        self.assertEqual(self.execute(), 0)
        self.assertEqual(len(self.backend.crafted), 2)

    def test_adaptive_creates_per_defense_artifacts(self):
        self.config["adaptive"] = True
        self.execute()
        self.assertEqual(len(self.backend.crafted), 4)
        self.assertEqual([d["name"] for _, d, _ in self.backend.crafted], ["none", "jpeg", "none", "jpeg"])
        self.assertEqual(len(list((self.directory / "images").glob("*.png"))), 4)

    def test_restart_preserves_rows_seed_and_artifact(self):
        self.backend.fail_at = 2
        with self.assertRaisesRegex(RuntimeError, "dead session"):
            self.execute()
        self.assertEqual(len(self.rows()), 1)
        first_bytes = (self.directory / "results.jsonl").read_bytes()
        self.backend.fail_at = None
        self.assertEqual(self.execute(), 3)
        self.assertEqual(len(self.backend.crafted), 2)
        self.assertTrue((self.directory / "results.jsonl").read_bytes().startswith(first_bytes))
        self.assertEqual(self.backend.predicted[1][2], self.backend.predicted[2][2])

    def test_recovers_only_partial_final_line(self):
        self.execute()
        path = self.directory / "results.jsonl"
        clean = path.read_bytes()
        path.write_bytes(clean + b'{"example_id":')
        self.assertEqual(self.execute(), 0)
        self.assertEqual(path.read_bytes(), clean)
        path.write_bytes(clean + b'{broken}\n')
        with self.assertRaises(json.JSONDecodeError):
            self.execute()
        self.assertEqual(path.read_bytes(), clean + b'{broken}\n')
        foreign = dict(json.loads(clean.splitlines()[0]), seed=999)
        final = clean + json.dumps(foreign).encode()
        path.write_bytes(final)
        with self.assertRaisesRegex(ValueError, "lacks a newline"):
            self.execute()
        self.assertEqual(path.read_bytes(), final)

    def test_carriage_return_inside_complete_corrupt_row_preserves_progress(self):
        self.execute()
        path = self.directory / "results.jsonl"
        _, rest = path.read_bytes().split(b"\n", 1)
        first = self.rows()[0]
        first.pop("target", None)
        corrupted = json.dumps(first).encode() + b"\n{broken\rcontent}\n" + rest
        path.write_bytes(corrupted)
        with self.assertRaises(json.JSONDecodeError):
            self.execute()
        self.assertEqual(path.read_bytes(), corrupted)

    def test_carriage_return_whitespace_does_not_split_a_valid_record(self):
        self.execute()
        path = self.directory / "results.jsonl"
        first, rest = path.read_bytes().split(b"\n", 1)
        with_carriage_returns = first[:-1] + b"\r}\r\n" + rest
        path.write_bytes(with_carriage_returns)
        self.assertEqual(self.execute(), 0)
        self.assertEqual(path.read_bytes(), with_carriage_returns)

    def test_resume_backfills_targets_in_legacy_rows(self):
        self.backend.fail_at = 2
        with self.assertRaisesRegex(RuntimeError, "dead session"):
            self.execute()
        path = self.directory / "results.jsonl"
        first, = self.rows()
        first.pop("target", None)
        path.write_bytes(json.dumps(first).encode() + b"\n{\"example_id\":")

        self.backend.fail_at = None
        self.assertEqual(self.execute(), 3)
        self.assertEqual(len(self.backend.crafted), 2)
        self.assertEqual(self.rows()[0], dict(first, target="banana"))
        self.assertEqual([row["target"] for row in self.rows()], ["banana"] * 4)
        self.assertEqual(self.execute(), 0)

    def test_targeted_rows_exclude_already_on_target_clean_answers(self):
        from scripts.aggregate import aggregate_rows
        from src.eval.logging import load_results

        self.execute()
        clean = self.directory / "clean"
        clean_config = self.config | {"attack": {"name": "none", "eps": 0, "steps": 0, "params": {}}}

        class CleanBackend(Backend):
            def predict(self, image, example, defense, seed):
                return "A banana." if example["example_id"] == "question-a" else "apple"

            def score(self, prediction, example):
                return 1.0, None

        self.assertEqual(run(clean_config, CleanBackend(), clean, warmup=0), 4)
        paths = [self.directory / "results.jsonl", clean / "results.jsonl"]
        summaries = [row for row in aggregate_rows(load_results(paths)) if row["attack"] == "pgd"]
        self.assertEqual(len(summaries), 2)
        for row in summaries:
            self.assertEqual((row["targeted_asr_num"], row["targeted_asr_denom"]), ("1", "1"))
            self.assertEqual(row["targeted_excluded"], "1")

    def test_partial_resume_rejects_numerically_equal_config_edits(self):
        self.backend.fail_at = 2
        with self.assertRaisesRegex(RuntimeError, "dead session"):
            self.execute()
        self.assertEqual(len(self.rows()), 1)
        results = self.directory / "results.jsonl"
        progress = results.read_bytes()
        images = self.directory / "images"
        artifacts = sorted(images.iterdir())

        self.backend.fail_at = None
        self.config["defenses"][1]["params"]["quality"] = 75.0
        with self.assertRaisesRegex(ValueError, "run identity changed"):
            self.execute()

        self.assertEqual(results.read_bytes(), progress)
        self.assertEqual(sorted(images.iterdir()), artifacts)
        self.assertEqual(len(self.backend.crafted), 1)

        self.config["defenses"][1]["params"]["quality"] = 75
        self.assertEqual(self.execute(), 3)

    def test_real_png_is_reloaded_before_inference(self):
        from PIL import Image

        class PNGBackend(Backend):
            def craft(self, example, attack, defense, seed):
                self.crafted.append(example["example_id"])
                return Image.new("RGB", (3, 2), (128, 127, 126))

            def save_png(self, image, path):
                image.save(path, format="PNG")

            def validate_png(self, path, example, attack):
                self.validated.append(path)
                with Image.open(path) as image:
                    if image.mode != "RGB" or image.size != (3, 2):
                        raise ValueError("invalid image shape")
                    if any(abs(channel - 127) / 255 > attack["eps"] for channel in image.tobytes()):
                        raise ValueError("budget exceeded")

            def load_png(self, path):
                with Image.open(path) as image:
                    return image.copy()

            def predict(self, image, example, defense, seed):
                self.asserted_pixel = image.getpixel((0, 0))
                return "banana"

        self.backend = PNGBackend()
        self.execute()
        self.assertEqual(self.backend.asserted_pixel, (128, 127, 126))
        self.assertEqual(len(self.backend.crafted), 2)
        self.assertEqual(len(self.backend.validated), 6)
        for path in (self.directory / "images").glob("*.png"):
            self.assertEqual(path.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

    def test_yaml_cli_runs_and_resumes_with_explicit_backend(self):
        import yaml
        module = self.directory / "fixture_backend.py"
        module.write_text("from tests.test_runner import Backend\ndef create(config):\n    return Backend()\n")
        configuration = self.config | {"backend": "fixture_backend:create"}
        path = self.directory / "config.yaml"
        path.write_text(yaml.safe_dump(configuration))
        output = self.directory / "run"
        root = Path(__file__).resolve().parents[1]
        command = [sys.executable, str(root / "scripts/run_experiment.py"), "--config", str(path), "--output-dir", str(output), "--warmup", "0"]
        environment = dict(os.environ, PYTHONPATH=str(self.directory))
        first = subprocess.run(command, cwd=root, env=environment, capture_output=True, text=True, timeout=20)
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertIn("Wrote 4 new rows", first.stdout)
        second = subprocess.run(command, cwd=root, env=environment, capture_output=True, text=True, timeout=20)
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertIn("Wrote 0 new rows", second.stdout)
        self.assertEqual(len((output / "results.jsonl").read_text().splitlines()), 4)

    def test_rejects_changed_provenance_target_seed_subset_and_content(self):
        self.execute()
        baseline = copy.deepcopy(self.config)
        for field, value in (("seed", 43), ("subset", "other.json"), ("provenance", "v2")):
            with self.subTest(field=field):
                self.config = copy.deepcopy(baseline)
                self.config[field] = value
                with self.assertRaisesRegex(ValueError, "identity changed"):
                    self.execute()
        self.config = copy.deepcopy(baseline)
        self.config["attack"]["params"]["target"] = "apple"
        with self.assertRaisesRegex(ValueError, "identity changed"):
            self.execute()
        self.config = baseline
        self.backend.samples[0]["fingerprint"] = "changed-clean-image"
        with self.assertRaisesRegex(ValueError, "identity changed"):
            self.execute()

    def test_rejects_duplicate_wrong_or_invalid_complete_rows(self):
        self.execute()
        path = self.directory / "results.jsonl"
        original = path.read_text()
        row = self.rows()[0]
        cases = [dict(row, seed=99), dict(row, vqa_acc=2), dict(row, target_hit=1),
                 dict(row, latency_ms=-1), dict(row, example_id="unknown"),
                 dict(row, target="apple"), dict(row, target=1), dict(row, target=None)]
        for wrong in cases:
            with self.subTest(wrong=wrong):
                path.write_text(json.dumps(wrong) + "\n")
                with self.assertRaises(ValueError):
                    self.execute()
        path.write_text(original + json.dumps(row) + "\n")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.execute()

    def test_rejects_corrupt_cached_png_before_resume_prediction(self):
        self.backend.fail_at = 2
        with self.assertRaises(RuntimeError):
            self.execute()
        image = next((self.directory / "images").glob("*.png"))
        image.write_bytes(b"corrupt")
        self.backend.fail_at = None
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.execute()

    def test_missing_sidecar_regenerates_interrupted_cache(self):
        self.backend.fail_at = 2
        with self.assertRaises(RuntimeError):
            self.execute()
        next((self.directory / "images").glob("*.json")).unlink()
        self.backend.fail_at = None
        self.execute()
        self.assertEqual(len(self.backend.crafted), 3)

    def test_warmup_runs_once_per_condition_and_excludes_score(self):
        run(self.config, self.backend, self.directory, clock=lambda: next(self.ticks), warmup=2)
        self.assertEqual(len(self.backend.predicted), 8)
        self.assertEqual(self.backend.calls[:8], ["load", "predict", "predict", "sync", "predict", "sync", "score", "load"])

    def test_invalid_backend_scores_do_not_append(self):
        self.backend.score = lambda *args: (float("nan"), None)
        with self.assertRaises(ValueError):
            self.execute()
        self.assertFalse((self.directory / "results.jsonl").exists())

    def test_partial_utf8_final_append_is_recovered_but_complete_bad_utf8_is_not(self):
        self.execute()
        path = self.directory / "results.jsonl"
        original = path.read_bytes()
        path.write_bytes(original + b'{"prediction":"\xe2\x82')
        self.assertEqual(self.execute(), 0)
        self.assertEqual(path.read_bytes(), original)
        corrupted = original + b'{"prediction":"\xe2\x82\n'
        path.write_bytes(corrupted)
        with self.assertRaises(UnicodeDecodeError):
            self.execute()
        self.assertEqual(path.read_bytes(), corrupted)

    def test_resume_rejects_boolean_numeric_aliases_and_nonstring_metadata(self):
        self.config["attack"] = {"name": "none", "eps": 0, "steps": 0, "params": {}}
        self.config["seed"] = 0
        self.backend.score = lambda *args: (0.75, None)
        self.execute()
        path = self.directory / "results.jsonl"
        row = self.rows()[0]
        for field, value in (("eps", False), ("steps", False), ("seed", False),
                             ("adaptive", 0), ("model", 0), ("vision_encoder", 1),
                             ("prediction", None), ("defense_params", [])):
            with self.subTest(field=field):
                path.write_text(json.dumps(dict(row, **{field: value})) + "\n")
                with self.assertRaises(ValueError):
                    self.execute()

    def test_malformed_complete_result_objects_are_rejected(self):
        self.execute()
        path = self.directory / "results.jsonl"
        row = self.rows()[0]
        for malformed in ([], None, {"prediction": "banana"}, dict(row, extra="field")):
            with self.subTest(malformed=malformed):
                path.write_text(json.dumps(malformed) + "\n")
                with self.assertRaises(ValueError):
                    self.execute()

    def test_clean_run_rejects_target_success_measurement(self):
        self.config["attack"] = {"name": "none", "eps": 0, "steps": 0, "params": {}}
        with self.assertRaisesRegex(ValueError, "target_hit"):
            self.execute()
        self.assertFalse((self.directory / "results.jsonl").exists())

    def test_warmup_and_runner_version_are_part_of_identity(self):
        self.execute()
        with self.assertRaisesRegex(ValueError, "identity changed"):
            run(self.config, self.backend, self.directory, warmup=1)
        manifest = self.directory / "run.json"
        payload = json.loads(manifest.read_text())
        payload["runner_version"] = 999
        manifest.write_text(json.dumps(payload))
        with self.assertRaisesRegex(ValueError, "identity changed"):
            self.execute()

    def test_each_row_is_flushed_before_its_fsync(self):
        real_fsync = os.fsync
        counts = []
        results = self.directory / "results.jsonl"

        def observe(fd):
            if results.exists() and os.fstat(fd).st_ino == results.stat().st_ino:
                raw = results.read_bytes()
                self.assertTrue(raw.endswith(b"\n"))
                counts.append(len(raw.splitlines()))
            real_fsync(fd)

        with patch("src.eval.runner.os.fsync", side_effect=observe):
            self.execute()
        self.assertEqual(counts, [1, 2, 3, 4])

    def test_seed_is_stable_under_ordering_and_changes_with_run_seed(self):
        self.execute()
        expected = {item[0]: item[2] for item in self.backend.crafted}
        self.backend = Backend()
        self.backend.samples.reverse()
        run(self.config, self.backend, self.directory / "reordered", warmup=0)
        self.assertEqual({item[0]: item[2] for item in self.backend.crafted}, expected)
        self.backend = Backend()
        self.config["seed"] += 1
        run(self.config, self.backend, self.directory / "new-seed", warmup=0)
        self.assertTrue(all(expected[item[0]] != item[2] for item in self.backend.crafted))

    def test_timer_excludes_loading_warmup_presync_and_scoring(self):
        elapsed = [0]

        class TimedBackend(Backend):
            def craft(self, *args):
                elapsed[0] += 100
                return super().craft(*args)

            def load_png(self, path):
                elapsed[0] += 200
                return super().load_png(path)

            def synchronize(self):
                elapsed[0] += 2

            def predict(self, *args):
                elapsed[0] += 3
                return super().predict(*args)

            def score(self, *args):
                elapsed[0] += 400
                return super().score(*args)

        self.backend = TimedBackend()
        run(self.config, self.backend, self.directory, clock=lambda: elapsed[0], warmup=2)
        self.assertEqual([r["latency_ms"] for r in self.rows()], [5000] * 4)

    def test_duplicate_ids_empty_dataset_and_unbound_results_rejected(self):
        self.backend.samples.append(self.backend.samples[0])
        with self.assertRaisesRegex(ValueError, "duplicate example"):
            self.execute()
        self.backend.samples = []
        with self.assertRaisesRegex(ValueError, "nonempty"):
            self.execute()
        self.backend = Backend()
        (self.directory / "results.jsonl").write_text("")
        with self.assertRaisesRegex(ValueError, "without a run identity"):
            self.execute()

    def test_lock_rejects_second_writer(self):
        from src.eval.runner import _single_writer
        with _single_writer(self.directory):
            with self.assertRaisesRegex(RuntimeError, "another writer"):
                self.execute()

    def test_strict_config_and_clean_semantics(self):
        mutations = [lambda c: c.update(seed=True), lambda c: c.update(adaptive="false"), lambda c: c.update(defenses=[]), lambda c: c["defenses"].append(c["defenses"][0]), lambda c: c["attack"].update(eps=float("inf")), lambda c: c["attack"].update(steps=1.5), lambda c: c["attack"].update(name="none"), lambda c: c.update(unexpected=1)]
        for mutation in mutations:
            bad = config()
            mutation(bad)
            with self.assertRaises(ValueError):
                validate_config(bad)
        self.config["attack"] = {"name": "none", "eps": 0, "steps": 0, "params": {}}
        self.backend.score = lambda *args: (0.75, None)
        self.execute()
        self.assertTrue(all(r["attack"] == "none" for r in self.rows()))


class TestRuntime(unittest.TestCase):
    def test_eot_and_adaptive_defense_multipliers(self):
        args = dict(examples=200, defenses=4, steps=30, eot_samples=5, step_seconds=0.5, inference_seconds=2, adaptive=False)
        self.assertAlmostEqual(estimate_hours(**args), (200*30*5*0.5 + 200*4*2)/3600)
        args["adaptive"] = True
        self.assertAlmostEqual(estimate_hours(**args), (200*4*30*5*0.5 + 200*4*2)/3600)
        args["attack"] = False
        self.assertAlmostEqual(estimate_hours(**args), 1600/3600)

    def test_invalid_measurements(self):
        args = dict(examples=1, defenses=1, steps=1, eot_samples=1, step_seconds=1, inference_seconds=1, adaptive=False)
        for field, value in (("examples", 0), ("defenses", True), ("eot_samples", 0), ("step_seconds", -1), ("inference_seconds", float("nan")), ("steps", -1)):
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    estimate_hours(**(args | {field: value}))


if __name__ == "__main__":
    unittest.main()
