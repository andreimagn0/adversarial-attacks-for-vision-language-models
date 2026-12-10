"""Integration checks for saved ensemble PNGs and the durable result runner."""
import copy
import json
from types import SimpleNamespace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from src.eval import ensemble_backend
from src.eval.ensemble_backend import EnsembleBackend, file_hash, validate_pixels
from src.eval.runner import _atomic_json, run
from src.models.preprocess import save_adv_png


class FakeWrapper:
    model_id = "fake/vlm"

    def __init__(self):
        self.calls = 0

    def answer(self, image, question):
        self.calls += 1
        return "dog" if image.mean() > 0.5 else "cat"


class EnsembleBackendTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.clean = torch.full((1, 3, 336, 336), 127 / 255)
        self.adv = torch.full_like(self.clean, 129 / 255)
        save_adv_png(self.clean, self.root / "clean.png")
        save_adv_png(self.adv, self.root / "adv.png")
        self.manifest = self.root / "manifest.json"
        _atomic_json(self.manifest, {
            "identity": {"eps_levels": [2], "steps": 30, "target_answer": "dog"},
            "examples": [{"example_id": "42", "question": "What animal?",
                "answers": ["cat"] * 10, "split": "dev", "clean_png": "clean.png",
                "clean_sha256": file_hash(self.root / "clean.png"),
                "attacks": {"2": {"png": "adv.png", "sha256": file_hash(self.root / "adv.png")}}}],
        })
        self.config = {"model": "fake", "vision_encoder": "fake",
            "backend": "src.eval.ensemble_backend:create", "subset": str(self.manifest),
            "provenance": "test", "seed": 0, "adaptive": False,
            "defenses": [{"name": "none", "params": {}}],
            "attack": {"name": "targeted_ensemble", "eps": 2 / 255, "steps": 30,
                "params": {"target": "dog", "manifest_sha256": file_hash(self.manifest)}}}

    def test_saved_attack_scores_target_and_resume_does_no_inference(self):
        wrapper = FakeWrapper()
        backend = EnsembleBackend(self.config, wrapper=wrapper)
        output = self.root / "results"
        self.assertEqual(run(self.config, backend, output), 1)
        self.assertEqual(wrapper.calls, 2)  # one warmup, one measured answer
        row = json.loads((output / "results.jsonl").read_text())
        self.assertTrue(row["target_hit"])
        self.assertEqual(row["vqa_acc"], 0)
        self.assertEqual(row["target"], "dog")
        self.assertEqual(run(self.config, backend, output), 0)
        self.assertEqual(wrapper.calls, 2)

    def test_zero_warmup_loads_before_timer_and_complete_resume_never_loads(self):
        config = copy.deepcopy(self.config)
        checkpoint = {"model_id": "fixture", "revision": "a" * 40,
                      "processor_revision": "b" * 40}
        config["provenance"] = json.dumps({"checkpoint": checkpoint})
        events = []
        def load(*args, **kwargs):
            events.append("load")
            self.assertEqual(kwargs["revision"], "a" * 40)
            self.assertEqual(kwargs["processor_revision"], "b" * 40)
            return FakeWrapper()
        def clock():
            events.append("clock")
            return float(len(events))
        output = self.root / "zero-warmup"
        with patch("src.models.load_model", side_effect=load) as loader:
            backend = EnsembleBackend(config)
            backend.device = "cpu"
            self.assertEqual(run(config, backend, output, warmup=0, clock=clock), 1)
            self.assertEqual(events, ["load", "clock", "clock"])
            loader.reset_mock()
            resumed = EnsembleBackend(config)
            resumed.device = "cpu"
            self.assertEqual(run(config, resumed, output, warmup=0, clock=clock), 0)
            loader.assert_not_called()
            self.assertIsNone(resumed.wrapper)

    def test_unpinned_backend_revision_is_refused_before_loading(self):
        config = copy.deepcopy(self.config)
        config["provenance"] = json.dumps({"checkpoint": {
            "revision": "main", "processor_revision": "b" * 40}})
        backend = EnsembleBackend(config)
        with patch("src.models.load_model") as loader:
            with self.assertRaisesRegex(ValueError, "bind model and processor"):
                backend.synchronize()
            loader.assert_not_called()

    def test_clean_uses_identical_examples_but_no_target_score(self):
        config = copy.deepcopy(self.config)
        config["attack"] = {"name": "none", "eps": 0, "steps": 0, "params": {}}
        backend = EnsembleBackend(config, wrapper=FakeWrapper())
        output = self.root / "clean-results"
        run(config, backend, output)
        row = json.loads((output / "results.jsonl").read_text())
        self.assertEqual(row["prediction"], "cat")
        self.assertEqual(row["vqa_acc"], 1)
        self.assertIsNone(row["target_hit"])

    def test_changed_attack_pixels_fail_even_inside_budget(self):
        backend = EnsembleBackend(self.config, wrapper=FakeWrapper())
        example = backend.examples(self.config)[0]
        other = self.root / "other.png"
        save_adv_png(self.clean, other)
        with self.assertRaisesRegex(ValueError, "configured attack"):
            backend.validate_png(other, example, self.config["attack"])
        save_adv_png(self.clean, self.root / "adv.png")
        with self.assertRaisesRegex(ValueError, "changed"):
            backend.craft(example, self.config["attack"], None, 0)

    def test_modified_manifest_or_wrong_budget_is_rejected(self):
        config = copy.deepcopy(self.config)
        config["attack"]["eps"] = 8 / 255
        with self.assertRaises(ValueError):
            EnsembleBackend(config)
        with self.assertRaisesRegex(ValueError, "budget"):
            validate_pixels(self.adv, self.clean, 1 / 255)
        self.manifest.write_text(self.manifest.read_text() + "\n")
        with self.assertRaises(ValueError):
            EnsembleBackend(self.config)

    def test_loaded_model_must_match_identity_revision(self):
        config = copy.deepcopy(self.config)
        config["provenance"] = json.dumps({"model_revision": "abc"})
        with patch.object(ensemble_backend, "cached_revision", return_value="def"):
            with self.assertRaisesRegex(ValueError, "revision def"):
                EnsembleBackend(config, wrapper=FakeWrapper()).load()
        with patch.object(ensemble_backend, "cached_revision", return_value="abc"):
            self.assertIsInstance(EnsembleBackend(config, wrapper=FakeWrapper()).load(), FakeWrapper)

    def test_pinned_load_reporting_another_commit_is_refused(self):
        config = copy.deepcopy(self.config)
        config["provenance"] = json.dumps({"checkpoint": {
            "revision": "a" * 40, "processor_revision": "b" * 40}})
        wrapper = FakeWrapper()
        wrapper.model = SimpleNamespace(config=SimpleNamespace(_commit_hash="c" * 40))
        with patch("src.models.load_model", return_value=wrapper):
            with self.assertRaisesRegex(ValueError, "revision " + "c" * 40):
                EnsembleBackend(config).load()
        wrapper.model.config._commit_hash = "a" * 40
        with patch("src.models.load_model", return_value=wrapper):
            self.assertIs(EnsembleBackend(config).load(), wrapper)

    def test_factory_defers_model_loading_until_pre_timer_synchronize(self):
        config = copy.deepcopy(self.config)
        config["provenance"] = json.dumps({"checkpoint": {
            "revision": "a" * 40, "processor_revision": "b" * 40}})
        with patch("src.models.load_model", return_value=FakeWrapper()) as load:
            backend = ensemble_backend.create(config)
            load.assert_not_called()
            backend.synchronize()
            load.assert_called_once_with("fake", device=backend.device, seed=0,
                revision="a" * 40, processor_revision="b" * 40)
        self.assertIsNotNone(backend.wrapper)


if __name__ == "__main__":
    unittest.main()
