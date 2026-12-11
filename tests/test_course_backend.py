"""Real PNG, pairing, provenance and no-load resume checks with tiny CPU models."""
from argparse import Namespace
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image
import torch
import yaml

from scripts import prepare_course_run as command
from src.eval import course_backend as backend_module
from src.eval.course_backend import CourseBackend, attack_spec, make_defense
from src.eval.dataset import VQAExample, save_subset_manifest
from src.eval.runner import canonical, run
from src.models.preprocess import save_adv_png


class FakeWrapper:
    device = torch.device("cpu")
    model_id = "fixture"

    def __init__(self):
        self.model = torch.nn.Linear(1, 1)
        self.images = []

    def answer(self, image, question):
        self.images.append(image.detach().clone())
        return "cat" if image.mean() < 0.5 else "dog"


class FakeAttack:
    seeds = []
    def __init__(self, wrapper, *, eps, steps=1, alpha=None, mode="untargeted", seed=0):
        self.eps, self.steps, self.seed = eps, steps, seed
        self.losses = []
        FakeAttack.seeds.append(seed)

    def label(self, image, question, answers):
        return "cat"

    def run(self, image, question, label):
        self.losses = [float(i) for i in range(self.steps)]
        return image + self.eps / 2


class CourseBackendTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.images = self.root / "data/images"
        self.images.mkdir(parents=True)
        records = []
        for qid, split in [(1, "dev"), (2, "eval")]:
            filename = f"image{qid}.jpg"
            Image.new("RGB", (336, 336), (100, 100, 100)).save(self.images / filename)
            records.append(VQAExample(qid, qid, "What animal?", ["cat"] * 10, split, filename))
        self.manifest = self.root / "data/subset.json"
        save_subset_manifest(records, self.manifest)
        self.revisions = {"model_id": "fixture", "revision": "a" * 40, "processor_revision": "b" * 40}
        for patcher in [patch.object(command, "ROOT", self.root),
                        patch.object(backend_module, "ROOT", self.root),
                        patch.object(backend_module, "source_hashes", return_value={"fixture": "source"}),
                        patch.object(command, "source_hashes", return_value={"fixture": "source"}),
                        patch.object(command, "resolve_model_revisions", return_value=self.revisions)]:
            patcher.start()
            self.addCleanup(patcher.stop)
        FakeAttack.seeds = []

    def args(self, **changes):
        values = dict(model="qwen2.5-vl-3b", split="dev", n=1, attack="none", eps=0,
            steps=0, alpha=None, seed=0, manifest=Path("data/subset.json"),
            images_dir=Path("data/images"), output=Path("configs/smoke.yaml"),
            artifact_dir=None, download_images=False, selected_settings=None,
            revision=None, processor_revision=None, attack_images_dir=None, attack_seed=None)
        values.update(changes)
        return Namespace(**values)

    def prepare(self, **changes):
        return command.prepare(self.args(**changes))

    def test_prepare_round_trip_is_portable_pinned_and_idempotent(self):
        config = self.prepare()
        again = self.prepare()
        self.assertEqual(config, again)
        self.assertEqual(yaml.safe_load((self.root / "configs/smoke.yaml").read_text()), config)
        self.assertNotIn(str(self.root), canonical(config))
        provenance = json.loads(config["provenance"])
        self.assertEqual(provenance["checkpoint"], self.revisions)
        self.assertEqual(provenance["question_ids"], ["1"])
        backend = CourseBackend(config, wrapper=FakeWrapper())
        self.assertEqual([e["example_id"] for e in backend.examples(config)], ["1"])

    def test_zero_warmup_loads_before_timer_and_complete_resume_loads_nothing(self):
        config = self.prepare()
        output = self.root / "run"
        events = []
        wrapper = FakeWrapper()
        def loader(*args, **kwargs):
            events.append("load")
            self.assertEqual(kwargs["revision"], "a" * 40)
            self.assertEqual(kwargs["processor_revision"], "b" * 40)
            return wrapper
        def clock():
            events.append("clock")
            return float(len(events))
        with patch("src.models.load_model", side_effect=loader) as load:
            backend = CourseBackend(config)
            backend.device = "cpu"
            self.assertEqual(run(config, backend, output, warmup=0, clock=clock), 1)
            self.assertEqual(events, ["load", "clock", "clock"])
            saved = json.loads((output / "results.jsonl").read_text())
            self.assertEqual(saved["vqa_acc"], 1)
            load.reset_mock()
            resumed = CourseBackend(config)
            resumed.device = "cpu"
            self.assertEqual(run(config, resumed, output, warmup=0, clock=clock), 0)
            load.assert_not_called()

    def test_png_budget_and_exact_clean_pixels_checked(self):
        config = self.prepare()
        backend = CourseBackend(config, wrapper=FakeWrapper())
        example = backend.examples(config)[0]
        path = self.root / "tampered.png"
        save_adv_png(example["image"] + 1 / 255, path)
        with self.assertRaisesRegex(ValueError, "budget|canonical"):
            backend.validate_png(path, example, config["attack"])
        attack = attack_spec("pgd", eps=2 / 255, steps=2)
        save_adv_png(example["image"] + 3 / 255, path)
        with self.assertRaisesRegex(ValueError, "budget"):
            backend.validate_png(path, example, attack)
        Image.new("L", (336, 336), 100).save(path)
        with self.assertRaisesRegex(ValueError, "RGB"):
            backend.validate_png(path, example, attack)

    def test_nonadaptive_attack_png_reused_across_defenses_and_restart(self):
        settings = self.root / "selection.json"
        settings.write_text(json.dumps([{"defense": "gaussian_blur", "defense_params": {"sigma": 0.5}}]))
        config = self.prepare(attack="pgd", eps=8, steps=2, selected_settings=Path("selection.json"))
        wrapper = FakeWrapper()
        output = self.root / "run"
        backend = CourseBackend(config, wrapper=wrapper)
        with patch("src.attacks.PGD", FakeAttack):
            self.assertEqual(run(config, backend, output, warmup=0), 2)
        self.assertEqual(len(FakeAttack.seeds), 1)
        self.assertEqual(len(list((output / "images").glob("*.png"))), 1)
        event, = backend.generation_events
        self.assertEqual(event["gradient_evaluations"], 2)
        self.assertGreaterEqual(event["attack_seconds"], 0)
        logs = self.root / json.loads(config["provenance"])["generation_log"]
        self.assertEqual(json.loads(logs.read_text())["pixels_sha256"], event["pixels_sha256"])
        with patch("src.models.load_model") as load, patch("src.attacks.PGD", side_effect=AssertionError("recrafted")):
            self.assertEqual(run(config, CourseBackend(config), output, warmup=0), 0)
            load.assert_not_called()
        rows = [json.loads(line) for line in (output / "results.jsonl").read_text().splitlines()]
        self.assertEqual({r["defense"] for r in rows}, {"none", "gaussian_blur"})
        self.assertEqual({r["example_id"] for r in rows}, {"1"})
        self.assertTrue(all(r["target_hit"] is None for r in rows))

    def test_changed_image_source_and_checkpoint_identity_cannot_resume(self):
        config = self.prepare()
        output = self.root / "run"
        run(config, CourseBackend(config, wrapper=FakeWrapper()), output, warmup=0)
        changed = copy.deepcopy(config)
        provenance = json.loads(changed["provenance"])
        provenance["checkpoint"]["processor_revision"] = "c" * 40
        changed["provenance"] = canonical(provenance)
        with self.assertRaisesRegex(ValueError, "identity changed"):
            run(changed, CourseBackend(changed, wrapper=FakeWrapper()), output, warmup=0)
        Image.new("RGB", (336, 336), "black").save(self.images / "image1.jpg")
        with self.assertRaisesRegex(ValueError, "source image bytes"):
            CourseBackend(config, wrapper=FakeWrapper()).examples(config)

    def test_changed_sources_or_selection_refused(self):
        settings = self.root / "selection.json"
        settings.write_text(json.dumps([{"defense": "jpeg", "defense_params": {"quality": 75}}]))
        config = self.prepare(selected_settings=Path("selection.json"))
        with patch.object(backend_module, "source_hashes", return_value={"fixture": "edited"}):
            with self.assertRaisesRegex(ValueError, "sources changed"):
                CourseBackend(config)
        settings.write_text("[]")
        with self.assertRaisesRegex(ValueError, "selection changed"):
            CourseBackend(config)

    def test_random_transform_repeat_is_seeded_without_global_rng_drift(self):
        config = self.prepare()
        wrapper = FakeWrapper()
        backend = CourseBackend(config, wrapper=wrapper)
        example = backend.examples(config)[0]
        spec = {"name": "random_resize_pad", "params": {"scale_range": [0.9, 1.1]}}
        rng = torch.random.get_rng_state().clone()
        backend.predict(example["image"], example, spec, 123)
        first = wrapper.images[-1]
        backend.predict(example["image"], example, spec, 999)
        backend.predict(example["image"], example, spec, 123)
        self.assertTrue(torch.equal(first, wrapper.images[-1]))
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))

    def test_adaptive_targeted_and_llava_whitebox_rejected(self):
        config = self.prepare()
        adaptive = copy.deepcopy(config)
        adaptive["adaptive"] = True
        adaptive["attack"] = attack_spec("pgd", eps=8 / 255, steps=2)
        with self.assertRaisesRegex(ValueError, "nonadaptive"):
            CourseBackend(adaptive)
        targeted = copy.deepcopy(adaptive)
        targeted["adaptive"] = False
        targeted["attack"]["params"]["mode"] = "targeted"
        with self.assertRaisesRegex(ValueError, "untargeted"):
            CourseBackend(targeted)
        with self.assertRaisesRegex(ValueError, "LLaVA"):
            self.prepare(model="llava-1.5-7b-4bit", attack="pgd", eps=8, steps=2)
        clean = self.prepare(model="llava-1.5-7b-4bit", output=Path("configs/llava.yaml"))
        self.assertEqual(run(clean, CourseBackend(clean, wrapper=FakeWrapper()), self.root / "llava", warmup=0), 1)

    def test_every_defense_constructs_and_fgsm_bim_configs_match(self):
        for spec in [{"name": "jpeg", "params": {"quality": 75}},
                     {"name": "gaussian_blur", "params": {"sigma": 0.5}},
                     {"name": "bit_depth", "params": {"bits": 4}},
                     {"name": "random_resize_pad", "params": {"scale_range": [0.9, 1.1]}}]:
            self.assertEqual(make_defense(spec, 0).defend(torch.zeros(1, 3, 336, 336)).shape, (1, 3, 336, 336))
        from src.attacks import FGSM, BIM
        self.assertEqual(attack_spec("fgsm", eps=8 / 255, steps=1), FGSM(None, eps=8 / 255).config())
        self.assertEqual(attack_spec("bim", eps=8 / 255, steps=10), BIM(None, eps=8 / 255, steps=10).config())

    def test_frozen_selection_is_model_specific(self):
        path = self.root / "selected.json"
        path.write_text(json.dumps({"selection_split": "dev", "groups": [
            {"model": "qwen2.5-vl-3b", "vision_encoder": "qwen2.5-vl", "defense": "jpeg", "settings": [{"quality": 90}]},
            {"model": "llava-1.5-7b-4bit", "vision_encoder": "clip-vit-l-336", "defense": "bit_depth", "settings": [{"bits": 5}]}]}))
        result = command.selected_defenses(path, "qwen2.5-vl-3b")
        self.assertEqual(result, [{"name": "none", "params": {}}, {"name": "jpeg", "params": {"quality": 90}}])

    def test_grouped_settings_require_dev_label_and_eval_refuses_flat_lists(self):
        path = self.root / "selected.json"
        group = {"model": "qwen2.5-vl-3b", "vision_encoder": "qwen2.5-vl",
                 "defense": "jpeg", "settings": [{"quality": 90}]}
        for label in (None, "eval", "test"):
            payload = {"groups": [group]}
            if label is not None:
                payload["selection_split"] = label
            path.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, "selection_split"):
                self.prepare(split="eval", selected_settings=Path("selected.json"))
        path.write_text(json.dumps([{"defense": "jpeg", "defense_params": {"quality": 90}}]))
        with self.assertRaisesRegex(ValueError, "development selection"):
            self.prepare(split="eval", selected_settings=Path("selected.json"))
        path.write_text(json.dumps({"selection_split": "dev", "groups": [group]}))
        self.assertEqual(len(self.prepare(split="eval", selected_settings=Path("selected.json"))["defenses"]), 2)

    def saved_attack(self, delta=8, mode="RGB", size=(336, 336)):
        directory = self.root / "existing/pgd_eps8"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "1.png"
        color = (100 + delta,) * 3 if mode == "RGB" else 100 + delta
        Image.new(mode, size, color).save(path)
        return path

    def test_imported_png_is_hashed_reused_exactly_and_resumes_without_crafting(self):
        source = self.saved_attack()
        settings = self.root / "selection.json"
        settings.write_text(json.dumps([{"defense": "gaussian_blur", "defense_params": {"sigma": 0.5}}]))
        config = self.prepare(attack="pgd", eps=8, steps=20, seed=42,
            attack_images_dir=Path("existing/pgd_eps8"), attack_seed=0,
            selected_settings=Path("selection.json"))
        imported = json.loads(config["provenance"])["imported_attack"]
        self.assertEqual(imported["source_seed"], 0)
        self.assertEqual(imported["images"]["1"]["sha256"], backend_module.file_hash(source))
        output = self.root / "run"
        backend = CourseBackend(config, wrapper=FakeWrapper())
        with patch("src.attacks.PGD", side_effect=AssertionError("must not recraft")):
            self.assertEqual(run(config, backend, output, warmup=0), 2)
            cached, = (output / "images").glob("*.png")
            self.assertTrue(torch.equal(backend.load_png(cached), backend.load_png(source)))
            self.assertEqual(backend.generation_events, [])
            with patch("src.models.load_model") as load:
                self.assertEqual(run(config, CourseBackend(config), output, warmup=0), 0)
                load.assert_not_called()
        # Source hashes are rechecked even on completed resumes.
        self.saved_attack(delta=7)
        with self.assertRaisesRegex(ValueError, "imported attack PNG bytes changed"):
            run(config, CourseBackend(config), output, warmup=0)

    def test_import_rejects_missing_over_budget_noncanonical_and_unspecified_seed(self):
        options = dict(attack="pgd", eps=8, steps=20,
                       attack_images_dir=Path("existing/pgd_eps8"), attack_seed=0)
        with self.assertRaises(FileNotFoundError):
            self.prepare(**options)
        for delta, mode, size, message in [(9, "RGB", (336, 336), "budget"),
                (8, "L", (336, 336), "RGB"), (8, "RGB", (335, 336), "336")]:
            self.saved_attack(delta, mode, size)
            with self.assertRaisesRegex(ValueError, message):
                self.prepare(**options)
        self.saved_attack()
        with self.assertRaisesRegex(ValueError, "attack-seed"):
            self.prepare(**{**options, "attack_seed": None})
        with self.assertRaisesRegex(ValueError, "non-clean"):
            self.prepare(attack_images_dir=options["attack_images_dir"], attack_seed=0)

    def test_generation_log_does_not_pollute_prepared_folder_aggregation(self):
        from scripts.aggregate import discover_jsonl_files
        from src.eval import load_results
        config = self.prepare(attack="pgd", eps=8, steps=2)
        artifacts = self.root / "artifacts/issue24/smoke"
        backend = CourseBackend(config, wrapper=FakeWrapper())
        with patch("src.attacks.PGD", FakeAttack):
            run(config, backend, artifacts / "run", warmup=0)
        self.assertTrue((artifacts / "generation_timings.ndjson").exists())
        files = discover_jsonl_files([artifacts])
        self.assertEqual(files, [artifacts / "run/results.jsonl"])
        self.assertEqual(len(load_results(files)), 1)


if __name__ == "__main__":
    unittest.main()
