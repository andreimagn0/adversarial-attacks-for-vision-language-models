from argparse import Namespace
from contextlib import redirect_stdout
import copy
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image
import torch
from scripts import report_defense_costs as report
from scripts import run_clean_defense_study as study
from src.eval.dataset import VQAExample, save_subset_manifest


class CleanStudyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        images = self.root / "images"
        images.mkdir()
        examples = []
        for i, color in [(1, 80), (2, 160)]:
            filename = f"image{i}.jpg"
            Image.new("RGB", (336, 336), (color,) * 3).save(images / filename)
            examples.append(VQAExample(i, i, "What color?", ["gray"]*10, "dev", filename))
        manifest = self.root / "manifest.json"
        save_subset_manifest(examples, manifest)
        settings = self.root / "settings.json"
        settings.write_text(json.dumps([{"defense": "jpeg", "defense_params": {"quality": 75}},
                                       {"defense": "random_resize_pad", "defense_params": {"scale_range": [0.9, 1.1]}}]))
        self.args = Namespace(model="qwen2.5-vl-3b", manifest=manifest, images_dir=images,
            split="dev", n=2, settings=settings, seed=0, warmup=1, repetitions=2,
            threads=1, revision=None, processor_revision=None, output=self.root / "run")
        self.revisions = {"model_id":"fixture", "revision":"a"*40, "processor_revision":"b"*40}
        self.wrapper = SimpleNamespace(device=torch.device("cpu"), answer=lambda image, question: "gray")
        self.loader = patch.object(study, "load_model", return_value=self.wrapper).start()
        self.resolver = patch.object(study, "resolve_model_revisions", return_value=self.revisions).start()
        self.addCleanup(patch.stopall)

    def test_paired_conditions_resume_without_loading_and_pin_both_revisions(self):
        self.assertEqual(study.run_study(self.args), 6)
        rows = [json.loads(s) for s in (self.args.output / "results.jsonl").read_text().splitlines()]
        self.assertEqual(len(rows), 6)
        self.assertEqual({r["example_id"] for r in rows}, {"1", "2"})
        self.assertTrue(all(r["vqa_acc"] == 1 and r["latency_ms"] >= 0 for r in rows))
        self.loader.assert_called_once_with("qwen2.5-vl-3b", seed=0,
            revision="a"*40, processor_revision="b"*40)
        self.assertEqual(study.run_study(self.args), 0)
        self.assertEqual(self.loader.call_count, 1)

    def test_changed_checkpoint_or_timing_refuses_resume(self):
        study.run_study(self.args)
        self.resolver.return_value = {**self.revisions, "revision":"c"*40}
        with self.assertRaisesRegex(ValueError, "identity changed"):
            study.run_study(self.args)
        self.resolver.return_value = self.revisions
        args = copy.copy(self.args)
        args.repetitions = 3
        with self.assertRaisesRegex(ValueError, "identity changed"):
            study.run_study(args)

    def test_interrupted_tail_recovery_and_duplicate_rejection(self):
        study.run_study(self.args)
        path = self.args.output / "results.jsonl"
        original = path.read_bytes()
        with path.open("ab") as handle:
            handle.write(b'{"prediction":"\xe2\x82')
        self.assertEqual(study.run_study(self.args), 0)
        self.assertEqual(path.read_bytes(), original)
        with path.open("ab") as handle:
            handle.write(original.splitlines(keepends=True)[0])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            study.run_study(self.args)

    def test_eval_requires_frozen_settings(self):
        args = copy.copy(self.args)
        args.split = "eval"
        args.settings = None
        with self.assertRaisesRegex(ValueError, "frozen"):
            study.run_study(args)


    def fake_resolver(self, model, *, revision=None, processor_revision=None):
        """Hub stand-in: branch refs resolve to the current head, commits pass through."""
        head = self.head
        model_revision = revision if study.is_commit(revision) else head
        processor = (processor_revision if study.is_commit(processor_revision)
                     else head if processor_revision else model_revision)
        self.lookups += [ref for ref in (revision, processor_revision) if ref and not study.is_commit(ref)]
        if revision is None:
            self.lookups.append(None)
        return {"model_id": "fixture", "revision": model_revision, "processor_revision": processor}

    def test_resume_after_default_branch_moves_reuses_recorded_commits(self):
        self.head, self.lookups = "a" * 40, []
        self.resolver.side_effect = self.fake_resolver
        results = self.args.output / "results.jsonl"
        study.run_study(self.args)
        lines = results.read_text().splitlines(keepends=True)
        results.write_text("".join(lines[:3]))  # interrupted partway through
        self.head, self.lookups = "c" * 40, []  # main moved on
        self.assertEqual(study.run_study(self.args), 3)
        self.assertEqual(self.lookups, [])
        for ref in ("main", None):
            args = copy.copy(self.args)
            args.revision, args.processor_revision = "main", ref
            with redirect_stdout(io.StringIO()):
                self.assertEqual(study.run_study(args), 0)
        self.assertEqual(self.lookups, [])
        self.assertEqual(self.loader.call_args.kwargs["revision"], "a" * 40)
        args = copy.copy(self.args)
        args.revision = "c" * 40  # an explicit different commit is a different study
        with self.assertRaisesRegex(ValueError, "identity changed"):
            study.run_study(args)

    def test_pending_resume_on_other_hardware_or_threads_is_refused(self):
        study.run_study(self.args)
        results = self.args.output / "results.jsonl"
        results.write_text("".join(results.read_text().splitlines(keepends=True)[:3]))
        args = copy.copy(self.args)
        args.threads = 8
        with self.assertRaisesRegex(ValueError, "hardware or thread count changed"):
            study.run_study(args)
        args.threads = self.args.threads
        with patch.object(study.torch.cuda, "is_available", return_value=True), \
             patch.object(study.torch.cuda, "get_device_name", return_value="Other GPU"):
            with self.assertRaisesRegex(ValueError, "hardware or thread count changed"):
                study.run_study(args)
        self.assertEqual(study.run_study(self.args), 3)
        loads = self.loader.call_count
        args.threads = 8  # complete: nothing to time, so other hardware may resume
        with patch.object(study.torch.cuda, "is_available", return_value=True), \
             patch.object(study.torch.cuda, "get_device_name", return_value="Other GPU"):
            self.assertEqual(study.run_study(args), 0)
        self.assertEqual(self.loader.call_count, loads)

    def test_eval_takes_only_this_models_frozen_selection(self):
        frozen = {"selection_split": "dev", "groups": [
            {"model": "qwen2.5-vl-3b", "vision_encoder": "qwen2.5-vl", "defense": "jpeg",
             "settings": [{"quality": 75}]},
            {"model": "llava-1.5-7b-4bit", "vision_encoder": "clip-vit-l-336", "defense": "gaussian_blur",
             "settings": [{"sigma": 1.5}]}]}
        path = self.root / "frozen.json"
        path.write_text(json.dumps(frozen))
        self.assertEqual(study.load_settings(path, "qwen2.5-vl-3b", "eval"),
                         [{"defense": "jpeg", "defense_params": {"quality": 75}}])
        with self.assertRaisesRegex(ValueError, "frozen"):
            study.load_settings(self.args.settings, "qwen2.5-vl-3b", "eval")
        with self.assertRaisesRegex(ValueError, "no frozen settings for qwen2.5-vl-7b"):
            study.load_settings(path, "qwen2.5-vl-7b", "eval")
        path.write_text(json.dumps({**frozen, "selection_split": "eval"}))
        with self.assertRaisesRegex(ValueError, "development selection"):
            study.load_settings(path, "qwen2.5-vl-3b", "eval")
        committed = study.ROOT / "configs/selected_defense_settings_2026-12-09.json"
        for model in study.ENCODERS:
            settings = study.load_settings(committed, model, "eval")
            self.assertTrue(settings)
            for setting in settings:
                study.make_defense(setting, 0)


    def test_eval_run_binds_frozen_file_and_resumes(self):
        images = self.root / "images"
        examples = []
        for i, color in [(3, 40), (4, 200)]:
            Image.new("RGB", (336, 336), (color,) * 3).save(images / f"image{i}.jpg")
            examples.append(VQAExample(i, i, "What color?", ["gray"] * 10, "eval", f"image{i}.jpg"))
        manifest = self.root / "eval_manifest.json"
        save_subset_manifest(examples, manifest)
        committed = study.ROOT / "configs/selected_defense_settings_2026-12-09.json"
        args = copy.copy(self.args)
        args.manifest, args.split, args.settings = manifest, "eval", committed
        args.output = self.root / "eval"
        expected = 2 * (1 + len(study.load_settings(committed, args.model, "eval")))
        self.assertEqual(study.run_study(args), expected)
        identity = json.loads((args.output / "identity.json").read_text())
        self.assertEqual(identity["settings_source_sha256"], study.sha(committed))
        self.assertEqual(identity["split"], "eval")
        self.assertEqual(study.run_study(args), 0)


    def test_failed_first_load_does_not_pin_hardware(self):
        self.loader.side_effect = RuntimeError("no GPU visible")
        with self.assertRaisesRegex(RuntimeError, "no GPU"):
            study.run_study(self.args)  # recorded as cpu, zero rows written
        self.assertFalse((self.args.output / "results.jsonl").exists())
        self.loader.side_effect = None
        with patch.object(study.torch.cuda, "is_available", return_value=True), \
             patch.object(study.torch.cuda, "get_device_name", return_value="A100 MIG"), \
             patch.object(study.torch.cuda, "reset_peak_memory_stats"):
            self.assertEqual(study.run_study(self.args), 6)
        self.assertEqual(json.loads((self.args.output / "hardware.json").read_text())["device_name"], "A100 MIG")

    def test_completed_resume_recreates_missing_settings_manifest(self):
        study.run_study(self.args)
        manifest = self.args.output / "expected_settings.json"
        written = manifest.read_text()
        manifest.unlink()  # interrupted after the last row, before this file
        self.assertEqual(study.run_study(self.args), 0)
        self.assertEqual(manifest.read_text(), written)
        self.assertEqual(self.loader.call_count, 1)

    def test_report_labels_only_development_selections(self):
        study.run_study(self.args)
        run = self.args.output
        examples = [VQAExample(i, i, "What color?", ["gray"]*10, split, f"image{i}.jpg")
                    for i, split in [(1, "dev"), (2, "eval")]]
        mixed = self.root / "mixed.json"
        save_subset_manifest(examples, mixed)
        for manifest, label in [(self.args.manifest, "dev"), (mixed, None)]:
            with self.subTest(label=label), redirect_stdout(io.StringIO()):
                report.main([str(run / "results.jsonl"), "--manifest", str(manifest),
                             "--settings", str(run / "expected_settings.json"),
                             "--output-dir", str(self.root / "report")])
                selected = self.root / "report" / "selected_defense_settings.json"
                self.assertEqual(json.loads(selected.read_text()).get("selection_split"), label)
                if label:
                    self.assertTrue(study.load_settings(selected, self.args.model, "eval"))

    def test_report_labels_integer_example_ids(self):
        study.run_study(self.args)
        run = self.args.output
        rows = [json.loads(s) for s in (run / "results.jsonl").read_text().splitlines()]
        results = self.root / "integer.jsonl"
        results.write_text("".join(
            json.dumps({**row, "example_id": int(row["example_id"])}) + "\n" for row in rows))
        with redirect_stdout(io.StringIO()):
            report.main([str(results), "--manifest", str(self.args.manifest),
                         "--settings", str(run / "expected_settings.json"),
                         "--output-dir", str(self.root / "report")])
        selected = self.root / "report" / "selected_defense_settings.json"
        self.assertEqual(json.loads(selected.read_text()).get("selection_split"), "dev")


if __name__ == "__main__":
    unittest.main()
