from argparse import Namespace
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image
import torch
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


if __name__ == "__main__":
    unittest.main()
