"""Generation selection, portable identity, resume and decoded-budget checks."""
from argparse import Namespace
import copy
import importlib.metadata
import io
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image
import torch

from scripts import run_targeted_ensemble as command
from src.eval.dataset import VQAExample, save_subset_manifest, download_subset_images
from src.eval.ensemble_backend import file_hash
from src.models.preprocess import save_adv_png


class TinySurrogate:
    model = SimpleNamespace(config=SimpleNamespace(_commit_hash="fixture"),
        state_dict=lambda: {"fixture_weight": torch.tensor([1.0])})

    def embed(self, x):
        mean = x.mean(dim=(1, 2, 3))
        return torch.stack((mean, 1 - mean), dim=-1)


class GenerationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        images = self.root / "images"
        images.mkdir()
        # The first three source candidates must all be excluded for different
        # reasons: target image, normalized on-target gold answer, wrong split.
        entries = [(1, 1, "dog", "dev"), (2, 1, "cat", "dev"),
                   (3, 3, "Dog", "dev"), (4, 4, "cat", "eval"),
                   (5, 5, "cat", "dev")]
        examples = []
        for qid, image_id, answer, split in entries:
            filename = f"COCO_val2014_{image_id:012d}.jpg"
            Image.new("RGB", (336, 336), (220 if image_id == 1 else 100,) * 3).save(images / filename)
            examples.append(VQAExample(image_id, qid, "What animal?", [answer] * 10, split, filename))
        manifest = self.root / "subset.json"
        save_subset_manifest(examples, manifest)
        self.args = Namespace(manifest=manifest, images_dir=images, split="dev", n=1,
            target_id=1, target_answer="dog", surrogates=["clip-vit-base-patch16",
            "open-clip-vit-l-14-laion2b"], eps=[2], steps=1, seed=0, threads=1,
            output=self.root / "artifacts/run")
        for p in (patch.object(command, "load_surrogate", side_effect=lambda *a, **k: TinySurrogate()),
                  patch.object(command, "environment", return_value={"git_commit": "first"}),
                  patch.object(command, "source_hashes", return_value={"attack": "original"}),
                  patch.object(command.torch.cuda, "is_available", return_value=False)):
            p.start()
            self.addCleanup(p.stop)

    def test_selection_resume_unrelated_commit_and_changed_source_identity(self):
        original = command.TargetedEnsembleAttack.run
        with patch.object(command.TargetedEnsembleAttack, "run", autospec=True,
                          side_effect=original) as attack_run:
            command.generate(self.args)
            manifest = self.args.output / "manifest.json"
            before = manifest.read_bytes()
            data = json.loads(before)
            self.assertEqual([e["example_id"] for e in data["examples"]], ["5"])
            images = {p.name: (p.read_bytes(), p.stat().st_mtime_ns)
                      for p in self.args.output.glob("*.png")}
            command.environment.return_value = {"git_commit": "unrelated-docs-commit"}
            command.generate(self.args)
            self.assertEqual(attack_run.call_count, 1)
            self.assertEqual(manifest.read_bytes(), before)
            self.assertEqual(images, {p.name: (p.read_bytes(), p.stat().st_mtime_ns)
                                     for p in self.args.output.glob("*.png")})
            command.source_hashes.return_value = {"attack": "uncommitted-edit"}
            with self.assertRaisesRegex(ValueError, "identity changed"):
                command.generate(self.args)
            self.assertEqual(attack_run.call_count, 1)

    def test_changed_executed_weights_reject_resume_before_metadata_rewrite(self):
        with patch.object(command, "model_state_hash", return_value="first-weights") as weights:
            command.generate(self.args)
            manifest = self.args.output / "manifest.json"
            frozen = manifest.read_bytes()
            png = (self.args.output / "adv-5-eps2.png").read_bytes()
            weights.return_value = "different-weights"
            with self.assertRaisesRegex(ValueError, "identity changed"):
                command.generate(self.args)
            self.assertEqual(manifest.read_bytes(), frozen)
            self.assertEqual((self.args.output / "adv-5-eps2.png").read_bytes(), png)

    def test_evaluation_identity_binds_both_model_and_processor_commits(self):
        command.generate(self.args)
        args = Namespace(manifest=self.args.output / "manifest.json", model="qwen2.5-vl-3b", eps=2)
        checkpoint = {"model_id": "fixture", "revision": "a" * 40,
                      "processor_revision": "b" * 40}
        with patch.object(command, "ROOT", self.root), \
             patch("src.models.resolve_model_revisions", return_value=checkpoint):
            first = command.evaluation_config(args)
            self.assertEqual(json.loads(first["provenance"])["checkpoint"], checkpoint)
            for key in ("revision", "processor_revision"):
                changed = {**checkpoint, key: "c" * 40}
                with patch("src.models.resolve_model_revisions", return_value=changed):
                    self.assertNotEqual(command.evaluation_config(args), first)

    def test_reloaded_png_budget_checked_even_with_matching_checksum(self):
        command.generate(self.args)
        path = self.args.output / "adv-5-eps2.png"
        save_adv_png(torch.ones((1, 3, 336, 336)), path)
        diagnostic = path.with_suffix(".json")
        detail = json.loads(diagnostic.read_text())
        detail["sha256"] = file_hash(path)
        diagnostic.write_text(json.dumps(detail))
        with self.assertRaisesRegex(ValueError, "budget"):
            command.generate(self.args)

    def test_missing_target_and_incompatible_identity_fail_clearly(self):
        args = copy.deepcopy(self.args)
        args.target_id = 999
        with self.assertRaisesRegex(ValueError, "target question ID 999"):
            command.generate(args)
        command.generate(self.args)
        args = copy.deepcopy(self.args)
        args.steps = 2
        with self.assertRaisesRegex(ValueError, "identity changed"):
            command.generate(args)

    def test_relative_eval_config_survives_checkout_relocation(self):
        command.generate(self.args)
        args = Namespace(manifest=self.args.output / "manifest.json", model="qwen2.5-vl-3b", eps=2)
        checkpoint = {"model_id": "fixture", "revision": "a" * 40,
                      "processor_revision": "b" * 40}
        with patch.object(command, "ROOT", self.root), \
             patch("src.models.resolve_model_revisions", return_value=checkpoint):
            config = command.evaluation_config(args)
        moved = self.root / "relocated"
        shutil.copytree(self.args.output, moved / "artifacts/run")
        args.manifest = moved / "artifacts/run/manifest.json"
        with patch.object(command, "ROOT", moved), \
             patch("src.models.resolve_model_revisions", return_value=checkpoint):
            relocated = command.evaluation_config(args)
        self.assertEqual(config, relocated)
        self.assertEqual(config["subset"], "artifacts/run/manifest.json")
        self.assertNotIn(str(self.root), json.dumps(config))


class ProvenanceTests(unittest.TestCase):
    def test_weight_hash_tracks_values_dtype_shape_and_bfloat16(self):
        model = torch.nn.Linear(2, 2, bias=False).to(dtype=torch.bfloat16)
        before = command.model_state_hash(model)
        self.assertEqual(before, command.model_state_hash(model))
        with torch.no_grad():
            model.weight[0, 0] += 1
        self.assertNotEqual(before, command.model_state_hash(model))
        self.assertNotEqual(command.model_state_hash(model), command.model_state_hash(model.float()))

    def test_project_source_edits_change_identity_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = ["scripts/run_targeted_ensemble.py", "src/attacks/targeted_ensemble.py",
                     "src/attacks/surrogates.py", "src/models/preprocess.py"]
            for name in paths:
                p = root / name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("original")
            with patch.object(command, "ROOT", root):
                before = command.source_hashes("generation")
                for name in paths:
                    with self.subTest(module=name):
                        (root / name).write_text("uncommitted edit")
                        self.assertNotEqual(before[name], command.source_hashes("generation")[name])

    def test_git_and_optional_packages_are_not_required_for_metadata(self):
        with patch.object(command.subprocess, "check_output", side_effect=FileNotFoundError), \
             patch.object(command.importlib.metadata, "version", side_effect=importlib.metadata.PackageNotFoundError), \
             patch.object(command.torch.cuda, "is_available", return_value=False):
            metadata = command.environment()
        self.assertIsNone(metadata["git_commit"])
        self.assertIsNone(metadata["packages"]["open-clip-torch"])

    def test_study_results_scan_is_protected(self):
        with self.assertRaisesRegex(ValueError, "outside results"):
            command.output_directory(command.ROOT / "results/issue22")

    def test_shared_downloader_uses_verified_atomic_image_publication(self):
        data = io.BytesIO()
        Image.new("RGB", (2, 2), "red").save(data, format="JPEG")
        example = VQAExample(42, 1, "What?", ["red"] * 10, "dev", "image.jpg")
        with tempfile.TemporaryDirectory() as directory:
            with patch("src.eval.dataset.urllib.request.urlopen", return_value=io.BytesIO(data.getvalue())) as request:
                self.assertEqual(download_subset_images([example, example], directory), (1, 0))
            self.assertTrue(request.call_args.args[0].startswith("https://s3.amazonaws.com/"))
            self.assertFalse((Path(directory) / "image.download").exists())
            self.assertEqual(download_subset_images([example], directory), (0, 1))


if __name__ == "__main__":
    unittest.main()
