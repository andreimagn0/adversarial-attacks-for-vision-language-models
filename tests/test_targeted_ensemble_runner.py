"""Generation selection, portable identity, resume and decoded-budget checks."""
from argparse import Namespace
import copy
from contextlib import redirect_stdout
import importlib.metadata
import io
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image
import torch

from scripts import run_targeted_ensemble as command
from src.eval.dataset import VQAExample, save_subset_manifest, download_subset_images
from src.eval.ensemble_backend import file_hash
from src.models.preprocess import save_adv_png


class TinySurrogate:
    weight = 1.0  # class-level so a test can simulate an updated checkpoint

    def __init__(self):
        self.model = torch.nn.Linear(2, 2)
        with torch.no_grad():
            self.model.weight.fill_(TinySurrogate.weight)
            self.model.bias.zero_()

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
                  patch.object(command, "cached_revision", return_value="fixture-revision"),
                  patch.object(TinySurrogate, "weight", 1.0),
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

    def test_changed_surrogate_weights_cannot_reuse_pngs(self):
        command.generate(self.args)
        identity = json.loads((self.args.output / "generation.json").read_text())
        checkpoint = identity["checkpoints"]["clip-vit-base-patch16"]
        self.assertEqual(checkpoint["hf_revision"], "fixture-revision")
        self.assertEqual(len(checkpoint["weights_sha256"]), 64)
        manifest = json.loads((self.args.output / "manifest.json").read_text())
        self.assertEqual(manifest["identity"]["checkpoints"], identity["checkpoints"])
        TinySurrogate.weight = 2.0  # same registry entry, updated upstream weights
        with self.assertRaisesRegex(ValueError, "identity changed"):
            command.generate(self.args)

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


    def test_evaluation_binds_vlm_revision_and_resumes_without_loading(self):
        command.generate(self.args)
        args = Namespace(manifest=self.args.output / "manifest.json", model="qwen2.5-vl-3b",
                         eps=2, output=self.root / "artifacts/eval")
        checkpoint = {"model_id": "fixture", "revision": "a" * 40,
                      "processor_revision": "b" * 40}
        wrapper = SimpleNamespace(model_id="fixture", model=SimpleNamespace(config=SimpleNamespace(_commit_hash="a" * 40)),
                                  answer=lambda image, question: "cat")
        with patch.object(command, "ROOT", self.root), \
             patch("src.eval.ensemble_backend.ROOT", self.root), \
             patch("src.models.resolve_model_revisions", return_value=checkpoint) as resolve, \
             patch("src.models.load_model", return_value=wrapper) as loader, \
             redirect_stdout(io.StringIO()):
            command.evaluate(args)
            loader.assert_called_once_with("qwen2.5-vl-3b", device="cpu", seed=0,
                revision="a" * 40, processor_revision="b" * 40)
            model = json.loads((args.output / "model.json").read_text())
            self.assertEqual(model["hf_revision"], "a" * 40)
            self.assertEqual(model["checkpoint"], checkpoint)
            command.evaluate(args)
            self.assertEqual(loader.call_count, 1)
            resolve.return_value = {**checkpoint, "revision": "c" * 40}
            with self.assertRaisesRegex(ValueError, "identity changed"):
                command.evaluate(args)
            self.assertEqual(loader.call_count, 1)


    def test_resume_without_revision_reuses_recorded_pin_offline(self):
        command.generate(self.args)
        args = Namespace(manifest=self.args.output / "manifest.json", model="qwen2.5-vl-3b",
                         eps=2, output=self.root / "artifacts/eval", revision=None,
                         processor_revision=None)
        pinned = "a" * 40
        wrapper = SimpleNamespace(model_id="fixture", model=SimpleNamespace(config=SimpleNamespace(_commit_hash=pinned)),
                                  answer=lambda image, question: "cat")
        snapshot = lambda commit: f"/cache/models--qwen/snapshots/{commit}/config.json"
        hub = SimpleNamespace(hf_hub_download=Mock(return_value=snapshot(pinned)))
        with patch.object(command, "ROOT", self.root), \
             patch("src.eval.ensemble_backend.ROOT", self.root), \
             patch.dict("sys.modules", {"huggingface_hub": hub}), \
             patch("src.models.load_model", return_value=wrapper) as loader, \
             redirect_stdout(io.StringIO()):
            command.evaluate(args)
            self.assertEqual(hub.hf_hub_download.call_count, 1)
            loader.assert_called_once_with("qwen2.5-vl-3b", device="cpu", seed=0,
                revision=pinned, processor_revision=pinned)
            # The Hub's default branch moves on; a plain rerun must still resume.
            hub.hf_hub_download.reset_mock(return_value=True)
            hub.hf_hub_download.return_value = snapshot("c" * 40)
            command.evaluate(args)
            hub.hf_hub_download.assert_not_called()
            self.assertEqual(loader.call_count, 1)
            # An explicit pin still wins, and a different one is a new run.
            args.revision = "c" * 40
            with self.assertRaisesRegex(ValueError, "identity changed"):
                command.evaluate(args)
            args.revision = None
            self.assertIsNone(command.recorded_checkpoint(args.output, "llava-1.5-7b-4bit"))
            self.assertIsNone(command.recorded_checkpoint(self.root / "missing", "qwen2.5-vl-3b"))


    def test_resume_reuses_distinct_model_and_processor_pins(self):
        command.generate(self.args)
        args = Namespace(manifest=self.args.output / "manifest.json", model="qwen2.5-vl-3b",
                         eps=2, output=self.root / "artifacts/eval", revision="a" * 40,
                         processor_revision="b" * 40)
        wrapper = SimpleNamespace(model_id="fixture", model=SimpleNamespace(config=SimpleNamespace(_commit_hash="a" * 40)),
                                  answer=lambda image, question: "cat")
        hub = SimpleNamespace(hf_hub_download=Mock(side_effect=AssertionError("no Hub lookup")))
        with patch.object(command, "ROOT", self.root), \
             patch("src.eval.ensemble_backend.ROOT", self.root), \
             patch.dict("sys.modules", {"huggingface_hub": hub}), \
             patch("src.models.load_model", return_value=wrapper) as loader, \
             redirect_stdout(io.StringIO()):
            command.evaluate(args)
            (args.output / "results.jsonl").unlink()  # force pending work on resume
            (args.output / "run.json").unlink()
            command.evaluate(args)
            args.revision = args.processor_revision = None
            (args.output / "results.jsonl").unlink()
            command.evaluate(args)
        self.assertEqual(command.recorded_checkpoint(args.output, "qwen2.5-vl-3b"), ("a" * 40, "b" * 40))
        for call in loader.call_args_list:
            self.assertEqual(call.kwargs["revision"], "a" * 40)
            self.assertEqual(call.kwargs["processor_revision"], "b" * 40)
        hub.hf_hub_download.assert_not_called()

    def test_concurrent_generate_into_one_directory_is_refused(self):
        self.args.output.mkdir(parents=True, exist_ok=True)
        import fcntl
        with (self.args.output / ".lock").open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaisesRegex(RuntimeError, "another writer"):
                command.generate(self.args)
        self.assertFalse((self.args.output / "generation.json").exists())


    def test_model_json_survives_a_crash_after_the_last_row(self):
        command.generate(self.args)
        args = Namespace(manifest=self.args.output / "manifest.json", model="qwen2.5-vl-3b",
                         eps=2, output=self.root / "artifacts/eval", revision="a" * 40,
                         processor_revision="b" * 40)
        wrapper = SimpleNamespace(model_id="fixture", model=SimpleNamespace(config=SimpleNamespace(_commit_hash="a" * 40)),
                                  answer=lambda image, question: "cat")
        real_atomic_json = command._atomic_json
        def crash_on_model_json(path, value):
            if Path(path).name.startswith("model.json"):
                raise KeyboardInterrupt  # killed after results.jsonl is complete
            real_atomic_json(path, value)
        with patch.object(command, "ROOT", self.root), \
             patch("src.eval.ensemble_backend.ROOT", self.root), \
             patch("src.models.load_model", return_value=wrapper) as loader, \
             redirect_stdout(io.StringIO()):
            with patch.object(command, "_atomic_json", crash_on_model_json), \
                 self.assertRaises(KeyboardInterrupt):
                command.evaluate(args)
            self.assertFalse((args.output / "model.json").exists())
            command.evaluate(args)  # completed resume: no load, but metadata is written
        self.assertEqual(loader.call_count, 1)
        model = json.loads((args.output / "model.json").read_text())
        self.assertEqual(model["checkpoint"]["processor_revision"], "b" * 40)
        self.assertIsNone(model["resolved_revision"])

    def test_resume_repeating_only_processor_revision_keeps_model_pin(self):
        command.generate(self.args)
        args = Namespace(manifest=self.args.output / "manifest.json", model="qwen2.5-vl-3b",
                         eps=2, output=self.root / "artifacts/eval", revision=None,
                         processor_revision="b" * 40)
        wrapper = SimpleNamespace(model_id="fixture", model=SimpleNamespace(config=SimpleNamespace(_commit_hash="a" * 40)),
                                  answer=lambda image, question: "cat")
        snapshot = lambda commit: f"/cache/models--qwen/snapshots/{commit}/config.json"
        hub = SimpleNamespace(hf_hub_download=Mock(return_value=snapshot("a" * 40)))
        with patch.object(command, "ROOT", self.root), \
             patch("src.eval.ensemble_backend.ROOT", self.root), \
             patch.dict("sys.modules", {"huggingface_hub": hub}), \
             patch("src.models.load_model", return_value=wrapper), \
             redirect_stdout(io.StringIO()):
            command.evaluate(args)
            hub.hf_hub_download.reset_mock(return_value=True)
            hub.hf_hub_download.return_value = snapshot("c" * 40)  # main moved on
            command.evaluate(args)
            hub.hf_hub_download.assert_not_called()
            # A different explicit model pin is a different run, never the old processor.
            args.revision = "c" * 40
            args.processor_revision = None
            with self.assertRaisesRegex(ValueError, "identity changed"):
                command.evaluate(args)


    def test_repeated_branch_refs_resume_with_recorded_commits(self):
        command.generate(self.args)
        args = Namespace(manifest=self.args.output / "manifest.json", model="qwen2.5-vl-3b",
                         eps=2, output=self.root / "artifacts/eval", revision="main",
                         processor_revision="main")
        wrapper = SimpleNamespace(model_id="fixture", model=SimpleNamespace(config=SimpleNamespace(_commit_hash="a" * 40)),
                                  answer=lambda image, question: "cat")
        snapshot = lambda commit: f"/cache/models--qwen/snapshots/{commit}/config.json"
        hub = SimpleNamespace(hf_hub_download=Mock(return_value=snapshot("a" * 40)))
        with patch.object(command, "ROOT", self.root), \
             patch("src.eval.ensemble_backend.ROOT", self.root), \
             patch.dict("sys.modules", {"huggingface_hub": hub}), \
             patch("src.models.load_model", return_value=wrapper), \
             redirect_stdout(io.StringIO()) as output:
            command.evaluate(args)
            hub.hf_hub_download.reset_mock(return_value=True)
            hub.hf_hub_download.return_value = snapshot("c" * 40)  # main moved on
            command.evaluate(args)  # the identical command resumes
            hub.hf_hub_download.assert_not_called()
        self.assertIn("recorded model commit " + "a" * 40, output.getvalue())

    def test_publish_once_never_replaces_and_cleans_up(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            self.assertTrue(command.publish_once(path, {"first": 1}))
            self.assertFalse(command.publish_once(path, {"second": 2}))
            self.assertEqual(json.loads(path.read_text()), {"first": 1})
            self.assertEqual([p.name for p in Path(directory).iterdir()], ["model.json"])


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
            paths = {*command.SOURCES["generation"], *command.SOURCES["evaluation"],
                     *command.MODEL_SOURCES.values(), "src/eval/asr.py"}
            for name in paths:
                p = root / name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("original")
            with patch.object(command, "ROOT", root):
                for stage in ("generation", "evaluation"):
                    model = "qwen2.5-vl-3b" if stage == "evaluation" else None
                    for name in command.source_hashes(stage, model):
                        with self.subTest(stage=stage, module=name):
                            before = command.source_hashes(stage, model)
                            (root / name).write_text(f"uncommitted edit {stage}")
                            self.assertNotEqual(before[name], command.source_hashes(stage, model)[name])

    def test_unexecuted_modules_do_not_invalidate_resume(self):
        generation = command.source_hashes("generation")
        qwen = command.source_hashes("evaluation", "qwen2.5-vl-3b")
        self.assertIn("src/attacks/targeted_ensemble.py", generation)
        self.assertIn("src/models/qwen.py", qwen)
        for unrelated in ("src/eval/asr.py", "src/eval/defense_costs.py", "src/attacks/pgd.py"):
            self.assertNotIn(unrelated, generation)
            self.assertNotIn(unrelated, qwen)
        self.assertNotIn("src/models/llava.py", qwen)
        self.assertNotIn("src/models/qwen.py", generation)

    def test_weight_fingerprint_tracks_values_dtype_and_names(self):
        a, b = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
        b.load_state_dict(a.state_dict())
        self.assertEqual(command.weights_sha256(a), command.weights_sha256(b))
        with torch.no_grad():
            b.weight[0, 0] += 1e-3
        self.assertNotEqual(command.weights_sha256(a), command.weights_sha256(b))
        self.assertNotEqual(command.weights_sha256(a), command.weights_sha256(copy.deepcopy(a).double()))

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
            self.assertEqual(list(Path(directory).glob("*.download")), [])
            self.assertEqual(download_subset_images([example], directory), (0, 1))


    def test_shared_downloader_discards_corrupt_download(self):
        example = VQAExample(42, 1, "What?", ["red"] * 10, "dev", "image.jpg")
        with tempfile.TemporaryDirectory() as directory:
            with patch("src.eval.dataset.urllib.request.urlopen", return_value=io.BytesIO(b"not an image")):
                with self.assertRaises(Exception):
                    download_subset_images([example], directory)
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_shared_downloader_rejects_truncated_jpeg(self):
        data = io.BytesIO()
        Image.new("RGB", (64, 64), "red").save(data, format="JPEG")
        truncated = data.getvalue()[: len(data.getvalue()) // 2]
        example = VQAExample(42, 1, "What?", ["red"] * 10, "dev", "image.jpg")
        with tempfile.TemporaryDirectory() as directory:
            with patch("src.eval.dataset.urllib.request.urlopen", return_value=io.BytesIO(truncated)):
                with self.assertRaises(OSError):
                    download_subset_images([example], directory)
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_shared_downloader_leaves_other_writers_temp_files_alone(self):
        data = io.BytesIO()
        Image.new("RGB", (2, 2), "red").save(data, format="JPEG")
        example = VQAExample(42, 1, "What?", ["red"] * 10, "dev", "image.jpg")
        with tempfile.TemporaryDirectory() as directory:
            # Another process mid-download of the same image.
            other = Path(directory) / "image.jpg.1.other.download"
            other.write_bytes(b"partial")
            with patch("src.eval.dataset.urllib.request.urlopen", return_value=io.BytesIO(data.getvalue())):
                self.assertEqual(download_subset_images([example], directory), (1, 0))
            self.assertEqual(other.read_bytes(), b"partial")
            self.assertEqual(sorted(p.name for p in Path(directory).iterdir()),
                             ["image.jpg", "image.jpg.1.other.download"])


if __name__ == "__main__":
    unittest.main()
