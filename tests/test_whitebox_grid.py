"""Tests for configs/whitebox_grid.yaml, WhiteboxBackend, and scripts/run_whitebox_grid.py (#29)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image
import torch
import yaml

from scripts.run_whitebox_grid import expand_grid_configs
from src.eval.dataset import sample_vqav2_subset, save_subset_manifest
from src.eval.runner import run
from src.eval.whitebox_backend import WhiteboxBackend


class _FakeVLM:
    name = "qwen2.5-vl-3b"

    class _FakeModel:
        device = torch.device("cpu")
        dtype = torch.float32
        training = False

    model = _FakeModel()
    processor = object()

    def answer(self, image, question: str) -> str:
        return "cat" if image.mean().item() < 0.8 else "dog"


class WhiteboxGridTests(unittest.TestCase):
    def test_whitebox_grid_yaml_expands_into_valid_runner_configs(self):
        repo_root = Path(__file__).resolve().parent.parent
        grid = yaml.safe_load((repo_root / "configs" / "whitebox_grid.yaml").read_text())
        configs = expand_grid_configs(grid)

        # 1 clean + 3 attacks * 3 eps + 3 adaptive families = 13 runner configs
        self.assertEqual(len(configs), 13)
        by_name = dict(configs)
        self.assertIn("clean", by_name)
        self.assertIn("fgsm_eps8_std", by_name)
        adaptive = {
            name: sorted({d["name"] for d in cfg["defenses"]})
            for name, cfg in configs if cfg["adaptive"]
        }
        self.assertEqual(adaptive, {
            "pgd_eps8_adaptive_bpda": ["bit_depth", "jpeg"],
            "pgd_eps8_adaptive_gradient": ["gaussian_blur"],
            "pgd_eps8_adaptive_eot": ["random_resize_pad"],
        })
        for name in adaptive:
            self.assertEqual(by_name[name]["attack"]["steps"], 10)
        # BIM follows the #16 Kurakin schedule; PGD is PGD-10.
        self.assertEqual(
            [by_name[f"bim_eps{e}_std"]["attack"]["steps"] for e in (2, 4, 8)], [2, 5, 10]
        )
        self.assertEqual(
            [by_name[f"pgd_eps{e}_std"]["attack"]["steps"] for e in (2, 4, 8)], [10, 10, 10]
        )

    def test_whitebox_backend_runs_clean_through_runner(self):
        q_payload = {
            "questions": [
                {"image_id": 10, "question_id": 100, "question": "What animal?"},
            ]
        }
        a_payload = {
            "annotations": [
                {"image_id": 10, "question_id": 100, "answers": [{"answer": "cat"}] * 10},
            ]
        }
        examples = sample_vqav2_subset(q_payload, a_payload, n_eval=1, n_dev=0, seed=42)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            manifest = save_subset_manifest(examples, tmp / "subset.json", seed=42)
            img_dir = tmp / "images"
            img_dir.mkdir()
            Image.new("RGB", (336, 336), color=(20, 20, 20)).save(
                img_dir / examples[0].image_filename
            )

            cfg = {
                "model": "qwen2.5-vl-3b",
                "vision_encoder": "qwen2.5-vl",
                "backend": "src.eval.whitebox_backend:create",
                "provenance": "test-v1",
                "subset": str(manifest),
                "seed": 42,
                "adaptive": False,
                "attack": {"name": "none", "eps": 0.0, "steps": 0, "params": {}},
                "defenses": [
                    {"name": "none", "params": {}},
                    {"name": "jpeg", "params": {"quality": 75}},
                ],
            }
            backend = WhiteboxBackend(cfg, vlm=_FakeVLM(), images_dir=img_dir, split="eval")
            written = run(cfg, backend, tmp / "out", warmup=0)
            self.assertEqual(written, 2)
            self.assertTrue((tmp / "out" / "results.jsonl").exists())

    def test_adaptive_bpda_label_comes_from_the_defended_clean_image(self):
        from unittest import mock

        from src.defenses import JPEGDefense

        x_clean = torch.rand(1, 3, 336, 336)
        backend = WhiteboxBackend.__new__(WhiteboxBackend)
        backend._vlm = _FakeVLM()
        backend._clean_cache = {"100": x_clean}
        example = {"example_id": "100", "question": "What animal?", "answers": ["cat"] * 10}
        attack_cfg = {"name": "pgd", "eps": 8 / 255, "steps": 2, "params": {"target": None}}

        def fake_loss(_model, _processor, x, _q, _a, _mode, *, defense=None):
            return 0.0, torch.ones_like(x)

        seen = []

        def fake_label(_vlm, image, _question, _answers=None):
            seen.append(image)
            return "cat"

        with mock.patch("src.attacks.attack.untargeted_label", side_effect=fake_label), \
                mock.patch("src.attacks.attack.loss_fn", side_effect=fake_loss):
            backend.craft(example, attack_cfg, {"name": "jpeg", "params": {"quality": 75}}, 42)
            backend.craft(example, attack_cfg, None, 42)

        torch.testing.assert_close(seen[0], JPEGDefense(75).defend(x_clean), rtol=0, atol=0)
        self.assertIs(seen[1], x_clean)  # standard attack: undefended clean image


def _bare_backend(x_clean):
    backend = WhiteboxBackend.__new__(WhiteboxBackend)
    backend._vlm = _FakeVLM()
    backend._clean_cache = {"100": x_clean}
    return backend


def _fake_loss(_model, _processor, x, _q, _a, _mode, *, defense=None):
    out = defense(x) if defense is not None else x
    obj = out.mean()
    (grad,) = torch.autograd.grad(obj, x)
    return float(obj.item()), grad.detach()


class WhiteboxCraftTests(unittest.TestCase):
    EXAMPLE = {"example_id": "100", "question": "What animal?", "answers": ["cat"] * 10}

    def craft_with(self, defense_cfg, seed=7):
        """Craft PGD-2 at 8/255; return the attack the backend built."""
        from unittest import mock

        from src.attacks.attack import Attack

        built = []
        original_run = Attack.label

        def spy_label(atk, *args, **kwargs):
            built.append(atk)
            return original_run(atk, *args, **kwargs)

        cfg = {"name": "pgd", "eps": 8 / 255, "steps": 2, "params": {"target": None}}
        backend = _bare_backend(torch.full((1, 3, 336, 336), 0.5))
        with mock.patch.object(Attack, "label", spy_label), \
                mock.patch("src.attacks.attack.untargeted_label", return_value="cat"), \
                mock.patch("src.attacks.attack.loss_fn", side_effect=_fake_loss):
            backend.craft(self.EXAMPLE, cfg, defense_cfg, seed)
        return built[0]

    def test_standard_pgd_uses_the_runner_seed(self):
        from src.attacks import PGD

        atk = self.craft_with(None, seed=1234)
        self.assertIs(type(atk), PGD)
        self.assertEqual((atk.seed, atk.defense), (1234, None))

    def test_adaptive_attack_per_defense_family(self):
        from src.attacks import BPDAPGD, BPDADefense, PGD
        from src.defenses import BitDepthDefense, GaussianBlurDefense, JPEGDefense

        for defense_cfg, cls, inner in (
            ({"name": "jpeg", "params": {"quality": 50}}, BPDAPGD, JPEGDefense),
            ({"name": "bit_depth", "params": {"bits": 3}}, BPDAPGD, BitDepthDefense),
            ({"name": "gaussian_blur", "params": {"sigma": 1.5}}, PGD, GaussianBlurDefense),
        ):
            with self.subTest(defense=defense_cfg["name"]):
                atk = self.craft_with(defense_cfg, seed=99)
                self.assertIs(type(atk), cls)
                self.assertEqual(atk.seed, 99)
                defense = atk.defense.defense if cls is BPDAPGD else atk.defense
                if cls is BPDAPGD:
                    self.assertIsInstance(atk.defense, BPDADefense)
                self.assertIsInstance(defense, inner)
                self.assertEqual(
                    atk.config()["params"]["defense"],
                    {"name": defense_cfg["name"], "params": defense_cfg["params"]},
                )

    def test_random_resize_pad_uses_eot(self):
        from src.attacks import EOTPGD

        cfg = {"name": "random_resize_pad",
               "params": {"scale_min": 0.9, "scale_max": 1.1, "target_size": 336}}
        atk = self.craft_with(cfg, seed=5)
        self.assertIs(type(atk), EOTPGD)
        self.assertEqual(atk.seed, 5)
        self.assertEqual(atk.config()["params"]["eot_samples"], 5)

    def test_fgsm_image_is_crafted_saved_and_validated_through_runner(self):
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            gray = 128 / 255  # clean images are 8-bit, as canonicalize() makes them
            backend = _bare_backend(torch.full((1, 3, 336, 336), gray))
            backend.examples = lambda config: [{
                **self.EXAMPLE, "fingerprint": "f", "target": None, "image_path": "unused",
            }]
            cfg = {
                "model": "qwen2.5-vl-3b", "vision_encoder": "qwen2.5-vl",
                "backend": "src.eval.whitebox_backend:create", "provenance": "test-v1",
                "subset": "unused", "seed": 42, "adaptive": False,
                "attack": {"name": "fgsm", "eps": 8 / 255, "steps": 1, "params": {}},
                "defenses": [{"name": "none", "params": {}}],
            }
            with mock.patch("src.attacks.attack.untargeted_label", return_value="cat"), \
                    mock.patch("src.attacks.attack.loss_fn", side_effect=_fake_loss):
                self.assertEqual(run(cfg, backend, tmp / "out", warmup=0), 1)
            (png,) = (tmp / "out" / "images").glob("*.png")
            # The saved image moved by the full step and stayed inside the budget.
            linf = (backend.load_png(png) - gray).abs().max().item() * 255
            self.assertAlmostEqual(linf, 8, delta=1e-3)
            # validate_png rejects an image over budget.
            over = torch.full((1, 3, 336, 336), gray + 10 / 255)
            bad = tmp / "bad.png"
            backend.save_png(over, bad)
            with self.assertRaises(ValueError):
                backend.validate_png(bad, self.EXAMPLE, cfg["attack"])


class RunGridMainTests(unittest.TestCase):
    def test_main_runs_every_config_with_pinned_provenance_and_writes_summary(self):
        from unittest import mock

        import scripts.run_whitebox_grid as script

        seen = []

        def fake_run(cfg, backend, run_dir, warmup):
            seen.append((Path(run_dir).name, cfg["provenance"]))
            return 0

        with tempfile.TemporaryDirectory() as tmpdir, \
                mock.patch.object(script, "pinned_provenance", return_value="pinned"), \
                mock.patch.object(script, "create_backend", return_value=object()), \
                mock.patch.object(script, "run", side_effect=fake_run), \
                mock.patch("sys.stdout"):
            self.assertEqual(script.main(["--output-dir", tmpdir]), 0)
            self.assertTrue((Path(tmpdir) / "summary.csv").exists())
        self.assertEqual(len(seen), 13)
        self.assertEqual({provenance for _, provenance in seen}, {"pinned"})

    def test_provenance_pins_commits_and_source_hashes(self):
        from unittest import mock

        import scripts.run_whitebox_grid as script
        from src.eval.whitebox_backend import pinned_checkpoint

        commit = "a" * 40
        grid = {"model": "qwen2.5-vl-3b", "provenance": "label-v1"}
        with mock.patch("src.models.resolve_model_revisions", return_value={
            "model_id": "Qwen/Qwen2.5-VL-3B-Instruct", "revision": commit,
            "processor_revision": commit,
        }):
            provenance = script.pinned_provenance(grid)
        record = json.loads(provenance)
        self.assertEqual(record["label"], "label-v1")
        self.assertIn("src/eval/whitebox_backend.py", record["source_sha256"])
        self.assertIn("src/attacks/pgd.py", record["source_sha256"])
        self.assertIn("uv.lock", record["source_sha256"])
        # Transfer-attack modules the grid never imports do not pin the run.
        self.assertNotIn("src/attacks/surrogates.py", record["source_sha256"])
        self.assertEqual(set(record["packages"]), {"torch", "transformers", "pillow"})
        self.assertEqual(pinned_checkpoint({"provenance": provenance})["revision"], commit)
        # The backend refuses to load a model from an unpinned provenance.
        with self.assertRaisesRegex(ValueError, "40-hex"):
            WhiteboxBackend({"provenance": "label-v1", "model": "qwen2.5-vl-3b", "seed": 0})


class BuildDefenseTests(unittest.TestCase):
    def test_params_must_be_exact(self):
        from src.eval.whitebox_backend import build_defense

        self.assertEqual(build_defense({"name": "jpeg", "params": {"quality": 50}}, 0).quality, 50)
        for bad in (
            {"name": "jpeg", "params": {"qualty": 50}},
            {"name": "bit_depth", "params": {}},
            {"name": "gaussian_blur", "params": {"sigma": 1.0, "extra": 1}},
            {"name": "median", "params": {}},
        ):
            with self.subTest(defense=bad):
                with self.assertRaises(ValueError):
                    build_defense(bad, 0)
        with self.assertRaises(ValueError):  # caught when the grid is expanded
            expand_grid_configs({"defenses": [{"name": "jpeg", "params": {}}]})


if __name__ == "__main__":
    unittest.main()
