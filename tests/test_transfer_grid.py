"""Tests for configs/transfer_grid.yaml, TransferBackend, and scripts/run_transfer_grid.py (#30)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from PIL import Image
import torch
import torch.nn.functional as F
import yaml

from scripts import run_transfer_grid
from scripts.run_transfer_grid import expand_transfer_configs
from src.attacks.bpda import BPDADefense
from src.attacks.eot import eot_seed
from src.eval.dataset import VQAExample, save_subset_manifest
from src.eval.runner import run
from src.eval.transfer_backend import (
    ENSEMBLE,
    TransferBackend,
    attack_defense,
    check_config,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
EPS = 8 / 255
RRP = {"name": "random_resize_pad", "params": {"scale_min": 0.9, "scale_max": 1.1, "target_size": 336}}
JPEG = {"name": "jpeg", "params": {"quality": 75}}


class _FakeVLM:
    name = "llava-1.5-7b-4bit"

    def answer(self, image, question: str) -> str:
        return "cat" if image.mean().item() < 0.8 else "dog"


class _FakeSurrogate:
    """Differentiable stand-in: the embedding is the normalized mean color."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.calls = 0

    def embed(self, x):
        self.calls += 1
        return F.normalize(x.mean(dim=(2, 3)) + 1e-3, dim=-1)


def _surrogates():
    names = ("clip-vit-large-patch14-336", "clip-vit-base-patch16", "open-clip-vit-l-14-laion2b")
    return {n: _FakeSurrogate(n) for n in names}


def _subset(tmp: Path) -> tuple[Path, Path]:
    """Eval example 100 (gray image, "cat") and dev target 200 (red image, "dog")."""
    examples = [
        VQAExample(10, 100, "What animal?", ["cat"] * 10, "eval", "img10.jpg"),
        VQAExample(20, 200, "What animal is it?", ["dog"] * 10, "dev", "img20.jpg"),
    ]
    manifest = save_subset_manifest(examples, tmp / "subset.json", seed=42)
    img_dir = tmp / "images"
    img_dir.mkdir()
    for ex in examples:
        color = (200, 20, 20) if ex.split == "dev" else (90, 90, 90)
        Image.new("RGB", (336, 336), color=color).save(img_dir / ex.image_filename)
    return manifest, img_dir


def _config(manifest: Path, attack: str, **overrides):
    if attack == "none":
        atk = {"name": "none", "eps": 0.0, "steps": 0, "params": {}}
        encoder = "none"
    elif attack == "clip_spectral":
        atk = {"name": "clip_spectral", "eps": EPS, "steps": 1, "params": {"target": None}}
        encoder = "openai/clip-vit-base-patch16"
    else:
        atk = {"name": "targeted_ensemble", "eps": EPS, "steps": 3, "params": {
            "target": "dog", "target_question_id": 200}}
        encoder = "surrogate_ensemble"
    cfg = {
        "model": "llava-1.5-7b-4bit",
        "vision_encoder": encoder,
        "backend": "src.eval.transfer_backend:create",
        "provenance": "test-v1",
        "subset": str(manifest),
        "seed": 42,
        "adaptive": False,
        "attack": atk,
        "defenses": [{"name": "none", "params": {}}, JPEG],
    }
    cfg.update(overrides)
    return cfg


def _backend(img_dir: Path, cfg, surrogates=None) -> TransferBackend:
    return TransferBackend(cfg, vlm=_FakeVLM(), surrogates=surrogates or _surrogates(),
                           images_dir=img_dir, device="cpu")


class TransferGridConfigTests(unittest.TestCase):
    def test_transfer_grid_yaml_expands_into_valid_runner_configs(self):
        grid = yaml.safe_load((REPO_ROOT / "configs" / "transfer_grid.yaml").read_text())
        configs = expand_transfer_configs(grid)

        # Per model (2 models): 1 clean + 5 standard + 2 adaptive = 8 -> 16 total
        self.assertEqual(len(configs), 16)
        names = [name for name, _ in configs]
        self.assertIn("llava-1.5-7b-4bit__clean", names)
        self.assertIn("qwen2.5-vl-3b__clean", names)
        self.assertIn("qwen2.5-vl-3b__targeted_ensemble_2_eps8_std", names)

    def test_check_config_refuses_what_the_backend_cannot_run(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manifest, _ = _subset(Path(tmpdir))
            bad = []
            cfg = _config(manifest, "clip_spectral")
            cfg["attack"]["name"] = "pgd"
            bad.append(cfg)
            bad.append(_config(manifest, "clip_spectral", vision_encoder="openai/clip-vit-huge"))
            cfg = _config(manifest, "clip_spectral")
            cfg["attack"]["params"]["target"] = "dog"
            bad.append(cfg)
            cfg = _config(manifest, "targeted_ensemble")
            del cfg["attack"]["params"]["target_question_id"]
            bad.append(cfg)
            bad.append(_config(manifest, "targeted_ensemble", vision_encoder="openai/clip-vit-base-patch16"))
            cfg = _config(manifest, "targeted_ensemble")  # eot_samples, not adaptive
            cfg["attack"]["params"]["eot_samples"] = 5
            bad.append(cfg)
            bad.append(_config(manifest, "clip_spectral", defenses=[{"name": "jpeg", "params": {"q": 75}}]))
            for cfg in bad:
                with self.subTest(cfg=cfg["attack"]), self.assertRaises(ValueError):
                    check_config(cfg)
            check_config(_config(manifest, "targeted_ensemble"))


class TransferBackendTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.manifest, self.img_dir = _subset(self.tmp)

    def tearDown(self):
        self._tmp.cleanup()

    def test_targeted_ensemble_moves_toward_the_target_image(self):
        cfg = _config(self.manifest, "targeted_ensemble")
        surrogates = _surrogates()
        backend = _backend(self.img_dir, cfg, surrogates)
        (example,) = backend.examples(cfg)
        clean = backend._clean_tensor(example)
        adv = backend.craft(example, cfg["attack"], None, seed=1)
        delta = (adv - clean).mean(dim=(0, 2, 3))
        # Target is red, clean is gray: red goes up, green and blue go down.
        self.assertGreater(delta[0].item(), 0)
        self.assertLess(delta[1].item(), 0)
        self.assertLessEqual((adv - clean).abs().max().item(), EPS + 1e-6)
        # Only the #22 ensemble is used; the gray-box CLIP-L/336 is not.
        self.assertEqual(surrogates["clip-vit-large-patch14-336"].calls, 0)
        for name in ENSEMBLE:
            self.assertGreater(surrogates[name].calls, 0)

    def test_targeted_ensemble_runs_through_runner(self):
        cfg = _config(self.manifest, "targeted_ensemble")
        written = run(cfg, _backend(self.img_dir, cfg), self.tmp / "out", warmup=0)
        self.assertEqual(written, 2)
        rows = [json.loads(l) for l in (self.tmp / "out" / "results.jsonl").read_text().splitlines()]
        self.assertEqual({r["target"] for r in rows}, {"dog"})

    def test_target_must_be_an_annotated_dev_example(self):
        cfg = _config(self.manifest, "targeted_ensemble")
        cfg["attack"]["params"]["target"] = "banana"
        with self.assertRaisesRegex(ValueError, "not an annotated answer"):
            _backend(self.img_dir, cfg).examples(cfg)
        cfg = _config(self.manifest, "targeted_ensemble")
        cfg["attack"]["params"]["target_question_id"] = 100  # the eval example
        with self.assertRaisesRegex(ValueError, "use a dev example"):
            _backend(self.img_dir, cfg).examples(cfg)

    def test_craft_uses_the_running_configs_vision_encoder(self):
        clean_cfg = _config(self.manifest, "none")
        surrogates = _surrogates()
        backend = _backend(self.img_dir, clean_cfg, surrogates)
        backend.examples(clean_cfg)
        for encoder, name in (("openai/clip-vit-large-patch14-336", "clip-vit-large-patch14-336"),
                              ("openai/clip-vit-base-patch16", "clip-vit-base-patch16")):
            cfg = _config(self.manifest, "clip_spectral", vision_encoder=encoder)
            (example,) = backend.examples(cfg)
            before = {n: s.calls for n, s in surrogates.items()}
            backend.craft(example, cfg["attack"], None, seed=1)
            used = {n for n, s in surrogates.items() if s.calls != before[n]}
            self.assertEqual(used, {name})

    def test_craft_refuses_an_attack_examples_was_not_called_for(self):
        cfg = _config(self.manifest, "clip_spectral")
        backend = _backend(self.img_dir, cfg)
        (example,) = backend.examples(_config(self.manifest, "none"))
        with self.assertRaises(RuntimeError):
            backend.craft(example, cfg["attack"], None, seed=1)

    def test_adaptive_defenses_seen_by_the_attack(self):
        self.assertIsInstance(attack_defense(JPEG, 7), BPDADefense)
        self.assertIsInstance(
            attack_defense({"name": "bit_depth", "params": {"bits": 4}}, 7), BPDADefense)
        blur = attack_defense({"name": "gaussian_blur", "params": {"sigma": 1.0}}, 7)
        self.assertEqual(type(blur).__name__, "GaussianBlurDefense")
        # The attack's random draws are not the evaluation's (seeded with 7).
        rrp = attack_defense(RRP, 7)
        self.assertEqual(rrp.seed, eot_seed(7))
        self.assertIsNone(attack_defense(None, 7))

    def test_adaptive_targeted_ensemble_averages_eot_draws(self):
        cfg = _config(self.manifest, "targeted_ensemble", adaptive=True, defenses=[RRP, JPEG])
        cfg["attack"]["params"]["eot_samples"] = 4
        surrogates = _surrogates()
        backend = _backend(self.img_dir, cfg, surrogates)
        (example,) = backend.examples(cfg)
        before = {n: surrogates[n].calls for n in ENSEMBLE}
        backend.craft(example, cfg["attack"], RRP, seed=1)
        steps = cfg["attack"]["steps"]
        for name in ENSEMBLE:  # target features are cached from examples()/earlier
            self.assertGreaterEqual(surrogates[name].calls - before[name], steps * 4)
        with mock.patch("src.eval.transfer_backend.BPDADefense", wraps=BPDADefense) as bpda:
            adv = backend.craft(example, cfg["attack"], JPEG, seed=1)
        bpda.assert_called_once()
        self.assertGreater((adv - backend._clean_tensor(example)).abs().max().item(), 0)

    def test_adaptive_clip_spectral_gets_gradients_through_jpeg(self):
        cfg = _config(self.manifest, "clip_spectral", adaptive=True, defenses=[JPEG])
        backend = _backend(self.img_dir, cfg)
        (example,) = backend.examples(cfg)
        adv = backend.craft(example, cfg["attack"], JPEG, seed=1)
        clean = backend._clean_tensor(example)
        self.assertGreater((adv - clean).abs().max().item(), 0)
        self.assertLessEqual((adv - clean).abs().max().item(), EPS + 1e-6)


class _StubBackend:
    """Backend for main(): clean pixels for every attack; clip_spectral fails."""

    def __init__(self, config):
        self.model = config["model"]

    def examples(self, config):
        return [{"example_id": "100", "fingerprint": "f", "answers": ["cat"] * 10}]

    def craft(self, example, attack, defense, seed):
        if attack["name"] == "clip_spectral":
            raise RuntimeError("boom")
        return torch.full((1, 3, 4, 4), 0.5)

    def save_png(self, image, path):
        from src.models.preprocess import save_adv_png
        save_adv_png(image, path)

    def validate_png(self, path, example, attack):
        pass

    def load_png(self, path):
        from src.models.preprocess import load_png
        return load_png(path).unsqueeze(0)

    def synchronize(self):
        pass

    def predict(self, image, example, defense, seed):
        return "cat"

    def score(self, prediction, example):
        return 1.0, None


def stub_create(config):
    return _StubBackend(config)


class TransferGridMainTests(unittest.TestCase):
    def _grid(self, tmp: Path, manifest: Path, spectral: bool) -> Path:
        grid = yaml.safe_load((REPO_ROOT / "configs" / "transfer_grid.yaml").read_text())
        grid["backend"] = "tests.test_transfer_grid:stub_create"
        grid["subset"] = str(manifest)
        grid["defenses"] = [{"name": "none", "params": {}}]
        grid["standard_attacks"] = [
            a for a in grid["standard_attacks"] if spectral or a["name"] != "clip_spectral"
        ]
        grid["adaptive_attacks"] = []
        path = tmp / "grid.yaml"
        path.write_text(yaml.safe_dump(grid))
        return path

    def test_main_uses_yaml_backend_and_continues_after_a_failed_run(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            manifest, _ = _subset(tmp)
            out = tmp / "out"
            code = run_transfer_grid.main(
                ["--config", str(self._grid(tmp, manifest, spectral=True)),
                 "--output-dir", str(out), "--warmup", "0"])
            self.assertEqual(code, 1)
            # Both models' clean runs ran although llava's spectral runs failed first.
            for model in ("llava-1.5-7b-4bit", "qwen2.5-vl-3b"):
                self.assertTrue((out / f"{model}__clean" / "results.jsonl").exists())
            self.assertFalse((out / "summary.csv").exists())

    def test_summary_reads_only_this_grids_run_directories(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            manifest, _ = _subset(tmp)
            out = tmp / "out"
            stale = out / "llava-1.5-7b-4bit__old_run_eps8_std"
            stale.mkdir(parents=True)
            row = {"example_id": "100", "model": "llava-1.5-7b-4bit", "vision_encoder": "x",
                   "attack": "old", "eps": EPS, "steps": 1, "defense": "none",
                   "defense_params": {}, "adaptive": False, "prediction": "cat",
                   "vqa_acc": 1.0, "target_hit": None, "latency_ms": 1.0, "seed": 42}
            (stale / "results.jsonl").write_text(json.dumps(row) + "\n")
            code = run_transfer_grid.main(
                ["--config", str(self._grid(tmp, manifest, spectral=False)),
                 "--output-dir", str(out), "--warmup", "0"])
            self.assertEqual(code, 0)
            summary = (out / "summary.csv").read_text()
            self.assertNotIn("old", summary)
            self.assertIn("targeted_ensemble", summary)


if __name__ == "__main__":
    unittest.main()
