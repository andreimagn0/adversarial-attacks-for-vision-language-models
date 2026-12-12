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
    Crafter,
    TransferBackend,
    _DefendedSurrogate,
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
    """Eval example 100 (gray ramp, "cat") and dev target 200 (red image, "dog")."""
    examples = [
        VQAExample(10, 100, "What animal?", ["cat"] * 10, "eval", "img10.png"),
        VQAExample(20, 200, "What animal is it?", ["dog"] * 10, "dev", "img20.jpg"),
    ]
    manifest = save_subset_manifest(examples, tmp / "subset.json", seed=42)
    img_dir = tmp / "images"
    img_dir.mkdir()
    Image.new("RGB", (336, 336), color=(200, 20, 20)).save(img_dir / "img20.jpg")
    # A gray ramp, not a flat image, so different crops/pads of it differ.
    ramp = Image.linear_gradient("L").resize((336, 336)).point(lambda v: 40 + v * 100 // 255)
    Image.merge("RGB", (ramp, ramp, ramp)).save(img_dir / "img10.png")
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


def _crafter(tmp: Path, img_dir: Path, surrogates=None) -> Crafter:
    return Crafter(tmp / "crafted", surrogates=surrogates or _surrogates(),
                   images_dir=img_dir, device="cpu")


def _backend(tmp: Path, img_dir: Path, cfg) -> TransferBackend:
    return TransferBackend(cfg, store_dir=tmp / "crafted", vlm=_FakeVLM(), images_dir=img_dir)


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

    def test_pinned_provenance_binds_commits_and_sources_per_model(self):
        grid = yaml.safe_load((REPO_ROOT / "configs" / "transfer_grid.yaml").read_text())
        configs = expand_transfer_configs(
            grid, provenance=lambda m: run_transfer_grid.pinned_provenance(grid, m, {"w": "1"}))
        by_model = {cfg["model"]: json.loads(cfg["provenance"]) for _, cfg in configs}
        for model, provenance in by_model.items():
            self.assertEqual(provenance["checkpoint"]["revision"], grid["model_revisions"][model])
            self.assertIn("src/attacks/embedding_attack.py", provenance["source_sha256"])
            self.assertEqual(provenance["surrogate_weights_sha256"], {"w": "1"})
        self.assertEqual(run_transfer_grid.grid_surrogates(grid),
                         {"clip-vit-large-patch14-336", *ENSEMBLE, "clip-vit-base-patch16"})
        with self.assertRaisesRegex(ValueError, "unknown grid keys"):
            expand_transfer_configs({**grid, "model_revision": "x"})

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


class CrafterTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.manifest, self.img_dir = _subset(self.tmp)

    def tearDown(self):
        self._tmp.cleanup()

    def test_targeted_ensemble_moves_toward_the_target_image(self):
        cfg = _config(self.manifest, "targeted_ensemble")
        surrogates = _surrogates()
        crafter = _crafter(self.tmp, self.img_dir, surrogates)
        (example,) = crafter.examples(cfg)
        clean = crafter._clean_tensor(example)
        adv = crafter.craft(example, cfg, None, seed=1)
        delta = (adv - clean).mean(dim=(0, 2, 3))
        # Target is red, clean is gray: red goes up, green and blue go down.
        self.assertGreater(delta[0].item(), 0)
        self.assertLess(delta[1].item(), 0)
        self.assertLessEqual((adv - clean).abs().max().item(), EPS + 1e-6)
        # Only the #22 ensemble is used; the gray-box CLIP-L/336 is not.
        self.assertEqual(surrogates["clip-vit-large-patch14-336"].calls, 0)
        for name in ENSEMBLE:
            self.assertGreater(surrogates[name].calls, 0)

    def test_target_must_be_an_annotated_dev_example(self):
        crafter = _crafter(self.tmp, self.img_dir)
        cfg = _config(self.manifest, "targeted_ensemble")
        cfg["attack"]["params"]["target"] = "banana"
        with self.assertRaisesRegex(ValueError, "not an annotated answer"):
            crafter.examples(cfg)
        cfg = _config(self.manifest, "targeted_ensemble")
        cfg["attack"]["params"]["target_question_id"] = 100  # the eval example
        with self.assertRaisesRegex(ValueError, "use a dev example"):
            crafter.examples(cfg)

    def test_craft_uses_the_configs_vision_encoder(self):
        surrogates = _surrogates()
        crafter = _crafter(self.tmp, self.img_dir, surrogates)
        for encoder, name in (("openai/clip-vit-large-patch14-336", "clip-vit-large-patch14-336"),
                              ("openai/clip-vit-base-patch16", "clip-vit-base-patch16")):
            cfg = _config(self.manifest, "clip_spectral", vision_encoder=encoder)
            (example,) = crafter.examples(cfg)
            before = {n: s.calls for n, s in surrogates.items()}
            crafter.craft(example, cfg, None, seed=1)
            used = {n for n, s in surrogates.items() if s.calls != before[n]}
            self.assertEqual(used, {name})

    def test_precraft_frees_surrogates_the_config_does_not_use(self):
        loaded = []

        def fake_load(name, device="cpu"):
            loaded.append(name)
            surrogate = _FakeSurrogate(name)
            surrogate.model = torch.nn.Linear(1, 1)
            return surrogate

        with mock.patch("src.eval.transfer_backend.load_surrogate", fake_load):
            crafter = Crafter(self.tmp / "crafted", images_dir=self.img_dir, device="cpu")
            crafter.precraft(_config(self.manifest, "targeted_ensemble"))
            self.assertEqual(set(crafter._surrogates), set(ENSEMBLE))
            crafter.precraft(_config(self.manifest, "clip_spectral",
                                     vision_encoder="openai/clip-vit-large-patch14-336"))
            self.assertEqual(set(crafter._surrogates), {"clip-vit-large-patch14-336"})
            self.assertEqual(crafter._target_features, {})
            # A loaded surrogate whose weights differ from the provenance is refused.
            other = Crafter(self.tmp / "other", images_dir=self.img_dir, device="cpu",
                            expected_weights={"clip-vit-base-patch16": "0" * 64})
            with self.assertRaisesRegex(ValueError, "weights changed"):
                other.precraft(_config(self.manifest, "clip_spectral"))

    def test_precraft_refuses_a_store_another_writer_holds(self):
        from src.eval.runner import _single_writer

        store = self.tmp / "crafted"
        store.mkdir()
        with _single_writer(store), self.assertRaisesRegex(RuntimeError, "another writer"):
            _crafter(self.tmp, self.img_dir).precraft(_config(self.manifest, "targeted_ensemble"))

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
        crafter = _crafter(self.tmp, self.img_dir, surrogates)
        (example,) = crafter.examples(cfg)
        crafter.craft(example, cfg, None, seed=1)  # caches the target features
        before = {n: surrogates[n].calls for n in ENSEMBLE}
        seen = {n: [] for n in ENSEMBLE}
        for name in ENSEMBLE:
            embed = surrogates[name].embed
            surrogates[name].embed = (
                lambda x, embed=embed, name=name: (seen[name].append(x.detach().clone()), embed(x))[1])
        crafter.craft(example, cfg, RRP, seed=1)
        steps = cfg["attack"]["steps"]
        for name in ENSEMBLE:
            self.assertEqual(surrogates[name].calls - before[name], steps * 4)
            # The 4 draws of one step are different transforms of the same image.
            first_step = seen[name][:4]
            self.assertEqual(len(first_step), 4)
            for i in range(4):
                for j in range(i + 1, 4):
                    self.assertFalse(torch.equal(first_step[i], first_step[j]))
        with mock.patch("src.eval.transfer_backend.BPDADefense", wraps=BPDADefense) as bpda:
            adv = crafter.craft(example, cfg, JPEG, seed=1)
        bpda.assert_called_once()
        self.assertGreater((adv - crafter._clean_tensor(example)).abs().max().item(), 0)

    def test_adaptive_clip_spectral_attacks_through_bpda_jpeg(self):
        cfg = _config(self.manifest, "clip_spectral", adaptive=True, defenses=[JPEG])
        crafter = _crafter(self.tmp, self.img_dir)
        (example,) = crafter.examples(cfg)
        with mock.patch("src.eval.transfer_backend.disrupt",
                        side_effect=lambda s, x, *a, **k: x.clone()) as disrupt:
            crafter.craft(example, cfg, JPEG, seed=1)
        surrogate = disrupt.call_args.args[0]
        self.assertIsInstance(surrogate, _DefendedSurrogate)
        self.assertIsInstance(surrogate.defense, BPDADefense)
        self.assertEqual(type(surrogate.defense.defense).__name__, "JPEGDefense")
        # The pixels get a nonzero gradient through the real JPEG forward pass.
        x = crafter._clean_tensor(example).clone().requires_grad_(True)
        target = torch.tensor([[1.0, 0.0, 0.0]])
        with mock.patch.object(surrogate.defense.defense, "defend",
                               wraps=surrogate.defense.defense.defend) as jpeg:
            score = F.cosine_similarity(surrogate.embed(x), target).sum()
        jpeg.assert_called_once()
        (grad,) = torch.autograd.grad(score, x)
        self.assertGreater(grad.abs().sum().item(), 0)
        # And the real attack runs end to end within budget.
        adv = crafter.craft(example, cfg, JPEG, seed=1)
        self.assertLessEqual((adv - crafter._clean_tensor(example)).abs().max().item(), EPS + 1e-6)


class TransferBackendTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.manifest, self.img_dir = _subset(self.tmp)

    def tearDown(self):
        self._tmp.cleanup()

    def test_crafted_images_run_through_runner_for_both_models(self):
        cfg = _config(self.manifest, "targeted_ensemble")
        crafter = _crafter(self.tmp, self.img_dir)
        self.assertEqual(crafter.precraft(cfg), 1)
        qwen = {**cfg, "model": "qwen2.5-vl-3b"}
        self.assertEqual(crafter.precraft(qwen), 0)  # shared across target models
        for model_cfg in (cfg, qwen):
            out = self.tmp / model_cfg["model"]
            written = run(model_cfg, _backend(self.tmp, self.img_dir, model_cfg), out, warmup=0)
            self.assertEqual(written, 2)
            rows = [json.loads(l) for l in (out / "results.jsonl").read_text().splitlines()]
            self.assertEqual({r["target"] for r in rows}, {"dog"})
        stored = sorted((self.tmp / "crafted").glob("*.png"))
        self.assertEqual(len(stored), 1)
        cached = next((self.tmp / "llava-1.5-7b-4bit" / "images").glob("*.png"))
        self.assertEqual(cached.read_bytes(), stored[0].read_bytes())

    def test_adaptive_images_are_crafted_per_defense(self):
        cfg = _config(self.manifest, "targeted_ensemble", adaptive=True, defenses=[RRP, JPEG])
        self.assertEqual(_crafter(self.tmp, self.img_dir).precraft(cfg), 2)
        self.assertEqual(run(cfg, _backend(self.tmp, self.img_dir, cfg), self.tmp / "out", warmup=0), 2)

    def test_uncrafted_or_changed_images_are_refused(self):
        cfg = _config(self.manifest, "targeted_ensemble")
        with self.assertRaisesRegex(FileNotFoundError, "craft phase"):
            run(cfg, _backend(self.tmp, self.img_dir, cfg), self.tmp / "out", warmup=0)
        _crafter(self.tmp, self.img_dir).precraft(cfg)
        (png,) = (self.tmp / "crafted").glob("*.png")
        png.write_bytes(png.read_bytes() + b"x")
        with self.assertRaisesRegex(ValueError, "checksum"):
            run(cfg, _backend(self.tmp, self.img_dir, cfg), self.tmp / "out2", warmup=0)

    def test_craft_refuses_an_attack_examples_was_not_called_for(self):
        cfg = _config(self.manifest, "clip_spectral")
        backend = _backend(self.tmp, self.img_dir, cfg)
        (example,) = backend.examples(_config(self.manifest, "none"))
        with self.assertRaises(RuntimeError):
            backend.craft(example, cfg["attack"], None, seed=1)

    def test_validate_png_checks_shape(self):
        cfg = _config(self.manifest, "clip_spectral")
        backend = _backend(self.tmp, self.img_dir, cfg)
        (example,) = backend.examples(cfg)
        small = self.tmp / "small.png"
        Image.new("RGB", (1, 1), color=(90, 90, 90)).save(small)
        with self.assertRaisesRegex(ValueError, "shape"):
            backend.validate_png(small, example, cfg["attack"])


class _StubCrafter:
    """Crafter for main(): crafts nothing; clip_spectral fails."""

    def __init__(self, store_dir, expected_weights=None):
        pass

    def precraft(self, config):
        if config["attack"]["name"] == "clip_spectral":
            raise RuntimeError("boom")
        return 0


class _StubBackend:
    """Backend for main(): clean pixels for every attack."""

    def __init__(self, config):
        self.model = config["model"]

    def examples(self, config):
        return [{"example_id": "100", "fingerprint": "f", "answers": ["cat"] * 10}]

    def craft(self, example, attack, defense, seed):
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


def stub_create(config, *, store_dir):
    return _StubBackend(config)


@mock.patch("scripts.run_transfer_grid.surrogate_weights_sha256", lambda names: {})
@mock.patch("scripts.run_transfer_grid.pinned_provenance", lambda grid, model, weights: "test-provenance")
@mock.patch("scripts.run_transfer_grid.Crafter", _StubCrafter)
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
            # Both models' clean runs ran although the spectral crafts failed first.
            for model in ("llava-1.5-7b-4bit", "qwen2.5-vl-3b"):
                self.assertTrue((out / f"{model}__clean" / "results.jsonl").exists())
                self.assertFalse((out / f"{model}__clip_spectral_1_eps8_std").exists())
            self.assertFalse((out / "summary.csv").exists())

    def test_changed_runs_are_refused_before_crafting(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            manifest, _ = _subset(tmp)
            out = tmp / "out"
            grid = self._grid(tmp, manifest, spectral=False)
            argv = ["--config", str(grid), "--output-dir", str(out), "--warmup", "0"]
            self.assertEqual(run_transfer_grid.main(argv), 0)
            with mock.patch("scripts.run_transfer_grid.pinned_provenance",
                            lambda grid, model, weights: "changed"), \
                    mock.patch.object(_StubCrafter, "precraft") as precraft:
                self.assertEqual(run_transfer_grid.main(argv), 1)
            precraft.assert_not_called()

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
