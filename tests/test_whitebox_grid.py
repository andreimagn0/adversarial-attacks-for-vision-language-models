"""Tests for configs/whitebox_grid.yaml, WhiteboxBackend, and scripts/run_whitebox_grid.py (#29)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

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
        for name in adaptive:
            attack = by_name[name]["attack"]
            self.assertEqual((attack["name"], attack["eps"]), ("pgd", 8 / 255))
        self.assertEqual(
            [by_name[f"{a}_eps{e}_std"]["attack"]["eps"] for a in ("fgsm", "bim", "pgd")
             for e in (2, 4, 8)],
            [e / 255 for _ in range(3) for e in (2, 4, 8)],
        )
        from scripts.run_whitebox_grid import expected_rows
        # 10 standard configs x 11 defenses + adaptive 6 + 3 + 1.
        self.assertEqual(expected_rows(configs, 1), 120)
        self.assertEqual(expected_rows(configs, 200), 24000)
        # BIM follows the #16 Kurakin schedule; PGD is PGD-10.
        self.assertEqual(
            [by_name[f"bim_eps{e}_std"]["attack"]["steps"] for e in (2, 4, 8)], [2, 5, 10]
        )
        self.assertEqual(
            [by_name[f"pgd_eps{e}_std"]["attack"]["steps"] for e in (2, 4, 8)], [10, 10, 10]
        )

    def test_duplicate_run_names_are_refused(self):
        repo_root = Path(__file__).resolve().parent.parent
        grid = yaml.safe_load((repo_root / "configs" / "whitebox_grid.yaml").read_text())
        grid["standard_attacks"].append(
            {"name": "pgd", "steps": 20, "eps_list": [8 / 255], "params": {"target": None}}
        )
        with self.assertRaisesRegex(ValueError, "pgd_eps8_std"):
            expand_grid_configs(grid)

    def test_eot_samples_go_to_the_eot_family_only(self):
        repo_root = Path(__file__).resolve().parent.parent
        grid = yaml.safe_load((repo_root / "configs" / "whitebox_grid.yaml").read_text())
        grid["adaptive_attack"]["params"]["eot_samples"] = 3
        by_name = dict(expand_grid_configs(grid))
        self.assertEqual(by_name["pgd_eps8_adaptive_eot"]["attack"]["params"]["eot_samples"], 3)
        self.assertNotIn("eot_samples", by_name["pgd_eps8_adaptive_bpda"]["attack"]["params"])
        grid["adaptive_attack"]["params"]["restarts"] = 2
        with self.assertRaisesRegex(ValueError, "restarts"):
            expand_grid_configs(grid)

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

            # The fingerprint changes with the image pixels and with the answers,
            # so a changed subset cannot resume an old run.
            base_fp = backend.examples(cfg)[0]["fingerprint"]
            Image.new("RGB", (336, 336), color=(120, 20, 20)).save(
                img_dir / examples[0].image_filename
            )
            self.assertNotEqual(backend.examples(cfg)[0]["fingerprint"], base_fp)
            Image.new("RGB", (336, 336), color=(20, 20, 20)).save(
                img_dir / examples[0].image_filename
            )
            self.assertEqual(backend.examples(cfg)[0]["fingerprint"], base_fp)
            with mock.patch("src.eval.whitebox_backend.load_subset_manifest",
                            return_value=[examples[0].__class__(**{
                                **examples[0].__dict__, "answers": ["dog"] * 10})]):
                self.assertNotEqual(backend.examples(cfg)[0]["fingerprint"], base_fp)

            # The clean run's "image" must be the clean image itself (eps = 0).
            clean_attack = {"name": "none", "eps": 0.0, "steps": 0, "params": {}}
            ex = backend.examples(cfg)[0]
            same, changed = tmp / "same.png", tmp / "changed.png"
            x_clean = backend._clean_tensor(ex)
            backend.save_png(x_clean, same)
            backend.validate_png(same, ex, clean_attack)
            x_changed = x_clean.clone()
            x_changed[..., 0, 0] += 1 / 255
            backend.save_png(x_changed, changed)
            with self.assertRaises(ValueError):
                backend.validate_png(changed, ex, clean_attack)

            # A targeted config carries its target to every example, and scoring
            # reports whether the prediction hit it.
            targeted = {**cfg, "attack": {"name": "pgd", "eps": 8 / 255, "steps": 10,
                                          "params": {"target": "banana"}}}
            records = backend.examples(targeted)
            self.assertEqual({r["target"] for r in records}, {"banana"})
            self.assertEqual(backend.score("Banana.", records[0])[1], True)
            self.assertIsNone(backend.score("banana", backend.examples(cfg)[0])[1])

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

    def craft_with(self, defense_cfg, seed=7, attack="pgd", eps=8 / 255, steps=2, params=None):
        """Craft with the backend; return the attack it built (checked for eps/steps)."""
        from unittest import mock

        from src.attacks.attack import Attack

        built = []
        original_run = Attack.label

        def spy_label(atk, *args, **kwargs):
            built.append(atk)
            return original_run(atk, *args, **kwargs)

        cfg = {"name": attack, "eps": eps, "steps": steps,
               "params": {"target": None} if params is None else params}
        backend = _bare_backend(torch.full((1, 3, 336, 336), 0.5))
        with mock.patch.object(Attack, "label", spy_label), \
                mock.patch("src.attacks.attack.untargeted_label", return_value="cat"), \
                mock.patch("src.attacks.attack.loss_fn", side_effect=_fake_loss):
            backend.craft(self.EXAMPLE, cfg, defense_cfg, seed)
        atk = built[0]
        self.assertEqual((atk.eps, atk.steps), (eps, steps))
        return atk

    def test_eps_and_steps_reach_every_attack(self):
        self.craft_with(None, attack="fgsm", eps=2 / 255, steps=1)
        self.craft_with(None, attack="bim", eps=4 / 255, steps=3)  # not the Kurakin 5
        self.craft_with(None, attack="pgd", eps=4 / 255, steps=3)
        self.craft_with({"name": "jpeg", "params": {"quality": 75}}, eps=8 / 255, steps=3)
        self.craft_with({"name": "gaussian_blur", "params": {"sigma": 1.0}}, steps=4)

    def test_targeted_config_attacks_toward_the_target(self):
        from unittest import mock

        from src.attacks import PGD

        backend = _bare_backend(torch.full((1, 3, 336, 336), 0.5))
        cfg = {"name": "pgd", "eps": 8 / 255, "steps": 2, "params": {"target": "banana"}}
        with mock.patch.object(PGD, "run", autospec=True, return_value="adv") as run:
            self.assertEqual(backend.craft(self.EXAMPLE, cfg, None, 7), "adv")
        atk, _x, _question, label = run.call_args.args
        self.assertEqual((atk.mode, label), ("targeted", "banana"))

    def test_only_pgd_has_adaptive_variants(self):
        for attack, steps in (("fgsm", 1), ("bim", 5)):
            with self.subTest(attack=attack), self.assertRaises(NotImplementedError):
                self.craft_with({"name": "jpeg", "params": {"quality": 75}},
                                attack=attack, steps=steps)

    def test_config_that_would_be_logged_but_ignored_is_refused(self):
        with self.assertRaisesRegex(ValueError, "one step"):
            self.craft_with(None, attack="fgsm", steps=3)
        with self.assertRaisesRegex(ValueError, "eot_samples"):
            self.craft_with({"name": "jpeg", "params": {"quality": 75}},
                            params={"target": None, "eot_samples": 3})
        atk = self.craft_with(
            {"name": "random_resize_pad",
             "params": {"scale_min": 0.9, "scale_max": 1.1, "target_size": 336}},
            params={"target": None, "eot_samples": 3},
        )
        self.assertEqual(atk.config()["params"]["eot_samples"], 3)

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
            # Exactly at the budget passes; one 8-bit level over fails.
            for levels, ok in ((8, True), (9, False)):
                path = tmp / f"edge{levels}.png"
                x = torch.full((1, 3, 336, 336), gray)
                x[..., 0, 0] = gray + levels / 255
                backend.save_png(x, path)
                with self.subTest(levels=levels):
                    if ok:
                        backend.validate_png(path, self.EXAMPLE, cfg["attack"])
                    else:
                        with self.assertRaises(ValueError):
                            backend.validate_png(path, self.EXAMPLE, cfg["attack"])


class _RecordingVLM(_FakeVLM):
    def __init__(self):
        self.seen = []

    def answer(self, image, question):
        self.seen.append(image)
        return "cat"


class WhiteboxPredictTests(unittest.TestCase):
    EXAMPLE = {"example_id": "100", "question": "What animal?", "answers": ["cat"] * 10}

    def test_predict_scores_the_given_image_under_the_seeded_defense(self):
        from src.defenses import JPEGDefense, RandomResizePadDefense

        clean = torch.full((1, 3, 336, 336), 128 / 255)
        g = torch.Generator().manual_seed(0)
        adv = (torch.randint(0, 256, (1, 3, 336, 336), generator=g) / 255).float()
        backend = _bare_backend(clean)
        backend._vlm = vlm = _RecordingVLM()
        rrp = {"name": "random_resize_pad",
               "params": {"scale_min": 0.9, "scale_max": 1.1, "target_size": 336}}

        backend.predict(adv, self.EXAMPLE, {"name": "none", "params": {}}, 5)
        backend.predict(None, self.EXAMPLE, {"name": "none", "params": {}}, 5)
        backend.predict(adv, self.EXAMPLE, {"name": "jpeg", "params": {"quality": 50}}, 5)
        backend.predict(adv, self.EXAMPLE, rrp, 123)

        torch.testing.assert_close(vlm.seen[0], adv, rtol=0, atol=0)
        torch.testing.assert_close(vlm.seen[1], clean, rtol=0, atol=0)  # clean run
        torch.testing.assert_close(vlm.seen[2], JPEGDefense(50).defend(adv), rtol=0, atol=0)
        expected = RandomResizePadDefense((0.9, 1.1), target_size=336, seed=123).defend(adv)
        torch.testing.assert_close(vlm.seen[3], expected, rtol=0, atol=0)
        other_seed = RandomResizePadDefense((0.9, 1.1), target_size=336, seed=0).defend(adv)
        self.assertFalse(torch.equal(vlm.seen[3], other_seed))  # the seed matters


class RunGridMainTests(unittest.TestCase):
    IDS = ("100", "101")

    def write_rows(self, run_dir, cfg, ids=IDS):
        from src.eval import ResultRow, append_result

        for eid in ids:
            for defense in cfg["defenses"]:
                append_result(Path(run_dir) / "results.jsonl", ResultRow(
                    example_id=eid, model=cfg["model"], vision_encoder=cfg["vision_encoder"],
                    attack=cfg["attack"]["name"], eps=cfg["attack"]["eps"],
                    steps=cfg["attack"]["steps"], defense=defense["name"],
                    defense_params=defense["params"], adaptive=cfg["adaptive"],
                    prediction="cat", vqa_acc=1.0, target_hit=None, latency_ms=1.0,
                    seed=cfg["seed"],
                ))

    def run_main(self, tmpdir, fake_run):
        from unittest import mock

        import scripts.run_whitebox_grid as script

        backend = mock.Mock()
        backend.examples.return_value = [{"example_id": i} for i in self.IDS]
        with mock.patch.object(script, "pinned_provenance", return_value="pinned"), \
                mock.patch.object(script, "create_backend", return_value=backend), \
                mock.patch.object(script, "run", side_effect=fake_run), \
                mock.patch("sys.stdout"):
            return script.main(["--output-dir", tmpdir])

    def test_main_aggregates_only_complete_expanded_configs(self):
        import csv

        seen = []

        def fake_run(cfg, backend, run_dir, warmup):
            seen.append((Path(run_dir).name, cfg["provenance"]))
            Path(run_dir).mkdir(parents=True, exist_ok=True)
            self.write_rows(run_dir, cfg)
            return 0

        with tempfile.TemporaryDirectory() as tmpdir:
            # A stale run directory from another grid must not be aggregated.
            stale = {"model": "qwen2.5-vl-3b", "vision_encoder": "qwen2.5-vl", "seed": 42,
                     "adaptive": False,
                     "attack": {"name": "pgd", "eps": 16 / 255, "steps": 50, "params": {}},
                     "defenses": [{"name": "none", "params": {}}]}
            (Path(tmpdir) / "old_pgd_eps16").mkdir()
            self.write_rows(Path(tmpdir) / "old_pgd_eps16", stale)

            self.assertEqual(self.run_main(tmpdir, fake_run), 0)
            with (Path(tmpdir) / "summary.csv").open() as handle:
                summary = list(csv.DictReader(handle))
        self.assertEqual(len(seen), 13)
        self.assertEqual({provenance for _, provenance in seen}, {"pinned"})
        self.assertEqual(len(summary), 120)  # one per (config, defense)
        self.assertNotIn("50", {row["steps"] for row in summary})
        self.assertEqual({row["n_examples"] for row in summary}, {"2"})

    def test_collect_rows_refuses_duplicates_strays_and_extra_defenses(self):
        import scripts.run_whitebox_grid as script

        cfg = {"model": "qwen2.5-vl-3b", "vision_encoder": "qwen2.5-vl", "seed": 42,
               "adaptive": False,
               "attack": {"name": "fgsm", "eps": 8 / 255, "steps": 1, "params": {}},
               "defenses": [{"name": "none", "params": {}},
                            {"name": "jpeg", "params": {"quality": 75}}]}
        stray_defense = {**cfg, "defenses": [{"name": "jpeg", "params": {"quality": 90}}]}
        cases = {
            "duplicate": lambda d: self.write_rows(d, cfg, ("100", "101", "100")),
            "example outside the split": lambda d: self.write_rows(d, cfg, ("100", "101", "999")),
            "unexpected defense": lambda d: (self.write_rows(d, cfg),
                                             self.write_rows(d, stray_defense)),
        }
        for label, write in cases.items():
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmpdir:
                run_dir = Path(tmpdir) / "fgsm_eps8_std"
                run_dir.mkdir()
                write(run_dir)
                with self.assertRaises(ValueError):
                    script.collect_rows([("fgsm_eps8_std", cfg)], Path(tmpdir), set(self.IDS))
        with tempfile.TemporaryDirectory() as tmpdir:  # the complete case passes
            (Path(tmpdir) / "fgsm_eps8_std").mkdir()
            self.write_rows(Path(tmpdir) / "fgsm_eps8_std", cfg)
            rows = script.collect_rows([("fgsm_eps8_std", cfg)], Path(tmpdir), set(self.IDS))
            self.assertEqual(len(rows), 4)

    def test_a_failing_config_does_not_stop_the_others(self):
        ran = []

        def fake_run(cfg, backend, run_dir, warmup):
            ran.append(Path(run_dir).name)
            if Path(run_dir).name == "pgd_eps8_adaptive_bpda":
                raise RuntimeError("CUDA out of memory")
            Path(run_dir).mkdir(parents=True, exist_ok=True)
            self.write_rows(run_dir, cfg)
            return 0

        with tempfile.TemporaryDirectory() as tmpdir, mock.patch("sys.stderr"):
            self.assertEqual(self.run_main(tmpdir, fake_run), 1)
            self.assertFalse((Path(tmpdir) / "summary.csv").exists())
        self.assertEqual(len(ran), 13)
        self.assertIn("pgd_eps8_adaptive_eot", ran)

    def test_main_refuses_to_aggregate_a_grid_with_missing_rows(self):
        def fake_run(cfg, backend, run_dir, warmup):
            Path(run_dir).mkdir(parents=True, exist_ok=True)
            # One config is missing example 101.
            ids = ("100",) if Path(run_dir).name == "bim_eps4_std" else self.IDS
            self.write_rows(run_dir, cfg, ids)
            return 0

        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaisesRegex(ValueError, "bim_eps4_std.*1 missing"):
                self.run_main(tmpdir, fake_run)
            self.assertFalse((Path(tmpdir) / "summary.csv").exists())

    def test_provenance_pins_commits_and_source_hashes(self):
        import importlib.util
        from unittest import mock

        import scripts.run_whitebox_grid as script
        from src.eval.whitebox_backend import pinned_checkpoint

        commit = "a" * 40
        grid = {"model": "qwen2.5-vl-3b", "provenance": "label-v1"}
        patches = [
            mock.patch("src.models.resolve_model_revisions", return_value={
                "model_id": "Qwen/Qwen2.5-VL-3B-Instruct", "revision": commit,
                "processor_revision": commit,
            }),
        ]
        if importlib.util.find_spec("transformers") is None:
            patches.append(mock.patch("importlib.metadata.version", return_value="0.0.0-test"))
        with patches[0]:
            if len(patches) > 1:
                with patches[1]:
                    provenance = script.pinned_provenance(grid)
            else:
                provenance = script.pinned_provenance(grid)
        record = json.loads(provenance)
        self.assertEqual(record["label"], "label-v1")
        hashed = set(record["source_sha256"])
        # Every module that crafts, predicts or scores is hashed.
        expected = {
            "uv.lock",
            "src/eval/whitebox_backend.py",
            "src/eval/vqa_metric.py",
            "src/eval/runner.py",
            "src/models/__init__.py",
            "src/models/base.py",
            "src/models/preprocess.py",
            "src/models/qwen.py",
        } | {f"src/attacks/{m}.py" for m in (
            "__init__", "attack", "losses", "fgsm", "bim", "pgd", "bpda", "eot")
        } | {str(p.relative_to(Path(__file__).resolve().parent.parent))
             for p in (Path(__file__).resolve().parent.parent / "src" / "defenses").glob("*.py")}
        self.assertLessEqual(expected, hashed, f"not hashed: {sorted(expected - hashed)}")
        # Transfer-attack modules the grid never imports do not pin the run.
        self.assertNotIn("src/attacks/surrogates.py", record["source_sha256"])
        self.assertEqual(set(record["packages"]), {"torch", "transformers", "pillow"})
        self.assertEqual(pinned_checkpoint({"provenance": provenance})["revision"], commit)
        # The backend refuses to load a model from an unpinned provenance.
        with self.assertRaisesRegex(ValueError, "40-hex"):
            WhiteboxBackend({"provenance": "label-v1", "model": "qwen2.5-vl-3b", "seed": 0})

    def test_split_and_only_filter(self):
        from unittest import mock

        import scripts.run_whitebox_grid as script

        repo_root = Path(__file__).resolve().parent.parent
        grid = yaml.safe_load((repo_root / "configs" / "whitebox_grid.yaml").read_text())
        all_configs = script.expand_grid_configs(grid)
        subset = script._filter_configs(all_configs, ["clean", "pgd_eps8_adaptive_bpda"])
        self.assertEqual([n for n, _ in subset], ["clean", "pgd_eps8_adaptive_bpda"])
        with self.assertRaises(ValueError):
            script._filter_configs(all_configs, ["nonexistent_run"])

        with tempfile.TemporaryDirectory() as tmpdir:
            ran = []
            backend = mock.MagicMock()
            backend.examples.return_value = [{"example_id": "1"}]

            def fake_run(cfg, _backend, run_dir, warmup=1):
                ran.append(Path(run_dir).name)
                return 0

            with mock.patch.object(script, "pinned_provenance", return_value="{}"), \
                 mock.patch.object(script, "create_backend", return_value=backend) as create_mock, \
                 mock.patch.object(script, "run", side_effect=fake_run):
                rc = script.main([
                    "--config", str(repo_root / "configs" / "whitebox_grid.yaml"),
                    "--output-dir", tmpdir,
                    "--split", "dev",
                    "--only", "clean",
                ])
            self.assertEqual(rc, 0)
            self.assertEqual(ran, ["clean"])
            create_mock.assert_called_once()
            self.assertEqual(create_mock.call_args.kwargs["split"], "dev")
            self.assertFalse((Path(tmpdir) / "summary.csv").exists())

    def test_source_hash_refuses_an_entry_that_matches_no_file(self):
        from src.eval import whitebox_backend

        with mock.patch.object(whitebox_backend, "SOURCE_GLOBS",
                               whitebox_backend.SOURCE_GLOBS + ("src/attacks/renamed.py",)):
            with self.assertRaisesRegex(FileNotFoundError, "renamed"):
                whitebox_backend.source_sha256()

    def test_grid_yaml_pins_the_model_commit(self):
        repo_root = Path(__file__).resolve().parent.parent
        grid = yaml.safe_load((repo_root / "configs" / "whitebox_grid.yaml").read_text())
        self.assertRegex(grid["model_revision"], r"^[0-9a-f]{40}$")

    def test_backend_loads_exactly_the_pinned_commits(self):
        from unittest import mock

        model_commit, processor_commit = "a" * 40, "b" * 40
        provenance = json.dumps({"label": "x", "checkpoint": {
            "model_id": "Qwen/Qwen2.5-VL-3B-Instruct", "revision": model_commit,
            "processor_revision": processor_commit}})
        with mock.patch("src.eval.whitebox_backend.load_model") as load:
            WhiteboxBackend({"provenance": provenance, "model": "qwen2.5-vl-3b", "seed": 3})
        load.assert_called_once_with(
            "qwen2.5-vl-3b", seed=3, revision=model_commit, processor_revision=processor_commit
        )

    def test_unknown_grid_keys_are_refused(self):
        repo_root = Path(__file__).resolve().parent.parent
        grid = yaml.safe_load((repo_root / "configs" / "whitebox_grid.yaml").read_text())
        grid["model_revison"] = "a" * 40
        with self.assertRaisesRegex(ValueError, "model_revison"):
            expand_grid_configs(grid)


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
