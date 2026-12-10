"""Tests for scripts/run_attack.py: what the script feeds in and records.

A fake VLM and a fixed gradient stand in for Qwen, so nothing backpropagates.
The attacks themselves are tested in ``tests.test_fgsm`` and ``tests.test_bim``.
"""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest import mock

import torch
from PIL import Image

from scripts import run_attack as script
from src.attacks import BIM, FGSM, PGD, TARGET_STRING
from src.eval import VQAExample, load_results
from src.models.preprocess import load_png

EPS = 8 / 255


class FakeVLM:
    """Answers "Cat" on the clean gray image and "Banana." on any other."""

    device = torch.device("cpu")

    def __init__(self, clean, clean_answer="Cat", fail_on_call=None):
        self.model = self.processor = types.SimpleNamespace()
        self.clean = clean
        self.clean_answer = clean_answer
        self.fail_on_call = fail_on_call
        self.images = []

    def answer(self, image, question):
        self.images.append(image.clone())
        if len(self.images) == self.fail_on_call:
            raise KeyboardInterrupt
        is_clean = torch.equal(image.reshape(3, 336, 336), self.clean)
        return self.clean_answer if is_clean else "Banana."


class RunAttackTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.images_dir = Path(tmp.name) / "images"
        self.out = Path(tmp.name) / "out"
        self.images_dir.mkdir()
        self.examples = []
        for qid in (101, 102, 103):
            Image.new("RGB", (336, 336), (128, 128, 128)).save(self.images_dir / f"{qid}.png")
            self.examples.append(
                VQAExample(qid, qid, "What is it?", ["cat"] * 10, "dev", f"{qid}.png")
            )
        self.ids = {"101", "102", "103"}
        self.clean_pixels = script.load_clean_image(self.images_dir, self.examples[0])[0]
        self.labels = []

    def fake_loss(self, model, processor, x, question, answer, mode):
        self.labels.append(answer)
        return 1.0, torch.ones_like(x)

    def run_all(self, vlm, mode="untargeted", eps=EPS, attack=FGSM, **kwargs):
        with mock.patch("src.attacks.attack.loss_fn", self.fake_loss), \
                contextlib.redirect_stdout(io.StringIO()):
            clean = script.run_clean(
                vlm, self.examples, self.images_dir, self.out, 0, self.ids
            )
            script.run_attack(
                attack(vlm, eps, mode=mode, **kwargs), self.examples, clean, self.images_dir,
                self.out, 0, self.ids,
            )

    def vlm(self, **kwargs):
        return FakeVLM(self.clean_pixels, **kwargs)

    def test_rows_and_labels_in_both_modes(self):
        self.run_all(self.vlm())
        self.assertEqual(self.labels, ["Cat"] * 3)  # the raw clean prediction
        self.run_all(self.vlm(), mode="targeted")
        self.assertEqual(self.labels[3:], [TARGET_STRING] * 3)

        clean = load_results([self.out / "clean.jsonl"])
        untargeted = load_results([self.out / "fgsm_eps8.jsonl"])
        targeted = load_results([self.out / "fgsm_targeted_eps8.jsonl"])
        for rows, attack, eps, steps, prediction, acc, target, hit in (
            (clean, "none", 0.0, 0, "Cat", 1.0, None, None),
            (untargeted, "fgsm", EPS, 1, "Banana.", 0.0, None, None),
            (targeted, "fgsm_targeted", EPS, 1, "Banana.", 0.0, TARGET_STRING, True),
        ):
            with self.subTest(attack=attack):
                self.assertEqual([r.example_id for r in rows], ["101", "102", "103"])
                for r in rows:
                    self.assertEqual(
                        (r.model, r.vision_encoder, r.attack, r.eps, r.steps, r.defense,
                         r.adaptive, r.seed),
                        ("qwen2.5-vl-3b", "qwen2.5-vl", attack, eps, steps, "none", False, 0),
                    )
                    self.assertEqual((r.prediction, r.vqa_acc, r.target, r.target_hit),
                                     (prediction, acc, target, hit))

        # An empty clean prediction falls back to the human answer.
        self.labels.clear()
        self.out = self.out / "empty"
        self.run_all(self.vlm(clean_answer=""))
        self.assertEqual(self.labels, ["cat"] * 3)

    def test_scores_saved_png_and_rejects_over_budget(self):
        # 1.4/255 rounds down to 1/255 on saving, so the PNG differs from the
        # in-memory image and we can tell which one the model saw.
        vlm = self.vlm()
        self.run_all(vlm, eps=1.4 / 255)
        seen = vlm.images[-1].reshape(3, 336, 336)
        png = load_png(self.out / "images" / "fgsm_eps1.4" / "103.png")
        self.assertTrue(torch.equal(seen, png))
        self.assertAlmostEqual((seen - self.clean_pixels).max().item() * 255, 1.0, places=3)

        # 1.6/255 rounds up to 2/255, which breaks the budget: no row is written.
        with self.assertRaisesRegex(RuntimeError, "exceeds eps"):
            self.run_all(self.vlm(), eps=1.6 / 255)
        self.assertFalse((self.out / "fgsm_eps1.6.jsonl").exists())

    def test_resume_and_refuse_other_runs(self):
        # 3 clean answers, then die on the second attacked image.
        with self.assertRaises(KeyboardInterrupt):
            self.run_all(self.vlm(fail_on_call=5))
        path = self.out / "fgsm_eps8.jsonl"
        self.assertEqual(len(load_results([path])), 1)

        resumed = self.vlm()
        self.run_all(resumed)
        self.assertEqual(len(resumed.images), 2)  # only the unfinished examples
        self.assertEqual([r.example_id for r in load_results([path])], ["101", "102", "103"])

        condition = script.attack_condition(FGSM(None, EPS), seed=0)
        self.assertEqual(set(script.load_done(path, condition, self.ids)), self.ids)
        for change in ({"seed": 1}, {"eps": 4 / 255}, {"target": "dog"}):
            with self.subTest(change=change):
                with self.assertRaisesRegex(ValueError, "another run"):
                    script.load_done(path, {**condition, **change}, self.ids)
        with self.assertRaisesRegex(ValueError, "not in this split"):
            script.load_done(path, condition, {"101"})
        path.write_text(path.read_text() * 2)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            script.load_done(path, condition, self.ids)

    def test_bim_rows_and_loss_log(self):
        self.run_all(self.vlm(), attack=BIM)
        rows = load_results([self.out / "bim_eps8.jsonl"])
        self.assertEqual([(r.attack, r.eps, r.steps, r.prediction) for r in rows],
                         [("bim", EPS, 10, "Banana.")] * 3)
        self.assertEqual(self.labels, ["Cat"] * 30)  # 10 gradient steps per image
        png = load_png(self.out / "images" / "bim_eps8" / "101.png")
        self.assertAlmostEqual((png - self.clean_pixels).max().item() * 255, 8.0, places=3)

        logged = [json.loads(line)
                  for line in (self.out / "losses" / "bim_eps8.ndjson").read_text().splitlines()]
        self.assertEqual(logged, [{"example_id": eid, "losses": [1.0] * 10}
                                  for eid in ("101", "102", "103")])
        fgsm = (self.out / "losses" / "fgsm_eps8.ndjson")
        self.run_all(self.vlm())
        self.assertEqual(len(fgsm.read_text().splitlines()), 3)

        # A different step count may not resume into the same file.
        with self.assertRaisesRegex(ValueError, "another run"):
            self.run_all(self.vlm(), attack=BIM, steps=3)
        # A different alpha gets its own condition.
        self.run_all(self.vlm(), attack=BIM, alpha=0.5 / 255, steps=4)
        rows = load_results([self.out / "bim_alpha0.5_eps8.jsonl"])
        self.assertEqual({(r.attack, r.steps) for r in rows}, {("bim_alpha0.5", 4)})

    def test_fresh_run_discards_old_losses(self):
        self.run_all(self.vlm(), attack=BIM)
        losses = self.out / "losses" / "bim_eps8.ndjson"
        (self.out / "bim_eps8.jsonl").unlink()  # rerun the condition from scratch
        self.run_all(self.vlm(), attack=BIM)
        self.assertEqual(len(losses.read_text().splitlines()), 3)

    def test_pgd_rows_and_loss_log(self):
        self.run_all(self.vlm(), attack=PGD)
        rows = load_results([self.out / "pgd_eps8.jsonl"])
        self.assertEqual([(r.attack, r.eps, r.steps, r.seed) for r in rows],
                         [("pgd", EPS, 20, 0)] * 3)
        losses = (self.out / "losses" / "pgd_eps8.ndjson").read_text().splitlines()
        self.assertEqual([len(json.loads(line)["losses"]) for line in losses], [20] * 3)

    def test_refuses_an_attack_with_a_defense(self):
        # Its rows would be logged as undefended and overwrite pgd_eps8.
        from src.attacks import BPDAPGD
        from src.defenses import JPEGDefense

        with self.assertRaisesRegex(ValueError, "defense"):
            self.run_all(self.vlm(), attack=BPDAPGD, defense=JPEGDefense(quality=75))
        self.assertFalse((self.out / "pgd_eps8.jsonl").exists())

    def test_pgd_resume_reproduces_the_images(self):
        # A zero gradient leaves each PNG at its random start, so a start that
        # depended on the examples run before it would show up here.
        self.fake_loss = lambda model, processor, x, *args: (1.0, torch.zeros_like(x))
        base = self.out

        def pngs():
            folder = self.out / "images" / "pgd_eps8"
            return {p.name: load_png(p) for p in folder.glob("*.png")}

        self.out = base / "full"
        self.run_all(self.vlm(), attack=PGD)
        full = pngs()
        self.out = base / "resumed"
        with self.assertRaises(KeyboardInterrupt):
            self.run_all(self.vlm(fail_on_call=5), attack=PGD)
        self.run_all(self.vlm(), attack=PGD)
        resumed = pngs()

        self.assertEqual(sorted(resumed), ["101.png", "102.png", "103.png"])
        for name, image in full.items():
            self.assertTrue(torch.equal(resumed[name], image), name)
        self.assertFalse(torch.equal(full["101.png"], self.clean_pixels))

    def test_parse_args_pgd_flags_and_seed(self):
        args = script.parse_args(["--attack", "pgd", "--steps", "50", "--seed", "7"])
        self.assertEqual(script.attack_kwargs(args), {"steps": 50, "seed": 7})
        attack = script.ATTACKS["pgd"](None, EPS, **script.attack_kwargs(args))
        self.assertEqual((attack.steps, attack.seed, attack.name), (50, 7, "pgd"))

    def test_eps_zero_reproduces_the_clean_answers(self):
        for attack in (FGSM, BIM, PGD):
            with self.subTest(attack=attack.name):
                self.run_all(self.vlm(), eps=0.0, attack=attack)
                rows = load_results([self.out / f"{attack.name}_eps0.jsonl"])
                self.assertEqual([r.prediction for r in rows], ["Cat"] * 3)
        self.assertEqual(self.labels, [])  # no gradient steps at eps 0

    def test_parse_args_eps_range(self):
        self.assertEqual(script.parse_args(["--eps", "8", "0", "2"]).eps, [0, 2, 8])
        for value in ("-1", "256"):
            with self.subTest(value=value):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    script.parse_args(["--eps", value])

    def test_parse_args_attack_flags(self):
        args = script.parse_args(["--attack", "bim"])
        self.assertEqual(script.attack_kwargs(args), {})
        args = script.parse_args(["--attack", "bim", "--steps", "20", "--alpha", "0.5"])
        self.assertEqual(script.attack_kwargs(args), {"steps": 20, "alpha": 0.5 / 255})
        attack = BIM(None, EPS, **script.attack_kwargs(args))
        self.assertEqual((attack.steps, attack.name), (20, "bim_alpha0.5"))
        for argv in (["--steps", "5"], ["--alpha", "1"], ["--attack", "bim", "--steps", "0"],
                     ["--attack", "bim", "--alpha", "0"]):
            with self.subTest(argv=argv):
                with contextlib.redirect_stderr(io.StringIO()), \
                        self.assertRaises(SystemExit):
                    script.parse_args(argv)

    def test_output_aggregates(self):
        self.run_all(self.vlm())
        self.run_all(self.vlm(), mode="targeted")
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            script.summarize(self.out, self.ids)
        self.assertTrue((self.out / "summary.csv").exists())

        lines = printed.getvalue().splitlines()
        by_attack = {line.split()[0]: line for line in lines if line.strip()}
        self.assertIn("1.0000", by_attack["none"])
        self.assertIn("1.000 (3/3)", by_attack["fgsm"])
        self.assertEqual(by_attack["fgsm_targeted"].count("1.000 (3/3)"), 2)

        # With --n, rows saved by a longer run stay out of the summary.
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            script.summarize(self.out, {"101"})
        self.assertNotIn("3/3", printed.getvalue())
        self.assertEqual(printed.getvalue().count("1.000 (1/1)"), 3)


if __name__ == "__main__":
    unittest.main()
