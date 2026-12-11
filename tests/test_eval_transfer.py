"""CPU tests for scripts/eval_transfer.py (issue #21): stub model, synthetic images."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import torch
from PIL import Image

from scripts import eval_transfer as et
from src.eval import VQAExample, load_results, save_subset_manifest
from src.models.preprocess import save_adv_png

LLAVA = "llava-1.5-7b-4bit"
QWEN = "qwen2.5-vl-3b"
SHARED = "clip-vit-large-patch14-336"
OTHER = "clip-vit-base-patch16"


def example(question_id, split="eval"):
    return VQAExample(
        image_id=question_id, question_id=question_id, question=f"question {question_id}",
        answers=["red"] * 10, split=split, image_filename=f"{question_id}.png",
    )


class Fixture:
    """A manifest, grey clean images and an attack directory laid out like #19's."""

    def __init__(self, root, question_ids=(11, 22)):
        self.root = Path(root)
        self.images = self.root / "images"
        self.attacks = self.root / "attacks"
        self.out = self.root / "transfer"
        self.images.mkdir(parents=True)
        self.examples = [example(q) for q in question_ids]
        self.manifest = save_subset_manifest(self.examples, self.root / "subset.json")
        for ex in self.examples:
            Image.new("RGB", (336, 336), (128, 128, 128)).save(self.images / ex.image_filename)

    def attack(self, question_id, eps_255, *, surrogate=SHARED, variant="pooled",
               shift_255=None, seed=0, steps=30, copies=None):
        """Write a PNG shifted from the clean image by ``shift_255`` and log it."""
        shift = eps_255 if shift_255 is None else shift_255
        relative = f"{surrogate}/{variant}/eps{eps_255:g}/{question_id}.png"
        path = self.attacks / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        save_adv_png(torch.full((3, 336, 336), (128 + shift) / 255), path)
        row = {"example_id": str(question_id), "surrogate": surrogate, "variant": variant,
               "eps_255": float(eps_255), "steps": steps, "seed": seed + question_id, "png": relative}
        if copies is not None:
            row["copies"] = copies
        log = self.attacks / surrogate / "attack_log.jsonl"
        with log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
        return path

    def items(self):
        return et.build_items(self.examples, et.read_attack_logs(self.attacks), self.attacks)

    def load_image(self, ex):
        return et.load_clean(self.images / ex.image_filename)


def red_unless_brighter(pixels, question):
    """Stub model: correct on the clean grey, wrong once pixels move up by 8/255."""
    return "red" if pixels.max().item() * 255 < 135.5 else "blue"


class StubVLM:
    def __init__(self):
        self.calls = 0

    def answer(self, pixels, question):
        self.calls += 1
        return red_unless_brighter(pixels, question)


class TempCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.fx = Fixture(tmp.name)


class ItemTests(TempCase):
    def test_clean_first_then_attacks_with_converted_fields(self):
        self.fx.attack(11, 8, seed=5)
        self.fx.attack(11, 2, seed=5)
        items = self.fx.items()
        first = [i for i in items if i.example.question_id == 11]
        self.assertEqual([i.attack for i in first], ["none", f"embed_pooled@{SHARED}", f"embed_pooled@{SHARED}"])
        self.assertEqual([i.eps for i in first], [0.0, 2 / 255, 8 / 255])
        self.assertEqual([i.seed for i in first], [0, 5, 5])  # base seed, not per image
        self.assertEqual((first[0].steps, first[1].steps), (0, 30))
        self.assertEqual([i.attack for i in items if i.example.question_id == 22], ["none"])

    def test_last_log_row_per_png_wins(self):
        self.fx.attack(11, 8, steps=10)
        self.fx.attack(11, 8, steps=30)
        rows = et.read_attack_logs(self.fx.attacks)
        self.assertEqual([r["steps"] for r in rows], [30])

    def test_examples_outside_the_selection_are_ignored(self):
        self.fx.attack(11, 8)
        self.fx.attack(99, 8)
        self.assertEqual({i.example.question_id for i in self.fx.items()}, {11, 22})

    def test_missing_log_or_field_raises(self):
        with self.assertRaises(FileNotFoundError):
            et.read_attack_logs(self.fx.root)
        log = self.fx.attacks / SHARED / "attack_log.jsonl"
        log.parent.mkdir(parents=True)
        log.write_text('{"example_id": "11"}\n', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "missing fields"):
            et.read_attack_logs(self.fx.attacks)

    def test_attack_name_round_trip(self):
        self.assertEqual(et.split_attack_name(et.attack_name("patch", OTHER)), ("patch", OTHER))
        with self.assertRaises(ValueError):
            et.split_attack_name("pgd")


class PixelTests(TempCase):
    def test_png_is_loaded_unchanged(self):
        self.fx.attack(11, 4)
        item = self.fx.items()[1]
        pixels = et.load_pixels(item, self.fx.load_image(item.example))
        torch.testing.assert_close(pixels, torch.full((3, 336, 336), 132 / 255))

    def test_over_budget_png_raises(self):
        self.fx.attack(11, 2, shift_255=3)
        item = self.fx.items()[1]
        with self.assertRaisesRegex(ValueError, "exceeds eps"):
            et.load_pixels(item, self.fx.load_image(item.example))

    def test_wrong_shape_raises(self):
        path = self.fx.attack(11, 2)
        save_adv_png(torch.zeros(3, 224, 224), path)
        item = self.fx.items()[1]
        with self.assertRaisesRegex(ValueError, "shape"):
            et.load_pixels(item, self.fx.load_image(item.example))


class NoiseTests(TempCase):
    def test_noise_is_eps_sized_seeded_and_png_exact(self):
        clean = torch.full((3, 336, 336), 128 / 255)
        noisy = et.noise_pixels(clean, 4 / 255, seed=7)
        self.assertEqual(sorted((noisy * 255).round().unique().tolist()), [124.0, 132.0])
        self.assertAlmostEqual((noisy > clean).float().mean().item(), 0.5, delta=0.01)
        self.assertTrue(torch.equal(noisy, et.noise_pixels(clean, 4 / 255, seed=7)))
        self.assertFalse(torch.equal(noisy, et.noise_pixels(clean, 4 / 255, seed=8)))
        path = self.fx.root / "noisy.png"
        save_adv_png(noisy, path)
        self.assertTrue(torch.equal(et.load_png(path), noisy))

    def test_noise_is_clipped_to_the_pixel_range(self):
        for level in (0.0, 1.0):
            noisy = et.noise_pixels(torch.full((3, 8, 8), level), 8 / 255, seed=0)
            self.assertGreaterEqual(noisy.min().item(), 0.0)
            self.assertLessEqual(noisy.max().item(), 1.0)

    def test_one_item_per_logged_eps_for_every_example(self):
        self.fx.attack(11, 8)
        self.fx.attack(11, 2)
        rows = et.read_attack_logs(self.fx.attacks)
        plain = et.build_items(self.fx.examples, rows, self.fx.attacks)
        self.assertNotIn(et.NOISE, [i.attack for i in plain])
        items = et.build_items(self.fx.examples, iter(rows), self.fx.attacks,
                               clean_seed=3, noise_control=True)
        noise = [(i.example.question_id, i.eps, i.steps, i.seed) for i in items if i.attack == et.NOISE]
        self.assertEqual(noise, [(q, e / 255, 0, 3) for q in (11, 22) for e in (2, 8)])
        self.assertEqual(len(items), len(plain) + 4)


class EvaluateTests(TempCase):
    def run_eval(self, items, model=LLAVA, predict=red_unless_brighter):
        output = self.fx.out / f"{model}.jsonl"
        with redirect_stdout(io.StringIO()):
            et.evaluate(items, predict, load_image=self.fx.load_image, model=model,
                        output=output, warmup=2)
        return output

    def test_rows_follow_the_schema(self):
        self.fx.attack(11, 8, variant="patch")
        vlm = StubVLM()
        output = self.run_eval(self.fx.items(), predict=vlm.answer)
        rows = load_results([output])
        self.assertEqual(vlm.calls, 3 + 2)  # three items plus warm-up
        self.assertEqual([r.attack for r in rows], ["none", f"embed_patch@{SHARED}", "none"])
        self.assertEqual([r.vqa_acc for r in rows], [1.0, 0.0, 1.0])
        self.assertEqual(
            (rows[1].model, rows[1].vision_encoder, rows[1].eps, rows[1].defense, rows[1].target_hit),
            (LLAVA, "clip-vit-l-336", 8 / 255, "none", None),
        )

    def test_resume_keys_match_written_rows(self):
        self.fx.attack(11, 2)
        self.fx.attack(11, 8)
        items = self.fx.items()
        output = self.run_eval(items)
        done = et.existing_keys(output, model=LLAVA, allowed_ids=["11", "22"])
        self.assertEqual([i for i in items if i.key not in done], [])

    def test_refuses_foreign_files(self):
        self.fx.attack(11, 8)
        output = self.run_eval(self.fx.items())
        with self.assertRaisesRegex(ValueError, "another model"):
            et.existing_keys(output, model=QWEN, allowed_ids=["11", "22"])
        with self.assertRaisesRegex(ValueError, "not in the selected split"):
            et.existing_keys(output, model=LLAVA, allowed_ids=["11"])

    def test_refuses_duplicate_rows(self):
        self.fx.attack(11, 8)
        output = self.run_eval(self.fx.items())
        first = output.read_text(encoding="utf-8").splitlines()[0]
        with output.open("a", encoding="utf-8") as handle:
            handle.write(first + "\n")
        with self.assertRaisesRegex(ValueError, "duplicate row"):
            et.existing_keys(output, model=LLAVA, allowed_ids=["11", "22"])

    def test_refuses_another_clean_seed(self):
        self.fx.attack(11, 8)
        output = self.run_eval(self.fx.items())
        et.existing_keys(output, model=LLAVA, allowed_ids=["11", "22"], clean_seed=0)
        with self.assertRaisesRegex(ValueError, "--seed 0, not 1"):
            et.existing_keys(output, model=LLAVA, allowed_ids=["11", "22"], clean_seed=1)


class SummaryTests(TempCase):
    def test_asr_and_encoder_labels(self):
        for q in (11, 22):
            self.fx.attack(q, 2)
            self.fx.attack(q, 8)
            self.fx.attack(q, 8, surrogate=OTHER)
        for model in (LLAVA, QWEN):
            with redirect_stdout(io.StringIO()):
                et.evaluate(self.fx.items(), red_unless_brighter, load_image=self.fx.load_image,
                            model=model, output=self.fx.out / f"{model}.jsonl")
        table = et.summarize(self.fx.out)
        self.assertIn(f"| {LLAVA} | {SHARED} | shared | pooled | 8/255 | 2 | 0.00 | 100.00 | 100.0% | 2/2 |", table)
        self.assertIn(f"| {LLAVA} | {SHARED} | shared | pooled | 2/255 | 2 | 100.00 | 100.00 | 0.0% | 0/2 |", table)
        self.assertIn(f"| {LLAVA} | {OTHER} | separate |", table)
        self.assertIn(f"| {QWEN} | {SHARED} | separate |", table)
        self.assertIn("66.9%", table)
        self.assertIn(f"No random-noise control for {LLAVA}, {QWEN}", table)
        self.assertTrue((self.fx.out / "summary.csv").is_file())
        self.assertEqual((self.fx.out / "summary.md").read_text(encoding="utf-8"), table)


class NoiseSummaryTests(TempCase):
    def test_noise_rows_are_listed_and_the_footnote_names_the_gap(self):
        for q in (11, 22):
            self.fx.attack(q, 8)
        rows = et.read_attack_logs(self.fx.attacks)
        for model, noise in ((LLAVA, True), (QWEN, False)):
            items = et.build_items(self.fx.examples, rows, self.fx.attacks, noise_control=noise)
            et.evaluate(items, red_unless_brighter, load_image=self.fx.load_image,
                        model=model, output=self.fx.out / f"{model}.jsonl")
        table = et.summarize(self.fx.out)
        self.assertIn(f"| {LLAVA} | random noise | - | - | 8/255 | 2 | 0.00 | 100.00 | 100.0% | 2/2 |", table)
        self.assertIn("`random noise` rows", table)
        self.assertIn(f"No random-noise control for {QWEN},", table)


class PairedTestTests(TempCase):
    def test_mcnemar_exact_known_values(self):
        self.assertEqual(et.mcnemar_exact(0, 0), 1.0)
        self.assertAlmostEqual(et.mcnemar_exact(5, 0), 2 / 32)
        self.assertAlmostEqual(et.mcnemar_exact(12, 20), 0.2153, places=4)
        self.assertAlmostEqual(et.mcnemar_exact(17, 4), 0.0072, places=4)
        self.assertEqual(et.mcnemar_exact(3, 7), et.mcnemar_exact(7, 3))
        self.assertEqual(et.mcnemar_exact(4, 4), 1.0)

    def test_attack_no_better_than_noise_is_flagged(self):
        for q in (11, 22):
            self.fx.attack(q, 8)
        items = et.build_items(self.fx.examples, et.read_attack_logs(self.fx.attacks),
                               self.fx.attacks, noise_control=True)
        et.evaluate(items, red_unless_brighter, load_image=self.fx.load_image,
                    model=LLAVA, output=self.fx.out / f"{LLAVA}.jsonl")
        table = et.summarize(self.fx.out)
        self.assertIn(f"| {LLAVA} | 8/255 | pooled ({SHARED}) | random noise | 2 | 0 | 0 | 1.000 |", table)
        self.assertIn(f"- {LLAVA}, 8/255: pooled ({SHARED}) against random noise, p = 1.00 (0 vs 0 images).",
                      table)

    def test_compute_note_only_when_spectral_is_present(self):
        for q in (11, 22):
            self.fx.attack(q, 8)
        et.evaluate(self.fx.items(), red_unless_brighter, load_image=self.fx.load_image,
                    model=LLAVA, output=self.fx.out / f"{LLAVA}.jsonl")
        self.assertNotIn("counts optimizer steps", et.summarize(self.fx.out))
        for q in (11, 22):
            self.fx.attack(q, 8, variant="spectral", steps=10)
        et.evaluate([i for i in self.fx.items() if i.attack.startswith("embed_spectral")],
                    red_unless_brighter, load_image=self.fx.load_image,
                    model=LLAVA, output=self.fx.out / f"{LLAVA}.jsonl")
        table = et.summarize(self.fx.out)
        self.assertIn("passes per image are: pooled 30, spectral 200.", table)
        self.assertIn("assumed where no attack log gave them", table)
        self.assertIn(f"| {LLAVA} | 8/255 | pooled ({SHARED}) | spectral ({SHARED}) | 2 | 0 | 0 | 1.000 |", table)

    def test_runs_that_differ_only_in_seed_are_told_apart(self):
        for q in (11, 22):
            self.fx.attack(q, 8, seed=0)
        output = self.fx.out / f"{LLAVA}.jsonl"
        et.evaluate(self.fx.items(), red_unless_brighter, load_image=self.fx.load_image,
                    model=LLAVA, output=output)
        self.assertNotIn("seed 0)", et.summarize(self.fx.out))
        for q in (11, 22):
            self.fx.attack(q, 8, seed=1, shift_255=0)  # a second run whose images do nothing
        rerun = [i for i in self.fx.items() if i.attack != et.CLEAN and i.seed == 1]
        et.evaluate(rerun, red_unless_brighter, load_image=self.fx.load_image, model=LLAVA, output=output)
        table = et.summarize(self.fx.out)
        self.assertIn(f"| {LLAVA} | {SHARED} | shared | pooled (steps 30, seed 0) | 8/255 |", table)
        self.assertIn(f"| {LLAVA} | {SHARED} | shared | pooled (steps 30, seed 1) | 8/255 |", table)
        self.assertIn(f"| pooled ({SHARED}) (steps 30, seed 0) | pooled ({SHARED}) (steps 30, seed 1) | 2 | 2 | 0 |",
                      table)

    def test_compute_note_uses_the_logged_copies(self):
        for q in (11, 22):
            self.fx.attack(q, 8)
            self.fx.attack(q, 8, variant="spectral", steps=10, copies=5)
        et.evaluate(self.fx.items(), red_unless_brighter, load_image=self.fx.load_image,
                    model=LLAVA, output=self.fx.out / f"{LLAVA}.jsonl")
        table = et.summarize(self.fx.out, self.fx.attacks)
        self.assertIn("passes per image are: pooled 30, spectral 50.", table)
        self.assertIn("from the attack logs, as recorded in `spectral_copies.json`", table)
        # The record keeps the value without the logs.
        self.assertIn("passes per image are: pooled 30, spectral 50.", et.summarize(self.fx.out))
        # A condition with no record next to one with a record: both sources named.
        self.fx.attack(11, 8, variant="spectral", steps=12)
        self.fx.attack(22, 8, variant="spectral", steps=12)
        et.evaluate([i for i in self.fx.items() if i.steps == 12], red_unless_brighter,
                    load_image=self.fx.load_image, model=LLAVA, output=self.fx.out / f"{LLAVA}.jsonl")
        table = et.summarize(self.fx.out)
        self.assertIn("as recorded in `spectral_copies.json`; elsewhere 20, the #20 default, assumed", table)
        self.assertIn("spectral 50/240.", table)

    def test_recrafted_copies_warn_and_keep_the_rows_value(self):
        for q in (11, 22):
            self.fx.attack(q, 8)
            self.fx.attack(q, 8, variant="spectral", steps=10, copies=5)
        et.evaluate(self.fx.items(), red_unless_brighter, load_image=self.fx.load_image,
                    model=LLAVA, output=self.fx.out / f"{LLAVA}.jsonl")
        et.summarize(self.fx.out, self.fx.attacks)
        log = self.fx.attacks / SHARED / "attack_log.jsonl"
        log.write_text(log.read_text(encoding="utf-8").replace('"copies": 5', '"copies": 40'),
                       encoding="utf-8")
        table = et.summarize(self.fx.out, self.fx.attacks)  # nothing re-evaluated
        self.assertIn("spectral 50.", table)
        self.assertIn("**Warning:** the attack logs read for this summary give other copies", table)

    def test_summary_drops_copies_whose_rows_are_gone(self):
        for q in (11, 22):
            self.fx.attack(q, 8)
            self.fx.attack(q, 8, variant="spectral", steps=10, copies=5)
        for model in (LLAVA, QWEN):
            et.evaluate(self.fx.items(), red_unless_brighter, load_image=self.fx.load_image,
                        model=model, output=self.fx.out / f"{model}.jsonl", copies_dir=self.fx.out)
        record = self.fx.out / et.COPIES_FILE
        self.assertEqual(len(json.loads(record.read_text(encoding="utf-8"))), 2)
        (self.fx.out / f"{QWEN}.jsonl").unlink()
        et.summarize(self.fx.out)
        self.assertEqual([e["model"] for e in json.loads(record.read_text(encoding="utf-8"))], [LLAVA])
        rows = [r for r in (self.fx.out / f"{LLAVA}.jsonl").read_text(encoding="utf-8").splitlines()
                if "embed_spectral" not in r]
        (self.fx.out / f"{LLAVA}.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
        et.summarize(self.fx.out)
        self.assertFalse(record.exists())

    def test_recrafted_copies_warn_without_another_variant(self):
        for q in (11, 22):
            self.fx.attack(q, 8, variant="spectral", steps=10, copies=5)
        et.evaluate(self.fx.items(), red_unless_brighter, load_image=self.fx.load_image,
                    model=LLAVA, output=self.fx.out / f"{LLAVA}.jsonl")
        self.assertNotIn("**Warning:**", et.summarize(self.fx.out, self.fx.attacks))
        log = self.fx.attacks / SHARED / "attack_log.jsonl"
        log.write_text(log.read_text(encoding="utf-8").replace('"copies": 5', '"copies": 40'),
                       encoding="utf-8")
        table = et.summarize(self.fx.out, self.fx.attacks)
        self.assertNotIn("counts optimizer steps", table)  # one variant: nothing to compare
        self.assertIn("**Warning:**", table)

    def test_pairs_use_the_clean_run_of_their_seed(self):
        a = (LLAVA, f"embed_pooled@{SHARED}", 8 / 255, 30, 0)
        b = (LLAVA, et.NOISE, 8 / 255, 0, 0)
        correct = {a: {"1": False, "2": False}, b: {"1": True, "2": True}}
        # Seed 1's clean run got both images wrong; seed 0's (the match) got both right.
        clean = {(LLAVA, 0): {"1": True, "2": True}, (LLAVA, 1): {"1": False, "2": False}}
        text = "\n".join(et.paired_test_lines(clean, correct))
        self.assertIn(f"| pooled ({SHARED}) | random noise | 2 | 2 | 0 | 0.500 |", text)
        # Neither condition's seed has a clean run and there are two to choose from.
        moved = {(LLAVA, 3): clean[(LLAVA, 0)], (LLAVA, 4): clean[(LLAVA, 1)]}
        text = "\n".join(et.paired_test_lines(moved, correct))
        self.assertIn("1 pair(s) left out", text)
        self.assertNotIn("| random noise |", text)


class MainTests(TempCase):
    def argv(self, *extra):
        return ["--model", LLAVA, "--attacks", str(self.fx.attacks), "--out", str(self.fx.out),
                "--manifest", str(self.fx.manifest), "--images-dir", str(self.fx.images),
                "--device", "cpu", *extra]

    def test_end_to_end_and_rerun_loads_no_model(self):
        self.fx.attack(11, 8)
        self.fx.attack(22, 8)
        with mock.patch("src.models.load_model", return_value=StubVLM()) as load, \
                redirect_stdout(io.StringIO()) as printed:
            self.assertEqual(et.main(self.argv()), 0)
            self.assertEqual(et.main(self.argv()), 0)
        load.assert_called_once_with(LLAVA, device="cpu", seed=0)
        self.assertIn("4 rows already done, 0 to run", printed.getvalue())
        self.assertEqual(len(load_results([self.fx.out / f"{LLAVA}.jsonl"])), 4)

    def test_noise_control_can_be_added_to_a_finished_run(self):
        self.fx.attack(11, 8)
        self.fx.attack(22, 8)
        with mock.patch("src.models.load_model", return_value=StubVLM()), \
                redirect_stdout(io.StringIO()) as printed:
            et.main(self.argv())
            et.main(self.argv("--noise-control"))
        self.assertIn("4 rows already done, 2 to run", printed.getvalue())
        attacks = [r.attack for r in load_results([self.fx.out / f"{LLAVA}.jsonl"])]
        self.assertEqual(attacks.count(et.NOISE), 2)

    def test_run_records_the_copies_of_the_rows_it_writes(self):
        for q in (11, 22):
            self.fx.attack(q, 8)
            self.fx.attack(q, 8, variant="spectral", steps=10, copies=5)
        with mock.patch("src.models.load_model", return_value=StubVLM()), \
                redirect_stdout(io.StringIO()) as printed:
            et.main(self.argv())
            log = self.fx.attacks / SHARED / "attack_log.jsonl"
            log.write_text(log.read_text(encoding="utf-8").replace('"copies": 5', '"copies": 40'),
                           encoding="utf-8")
            et.main(self.argv())
        record = json.loads((self.fx.out / et.COPIES_FILE).read_text(encoding="utf-8"))
        self.assertEqual([(e["model"], e["attack"], e["copies"]) for e in record],
                         [(LLAVA, f"embed_spectral@{SHARED}", [5])])
        self.assertIn("**Warning:**", printed.getvalue())

    def test_extending_a_run_after_recrafting_warns(self):
        self.fx.attack(11, 8)
        self.fx.attack(11, 8, variant="spectral", steps=10, copies=5)
        with mock.patch("src.models.load_model", return_value=StubVLM()), \
                redirect_stdout(io.StringIO()) as printed:
            et.main(self.argv("--n", "1"))
            log = self.fx.attacks / SHARED / "attack_log.jsonl"
            log.write_text(log.read_text(encoding="utf-8").replace('"copies": 5', '"copies": 40'),
                           encoding="utf-8")
            self.fx.attack(22, 8)
            self.fx.attack(22, 8, variant="spectral", steps=10, copies=40)
            et.main(self.argv())  # example 22 is new; example 11's row is from the copies-5 image
        record = json.loads((self.fx.out / et.COPIES_FILE).read_text(encoding="utf-8"))
        self.assertEqual([e["copies"] for e in record], [[5, 40]])
        self.assertIn("spectral 50/400.", printed.getvalue())
        self.assertIn("**Warning:**", printed.getvalue())

    def test_crashed_run_resumed_after_recrafting_warns(self):
        for q in (11, 22):
            self.fx.attack(q, 8, variant="spectral", steps=10, copies=5)

        class Crashes(StubVLM):
            def answer(self, pixels, question):
                if self.calls >= 5:  # 3 warm-up calls, then clean 11 and spectral 11
                    raise RuntimeError("out of memory")
                return super().answer(pixels, question)

        with mock.patch("src.models.load_model", return_value=Crashes()), \
                redirect_stdout(io.StringIO()):
            with self.assertRaises(RuntimeError):
                et.main(self.argv())
        self.assertEqual(len(load_results([self.fx.out / f"{LLAVA}.jsonl"])), 2)
        log = self.fx.attacks / SHARED / "attack_log.jsonl"
        log.write_text(log.read_text(encoding="utf-8").replace('"copies": 5', '"copies": 40'),
                       encoding="utf-8")
        with mock.patch("src.models.load_model", return_value=StubVLM()), \
                redirect_stdout(io.StringIO()) as printed:
            et.main(self.argv())
        record = json.loads((self.fx.out / et.COPIES_FILE).read_text(encoding="utf-8"))
        self.assertEqual([e["copies"] for e in record], [[5, 40]])
        self.assertIn("**Warning:**", printed.getvalue())

    def test_a_run_that_writes_no_row_records_nothing(self):
        self.fx.attack(11, 8)
        self.fx.attack(11, 8, variant="spectral", steps=10, copies=5)
        with mock.patch("src.models.load_model", return_value=StubVLM()), \
                redirect_stdout(io.StringIO()):
            et.main(self.argv("--n", "1"))
        log = self.fx.attacks / SHARED / "attack_log.jsonl"
        log.write_text(log.read_text(encoding="utf-8").replace('"copies": 5', '"copies": 40'),
                       encoding="utf-8")
        self.fx.attack(22, 8)
        self.fx.attack(22, 8, variant="spectral", steps=10, copies=40)
        with mock.patch("src.models.load_model", side_effect=RuntimeError("no weights")), \
                redirect_stdout(io.StringIO()):
            with self.assertRaises(RuntimeError):
                et.main(self.argv())
        record = json.loads((self.fx.out / et.COPIES_FILE).read_text(encoding="utf-8"))
        self.assertEqual([e["copies"] for e in record], [[5]])

    def test_redoing_a_model_drops_its_old_copies(self):
        for q in (11, 22):
            self.fx.attack(q, 8, variant="spectral", steps=10, copies=5)
        with mock.patch("src.models.load_model", return_value=StubVLM()), \
                redirect_stdout(io.StringIO()) as printed:
            et.main(self.argv())
            (self.fx.out / f"{LLAVA}.jsonl").unlink()
            log = self.fx.attacks / SHARED / "attack_log.jsonl"
            log.write_text(log.read_text(encoding="utf-8").replace('"copies": 5', '"copies": 40'),
                           encoding="utf-8")
            printed.truncate(0)
            et.main(self.argv())
        record = json.loads((self.fx.out / et.COPIES_FILE).read_text(encoding="utf-8"))
        self.assertEqual([e["copies"] for e in record], [[40]])
        self.assertNotIn("**Warning:**", printed.getvalue())

    def test_bad_image_fails_before_loading_a_model(self):
        self.fx.attack(11, 8)
        self.fx.attack(22, 2, shift_255=9)
        with mock.patch("src.models.load_model") as load, redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "exceeds eps"):
                et.main(self.argv())
        load.assert_not_called()

    def test_no_images_for_the_split_stops(self):
        self.fx.attack(99, 8)
        with mock.patch("src.models.load_model") as load, redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit):
                et.main(self.argv())
        load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
