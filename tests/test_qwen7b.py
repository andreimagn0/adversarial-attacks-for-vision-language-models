"""Tests for Qwen2.5-VL-7B wrappers and scripts/eval_qwen7b.py (#26)."""

from __future__ import annotations

import contextlib
import importlib.util
import io
from pathlib import Path
import tempfile
import unittest

from PIL import Image
import torch

from scripts.aggregate import aggregate_rows
from scripts.eval_qwen7b import (
    TIMED_REPETITIONS,
    WARMUP_RUNS,
    build_defense,
    evaluate_subset,
    parse_args,
    parse_defense_params,
)
from src.eval import (
    ResultRow,
    append_result,
    load_results,
    load_vqav2_subset,
    sample_vqav2_subset,
    save_subset_manifest,
)
from src.eval.defense_costs import analyze_costs
from src.models import MODEL_NAMES, Qwen7B4BitVL, Qwen7BVL, load_qwen_7b, load_qwen_7b_4bit
from src.models.qwen import SKIP_MODULES


class _FakeWrapper:
    def __init__(self, answer_fn, name: str = "qwen2.5-vl-7b"):
        self.name = name
        self.model_id = "Qwen/Qwen2.5-VL-7B-Instruct"
        self._answer_fn = answer_fn
        self.calls = 0

    def answer(self, image, question: str) -> str:
        self.calls += 1
        return self._answer_fn(image, question)


def _make_dataset(tmp: Path):
    """Two-question subset with clean JPEG-named images and adversarial PNGs."""
    q_payload = {
        "questions": [
            {"image_id": 10, "question_id": 100, "question": "What animal?"},
            {"image_id": 11, "question_id": 101, "question": "What color?"},
        ]
    }
    a_payload = {
        "annotations": [
            {"image_id": 10, "question_id": 100, "answers": [{"answer": "cat"}] * 10},
            {"image_id": 11, "question_id": 101, "answers": [{"answer": "blue"}] * 10},
        ]
    }
    examples = sample_vqav2_subset(q_payload, a_payload, n_eval=2, n_dev=0, seed=42)
    manifest = save_subset_manifest(examples, tmp / "subset.json", seed=42)
    img_dir = tmp / "images"
    adv_dir = tmp / "adv"
    img_dir.mkdir()
    adv_dir.mkdir()
    for ex in examples:
        Image.new("RGB", (336, 336), color=(20, 40, 60)).save(img_dir / ex.image_filename)
        Image.new("RGB", (336, 336), color=(200, 10, 10)).save(adv_dir / f"{ex.question_id}.png")
    return load_vqav2_subset(manifest, img_dir, split="eval"), examples, img_dir, adv_dir


ADV = dict(attack="clip_spectral", eps=8 / 255, steps=50,
           vision_encoder="openai/clip-vit-large-patch14-336")


class Qwen7BTests(unittest.TestCase):
    def test_models_are_registered(self):
        self.assertIn("qwen2.5-vl-7b", MODEL_NAMES)
        self.assertIn("qwen2.5-vl-7b-4bit", MODEL_NAMES)
        self.assertEqual(Qwen7BVL.name, "qwen2.5-vl-7b")
        self.assertEqual(Qwen7B4BitVL.name, "qwen2.5-vl-7b-4bit")
        self.assertTrue(callable(load_qwen_7b))
        self.assertTrue(callable(load_qwen_7b_4bit))

    @unittest.skipUnless(importlib.util.find_spec("transformers"), "transformers not installed")
    def test_qwen_skip_list_protects_vision_side_only(self):
        from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration
        from transformers.quantizers.quantizers_utils import should_convert_module

        config = Qwen2_5_VLConfig(
            vision_config={
                "depth": 2,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_heads": 4,
                "out_hidden_size": 32,
            },
            text_config={
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "vocab_size": 128,
            },
        )
        with torch.device("meta"):
            model = Qwen2_5_VLForConditionalGeneration(config)

        quantized = {"visual": 0, "language_model": 0, "lm_head": 0}
        kept = dict(quantized)
        for name, module in model.named_modules():
            if isinstance(module, torch.nn.Linear):
                part = name.split(".")[1] if name.startswith("model.") else name
                bucket = quantized if should_convert_module(name, SKIP_MODULES) else kept
                bucket[part] += 1

        self.assertEqual(quantized["visual"], 0)
        self.assertEqual(quantized["lm_head"], 0)
        self.assertGreater(kept["visual"], 0)
        self.assertGreater(quantized["language_model"], 0)
        self.assertEqual(kept["language_model"], 0)

    def test_build_defense_returns_effective_params_and_rejects_bad_params(self):
        defense, eff = build_defense("jpeg", {}, seed=0)
        self.assertIsNotNone(defense)
        self.assertEqual(eff, {"quality": 75})

        params = parse_defense_params(["sigma=1"])
        _, eff_blur = build_defense("gaussian_blur", params, seed=0)
        self.assertEqual(eff_blur, {"sigma": 1.0})
        self.assertIsInstance(eff_blur["sigma"], float)

        with self.assertRaises(ValueError):
            build_defense("jpeg", {"sigma": 1.0}, seed=0)
        with self.assertRaises(ValueError):
            build_defense("jpeg", parse_defense_params(["quality=75.5"]), seed=0)

    def test_random_resize_pad_target_size_must_match_model_input(self):
        _, eff = build_defense("random_resize_pad", {}, seed=0)
        self.assertEqual(eff, {"scale_min": 0.9, "scale_max": 1.1, "target_size": 336})
        with self.assertRaises(ValueError):
            build_defense("random_resize_pad", {"target_size": 224}, seed=0)

    def test_output_is_appended_per_row_and_resumable(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            dataset, examples, _, adv_dir = _make_dataset(tmp)
            out = tmp / "out" / "rows.jsonl"

            first = _FakeWrapper(lambda _img, _q: "banana")
            rows = evaluate_subset(first, dataset, defense_name="jpeg", adv_dir=adv_dir,
                                   output=out, max_examples=1, seed=0, **ADV)
            self.assertEqual(len(rows), 1)
            self.assertEqual([r.example_id for r in load_results([out])], ["100"])

            # Same command again: only the missing example runs, warm-up included.
            resumed = _FakeWrapper(lambda _img, _q: "banana")
            rows = evaluate_subset(resumed, dataset, defense_name="jpeg", adv_dir=adv_dir,
                                   output=out, seed=0, **ADV)
            self.assertEqual([r.example_id for r in rows], ["101"])
            self.assertEqual(resumed.calls, WARMUP_RUNS + TIMED_REPETITIONS)
            self.assertEqual(sorted(r.example_id for r in load_results([out])), ["100", "101"])

            # Nothing left to do.
            idle = _FakeWrapper(lambda _img, _q: "banana")
            self.assertEqual(evaluate_subset(idle, dataset, defense_name="jpeg", adv_dir=adv_dir,
                                             output=out, seed=0, **ADV), [])
            self.assertEqual(idle.calls, 0)

            # A different condition (here, defense params) must not share the file.
            with self.assertRaises(ValueError):
                evaluate_subset(idle, dataset, defense_name="jpeg",
                                defense_params={"quality": 50}, adv_dir=adv_dir,
                                output=out, seed=0, **ADV)

    def test_adversarial_runs_do_not_need_clean_images(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            dataset, examples, img_dir, adv_dir = _make_dataset(tmp)
            for ex in examples:
                (img_dir / ex.image_filename).unlink()
            wrapper = _FakeWrapper(lambda _img, _q: "banana")
            rows = evaluate_subset(wrapper, dataset, defense_name="none", adv_dir=adv_dir,
                                   seed=0, repetitions=1, **ADV)
            self.assertEqual(len(rows), 2)
            self.assertEqual(wrapper.calls, WARMUP_RUNS + 2)
            self.assertEqual([r.vqa_acc for r in rows], [0.0, 0.0])

    def test_target_rejected_on_clean_runs_and_bad_repetitions(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset, _, _, adv_dir = _make_dataset(Path(tmpdir))
            wrapper = _FakeWrapper(lambda _img, _q: "cat")
            with self.assertRaises(ValueError):
                evaluate_subset(wrapper, dataset, defense_name="jpeg", target_str="banana")
            with self.assertRaises(ValueError):
                evaluate_subset(wrapper, dataset, defense_name="jpeg", repetitions=0)
            with self.assertRaises(ValueError):
                evaluate_subset(wrapper, dataset, defense_name="jpeg", warmup=0)
            with self.assertRaises(FileNotFoundError):
                evaluate_subset(wrapper, dataset, defense_name="jpeg",
                                adv_dir=Path(tmpdir) / "missing", **ADV)
            self.assertEqual(wrapper.calls, 0)

    def test_clean_runs_reject_nonzero_eps_or_steps(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset, _, _, _ = _make_dataset(Path(tmpdir))
            wrapper = _FakeWrapper(lambda _img, _q: "cat")
            with self.assertRaises(ValueError):
                evaluate_subset(wrapper, dataset, defense_name="jpeg", eps=8 / 255)
            with self.assertRaises(ValueError):
                evaluate_subset(wrapper, dataset, defense_name="jpeg", steps=50)
            self.assertEqual(wrapper.calls, 0)

    def test_resume_rejects_ids_outside_the_split(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            dataset, _, _, adv_dir = _make_dataset(tmp)
            out = tmp / "rows.jsonl"
            wrapper = _FakeWrapper(lambda _img, _q: "banana")
            evaluate_subset(wrapper, dataset, defense_name="jpeg", adv_dir=adv_dir,
                            output=out, max_examples=1, **ADV)
            # Same condition, but an ID from another split (e.g. a dev run).
            stray = load_results([out])[0].to_dict() | {"example_id": "999"}
            append_result(out, stray)
            with self.assertRaises(ValueError):
                evaluate_subset(wrapper, dataset, defense_name="jpeg", adv_dir=adv_dir,
                                output=out, **ADV)

    def test_random_resize_pad_draw_is_fixed_per_example(self):
        # The fake model "answers" with a digest of the defended pixels, so any
        # change in the scored random draw changes the prediction.
        def digest(img, _q):
            return f"{float(img.double().sum()):.6f}"

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            dataset, _, _, adv_dir = _make_dataset(tmp)
            kwargs = dict(defense_name="random_resize_pad",
                          defense_params={"scale_min": 0.5, "scale_max": 1.0},
                          adv_dir=adv_dir, **ADV)

            full = evaluate_subset(_FakeWrapper(digest), dataset, **kwargs)
            single = evaluate_subset(_FakeWrapper(digest), dataset, repetitions=1,
                                     warmup=1, **kwargs)
            out = tmp / "resumed.jsonl"
            evaluate_subset(_FakeWrapper(digest), dataset, output=out, max_examples=1, **kwargs)
            evaluate_subset(_FakeWrapper(digest), dataset, output=out, **kwargs)
            resumed = load_results([out])

            preds = [r.prediction for r in full]
            self.assertEqual([r.prediction for r in single], preds)
            self.assertEqual([r.prediction for r in resumed], preds)
            self.assertNotEqual(preds[0], preds[1])  # examples get different draws

    def test_default_seed_pairs_with_clean_baseline_in_analyze_costs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset, _, _, _ = _make_dataset(Path(tmpdir))
            wrapper = _FakeWrapper(lambda _img, q: "cat" if "animal" in q else "blue")
            defended = evaluate_subset(wrapper, dataset, defense_name="jpeg")
            # What run_clean_baseline.py writes with its default --seed 0.
            clean = [
                ResultRow(example_id=r.example_id, model=r.model, vision_encoder="qwen2.5-vl",
                          attack="none", eps=0.0, steps=0, defense="none", defense_params={},
                          adaptive=False, prediction=r.prediction, vqa_acc=r.vqa_acc,
                          target_hit=None, latency_ms=1.0, seed=0)
                for r in defended
            ]
            report, _ = analyze_costs(
                clean + defended,
                [{"defense": "jpeg", "defense_params": {"quality": 75}}],
            )
            self.assertEqual([(r["seed"], r["n"]) for r in report], [(0, 2)])

    def test_cli_requires_output_and_defaults_to_five_repetitions(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            parse_args(["--defense", "jpeg"])
        args = parse_args(["--defense", "jpeg", "--output", "x.jsonl"])
        self.assertEqual((args.warmup, args.repetitions), (WARMUP_RUNS, TIMED_REPETITIONS))
        self.assertEqual(args.seed, 0)

    def test_evaluate_subset_clean_defense_transfer_and_4bit_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset, _, _, adv_dir = _make_dataset(Path(tmpdir))

            # Clean undefended baseline belongs in run_clean_baseline.py.
            bf16_wrapper = _FakeWrapper(lambda _img, q: "cat" if "animal" in q else "blue")
            with self.assertRaises(ValueError):
                evaluate_subset(bf16_wrapper, dataset, attack="none", defense_name="none")

            # Clean + JPEG defense works and runs 3 warmups + 5 repetitions per example.
            clean_jpeg_rows = evaluate_subset(
                bf16_wrapper,
                dataset,
                defense_name="jpeg",
                defense_params={},
                seed=0,
            )
            self.assertEqual(bf16_wrapper.calls, WARMUP_RUNS + TIMED_REPETITIONS * 2)
            self.assertEqual(len(clean_jpeg_rows), 2)

            # Matching undefended clean rows (as run_clean_baseline.py writes).
            clean_rows = [
                ResultRow(
                    example_id=r.example_id,
                    model="qwen2.5-vl-7b",
                    vision_encoder="qwen2.5-vl",
                    attack="none",
                    eps=0.0,
                    steps=0,
                    defense="none",
                    defense_params={},
                    adaptive=False,
                    prediction=r.prediction,
                    vqa_acc=r.vqa_acc,
                    target_hit=None,
                    latency_ms=10.0,
                    seed=0,
                )
                for r in clean_jpeg_rows
            ]

            adv_wrapper = _FakeWrapper(lambda _img, _q: "banana")
            adv_rows = evaluate_subset(
                adv_wrapper,
                dataset,
                attack="clip_spectral",
                eps=8 / 255,
                steps=50,
                vision_encoder="openai/clip-vit-large-patch14-336",
                defense_name="jpeg",
                defense_params={},
                target_str="banana",
                adv_dir=adv_dir,
                seed=0,
            )
            self.assertEqual(len(adv_rows), 2)
            self.assertTrue(all(r.target_hit is True for r in adv_rows))
            self.assertTrue(all(r.defense_params == {"quality": 75} for r in adv_rows))

            # End-to-end 4-bit model name check
            four_bit_wrapper = _FakeWrapper(
                lambda _img, _q: "banana", name="qwen2.5-vl-7b-4bit"
            )
            four_bit_rows = evaluate_subset(
                four_bit_wrapper,
                dataset,
                attack="clip_spectral",
                eps=8 / 255,
                steps=50,
                vision_encoder="openai/clip-vit-large-patch14-336",
                defense_name="none",
                adv_dir=adv_dir,
                seed=0,
            )
            self.assertTrue(all(r.model == "qwen2.5-vl-7b-4bit" for r in four_bit_rows))

            # CLI validation checks
            with self.assertRaises(ValueError):
                evaluate_subset(bf16_wrapper, dataset, attack="none", defense_name="jpeg", adv_dir=adv_dir)
            with self.assertRaises(ValueError):
                evaluate_subset(bf16_wrapper, dataset, attack="clip_spectral", eps=8 / 255, steps=50, adv_dir=None)
            with self.assertRaises(ValueError):
                evaluate_subset(bf16_wrapper, dataset, attack="clip_spectral", eps=0.0, steps=50, adv_dir=adv_dir)
            with self.assertRaises(ValueError):
                evaluate_subset(bf16_wrapper, dataset, attack="clip_spectral", eps=8 / 255, steps=0, adv_dir=adv_dir)

            summaries = aggregate_rows(clean_rows + clean_jpeg_rows + adv_rows)
            self.assertEqual(len(summaries), 3)


if __name__ == "__main__":
    unittest.main()
