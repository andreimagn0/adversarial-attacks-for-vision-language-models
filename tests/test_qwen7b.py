"""Tests for Qwen2.5-VL-7B wrapper registration and scripts/eval_qwen7b.py (#26)."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from PIL import Image

from scripts.aggregate import aggregate_rows
from scripts.eval_qwen7b import build_defense, evaluate_subset, parse_defense_params
from src.eval import load_vqav2_subset, sample_vqav2_subset, save_subset_manifest
from src.models import MODEL_NAMES, Qwen7BVL, load_qwen_7b


class _FakeWrapper:
    name = "qwen2.5-vl-7b"
    model_id = "Qwen/Qwen2.5-VL-7B-Instruct"

    def __init__(self, answer_fn):
        self._answer_fn = answer_fn
        self.calls = 0

    def answer(self, image, question: str) -> str:
        self.calls += 1
        return self._answer_fn(image, question)


class Qwen7BTests(unittest.TestCase):
    def test_model_is_registered(self):
        self.assertIn("qwen2.5-vl-7b", MODEL_NAMES)
        self.assertEqual(Qwen7BVL.name, "qwen2.5-vl-7b")
        self.assertEqual(Qwen7BVL.model_id, "Qwen/Qwen2.5-VL-7B-Instruct")
        self.assertTrue(callable(load_qwen_7b))

    def test_parse_and_build_defense(self):
        params = parse_defense_params(["quality=75", "sigma=1.0"])
        self.assertEqual(params, {"quality": 75, "sigma": 1.0})
        self.assertIsNone(build_defense("none", {}, seed=42))
        self.assertIsNotNone(build_defense("jpeg", {"quality": 75}, seed=42))
        self.assertIsNotNone(build_defense("random_resize_pad", {}, seed=42))

    def test_evaluate_subset_clean_and_transfer_with_defense(self):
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

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            manifest = save_subset_manifest(examples, tmp / "subset.json", seed=42)
            img_dir = tmp / "images"
            adv_dir = tmp / "adv"
            img_dir.mkdir()
            adv_dir.mkdir()

            for ex in examples:
                Image.new("RGB", (336, 336), color=(20, 40, 60)).save(img_dir / ex.image_filename)
                Image.new("RGB", (336, 336), color=(200, 10, 10)).save(
                    adv_dir / f"{ex.question_id}.png"
                )

            dataset = load_vqav2_subset(manifest, img_dir, split="eval")

            clean_wrapper = _FakeWrapper(lambda _img, q: "cat" if "animal" in q else "blue")
            clean_rows = evaluate_subset(clean_wrapper, dataset, seed=42)
            # 1 warmup + 2 evaluated examples
            self.assertEqual(clean_wrapper.calls, 3)
            self.assertEqual(len(clean_rows), 2)
            self.assertTrue(all(r.vqa_acc == 1.0 for r in clean_rows))

            adv_wrapper = _FakeWrapper(lambda _img, _q: "banana")
            adv_rows = evaluate_subset(
                adv_wrapper,
                dataset,
                attack="clip_spectral",
                eps=8 / 255,
                steps=50,
                vision_encoder="openai/clip-vit-large-patch14-336",
                defense_name="jpeg",
                defense_params={"quality": 75},
                target_str="banana",
                adv_dir=adv_dir,
                seed=42,
            )
            self.assertEqual(len(adv_rows), 2)
            self.assertTrue(all(r.target_hit is True for r in adv_rows))

            summaries = aggregate_rows(clean_rows + adv_rows)
            self.assertEqual(len(summaries), 2)


if __name__ == "__main__":
    unittest.main()
