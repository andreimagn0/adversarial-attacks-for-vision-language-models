"""Tests for VQA v2 subset sampling, manifest I/O, and loader (Issue #3)."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from PIL import Image

from src.eval import (
    VQAv2Subset,
    coco_val2014_filename,
    coco_val2014_url,
    load_subset_manifest,
    load_vqav2_subset,
    sample_vqav2_subset,
    save_subset_manifest,
)


def _synthetic_vqa_payloads(n: int = 20):
    questions = []
    annotations = []
    for idx in range(n):
        qid = 1000 + idx
        img_id = 500 + (idx // 2)
        questions.append(
            {
                "image_id": img_id,
                "question_id": qid,
                "question": f"What is item {idx}?",
            }
        )
        annotations.append(
            {
                "image_id": img_id,
                "question_id": qid,
                "answers": [{"answer": f"ans_{k}"} for k in range(10)],
            }
        )
    return {"questions": questions}, {"annotations": annotations}


class VQAv2SubsetTests(unittest.TestCase):
    def test_sample_is_deterministic_and_disjoint(self):
        q_payload, a_payload = _synthetic_vqa_payloads(20)
        ex1 = sample_vqav2_subset(q_payload, a_payload, n_eval=10, n_dev=5, seed=42)
        ex2 = sample_vqav2_subset(q_payload, a_payload, n_eval=10, n_dev=5, seed=42)
        self.assertEqual(ex1, ex2)

        dev_qids = {e.question_id for e in ex1 if e.split == "dev"}
        eval_qids = {e.question_id for e in ex1 if e.split == "eval"}
        self.assertEqual(len(dev_qids), 5)
        self.assertEqual(len(eval_qids), 10)
        self.assertTrue(dev_qids.isdisjoint(eval_qids))
        for e in ex1:
            self.assertEqual(len(e.answers), 10)

    def test_coco_filename_and_url_formatting(self):
        self.assertEqual(coco_val2014_filename(42), "COCO_val2014_000000000042.jpg")
        self.assertEqual(
            coco_val2014_url(42),
            "https://s3.amazonaws.com/images.cocodataset.org/val2014/COCO_val2014_000000000042.jpg",
        )

    def test_manifest_round_trip_and_loader_returns_image_question_answers(self):
        q_payload, a_payload = _synthetic_vqa_payloads(12)
        examples = sample_vqav2_subset(q_payload, a_payload, n_eval=6, n_dev=3, seed=7)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            manifest = save_subset_manifest(examples, tmp / "subset_vqav2.json", seed=7)
            images_dir = tmp / "images"
            images_dir.mkdir()

            for ex in examples:
                img_path = images_dir / ex.image_filename
                if not img_path.exists():
                    Image.new("RGB", (32, 24), color=(10, 20, 30)).save(img_path)

            loaded_dev = load_subset_manifest(manifest, split="dev")
            self.assertEqual(len(loaded_dev), 3)

            loader = load_vqav2_subset(manifest, images_dir, split="eval")
            self.assertIsInstance(loader, VQAv2Subset)
            self.assertEqual(len(loader), 6)

            image, question, answers = loader[0]
            self.assertIsInstance(image, Image.Image)
            self.assertEqual(image.mode, "RGB")
            self.assertEqual(image.size, (32, 24))
            self.assertIsInstance(question, str)
            self.assertEqual(len(answers), 10)

    def test_limit_and_missing_images(self):
        q_payload, a_payload = _synthetic_vqa_payloads(12)
        examples = sample_vqav2_subset(q_payload, a_payload, n_eval=6, n_dev=4, seed=7)
        dev = [ex for ex in examples if ex.split == "dev"]

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            manifest = save_subset_manifest(examples, tmp / "subset_vqav2.json", seed=7)
            images_dir = tmp / "images"
            images_dir.mkdir()

            first_two = load_vqav2_subset(manifest, images_dir, split="dev", limit=2)
            self.assertEqual(
                [first_two.get_metadata(i).question_id for i in range(len(first_two))],
                [ex.question_id for ex in dev[:2]],
            )
            self.assertEqual(len(load_vqav2_subset(manifest, images_dir, split="dev", limit=99)), 4)
            for bad in (0, -1):
                with self.subTest(limit=bad), self.assertRaises(ValueError):
                    load_vqav2_subset(manifest, images_dir, split="dev", limit=bad)

            expected_missing = list(dict.fromkeys(images_dir / ex.image_filename for ex in dev[:2]))
            self.assertEqual(first_two.missing_images(), expected_missing)
            Image.new("RGB", (8, 8)).save(images_dir / dev[0].image_filename)
            self.assertNotIn(images_dir / dev[0].image_filename, first_two.missing_images())

    def test_committed_subset_manifest_if_present(self):
        repo_root = Path(__file__).resolve().parent.parent
        manifest = repo_root / "data" / "subset_vqav2.json"
        if not manifest.exists():
            self.skipTest("data/subset_vqav2.json not generated yet")
        dev_examples = load_subset_manifest(manifest, split="dev")
        eval_examples = load_subset_manifest(manifest, split="eval")
        self.assertEqual(len(dev_examples), 50)
        self.assertEqual(len(eval_examples), 200)
        dev_qids = {e.question_id for e in dev_examples}
        eval_qids = {e.question_id for e in eval_examples}
        self.assertTrue(dev_qids.isdisjoint(eval_qids))
        for ex in dev_examples + eval_examples:
            self.assertEqual(len(ex.answers), 10)
            self.assertTrue(ex.question)


if __name__ == "__main__":
    unittest.main()
