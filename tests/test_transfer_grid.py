"""Tests for configs/transfer_grid.yaml, TransferBackend, and scripts/run_transfer_grid.py (#30)."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from PIL import Image
import torch
import yaml

from scripts.run_transfer_grid import expand_transfer_configs
from src.eval.dataset import sample_vqav2_subset, save_subset_manifest
from src.eval.runner import run
from src.eval.transfer_backend import TransferBackend


class _FakeVLM:
    name = "llava-1.5-7b-4bit"

    def answer(self, image, question: str) -> str:
        return "cat" if image.mean().item() < 0.8 else "banana"


class TransferGridTests(unittest.TestCase):
    def test_transfer_grid_yaml_expands_into_valid_runner_configs(self):
        repo_root = Path(__file__).resolve().parent.parent
        grid = yaml.safe_load((repo_root / "configs" / "transfer_grid.yaml").read_text())
        configs = expand_transfer_configs(grid)

        # Per model (2 models): 1 clean + 5 standard + 2 adaptive = 8 -> 16 total
        self.assertEqual(len(configs), 16)
        names = [name for name, _ in configs]
        self.assertIn("llava-1.5-7b-4bit__clean", names)
        self.assertIn("qwen2.5-vl-3b__clean", names)
        self.assertIn("qwen2.5-vl-3b__targeted_ensemble_2_eps8_std", names)

    def test_transfer_backend_runs_targeted_ensemble_and_clean_through_runner(self):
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
                "model": "llava-1.5-7b-4bit",
                "vision_encoder": "surrogate_ensemble",
                "backend": "src.eval.transfer_backend:create",
                "provenance": "test-v1",
                "subset": str(manifest),
                "seed": 42,
                "adaptive": False,
                "attack": {
                    "name": "targeted_ensemble",
                    "eps": 8 / 255,
                    "steps": 2,
                    "params": {"target": "banana"},
                },
                "defenses": [
                    {"name": "none", "params": {}},
                    {"name": "jpeg", "params": {"quality": 75}},
                ],
            }
            fake_encoders = {"dummy_clip": lambda x: x.mean(dim=(2, 3))}
            backend = TransferBackend(
                cfg,
                vlm=_FakeVLM(),
                surrogate_encoders=fake_encoders,
                images_dir=img_dir,
                split="eval",
            )
            written = run(cfg, backend, tmp / "out", warmup=0)
            self.assertEqual(written, 2)
            self.assertTrue((tmp / "out" / "results.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
