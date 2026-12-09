"""Tests for configs/whitebox_grid.yaml, WhiteboxBackend, and scripts/run_whitebox_grid.py (#29)."""

from __future__ import annotations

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

        # 1 clean + 3 attacks * 3 eps + 1 adaptive = 11 runner configs
        self.assertEqual(len(configs), 11)
        names = [name for name, _ in configs]
        self.assertIn("clean", names)
        self.assertIn("fgsm_eps8_std", names)
        self.assertIn("pgd_eps8_adaptive", names)

    def test_whitebox_backend_runs_fgsm_and_clean_through_runner(self):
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


if __name__ == "__main__":
    unittest.main()
