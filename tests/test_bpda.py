"""Tests for BPDA straight-through wrapper and PGD integration (#27)."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import torch

from src.attacks import BPDADefense, BPDAPGD, PGD, bpda_apply
from src.defenses import BitDepthDefense, GaussianBlurDefense, JPEGDefense


class _DummyVLM:
    model = object()
    processor = object()


class BPDATests(unittest.TestCase):
    def test_forward_matches_defense_and_backward_is_identity(self):
        x_base = torch.rand(2, 3, 24, 24, dtype=torch.float32)
        weights = torch.randn_like(x_base)

        for defense in (JPEGDefense(quality=75), BitDepthDefense(bits=4)):
            with self.subTest(defense=type(defense).__name__):
                x = x_base.clone().requires_grad_(True)
                y_bpda = BPDADefense(defense)(x)
                y_raw = defense.defend(x_base)
                torch.testing.assert_close(y_bpda, y_raw, rtol=0, atol=0)

                loss = (y_bpda * weights).sum()
                loss.backward()
                self.assertIsNotNone(x.grad)
                torch.testing.assert_close(x.grad, weights, rtol=0, atol=0)

    def test_bpda_apply_matches_wrapper(self):
        x = torch.rand(1, 3, 16, 16, dtype=torch.float32, requires_grad=True)
        defense = BitDepthDefense(bits=3)
        y = bpda_apply(defense, x)
        y.sum().backward()
        torch.testing.assert_close(x.grad, torch.ones_like(x), rtol=0, atol=0)

    def test_pgd_with_bpda_defense_uses_loss_fn_and_respects_budget(self):
        x = torch.full((1, 3, 28, 28), 0.55, dtype=torch.float32)
        eps = 8 / 255
        for raw_defense in (JPEGDefense(quality=75), BitDepthDefense(bits=4)):
            with self.subTest(defense=type(raw_defense).__name__):
                bpda_def = BPDADefense(raw_defense)
                attack = PGD(_DummyVLM(), eps=eps, steps=10, seed=42, defense=bpda_def)
                self.assertEqual(attack.steps, 10)
                self.assertEqual(attack.name, "pgd")

                def _fake_loss_fn(_model, _processor, x_in, _q, _a, _mode, *, defense=None):
                    out = defense(x_in) if defense is not None else x_in
                    obj = out.mean()
                    (grad,) = torch.autograd.grad(obj, x_in)
                    return float(obj.item()), grad.detach()

                with patch("src.attacks.attack.loss_fn", side_effect=_fake_loss_fn) as mocked:
                    x_adv = attack.run(x, "What color?", "red")

                self.assertEqual(mocked.call_count, 10)
                self.assertEqual(len(attack.losses), 10)
                self.assertGreaterEqual(x_adv.min().item(), 0.0)
                self.assertLessEqual(x_adv.max().item(), 1.0)
                self.assertLessEqual((x_adv - x).abs().max().item(), eps + 1e-6)
                self.assertGreater(
                    raw_defense.defend(x_adv).mean().item(),
                    raw_defense.defend(x).mean().item(),
                )

    def test_validation_rejects_invalid_defense(self):
        with self.assertRaises(TypeError):
            BPDADefense(object())

    def test_rejects_a_defense_that_changes_the_layout(self):
        class _Crop:
            def defend(self, x):
                return x[..., :8, :8]

        x = torch.rand(1, 3, 16, 16, requires_grad=True)
        with self.assertRaisesRegex(ValueError, "shape"):
            BPDADefense(_Crop())(x)

    def test_untargeted_label_uses_the_defended_clean_image(self):
        seen = []

        def _fake_label(vlm, image, question, human_answers=None):
            seen.append(image)
            return "dog"

        x = torch.rand(1, 3, 16, 16)
        bits = BitDepthDefense(bits=3)
        with patch("src.attacks.attack.untargeted_label", side_effect=_fake_label):
            self.assertEqual(BPDAPGD(_DummyVLM(), eps=8 / 255, defense=bits).label(x, "q"), "dog")
            PGD(_DummyVLM(), eps=8 / 255).label(x, "q")
        torch.testing.assert_close(seen[0], bits.defend(x), rtol=0, atol=0)
        self.assertFalse(seen[0].requires_grad)
        self.assertIs(seen[1], x)

    def test_bpda_pgd_wraps_the_raw_defense(self):
        jpeg = JPEGDefense(quality=75)
        attack = BPDAPGD(_DummyVLM(), eps=8 / 255, steps=10, seed=3, defense=jpeg)
        self.assertIsInstance(attack, PGD)
        self.assertIsInstance(attack.defense, BPDADefense)
        self.assertIs(attack.defense.defense, jpeg)
        self.assertEqual((attack.name, attack.steps, attack.seed), ("pgd", 10, 3))
        with self.assertRaises(TypeError):
            BPDAPGD(_DummyVLM(), eps=8 / 255, defense=BPDADefense(jpeg))
        with self.assertRaises(TypeError):
            BPDAPGD(_DummyVLM(), eps=8 / 255)  # defense is required

    def test_config_records_the_defense(self):
        self.assertNotIn("defense", PGD(_DummyVLM(), eps=8 / 255).config()["params"])
        cases = (
            (BPDAPGD(_DummyVLM(), eps=8 / 255, defense=JPEGDefense(quality=50)),
             {"name": "JPEGDefense", "params": {"quality": 50}, "gradient": "bpda"}),
            (BPDAPGD(_DummyVLM(), eps=8 / 255, defense=BitDepthDefense(bits=3)),
             {"name": "BitDepthDefense", "params": {"bits": 3}, "gradient": "bpda"}),
            (PGD(_DummyVLM(), eps=8 / 255, defense=GaussianBlurDefense(sigma=1.5)),
             {"name": "GaussianBlurDefense", "params": {"sigma": 1.5, "kernel_size": 11}}),
        )
        for attack, expected in cases:
            with self.subTest(defense=expected["name"]):
                self.assertEqual(attack.config()["params"]["defense"], expected)


if __name__ == "__main__":
    unittest.main()
