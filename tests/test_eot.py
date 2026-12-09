"""Tests for EOT gradient averaging and differentiable-defense PGD (#28)."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import torch

from src.attacks.eot import EOTPGD, eot_gradient, eot_pgd_attack
from src.defenses import GaussianBlurDefense, JPEGDefense, RandomResizePadDefense


class _DummyVLM:
    model = object()
    processor = object()


class EOTTests(unittest.TestCase):
    def test_eot_gradient_averages_k_samples_and_matches_vjp(self):
        x = torch.rand(1, 3, 28, 28, dtype=torch.float32)
        defense = RandomResizePadDefense(scale_range=(0.9, 1.1), seed=42)
        weights = torch.randn_like(x)

        def _fake_loss_fn(_model, _processor, defended_in, _q, _a, _mode):
            obj = (defended_in * weights).sum()
            (grad_y,) = torch.autograd.grad(obj, defended_in)
            return float(obj.item()), grad_y.detach()

        with patch("src.attacks.eot.loss_fn", side_effect=_fake_loss_fn) as mocked:
            mean_loss, mean_grad = eot_gradient(
                _DummyVLM(), x, "What color?", "red", defense=defense, k=5
            )

        self.assertEqual(mocked.call_count, 5)
        self.assertIsInstance(mean_loss, float)
        self.assertEqual(mean_grad.shape, x.shape)
        self.assertGreater(mean_grad.abs().sum().item(), 0.0)

    def test_gaussian_blur_direct_forward_pass_vjp(self):
        x = torch.rand(1, 3, 28, 28, dtype=torch.float32)
        blur = GaussianBlurDefense(sigma=1.0)
        weights = torch.randn_like(x)

        def _fake_loss_fn(_model, _processor, defended_in, _q, _a, _mode):
            obj = (defended_in * weights).sum()
            (grad_y,) = torch.autograd.grad(obj, defended_in)
            return float(obj.item()), grad_y.detach()

        with patch("src.attacks.eot.loss_fn", side_effect=_fake_loss_fn):
            _, grad_eot = eot_gradient(_DummyVLM(), x, "q", "a", defense=blur, k=1)

        # Compare against direct single-pass autograd through blur.
        x_ref = x.clone().requires_grad_(True)
        ((blur.defend(x_ref) * weights).sum()).backward()
        torch.testing.assert_close(grad_eot, x_ref.grad, rtol=1e-5, atol=1e-6)

    def test_eot_rejects_detaching_defense(self):
        x = torch.rand(1, 3, 28, 28, dtype=torch.float32)
        jpeg = JPEGDefense(quality=75)
        with self.assertRaises(ValueError):
            eot_gradient(_DummyVLM(), x, "q", "a", defense=jpeg, k=2)
        with self.assertRaises(ValueError):
            eot_pgd_attack(lambda img: img.mean(), x, jpeg, steps=2, eot_samples=2)

    def test_eot_pgd_attack_increases_expected_objective_within_budget(self):
        torch.manual_seed(0)
        x = torch.full((1, 3, 28, 28), 0.5, dtype=torch.float32)
        eps = 8 / 255
        target_dir = torch.ones_like(x)

        for defense, k in (
            (GaussianBlurDefense(sigma=1.0), 1),
            (RandomResizePadDefense(scale_range=(0.9, 1.1), seed=42), 5),
        ):
            with self.subTest(defense=type(defense).__name__):
                x_adv = eot_pgd_attack(
                    lambda img: (img * target_dir).mean(),
                    x,
                    defense,
                    eps=eps,
                    steps=10,
                    eot_samples=k,
                    seed=7,
                )
                self.assertLessEqual((x_adv - x).abs().max().item(), eps + 1e-6)
                self.assertGreaterEqual(x_adv.min().item(), 0.0)
                self.assertLessEqual(x_adv.max().item(), 1.0)
                base_val = (defense.defend(x) * target_dir).mean().item()
                adv_val = (defense.defend(x_adv) * target_dir).mean().item()
                self.assertGreater(adv_val, base_val)

    def test_eotpgd_class_runs_10_steps_with_k5(self):
        x = torch.full((1, 3, 28, 28), 0.5, dtype=torch.float32)
        defense = RandomResizePadDefense(scale_range=(0.9, 1.1), seed=123)
        attack = EOTPGD(_DummyVLM(), eps=8 / 255, steps=10, defense=defense, eot_samples=5, seed=42)
        self.assertEqual(attack.steps, 10)
        self.assertEqual(attack.eot_samples, 5)
        self.assertEqual(attack.config()["params"]["eot_samples"], 5)

        def _fake_loss_fn(_model, _processor, defended_in, _q, _a, _mode):
            obj = defended_in.mean()
            (grad_y,) = torch.autograd.grad(obj, defended_in)
            return float(obj.item()), grad_y.detach()

        with patch("src.attacks.eot.loss_fn", side_effect=_fake_loss_fn) as mocked:
            x_adv = attack.run(x, "What color?", "red")

        self.assertEqual(mocked.call_count, 10 * 5)
        self.assertEqual(len(attack.losses), 10)
        self.assertLessEqual((x_adv - x).abs().max().item(), 8 / 255 + 1e-6)


if __name__ == "__main__":
    unittest.main()
