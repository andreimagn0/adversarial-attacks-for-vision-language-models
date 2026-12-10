"""Tests for EOT-PGD through random and differentiable defenses (#28)."""

from __future__ import annotations

import copy
import unittest
from unittest.mock import patch

import torch

from src.attacks import BPDADefense, EOTPGD, PGD
from src.defenses import (
    BitDepthDefense, GaussianBlurDefense, JPEGDefense, RandomResizePadDefense,
)

EPS = 8 / 255
SHAPE = (1, 3, 28, 28)
WEIGHTS = torch.randn(SHAPE, generator=torch.Generator().manual_seed(0))


class _DummyVLM:
    model = object()
    processor = object()


class _Wrapper:
    name = "wrapper"

    def __init__(self, inner):
        self.inner = inner

    def defend(self, x):
        return self.inner.defend(x)


def _objective(defended):
    return (defended * WEIGHTS).sum()


def _fake_loss_fn(_model, _processor, x_in, _q, _a, _mode, *, defense=None):
    out = defense(x_in) if defense is not None else x_in
    obj = _objective(out)
    (grad,) = torch.autograd.grad(obj, x_in)
    return float(obj.item()), grad.detach()


def _patched():
    return patch("src.attacks.attack.loss_fn", side_effect=_fake_loss_fn)


def _per_draw_grads(defense, x, seed, k):
    """Gradients of k consecutive draws of ``defense`` reseeded with ``seed``."""
    ref = copy.deepcopy(defense)
    ref.reset_seed(seed)
    grads = []
    for _ in range(k):
        x_in = x.clone().requires_grad_(True)
        (grad,) = torch.autograd.grad(_objective(ref.defend(x_in)), x_in)
        grads.append(grad)
    return grads


class EOTGradientTests(unittest.TestCase):
    def test_gradient_is_mean_over_k_distinct_draws(self):
        x = torch.rand(SHAPE)
        defense = RandomResizePadDefense(scale_range=(0.8, 1.2), seed=99)
        attack = EOTPGD(_DummyVLM(), eps=EPS, steps=1, defense=defense, seed=3)
        self.assertEqual(attack.eot_samples, 5)

        attack._reseed()
        with _patched() as mocked:
            grad = attack.gradient(x, "q", "a")
        self.assertEqual(mocked.call_count, 5)

        draws = _per_draw_grads(defense, x, seed=3, k=5)
        self.assertFalse(all(torch.equal(draws[0], g) for g in draws[1:]))
        torch.testing.assert_close(grad, torch.stack(draws).mean(0))
        self.assertEqual(len(attack.losses), 1)  # one mean loss per step

    def test_blur_uses_its_real_gradient_with_one_sample(self):
        x = torch.rand(SHAPE)
        blur = GaussianBlurDefense(sigma=1.0)
        attack = EOTPGD(_DummyVLM(), eps=EPS, steps=1, defense=blur)
        self.assertEqual(attack.eot_samples, 1)
        with _patched() as mocked:
            grad = attack.gradient(x, "q", "a")
        self.assertEqual(mocked.call_count, 1)

        x_ref = x.clone().requires_grad_(True)
        _objective(blur.defend(x_ref)).backward()
        torch.testing.assert_close(grad, x_ref.grad)

    def test_deterministic_defense_refuses_more_samples(self):
        with self.assertRaisesRegex(ValueError, "deterministic"):
            EOTPGD(_DummyVLM(), eps=EPS, defense=GaussianBlurDefense(sigma=1.0), eot_samples=5)

    def test_float64_image_keeps_dtype(self):
        x = torch.rand(SHAPE, dtype=torch.float64)
        attack = EOTPGD(_DummyVLM(), eps=EPS, steps=2, defense=RandomResizePadDefense(), eot_samples=2)

        def _loss64(_m, _p, x_in, _q, _a, _mode, *, defense=None):
            obj = (defense(x_in) * WEIGHTS.double()).sum()
            (grad,) = torch.autograd.grad(obj, x_in)
            return float(obj.item()), grad.detach()

        with patch("src.attacks.attack.loss_fn", side_effect=_loss64):
            x_adv = attack.run(x, "q", "a")
        self.assertEqual(x_adv.dtype, torch.float64)


class EOTRunTests(unittest.TestCase):
    def _attack(self, defense, **kwargs):
        kwargs.setdefault("seed", 0)
        return EOTPGD(_DummyVLM(), eps=EPS, steps=10, defense=defense, **kwargs)

    def test_runs_steps_times_k_samples_within_budget(self):
        x = torch.full(SHAPE, 0.5)
        attack = self._attack(RandomResizePadDefense(), eot_samples=5)
        with _patched() as mocked:
            x_adv = attack.run(x, "q", "a")
        self.assertEqual(mocked.call_count, 10 * 5)
        self.assertEqual(len(attack.losses), 10)
        self.assertLessEqual((x_adv - x).abs().max().item(), EPS + 1e-6)
        self.assertGreaterEqual(x_adv.min().item(), 0.0)
        self.assertLessEqual(x_adv.max().item(), 1.0)
        self.assertGreater(attack.losses[-1], attack.losses[0])

    def test_rerun_and_label_first_give_the_same_image(self):
        x = torch.rand(SHAPE)
        attack = self._attack(RandomResizePadDefense(seed=None), eot_samples=3)
        with _patched():
            first = attack.run(x, "q", "a")
            second = attack.run(x, "q", "a")
            with patch("src.attacks.attack.untargeted_label", return_value="cat"):
                attack.label(x, "q")
            after_label = attack.run(x, "q", "a")
            other_seed = self._attack(RandomResizePadDefense(), eot_samples=3, seed=1).run(x, "q", "a")
        self.assertTrue(torch.equal(first, second))
        self.assertTrue(torch.equal(first, after_label))
        self.assertFalse(torch.equal(first, other_seed))

    def test_callers_defense_and_global_rng_are_untouched(self):
        x = torch.rand(SHAPE)
        defense = RandomResizePadDefense(seed=7)
        expected = copy.deepcopy(defense).defend(x)
        attack = self._attack(defense, eot_samples=2)
        rng_state = torch.get_rng_state()
        with _patched():
            attack.run(x, "q", "a")
        self.assertTrue(torch.equal(torch.get_rng_state(), rng_state))
        self.assertTrue(torch.equal(defense.defend(x), expected))
        self.assertEqual(defense.seed, 7)

    def test_label_is_on_the_defended_clean_image(self):
        x = torch.rand(SHAPE)
        defense = RandomResizePadDefense(scale_range=(0.8, 1.2))
        attack = self._attack(defense, seed=4)
        with patch("src.attacks.attack.untargeted_label", return_value="cat") as mocked:
            self.assertEqual(attack.label(x, "q", ["dog"]), "cat")
        ref = copy.deepcopy(defense)
        ref.reset_seed(4)
        torch.testing.assert_close(mocked.call_args.args[1], ref.defend(x))

    def test_config_records_what_ran(self):
        attack = self._attack(RandomResizePadDefense(seed=None), seed=5)
        params = attack.config()["params"]
        self.assertEqual(attack.config()["name"], "pgd")
        self.assertEqual(params["seed"], 5)
        self.assertEqual(params["eot_samples"], 5)
        self.assertEqual(params["defense"]["name"], "random_resize_pad")
        self.assertEqual(params["defense"]["params"]["seed"], 5)
        self.assertNotIn("defense_gradient", params)
        self.assertEqual(self._attack(GaussianBlurDefense(sigma=1.0)).config()["params"]["eot_samples"], 1)
        self.assertEqual(self._attack(RandomResizePadDefense(), alpha=1 / 255).name, "pgd_alpha1")

    def test_nested_random_defense_is_reseeded(self):
        x = torch.rand(SHAPE)
        attack = self._attack(_Wrapper(RandomResizePadDefense()), eot_samples=2)
        with _patched():
            first = attack.run(x, "q", "a")
            second = attack.run(x, "q", "a")
        self.assertTrue(torch.equal(first, second))


class EOTDefenseCheckTests(unittest.TestCase):
    def test_detaching_or_bpda_defenses_refused_at_construction(self):
        for defense in (JPEGDefense(quality=75), BitDepthDefense(bits=4)):
            with self.subTest(defense=type(defense).__name__):
                with self.assertRaisesRegex(ValueError, "BPDA"):
                    EOTPGD(_DummyVLM(), eps=EPS, defense=defense)
                with self.assertRaisesRegex(TypeError, "BPDAPGD"):
                    EOTPGD(_DummyVLM(), eps=EPS, defense=BPDADefense(defense))
        with self.assertRaises(TypeError):
            EOTPGD(_DummyVLM(), eps=EPS, defense=None)

    def test_bad_eot_samples_refused(self):
        for bad in (0, -1, 2.0, True, "5"):
            with self.subTest(eot_samples=bad):
                with self.assertRaises(ValueError):
                    EOTPGD(_DummyVLM(), eps=EPS, defense=RandomResizePadDefense(), eot_samples=bad)

    def test_plain_pgd_still_refuses_random_defenses(self):
        with self.assertRaisesRegex(ValueError, "EOT"):
            PGD(_DummyVLM(), eps=EPS, defense=RandomResizePadDefense())


if __name__ == "__main__":
    unittest.main()
