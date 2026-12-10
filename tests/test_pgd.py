"""Tests for PGD (issue #17).

Like ``tests.test_bim``, most tests patch ``loss_fn`` with a fake gradient. A
zero gradient leaves the image where it started, which exposes the random start.
"""

from pathlib import Path
import tempfile
import unittest

import torch

from src.attacks import PGD, loss_fn
from src.models.preprocess import check_linf, load_png, save_adv_png
from tests.test_bim import ScheduledLoss, _interior, _run
from tests.test_fgsm import FakeLoss, _grad, _image, _vlm
from tests.test_losses import SIDE, StubProcessor, StubVLM

EPS = 8 / 255


def _start(attack, x):
    """The random start: with a zero gradient no step moves the image."""
    return _run(attack, x, FakeLoss(torch.zeros_like(x, dtype=torch.float32)))


class TestSchedule(unittest.TestCase):
    def test_default_steps_and_alpha(self):
        for eps, alpha in ((2, 0.25), (4, 0.5), (8, 1.0)):
            with self.subTest(eps=eps):
                attack = PGD(_vlm(), eps / 255)
                self.assertEqual((attack.steps, attack.name), (20, "pgd"))
                self.assertAlmostEqual(attack.alpha * 255, alpha)
        self.assertAlmostEqual(PGD(_vlm(), EPS, steps=50).alpha * 255, 0.4)

    def test_config(self):
        attack = PGD(_vlm(), EPS, mode="targeted", seed=3)
        config = attack.config()
        self.assertEqual((config["name"], config["eps"], config["steps"]), ("pgd", EPS, 20))
        self.assertEqual(config["params"]["mode"], "targeted")
        self.assertEqual(config["params"]["seed"], 3)

    def test_only_a_non_default_alpha_changes_the_name(self):
        self.assertEqual(PGD(_vlm(), EPS, alpha=1 / 255).name, "pgd")  # the default at eps 8
        self.assertEqual(PGD(_vlm(), EPS, alpha=2 / 255).name, "pgd_alpha2")
        self.assertEqual(PGD(_vlm(), 2 / 255, alpha=1 / 255).name, "pgd_alpha1")
        self.assertEqual(PGD.name, "pgd")

    def test_parameter_validation(self):
        bad = [{"eps": -1 / 255}, {"eps": 8}, {"eps": True}, {"eps": "8/255"},
               {"steps": 0}, {"steps": 2.0}, {"alpha": -0.1}, {"alpha": 2},
               {"mode": "x"}, {"seed": 1.5}, {"seed": True}, {"seed": None}]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    PGD(_vlm(), **{"eps": EPS, **kwargs})


class TestRandomStart(unittest.TestCase):
    def test_spread_over_the_eps_ball(self):
        x = _interior()
        for eps in (2 / 255, 8 / 255):
            with self.subTest(eps=eps * 255):
                delta = (_start(PGD(_vlm(), eps), x) - x) / eps
                self.assertLessEqual(delta.abs().max().item(), 1 + 1e-4)
                self.assertLess(delta.min().item(), -0.9)
                self.assertGreater(delta.max().item(), 0.9)
                self.assertLess(delta.mean().abs().item(), 0.1)

    def test_clipped_to_pixel_range(self):
        for value in (0.0, 1.0):
            with self.subTest(value=value):
                x = torch.full((1, 3, SIDE, SIDE), value)
                start = _start(PGD(_vlm(), EPS), x)
                self.assertGreaterEqual(start.min().item(), 0.0)
                self.assertLessEqual(start.max().item(), 1.0)

    def test_depends_only_on_the_seed(self):
        x = _interior()
        attack = PGD(_vlm(), EPS, seed=5)
        first = _start(attack, x)
        _start(attack, _interior(1))  # another image in between
        torch.manual_seed(123)  # and unrelated use of the global generator
        torch.rand(10)
        self.assertTrue(torch.equal(_start(attack, x), first))
        self.assertTrue(torch.equal(_start(PGD(_vlm(), EPS, seed=5), x), first))
        self.assertFalse(torch.equal(_start(PGD(_vlm(), EPS, seed=6), x), first))

    def test_first_gradient_is_taken_at_the_start(self):
        x = _interior()
        fake = FakeLoss(torch.zeros_like(x))
        start = _run(PGD(_vlm(), EPS), x, fake)
        self.assertTrue(torch.equal(fake.calls[0]["x"], start))
        self.assertFalse(torch.equal(start, x))


class TestPGDSteps(unittest.TestCase):
    def test_constant_gradient_saturates_at_eps_from_any_start(self):
        x, grad = _interior(), _grad()
        for eps in (2 / 255, 4 / 255, 8 / 255):
            with self.subTest(eps=eps * 255):
                x_adv = _run(PGD(_vlm(), eps), x, FakeLoss(grad))
                moved = grad.sign() != 0
                torch.testing.assert_close(x_adv[moved], (x + eps * grad.sign())[moved])

    def test_projects_after_every_step(self):
        # 20 steps up saturate at +eps; 4 steps down of 1/255 then leave +4/255.
        x, grad = _interior(), _grad()
        fake = ScheduledLoss([grad] * 20 + [-grad] * 4)
        x_adv = _run(PGD(_vlm(), EPS, alpha=1 / 255, steps=24), x, fake)
        moved = grad.sign() != 0
        torch.testing.assert_close(x_adv[moved], (x + 4 / 255 * grad.sign())[moved])

    def test_one_logged_loss_per_step(self):
        attack = PGD(_vlm(), EPS)
        for seed in (0, 1):
            fake = ScheduledLoss([_grad()] * 20)
            _run(attack, _image(seed), fake)
            self.assertEqual(len(fake.calls), 20)
            self.assertEqual(attack.losses, [float(i) for i in range(20)])

    def test_budget_survives_the_png_round_trip(self):
        g = torch.Generator().manual_seed(0)
        x = torch.randint(0, 256, (1, 3, SIDE, SIDE), generator=g).float() / 255
        x[..., :4], x[..., -4:] = 0.0, 1.0
        with tempfile.TemporaryDirectory() as tmp:
            for eps in (2 / 255, 4 / 255, 8 / 255):
                with self.subTest(eps=eps * 255):
                    grads = [_grad(seed) for seed in range(20)]
                    x_adv = _run(PGD(_vlm(), eps), x, ScheduledLoss(grads))
                    self.assertLessEqual((x_adv - x).abs().max().item(), eps + 1e-7)
                    path = Path(tmp) / "adv.png"
                    save_adv_png(x_adv, path)
                    self.assertLessEqual(check_linf(load_png(path), x[0], eps), eps * 255 + 1e-3)

    def test_output_contract_and_no_mutation(self):
        for dtype in (torch.float32, torch.float64, torch.bfloat16):
            with self.subTest(dtype=dtype):
                x = _image(dtype=dtype).requires_grad_(dtype != torch.bfloat16)
                before = x.detach().clone()
                x_adv = _run(PGD(_vlm(), EPS), x, FakeLoss(_grad()))
                self.assertEqual((x_adv.shape, x_adv.dtype, x_adv.device),
                                 (x.shape, x.dtype, x.device))
                self.assertFalse(x_adv.requires_grad)
                self.assertIsNone(x.grad)
                self.assertTrue(torch.equal(x.detach(), before))

    def test_eps_zero_returns_copy_without_model_call(self):
        x = _image()
        fake = FakeLoss(_grad())
        x_adv = _run(PGD(_vlm(), 0.0), x, fake)
        self.assertEqual(fake.calls, [])
        self.assertTrue(torch.equal(x_adv, x))
        self.assertIsNot(x_adv, x)


class TestPGDWithStubModel(unittest.TestCase):
    """Real ``loss_fn`` and autograd on the CPU stand-ins (no transformers)."""

    def test_raises_objective_in_both_modes(self):
        for mode in ("untargeted", "targeted"):
            with self.subTest(mode=mode):
                vlm = StubVLM("dog")
                vlm.processor = StubProcessor()
                x = _image(dtype=torch.float64) * 0.8 + 0.1
                eps = 4e-3
                attack = PGD(vlm, eps, mode=mode)
                x_adv = attack.run(x, "What is it?", "dog")
                self.assertEqual(len(attack.losses), 20)
                after, _ = loss_fn(vlm.model, vlm.processor, x_adv.requires_grad_(True),
                                   "What is it?", "dog", mode)
                self.assertGreater(after, attack.losses[0])
                self.assertLessEqual((x_adv - x).abs().max().item(), eps + 1e-12)
                self.assertFalse(vlm.model.training)


if __name__ == "__main__":
    unittest.main()
