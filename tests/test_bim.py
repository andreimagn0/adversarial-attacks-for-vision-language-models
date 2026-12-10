"""Tests for BIM (issue #16).

Like ``tests.test_fgsm``, most tests patch ``loss_fn`` with a fake gradient, so
they need no model; ``TestBIMWithStubModel`` runs the real ``loss_fn`` on the
CPU stand-ins from ``tests.test_losses``.
"""

import unittest
from unittest import mock

import torch

from src.attacks import BIM, kurakin_steps, loss_fn
from tests.test_fgsm import FakeLoss, _grad, _image, _vlm
from tests.test_losses import SIDE, StubProcessor, StubVLM

EPS = 8 / 255
ALPHA = 1 / 255


class ScheduledLoss(FakeLoss):
    """Returns ``grads[i]`` on the i-th call and loss ``i``."""

    def __init__(self, grads):
        super().__init__(grads[0])
        self.grads = grads

    def __call__(self, model, processor, x, question, answer, mode):
        self.grad = self.grads[len(self.calls)]
        self.loss = float(len(self.calls))
        return super().__call__(model, processor, x, question, answer, mode)


def _run(attack, x, fake, question="What is it?", answer="dog"):
    with mock.patch("src.attacks.attack.loss_fn", fake):
        return attack.run(x, question, answer)


def _interior(seed=0):
    """8-bit image with every pixel at least 16/255 from 0 and 1: no [0, 1] clipping."""
    g = torch.Generator().manual_seed(seed)
    return torch.randint(16, 240, (1, 3, SIDE, SIDE), generator=g).float() / 255


class TestSchedule(unittest.TestCase):
    def test_kurakin_steps(self):
        self.assertEqual([kurakin_steps(e / 255) for e in (1, 2, 4, 8, 16, 32)],
                         [1, 2, 5, 10, 20, 36])
        self.assertEqual(kurakin_steps(0.0), 1)

    def test_defaults_and_config(self):
        for eps, steps in ((2, 2), (4, 5), (8, 10)):
            with self.subTest(eps=eps):
                attack = BIM(_vlm(), eps / 255)
                self.assertEqual((attack.alpha, attack.steps, attack.name),
                                 (ALPHA, steps, "bim"))
        attack = BIM(_vlm(), EPS, mode="targeted")
        self.assertEqual(attack.config(), {
            "name": "bim", "eps": EPS, "steps": 10,
            "params": {"alpha": ALPHA, "mode": "targeted"},
        })
        self.assertEqual(repr(attack), "BIM(eps=8/255, alpha=1/255, steps=10, mode='targeted')")

    def test_overrides_and_alpha_in_name(self):
        attack = BIM(_vlm(), EPS, alpha=0.5 / 255, steps=20)
        self.assertEqual((attack.steps, attack.name), (20, "bim_alpha0.5"))
        self.assertEqual(BIM(_vlm(), EPS, alpha=2 / 255).name, "bim_alpha2")
        self.assertEqual(BIM.name, "bim")  # the class default is untouched

    def test_default_steps_scale_up_for_small_alpha(self):
        for eps, alpha, steps in ((8, 0.5, 20), (2, 0.5, 4), (4, 0.3, 17), (8, 2, 10), (2, 2, 2)):
            with self.subTest(eps=eps, alpha=alpha):
                attack = BIM(_vlm(), eps / 255, alpha=alpha / 255)
                self.assertEqual(attack.steps, steps)

    def test_parameter_validation(self):
        bad = [{"eps": -1 / 255}, {"eps": 8}, {"eps": True}, {"eps": "8/255"},
               {"steps": 0}, {"steps": 2.0}, {"alpha": -0.1}, {"alpha": 2}, {"mode": "x"}]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    BIM(_vlm(), **{"eps": EPS, **kwargs})


class TestBIMSteps(unittest.TestCase):
    def test_constant_gradient_saturates_at_eps(self):
        x, grad = _interior(), _grad()
        for eps, steps in ((2, 2), (4, 5), (8, 10), (8, 3)):
            with self.subTest(eps=eps, steps=steps):
                attack = BIM(_vlm(), eps / 255, steps=steps)
                x_adv = _run(attack, x, FakeLoss(grad))
                moved = min(steps, eps) / 255
                torch.testing.assert_close(x_adv, x + moved * grad.sign())
                self.assertEqual(x_adv[0, 0, 0, 0].item(), x[0, 0, 0, 0].item())

    def test_projects_after_every_step(self):
        # 10 steps up then 2 down at eps 8: projecting each step leaves +6/255.
        # Projecting only at the end would give +8/255.
        x, grad = _interior(), _grad()
        fake = ScheduledLoss([grad] * 10 + [-grad] * 2)
        x_adv = _run(BIM(_vlm(), EPS, steps=12), x, fake)
        torch.testing.assert_close(x_adv, x + 6 / 255 * grad.sign())

    def test_each_call_sees_current_iterate(self):
        x, grad = _interior(), _grad()
        vlm = _vlm()
        for mode in ("untargeted", "targeted"):
            with self.subTest(mode=mode):
                attack = BIM(vlm, EPS, mode=mode)
                fake = ScheduledLoss([grad] * attack.steps)
                _run(attack, x, fake, answer="banana")
                self.assertEqual(len(fake.calls), 10)
                for i, call in enumerate(fake.calls):
                    self.assertIs(call["model"], vlm.model)
                    self.assertIs(call["processor"], vlm.processor)
                    self.assertTrue(call["requires_grad"])
                    self.assertEqual((call["question"], call["answer"], call["mode"]),
                                     ("What is it?", "banana", mode))
                    torch.testing.assert_close(call["x"], x + min(i, 8) / 255 * grad.sign())
                self.assertEqual(attack.losses, [float(i) for i in range(10)])

    def test_losses_reset_each_run(self):
        attack = BIM(_vlm(), 4 / 255)
        _run(attack, _image(), FakeLoss(_grad()))
        _run(attack, _image(1), FakeLoss(_grad()))
        self.assertEqual(attack.losses, [1.5] * 5)

    def test_budget_and_range(self):
        x = torch.cat([torch.zeros(1, 3, SIDE, 8), _image()[..., 8:]], dim=-1)
        x[..., -4:] = 1.0
        for eps in (2 / 255, 4 / 255, 8 / 255):
            with self.subTest(eps=eps * 255):
                grads = [_grad(seed) for seed in range(kurakin_steps(eps))]
                x_adv = _run(BIM(_vlm(), eps), x, ScheduledLoss(grads))
                self.assertLessEqual((x_adv - x).abs().max().item(), eps + 1e-7)
                self.assertGreaterEqual(x_adv.min().item(), 0.0)
                self.assertLessEqual(x_adv.max().item(), 1.0)

    def test_stays_on_8bit_grid(self):
        x = torch.randint(0, 256, (1, 3, SIDE, SIDE)).float() / 255
        grads = [_grad(seed) for seed in range(10)]
        x_adv = _run(BIM(_vlm(), EPS), x, ScheduledLoss(grads))
        torch.testing.assert_close(x_adv, (x_adv * 255).round() / 255, atol=1e-6, rtol=0)

    def test_output_contract_and_no_mutation(self):
        for dtype in (torch.float32, torch.float64, torch.bfloat16):
            with self.subTest(dtype=dtype):
                x = _image(dtype=dtype).requires_grad_(dtype != torch.bfloat16)
                before = x.detach().clone()
                x_adv = _run(BIM(_vlm(), EPS), x, FakeLoss(_grad()))
                self.assertEqual((x_adv.shape, x_adv.dtype, x_adv.device),
                                 (x.shape, x.dtype, x.device))
                self.assertFalse(x_adv.requires_grad)
                self.assertIsNone(x.grad)
                self.assertTrue(torch.equal(x.detach(), before))

    def test_eps_zero_returns_copy_without_model_call(self):
        x = _image()
        fake = FakeLoss(_grad())
        x_adv = _run(BIM(_vlm(), 0.0), x, fake)
        self.assertEqual(fake.calls, [])
        self.assertTrue(torch.equal(x_adv, x))
        self.assertIsNot(x_adv, x)


class TestBIMWithStubModel(unittest.TestCase):
    """Real ``loss_fn`` and autograd on the CPU stand-ins (no transformers)."""

    def test_raises_objective_in_both_modes(self):
        for mode in ("untargeted", "targeted"):
            with self.subTest(mode=mode):
                vlm = StubVLM("dog")
                vlm.processor = StubProcessor()
                x = _image(dtype=torch.float64) * 0.8 + 0.1
                eps = 4e-3
                attack = BIM(vlm, eps, alpha=1e-3, steps=4, mode=mode)
                x_adv = attack.run(x, "What is it?", "dog")
                self.assertEqual(len(attack.losses), 4)
                after, _ = loss_fn(vlm.model, vlm.processor, x_adv.requires_grad_(True),
                                   "What is it?", "dog", mode)
                self.assertGreater(after, attack.losses[0])
                self.assertLessEqual((x_adv - x).abs().max().item(), eps + 1e-12)
                self.assertFalse(vlm.model.training)


if __name__ == "__main__":
    unittest.main()
