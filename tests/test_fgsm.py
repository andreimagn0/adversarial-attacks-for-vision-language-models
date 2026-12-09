"""Tests for the shared Attack interface and FGSM (issue #15).

Most tests patch ``loss_fn`` with a fake that returns a fixed gradient, so they
need no autograd and no model. ``TestFGSMWithStubModel`` runs the real
``loss_fn`` on the CPU stand-ins from ``tests.test_losses``.
"""

import types
import unittest
from unittest import mock

import torch

from src.attacks import FGSM, TARGET_STRING, Attack, loss_fn
from src.attacks.losses import untargeted_label
from tests.test_losses import SIDE, StubProcessor, StubVLM

EPS = 8 / 255


class FakeLoss:
    """Stands in for ``loss_fn``: records calls, returns a fixed gradient."""

    def __init__(self, grad, loss=1.5):
        self.grad = grad
        self.loss = loss
        self.calls = []

    def __call__(self, model, processor, x, question, answer, mode):
        self.calls.append(dict(model=model, processor=processor, x=x.detach().clone(),
                               requires_grad=x.requires_grad, question=question,
                               answer=answer, mode=mode))
        return self.loss, self.grad.to(dtype=x.dtype, device=x.device)


def _vlm():
    return types.SimpleNamespace(model=object(), processor=object())


def _image(seed=0, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(1, 3, SIDE, SIDE, generator=g).to(dtype)


def _grad(seed=1):
    g = torch.Generator().manual_seed(seed)
    grad = torch.randn(1, 3, SIDE, SIDE, generator=g)
    grad[0, 0, 0, 0] = 0.0  # sign(0) = 0: that pixel must not move
    return grad


def _run(attack, x, grad, question="What is it?", answer="dog"):
    fake = FakeLoss(grad)
    with mock.patch("src.attacks.attack.loss_fn", fake):
        x_adv = attack.run(x, question, answer)
    return x_adv, fake


class TestFGSMStep(unittest.TestCase):
    def test_matches_formula(self):
        x, grad = _image(), _grad()
        x_adv, _ = _run(FGSM(_vlm(), EPS), x, grad)
        expected = (x + EPS * grad.sign()).clamp(0, 1)
        torch.testing.assert_close(x_adv, expected)
        self.assertEqual(x_adv[0, 0, 0, 0].item(), x[0, 0, 0, 0].item())

    def test_budget_and_range(self):
        # Pixels near 0 and 1 get clipped, so the change can be below eps there.
        x = torch.cat([torch.zeros(1, 3, SIDE, 8), _image()[..., 8:]], dim=-1)
        x[..., -4:] = 1.0
        for eps in (2 / 255, 4 / 255, 8 / 255):
            with self.subTest(eps=eps * 255):
                x_adv, _ = _run(FGSM(_vlm(), eps), x, _grad())
                self.assertLessEqual((x_adv - x).abs().max().item(), eps + 1e-7)
                self.assertGreaterEqual(x_adv.min().item(), 0.0)
                self.assertLessEqual(x_adv.max().item(), 1.0)

    def test_stays_on_8bit_grid(self):
        # Clean images are uint8/255 and eps is k/255, so x_adv quantizes losslessly.
        x = torch.randint(0, 256, (1, 3, SIDE, SIDE)).float() / 255
        x_adv, _ = _run(FGSM(_vlm(), EPS), x, _grad())
        torch.testing.assert_close(x_adv, (x_adv * 255).round() / 255, atol=1e-6, rtol=0)

    def test_output_contract_and_no_mutation(self):
        for dtype in (torch.float32, torch.float64, torch.bfloat16):
            with self.subTest(dtype=dtype):
                x = _image(dtype=dtype)
                before = x.clone()
                x_adv, _ = _run(FGSM(_vlm(), EPS), x, _grad())
                self.assertEqual((x_adv.shape, x_adv.dtype, x_adv.device),
                                 (x.shape, x.dtype, x.device))
                self.assertFalse(x_adv.requires_grad)
                self.assertTrue(torch.equal(x, before))

    def test_input_with_requires_grad_is_untouched(self):
        x = _image().requires_grad_(True)
        x_adv, _ = _run(FGSM(_vlm(), EPS), x, _grad())
        self.assertIsNone(x.grad)
        self.assertFalse(x_adv.requires_grad)

    def test_calls_loss_once_with_mode_and_answer(self):
        vlm = _vlm()
        for mode in ("untargeted", "targeted"):
            with self.subTest(mode=mode):
                x = _image()
                attack = FGSM(vlm, EPS, mode=mode)
                _, fake = _run(attack, x, _grad(), answer="banana")
                (call,) = fake.calls
                self.assertIs(call["model"], vlm.model)
                self.assertIs(call["processor"], vlm.processor)
                self.assertTrue(call["requires_grad"])
                self.assertTrue(torch.equal(call["x"], x))
                self.assertEqual((call["question"], call["answer"], call["mode"]),
                                 ("What is it?", "banana", mode))
                self.assertEqual(attack.losses, [1.5])

    def test_both_modes_ascend(self):
        # loss_fn already negates CE in targeted mode, so the step is the same.
        x, grad = _image(), _grad()
        up, _ = _run(FGSM(_vlm(), EPS, mode="untargeted"), x, grad)
        down, _ = _run(FGSM(_vlm(), EPS, mode="targeted"), x, grad)
        torch.testing.assert_close(up, down)

    def test_eps_zero_returns_copy_without_model_call(self):
        x = _image()
        x_adv, fake = _run(FGSM(_vlm(), 0.0), x, _grad())
        self.assertEqual(fake.calls, [])
        self.assertTrue(torch.equal(x_adv, x))
        self.assertIsNot(x_adv, x)

    def test_losses_reset_each_run(self):
        attack = FGSM(_vlm(), EPS)
        _run(attack, _image(), _grad())
        _run(attack, _image(1), _grad())
        self.assertEqual(attack.losses, [1.5])


class TestAttackInterface(unittest.TestCase):
    def test_fgsm_parameters_and_config(self):
        attack = FGSM(_vlm(), EPS, mode="targeted")
        self.assertEqual((attack.eps, attack.alpha, attack.steps), (EPS, EPS, 1))
        self.assertEqual(attack.config(), {
            "name": "fgsm", "eps": EPS, "steps": 1,
            "params": {"alpha": EPS, "mode": "targeted"},
        })
        self.assertEqual(repr(attack), "FGSM(eps=8/255, alpha=8/255, steps=1, mode='targeted')")

    def test_base_class_is_abstract(self):
        with self.assertRaises(TypeError):
            Attack(_vlm(), EPS)

    def test_alpha_defaults_to_eps(self):
        class Dummy(Attack):
            def run(self, x, question, answer):
                return x

        self.assertEqual(Dummy(_vlm(), EPS).alpha, EPS)
        dummy = Dummy(_vlm(), EPS, alpha=1 / 255, steps=10)
        self.assertEqual((dummy.alpha, dummy.steps), (1 / 255, 10))

    def test_project(self):
        class Dummy(Attack):
            def run(self, x, question, answer):
                return x

        x = torch.tensor([0.0, 0.5, 1.0, 0.5]).reshape(1, 1, 1, 4)
        far = torch.tensor([-1.0, 0.9, 2.0, 0.1]).reshape(1, 1, 1, 4)
        out = Dummy(_vlm(), 0.1).project(far, x)
        torch.testing.assert_close(out, torch.tensor([0.0, 0.6, 1.0, 0.4]).reshape(1, 1, 1, 4))

    def test_parameter_validation(self):
        bad = [
            {"eps": -1 / 255}, {"eps": 8}, {"eps": True}, {"eps": "8/255"},
            {"mode": "other"},
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    FGSM(_vlm(), **{"eps": EPS, **kwargs})

        class Dummy(Attack):
            def run(self, x, question, answer):
                return x

        for kwargs in ({"steps": 0}, {"steps": 2.0}, {"steps": True}, {"alpha": -0.1}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    Dummy(_vlm(), EPS, **kwargs)

    def test_input_validation(self):
        attack = FGSM(_vlm(), EPS)
        good = _image()
        bad = [
            (TypeError, good.numpy()),
            (ValueError, good[0]),
            (ValueError, good.repeat(2, 1, 1, 1)),
            (ValueError, good[:, :1]),
            (TypeError, (good * 255).to(torch.uint8)),
            (ValueError, good + 1),
            (ValueError, good * float("nan")),
        ]
        for error, x in bad:
            with self.subTest(error=error.__name__, shape=getattr(x, "shape", None)):
                with self.assertRaises(error):
                    _run(attack, x, _grad())

    def test_label_by_mode(self):
        vlm = StubVLM("Dog")
        x = _image()
        self.assertEqual(FGSM(vlm, EPS, mode="targeted").label(x, "q"), TARGET_STRING)
        self.assertEqual(vlm.calls, [])  # targeted label needs no generation
        self.assertEqual(FGSM(vlm, EPS).label(x, "q", ["dog"] * 10), "Dog")
        self.assertIs(vlm.calls[0][0], x)
        empty = StubVLM("")
        self.assertEqual(
            FGSM(empty, EPS).label(x, "q", ["The dog", "dog"]),
            untargeted_label(StubVLM(""), x, "q", ["The dog", "dog"]),
        )


class TestFGSMWithStubModel(unittest.TestCase):
    """Real ``loss_fn`` and autograd on the CPU stand-ins (no transformers)."""

    def test_raises_objective_in_both_modes(self):
        for mode in ("untargeted", "targeted"):
            with self.subTest(mode=mode):
                vlm = StubVLM("dog")
                vlm.processor = StubProcessor()
                x = _image(dtype=torch.float64) * 0.8 + 0.1
                attack = FGSM(vlm, 1e-3, mode=mode)
                x_adv = attack.run(x, "What is it?", "dog")
                before = attack.losses[0]
                after, _ = loss_fn(vlm.model, vlm.processor, x_adv.requires_grad_(True),
                                   "What is it?", "dog", mode)
                self.assertGreater(after, before)
                self.assertLessEqual((x_adv - x).abs().max().item(), 1e-3 + 1e-12)
                self.assertFalse(vlm.model.training)


if __name__ == "__main__":
    unittest.main()
