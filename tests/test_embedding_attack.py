"""Tests for src/attacks/embedding_attack.py (issue #19).

All tests use tiny randomly initialized surrogates (no downloads, CPU). They need
``transformers`` (and ``open_clip`` for the second backend) and skip without them.
"""

import json
import tempfile
import unittest
from pathlib import Path

import torch

from src.attacks.embedding_attack import (
    EPS_GRID,
    VARIANTS,
    append_log,
    craft_and_save,
    disrupt,
    quantize_to_budget,
    similarity,
)
from src.models.preprocess import check_linf, load_png
from tests.test_surrogates import (
    HAS_OPEN_CLIP,
    HAS_TRANSFORMERS,
    random_pixels,
    tiny_hf_surrogate,
    tiny_open_clip_surrogate,
)

SIZE = 32
EPS = 8 / 255


def grid_image(batch=1, size=SIZE, seed=1):
    """A random image on the 8-bit grid, like a canonical image divided by 255."""
    return (random_pixels(batch=batch, size=size, seed=seed) * 255).round() / 255


def noise_like(x, eps, seed=5):
    generator = torch.Generator().manual_seed(seed)
    noise = (torch.rand(x.shape, generator=generator) * 2 - 1) * eps
    return (x + noise).clamp(0, 1)


class _AttackContract:
    """Shared checks; subclasses provide ``make_surrogate``."""

    def make_surrogate(self):
        raise NotImplementedError

    def test_stays_in_budget_and_range(self):
        s = self.make_surrogate()
        x = grid_image(batch=2)
        for variant in VARIANTS:
            for eps in EPS_GRID:
                with self.subTest(variant=variant, eps=eps * 255):
                    adv = disrupt(s, x, eps, variant, steps=4)
                    self.assertEqual((adv.shape, adv.dtype, adv.device), (x.shape, x.dtype, x.device))
                    self.assertFalse(adv.requires_grad)
                    self.assertLessEqual((adv - x).abs().max().item(), eps + 1e-6)
                    self.assertGreaterEqual(adv.min().item(), 0.0)
                    self.assertLessEqual(adv.max().item(), 1.0)
                    self.assertGreater((adv - x).abs().max().item(), 0.0)

    def test_cosine_drops_below_a_random_noise_control(self):
        s = self.make_surrogate()
        x = grid_image()
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                attacked = similarity(s, disrupt(s, x, EPS, variant, steps=20), x, variant).item()
                control = similarity(s, noise_like(x, EPS), x, variant).item()
                self.assertLess(attacked, 1.0)
                self.assertLess(attacked, control)

    def test_attack_state_is_not_left_behind(self):
        s = self.make_surrogate()
        x = grid_image().requires_grad_(True)
        disrupt(s, x, EPS, "pooled", steps=2)
        self.assertIsNone(x.grad)
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in s.model.parameters()))
        self.assertFalse(s.model.training)

    def test_gradient_vanishes_at_the_clean_point(self):
        # Why the attack needs a random start: the cosine is maximal at x_adv == x.
        s = self.make_surrogate()
        x = grid_image()
        ref = s.embed(x).detach()

        def gradient(point):
            leaf = point.clone().requires_grad_(True)
            (grad,) = torch.autograd.grad((1 - (s.embed(leaf) * ref).sum(-1)).sum(), leaf)
            return grad.abs().max().item()

        self.assertLess(gradient(x), 1e-3 * gradient(noise_like(x, EPS)))

    def test_seed_controls_the_random_start(self):
        s = self.make_surrogate()
        x = grid_image()
        a = disrupt(s, x, EPS, "pooled", steps=3, seed=1)
        b = disrupt(s, x, EPS, "pooled", steps=3, seed=1)
        c = disrupt(s, x, EPS, "pooled", steps=3, seed=2)
        self.assertTrue(torch.equal(a, b))
        self.assertFalse(torch.equal(a, c))

    def test_zero_eps_returns_a_copy(self):
        s = self.make_surrogate()
        x = grid_image()
        out = disrupt(s, x, 0.0, "patch")
        self.assertTrue(torch.equal(out, x))
        self.assertIsNot(out, x)

    def test_similarity_of_identical_images_is_one(self):
        s = self.make_surrogate()
        x = grid_image(batch=2)
        for variant in VARIANTS:
            torch.testing.assert_close(
                similarity(s, x, x, variant), torch.ones(2), atol=1e-5, rtol=0
            )

    def test_invalid_arguments(self):
        s = self.make_surrogate()
        x = grid_image()
        bad = [
            (ValueError, dict(eps=-0.1)),
            (ValueError, dict(eps=1.5)),
            (ValueError, dict(eps=float("nan"))),
            (ValueError, dict(eps=EPS, steps=0)),
            (ValueError, dict(eps=EPS, variant="spectral")),
            (ValueError, dict(eps=EPS, step_size=0.0)),
            (ValueError, dict(eps=EPS, x=x * 2)),
            (TypeError, dict(eps=EPS, x=x.double().numpy())),
        ]
        for error, kwargs in bad:
            with self.subTest(kwargs=sorted(kwargs)):
                kwargs = dict(dict(x=x), **kwargs)
                with self.assertRaises(error):
                    disrupt(s, kwargs.pop("x"), **kwargs)

    def test_craft_and_save_measures_the_saved_png(self):
        s = self.make_surrogate()
        x = grid_image()
        with tempfile.TemporaryDirectory() as tmp:
            for variant in VARIANTS:
                row = craft_and_save(s, x, tmp, "123", variant, 4 / 255, steps=3, seed=7)
                with self.subTest(variant=variant):
                    path = Path(tmp) / row["png"]
                    self.assertEqual(row["png"], f"{s.name}/{variant}/eps4/123.png")
                    loaded = load_png(path)[None]
                    self.assertLessEqual(check_linf(loaded, x, 4 / 255), 4 + 1e-3)
                    self.assertAlmostEqual(row["linf_255"], check_linf(loaded, x, 4 / 255))
                    self.assertAlmostEqual(
                        row["cos_png"], similarity(s, loaded, x, variant).item(), places=6
                    )
                    # Quantization moves the cosine only a little.
                    self.assertAlmostEqual(row["cos_png"], row["cos_float"], delta=0.05)
                    self.assertEqual(
                        (row["surrogate"], row["variant"], row["eps_255"], row["steps"], row["seed"]),
                        (s.name, variant, 4.0, 3, 7),
                    )
                    json.dumps(row)  # serializable


@unittest.skipUnless(HAS_TRANSFORMERS, "needs transformers")
class HFAttackTests(_AttackContract, unittest.TestCase):
    def make_surrogate(self):
        return tiny_hf_surrogate()


@unittest.skipUnless(HAS_OPEN_CLIP, "needs open_clip")
class OpenCLIPAttackTests(_AttackContract, unittest.TestCase):
    def make_surrogate(self):
        return tiny_open_clip_surrogate()


class QuantizeTests(unittest.TestCase):
    def test_result_is_on_the_grid_and_inside_the_budget(self):
        clean = grid_image(batch=2)
        for eps in EPS_GRID:
            adv = (clean + (torch.rand(clean.shape) * 2 - 1) * eps).clamp(0, 1)
            out = quantize_to_budget(adv, clean, eps)
            self.assertEqual((out.dtype, out.shape), (adv.dtype, adv.shape))
            torch.testing.assert_close(out * 255, (out * 255).round(), atol=1e-4, rtol=0)
            self.assertLessEqual((out - clean).abs().max().item() * 255, eps * 255 + 1e-3)

    def test_fractional_budget_is_not_exceeded_by_rounding(self):
        clean = torch.full((1, 3, 2, 2), 100 / 255)
        eps = 1.4 / 255  # allows 99..101, but rounding 101.6 alone would give 102
        out = quantize_to_budget(clean + 1.6 / 255, clean, eps)
        self.assertAlmostEqual(out[0, 0, 0, 0].item() * 255, 101.0, places=4)
        inside = quantize_to_budget(clean + 0.4 / 255, clean, eps)
        self.assertAlmostEqual(inside[0, 0, 0, 0].item() * 255, 100.0, places=4)

    def test_budget_without_an_8_bit_level_raises(self):
        clean = torch.full((1, 3, 2, 2), 100.4 / 255)
        with self.assertRaises(ValueError):
            quantize_to_budget(clean, clean, 0.1 / 255)

    def test_zero_eps_on_the_grid_returns_the_clean_image(self):
        clean = grid_image()
        self.assertTrue(torch.equal(quantize_to_budget(clean + 0.3 / 255, clean, 0.0), clean))


class LogTests(unittest.TestCase):
    def test_append_log_writes_json_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "log.jsonl"
            append_log(path, {"a": 1})
            append_log(path, {"b": [2.5]})
            lines = path.read_text(encoding="utf-8").splitlines()
            self.assertEqual([json.loads(line) for line in lines], [{"a": 1}, {"b": [2.5]}])


if __name__ == "__main__":
    unittest.main()
