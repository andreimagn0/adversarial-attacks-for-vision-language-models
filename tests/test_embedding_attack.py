"""Tests for src/attacks/embedding_attack.py (issue #19).

All tests use tiny randomly initialized surrogates (no downloads, CPU). They need
``transformers`` (and ``open_clip`` for the second backend) and skip without them.
"""

import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
from PIL import Image

from scripts import run_embedding_attack
from src.attacks import embedding_attack
from src.attacks.embedding_attack import (
    EPS_GRID,
    VARIANTS,
    append_log,
    craft_and_save,
    dct_matrix,
    disrupt,
    quantize_to_budget,
    sign_noise,
    similarity,
    spectrum_augment,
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
            (ValueError, dict(eps=EPS, variant="wavelet")),
            (ValueError, dict(eps=EPS, variant="spectral", copies=0)),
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
                    noisy = sign_noise(x, 4 / 255, seed=7)
                    self.assertAlmostEqual(
                        row["cos_noise"], similarity(s, noisy, x, variant).item(), places=6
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


class SignNoiseTests(unittest.TestCase):
    def test_every_value_moves_by_eps_unless_clipped(self):
        x = grid_image()
        out = sign_noise(x, EPS, seed=3)
        change = ((out - x) * 255).round()
        inside = (x * 255 >= 8) & (x * 255 <= 247)
        self.assertTrue(torch.equal(change[inside].abs(), torch.full_like(change[inside], 8)))
        self.assertLessEqual((out - x).abs().max().item(), EPS + 1e-6)
        self.assertTrue(torch.equal(out, sign_noise(x, EPS, seed=3)))
        self.assertFalse(torch.equal(out, sign_noise(x, EPS, seed=4)))


class SpectrumTests(unittest.TestCase):
    def test_dct_is_orthonormal(self):
        x = torch.rand(2, 3, 12, 12, dtype=torch.float64)
        matrix = dct_matrix(12, x)
        torch.testing.assert_close(matrix @ matrix.T, torch.eye(12, dtype=torch.float64))
        torch.testing.assert_close(matrix.T @ (matrix @ x @ matrix.T) @ matrix, x)
        flat = matrix @ torch.ones(12, 12, dtype=torch.float64) @ matrix.T
        self.assertAlmostEqual(flat[0, 0].item(), 12.0)  # a flat image is all DC
        self.assertLess(flat.abs().sum().item() - 12.0, 1e-9)

    def test_augment_is_seeded_random_and_in_range(self):
        x = grid_image(batch=2)

        def augment(seed):
            return spectrum_augment(x, torch.Generator().manual_seed(seed))

        a = augment(1)
        self.assertEqual(a.shape, x.shape)
        self.assertGreaterEqual(a.min().item(), 0.0)
        self.assertLessEqual(a.max().item(), 1.0)
        self.assertTrue(torch.equal(a, augment(1)))
        self.assertFalse(torch.equal(a, augment(2)))
        self.assertGreater((a - x).abs().mean().item(), 0.01)

    @unittest.skipUnless(HAS_TRANSFORMERS, "needs transformers")
    def test_copies_change_the_attack_only_for_spectral(self):
        s, x = tiny_hf_surrogate(), grid_image()
        for variant, differs in (("spectral", True), ("pooled", False)):
            few = disrupt(s, x, EPS, variant, steps=3, copies=1)
            many = disrupt(s, x, EPS, variant, steps=3, copies=7)
            with self.subTest(variant=variant):
                self.assertEqual(not torch.equal(few, many), differs)


class FeaturePathTests(unittest.TestCase):
    def test_unlisted_variant_does_not_fall_back_to_pooled(self):
        features = torch.ones(1, 4)
        with self.assertRaisesRegex(ValueError, "wavelet"):
            embedding_attack._cosine(features, features, "wavelet")
        with self.assertRaisesRegex(ValueError, "wavelet"):
            embedding_attack._features(mock.Mock(), features, "wavelet")


class _FakeSubset:
    """Two grey images standing in for the VQA subset."""

    def __len__(self):
        return 2

    def get_metadata(self, i):
        return SimpleNamespace(question_id=100 + i)

    def __getitem__(self, i):
        return Image.new("RGB", (48, 48), (60 + 100 * i,) * 3), None, None


@unittest.skipUnless(HAS_TRANSFORMERS, "needs transformers")
class ResumeTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.out = Path(directory.name)
        self.surrogate = tiny_hf_surrogate()

    def run_script(self, *extra):
        argv = [
            "run_embedding_attack", "--surrogate", "clip-vit-base-patch16", "--out", str(self.out),
            "--variant", "pooled", "--eps", "8", "--steps", "2", "--device", "cpu", *extra,
        ]
        self.surrogate.name = "clip-vit-base-patch16"
        with mock.patch("sys.argv", argv), \
                mock.patch.object(run_embedding_attack, "load_vqav2_subset", return_value=_FakeSubset()), \
                mock.patch.object(run_embedding_attack, "load_surrogate", return_value=self.surrogate), \
                redirect_stdout(StringIO()) as printed:
            run_embedding_attack.main()
        return printed.getvalue()

    def log(self):
        path = self.out / "clip-vit-base-patch16" / "attack_log.jsonl"
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    def test_same_settings_resume(self):
        self.assertIn("random noise mean", self.run_script("--n", "1"))
        self.assertIn("new images: 1 (skipped 1 already done)", self.run_script())
        self.assertEqual([row["example_id"] for row in self.log()], ["100", "101"])

    def test_other_steps_or_seed_is_refused(self):
        self.run_script()
        before = self.log()
        with self.assertRaisesRegex(ValueError, "--steps 2 --seed 0.*another --out"):
            self.run_script("--steps", "3")
        with self.assertRaisesRegex(ValueError, "--steps 2 --seed 0.*another --out"):
            self.run_script("--seed", "1")
        self.assertEqual(self.log(), before)

    def test_deleted_png_is_recrafted_without_a_duplicate_row(self):
        self.run_script()
        (self.out / self.log()[0]["png"]).unlink()
        self.run_script()
        self.assertEqual(sorted(row["example_id"] for row in self.log()), ["100", "101"])
        self.assertIn("new images: 0", self.run_script())

    def test_spectral_shares_the_folder_with_other_variants(self):
        self.run_script()
        self.run_script("--variant", "spectral", "--copies", "2")  # --steps 2 from run_script
        rows = [row for row in self.log() if row["variant"] == "spectral"]
        self.assertEqual([(row["copies"], row["steps"]) for row in rows], [(2, 2), (2, 2)])
        self.assertTrue((self.out / rows[0]["png"]).exists())
        self.assertIn("new images: 0", self.run_script())
        with self.assertRaisesRegex(ValueError, "--copies 2, not 3"):
            self.run_script("--variant", "spectral", "--copies", "3")

    def test_copies_is_refused_outside_spectral(self):
        for variant in ("pooled", "patch", "both"):
            with self.subTest(variant=variant), redirect_stderr(StringIO()) as errors:
                with self.assertRaises(SystemExit):
                    self.run_script("--variant", variant, "--copies", "3")
                self.assertIn("--copies applies to --variant spectral only", errors.getvalue())

    def test_duplicate_rows_are_refused(self):
        self.run_script("--n", "1")
        append_log(self.out / "clip-vit-base-patch16" / "attack_log.jsonl", self.log()[0])
        with self.assertRaisesRegex(ValueError, "two rows"):
            self.run_script()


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
