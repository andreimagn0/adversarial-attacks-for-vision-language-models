"""Embedding-disruption attack (#19): python -m unittest discover -s tests -v.

CPU only, no downloads: a tiny randomly initialized conv encoder stands in for
CLIP. One class also runs the attack through the real ``Surrogate`` wrapper with
a tiny HF config (skipped without ``transformers``).
"""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch import nn

from scripts.run_embedding_attack import (
    MANIFEST,
    eps_dir,
    main,
    read_manifest,
    run,
    start_seed,
    unique_images,
)
from src.attacks.embedding_disruption import (
    clean_features,
    cosine_distance,
    embedding_disruption_attack,
    feature_cosine,
)
from src.eval import VQAExample, save_subset_manifest
from src.models.preprocess import canonicalize, check_linf, load_png

HAS_TRANSFORMERS = importlib.util.find_spec("transformers") is not None
TOL = 1e-6


class TinyEncoder(nn.Module):
    """Patchify conv + GELU (patch features) and a projection head (pooled)."""

    def __init__(self, patch=8, width=8, dim=6, seed=0):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.conv = nn.Conv2d(3, width, patch, stride=patch)
        self.proj = nn.Linear(width, dim)
        with torch.no_grad():
            for p in self.parameters():
                p.copy_(torch.randn(p.shape, generator=generator) * 0.5)
        self.requires_grad_(False)

    def patch_features(self, x):
        return F.gelu(self.conv(x)).flatten(2).transpose(1, 2)  # (B, N, C)

    def embed(self, x):
        return F.normalize(self.proj(self.patch_features(x).mean(dim=1)), dim=-1)


def encoder_for(model, variant):
    return model.embed if variant == "pooled" else model.patch_features


def images(batch=2, size=32, seed=0):
    return torch.rand(batch, 3, size, size, generator=torch.Generator().manual_seed(seed))


def seeded(seed=0):
    return torch.Generator().manual_seed(seed)


class AttackTests(unittest.TestCase):
    def setUp(self):
        self.model = TinyEncoder()
        self.x = images()

    def cos(self, encode, adv, x):
        return feature_cosine(encode(adv), encode(x))

    def test_cosine_drops_below_random_noise_for_both_variants(self):
        eps = 8 / 255
        for variant in ("pooled", "patch"):
            with self.subTest(variant=variant):
                encode = encoder_for(self.model, variant)
                adv = embedding_disruption_attack(
                    self.x, encode, eps=eps, variant=variant, generator=seeded()
                )
                noise = (self.x + torch.empty_like(self.x).uniform_(
                    -eps, eps, generator=seeded(1))).clamp(0, 1)
                adv_cos = self.cos(encode, adv, self.x)
                noise_cos = self.cos(encode, noise, self.x)
                self.assertEqual(adv_cos.shape, (2,))
                self.assertTrue((adv_cos < noise_cos).all(), (adv_cos, noise_cos))
                self.assertTrue((adv_cos < 1 - 1e-3).all(), adv_cos)
                self.assertLessEqual((adv - self.x).abs().max().item(), eps + TOL)
                self.assertFalse(adv.requires_grad)

    def test_loss_increases_with_more_steps(self):
        encode = self.model.embed
        losses = []
        for steps in (1, 5, 30):
            adv = embedding_disruption_attack(
                self.x, encode, eps=8 / 255, steps=steps, step_size=1 / 255,
                generator=seeded(),
            )
            losses.append(cosine_distance(encode(adv), encode(self.x)).sum().item())
        self.assertLess(losses[0], losses[1])
        self.assertLess(losses[1], losses[2])

    def test_iterates_stay_in_budget_and_pixel_range_at_every_step(self):
        x = images(batch=1)
        x[..., :4, :] = 0.0
        x[..., -4:, :] = 1.0
        eps, steps = 4 / 255, 6
        seen = []

        def recording(inputs):
            seen.append(inputs.detach().clone())
            return self.model.patch_features(inputs)

        adv = embedding_disruption_attack(
            x, recording, eps=eps, steps=steps, step_size=0.1, variant="patch",
            generator=seeded(),
        )
        self.assertEqual(len(seen), steps + 1)  # one clean encoding + one per step
        torch.testing.assert_close(seen[0], x, rtol=0, atol=0)
        for iterate in seen[1:] + [adv]:
            self.assertGreaterEqual(iterate.min().item(), 0.0)
            self.assertLessEqual(iterate.max().item(), 1.0)
            self.assertLessEqual((iterate - x).abs().max().item(), eps + TOL)
        # A step size far above eps must saturate interior pixels at the boundary.
        interior = (x > eps) & (x < 1 - eps)
        self.assertTrue(torch.allclose((adv - x).abs()[interior],
                                       torch.full_like(x, eps)[interior], atol=TOL))

    def test_one_step_matches_manual_sign_gradient_update(self):
        eps, step = 8 / 255, 2 / 255
        for variant in ("pooled", "patch"):
            with self.subTest(variant=variant):
                encode = encoder_for(self.model, variant)
                noise = torch.empty(self.x.shape).uniform_(-eps, eps, generator=seeded(3))
                start = (self.x + noise).clamp(0, 1)
                leaf = start.clone().requires_grad_(True)
                loss = cosine_distance(encode(leaf), encode(self.x).detach()).sum()
                (grad,) = torch.autograd.grad(loss, leaf)
                expected = torch.maximum((self.x - eps).clamp(0, 1), torch.minimum(
                    (self.x + eps).clamp(0, 1), start + step * grad.sign()))
                adv = embedding_disruption_attack(
                    self.x, encode, eps=eps, steps=1, step_size=step, variant=variant,
                    generator=seeded(3),
                )
                torch.testing.assert_close(adv, expected, rtol=0, atol=0)

    def test_default_step_size_is_project_preset(self):
        eps = 8 / 255
        a = embedding_disruption_attack(self.x, self.model.embed, eps=eps, generator=seeded())
        b = embedding_disruption_attack(self.x, self.model.embed, eps=eps, steps=30,
                                        step_size=2.5 * eps / 30, generator=seeded())
        torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_clean_image_is_a_stationary_point_hence_random_start(self):
        # Why random_start defaults to True: at delta = 0 the gradient is zero up
        # to float roundoff, so the first sign step from the clean image is either
        # no step or the sign of rounding noise.
        encode = self.model.embed
        target = clean_features(self.x, encode)

        def grad_at(point):
            leaf = point.clone().requires_grad_(True)
            (grad,) = torch.autograd.grad(cosine_distance(encode(leaf), target).sum(), leaf)
            return grad.abs().max().item()

        self.assertLess(grad_at(self.x), 1e-6)
        noisy = (self.x + torch.empty_like(self.x).uniform_(
            -8 / 255, 8 / 255, generator=seeded())).clamp(0, 1)
        self.assertGreater(grad_at(noisy), 1e-4)

    def test_random_start_is_reproducible_from_the_seed(self):
        encode = self.model.embed
        a = embedding_disruption_attack(self.x, encode, eps=4 / 255, generator=seeded(5))
        b = embedding_disruption_attack(self.x, encode, eps=4 / 255, generator=seeded(5))
        c = embedding_disruption_attack(self.x, encode, eps=4 / 255, generator=seeded(6))
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        self.assertFalse(torch.equal(a, c))

    def test_clean_features_are_detached_and_nothing_is_mutated(self):
        model = TinyEncoder()
        model.requires_grad_(True)  # even trainable parameters must stay untouched
        for p in model.parameters():
            p.grad = torch.full_like(p, 9.0)
        before = [p.detach().clone() for p in model.parameters()]
        x = self.x.clone().requires_grad_(True)
        x.grad = torch.full_like(x, 7.0)
        calls = []

        def objective(adv_features, clean):
            calls.append(1)
            self.assertFalse(clean.requires_grad)
            self.assertIsNone(clean.grad_fn)
            self.assertTrue(adv_features.requires_grad)
            return cosine_distance(adv_features, clean)

        with torch.no_grad():  # the attack must re-enable gradients itself
            adv = embedding_disruption_attack(
                x, model.patch_features, eps=4 / 255, steps=3, variant="patch",
                objective=objective, generator=seeded(),
            )
        self.assertEqual(len(calls), 3)
        self.assertFalse(adv.requires_grad)
        self.assertFalse(torch.equal(adv, x.detach()))
        torch.testing.assert_close(x.detach(), self.x)
        torch.testing.assert_close(x.grad, torch.full_like(x, 7.0))
        for p, b in zip(model.parameters(), before):
            torch.testing.assert_close(p.detach(), b)
            torch.testing.assert_close(p.grad, torch.full_like(p, 9.0))
        target = clean_features(x, model.embed)
        self.assertFalse(target.requires_grad)

    def test_objective_extension_point_controls_the_direction(self):
        encode = self.model.embed
        eps, step = 8 / 255, 1 / 255
        calls = []

        def attract(adv_features, clean):  # minimize the distance instead
            calls.append((adv_features.shape, clean.shape))
            return -cosine_distance(adv_features, clean)

        start = (self.x + torch.empty(self.x.shape).uniform_(
            -eps, eps, generator=seeded(2))).clamp(0, 1)
        kwargs = {"eps": eps, "steps": 1, "step_size": step}
        away = embedding_disruption_attack(self.x, encode, generator=seeded(2), **kwargs) - start
        toward = embedding_disruption_attack(self.x, encode, objective=attract,
                                             generator=seeded(2), **kwargs) - start
        self.assertEqual(calls, [((2, 6), (2, 6))])
        # Where neither update was clipped by the projection, the steps are mirrored.
        free = ((away.abs() - step).abs() < TOL) & ((toward.abs() - step).abs() < TOL)
        self.assertGreater(free.float().mean().item(), 0.5)
        torch.testing.assert_close(toward[free], -away[free])
        with self.assertRaises(ValueError):
            embedding_disruption_attack(self.x, encode, eps=eps,
                                        objective=lambda a, c: cosine_distance(a, c).sum())

    def test_variant_must_match_feature_shape(self):
        cases = (("pooled", self.model.patch_features), ("patch", self.model.embed))
        for variant, encode in cases:
            with self.subTest(variant=variant), self.assertRaises(ValueError):
                embedding_disruption_attack(self.x, encode, eps=4 / 255, variant=variant)
        with self.assertRaises(ValueError):
            embedding_disruption_attack(self.x, self.model.embed, eps=4 / 255, variant="cls")
        with self.assertRaises(ValueError):  # encoder collapses the batch
            embedding_disruption_attack(self.x, lambda x: self.model.embed(x)[:1], eps=4 / 255)

    def test_zero_budget_returns_an_unchanged_copy(self):
        adv = embedding_disruption_attack(self.x, self.model.embed, eps=0)
        torch.testing.assert_close(adv, self.x, rtol=0, atol=0)
        self.assertNotEqual(adv.data_ptr(), self.x.data_ptr())

    def test_dtype_and_device_preserved(self):
        model = TinyEncoder().double()
        x = self.x.double()
        adv = embedding_disruption_attack(x, model.embed, eps=2 / 255, steps=2, generator=seeded())
        self.assertEqual(adv.dtype, torch.float64)
        self.assertEqual(adv.device, x.device)
        self.assertEqual(adv.shape, x.shape)

    def test_invalid_arguments(self):
        encode = self.model.embed
        for kwargs in ({"eps": -1}, {"eps": 2}, {"eps": float("nan")}, {"eps": True},
                       {"eps": 0.1, "steps": 0}, {"eps": 0.1, "steps": 1.5},
                       {"eps": 0.1, "step_size": 0}, {"eps": 0.1, "step_size": -1},
                       {"eps": 0.1, "step_size": float("inf")}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                embedding_disruption_attack(self.x, encode, **kwargs)
        for x in (self.x.half(), self.x.long(), self.x[0], self.x[:, :2], self.x + 1,
                  self.x * float("nan")):
            with self.subTest(shape=tuple(x.shape)), self.assertRaises((TypeError, ValueError)):
                embedding_disruption_attack(x, encode, eps=0.1)
        for bad in (lambda x: encode(x).detach(), lambda x: encode(x) * float("inf")):
            with self.assertRaises(ValueError):
                embedding_disruption_attack(self.x, bad, eps=0.1, steps=1)


@unittest.skipUnless(HAS_TRANSFORMERS, "transformers not installed")
class SurrogateIntegrationTests(unittest.TestCase):
    def test_attack_through_tiny_hf_surrogate(self):
        from tests.test_surrogates import tiny_hf_surrogate

        surrogate = tiny_hf_surrogate()
        x = images(batch=1, size=56)
        for variant, encode in (("pooled", surrogate.embed),
                                ("patch", surrogate.patch_features)):
            with self.subTest(variant=variant):
                adv = embedding_disruption_attack(x, encode, eps=8 / 255, steps=10,
                                                  variant=variant, generator=seeded())
                self.assertLessEqual((adv - x).abs().max().item(), 8 / 255 + TOL)
                with torch.no_grad():
                    cos = feature_cosine(encode(adv), encode(x)).item()
                self.assertLess(cos, 1 - 1e-3)


def write_jpeg(path, size, seed):
    rng = np.random.default_rng(seed)
    Image.fromarray(rng.integers(0, 256, (*size, 3), dtype=np.uint8)).save(path, quality=90)


class ScriptTests(unittest.TestCase):
    """``scripts.run_embedding_attack``: saving, verification and resume."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.sources = []
        for image_id, size in ((11, (40, 52)), (22, (60, 45))):
            path = self.root / f"COCO_val2014_{image_id:012d}.jpg"
            write_jpeg(path, size, image_id)
            self.sources.append((image_id, path))
        self.out = self.root / "adv"
        self.model = TinyEncoder(patch=28)
        self.calls = 0

    def tearDown(self):
        self.tmp.cleanup()

    def encode(self, x):
        self.calls += 1
        return self.model.embed(x)

    def run_attack(self, eps=(2, 8), steps=3):
        return run(self.sources, self.encode, surrogate="tiny", variant="pooled",
                   eps_255s=list(eps), output_root=self.out, steps=steps, seed=4,
                   log=lambda _: None)

    def clean(self, image_id):
        path = dict(self.sources)[image_id]
        with Image.open(path) as image:
            return canonicalize(image).float().div(255).unsqueeze(0)

    def test_saved_pngs_respect_budget_and_cosine_is_measured_on_reload(self):
        counts = self.run_attack()
        self.assertEqual(counts, {"crafted": 4, "backfilled": 0, "skipped": 0})
        for k in (2, 8):
            directory = eps_dir(self.out, "tiny", "pooled", k)
            self.assertEqual(directory, self.out / "tiny" / "pooled" / f"eps{k}")
            rows = read_manifest(directory / MANIFEST)
            self.assertEqual(sorted(rows), [11, 22])
            self.assertEqual(sorted(p.name for p in directory.iterdir()),
                             ["11.png", "22.png", MANIFEST])
            for image_id, row in rows.items():
                clean = self.clean(image_id)
                loaded = load_png(directory / f"{image_id}.png").unsqueeze(0)
                self.assertEqual(loaded.shape, (1, 3, 336, 336))
                linf = check_linf(loaded, clean, k / 255)
                self.assertLessEqual(linf, k + 1e-4)
                self.assertGreater(linf, 0)
                with torch.no_grad():
                    reloaded_cos = feature_cosine(self.model.embed(loaded),
                                                  self.model.embed(clean)).item()
                self.assertAlmostEqual(row["final_cos"], reloaded_cos, places=5)
                self.assertAlmostEqual(row["linf_255"], linf, places=5)
                self.assertAlmostEqual(row["clean_cos"], 1.0, places=5)
                self.assertLess(row["final_cos"], row["clean_cos"])
                self.assertEqual(
                    {key: row[key] for key in ("surrogate", "variant", "eps", "eps_255",
                                               "steps", "seed", "random_start")},
                    {"surrogate": "tiny", "variant": "pooled", "eps": k / 255,
                     "eps_255": k, "steps": 3, "seed": 4, "random_start": True})
                self.assertAlmostEqual(row["step_size"], 2.5 * (k / 255) / 3)

    def test_resume_skips_existing_pngs_without_encoding(self):
        self.run_attack()
        manifests = {k: (eps_dir(self.out, "tiny", "pooled", k) / MANIFEST).read_text()
                     for k in (2, 8)}
        pngs = {p: p.read_bytes() for p in self.out.rglob("*.png")}
        self.calls = 0
        counts = self.run_attack()
        self.assertEqual(counts, {"crafted": 0, "backfilled": 0, "skipped": 4})
        self.assertEqual(self.calls, 0)
        for k, text in manifests.items():
            self.assertEqual((eps_dir(self.out, "tiny", "pooled", k) / MANIFEST).read_text(), text)
        self.assertEqual({p: p.read_bytes() for p in self.out.rglob("*.png")}, pngs)

    def test_resume_crafts_only_missing_pairs_and_matches_a_fresh_run(self):
        self.run_attack(eps=(2,))
        first = (eps_dir(self.out, "tiny", "pooled", 2) / "22.png").read_bytes()
        (eps_dir(self.out, "tiny", "pooled", 2) / "22.png").unlink()
        rows = (eps_dir(self.out, "tiny", "pooled", 2) / MANIFEST).read_text().splitlines()
        (eps_dir(self.out, "tiny", "pooled", 2) / MANIFEST).write_text(rows[0] + "\n")
        counts = self.run_attack(eps=(2, 8))
        self.assertEqual(counts, {"crafted": 3, "backfilled": 0, "skipped": 1})
        # Seeds are per (image, eps), so a resumed image matches the original run.
        self.assertEqual((eps_dir(self.out, "tiny", "pooled", 2) / "22.png").read_bytes(), first)
        self.assertNotEqual(start_seed(4, 11, 2), start_seed(4, 22, 2))

    def test_resume_backfills_a_missing_manifest_row_from_the_png(self):
        self.run_attack(eps=(8,))
        manifest = eps_dir(self.out, "tiny", "pooled", 8) / MANIFEST
        original = read_manifest(manifest)
        png = (eps_dir(self.out, "tiny", "pooled", 8) / "11.png").read_bytes()
        manifest.write_text(json.dumps(original[22]) + "\n")
        counts = self.run_attack(eps=(8,))
        self.assertEqual(counts, {"crafted": 0, "backfilled": 1, "skipped": 1})
        self.assertEqual((eps_dir(self.out, "tiny", "pooled", 8) / "11.png").read_bytes(), png)
        rebuilt = read_manifest(manifest)
        self.assertAlmostEqual(rebuilt[11]["final_cos"], original[11]["final_cos"], places=6)
        self.assertEqual(len(manifest.read_text().splitlines()), 2)

    def test_existing_png_over_budget_is_rejected(self):
        directory = eps_dir(self.out, "tiny", "pooled", 2)
        directory.mkdir(parents=True)
        bad = (self.clean(11)[0] + 5 / 255).clamp(0, 1)
        arr = (bad * 255).round().to(torch.uint8).permute(1, 2, 0).numpy()
        Image.fromarray(arr).save(directory / "11.png")
        with self.assertRaisesRegex(ValueError, "exceeds budget"):
            self.run_attack(eps=(2,))
        self.assertEqual(read_manifest(directory / MANIFEST), {})

    def test_unique_images_crafts_once_per_image(self):
        def example(qid, image_id):
            return VQAExample(image_id=image_id, question_id=qid, question="q?",
                              answers=["a"] * 10, split="dev",
                              image_filename=f"img{image_id}.jpg")

        examples = [example(1, 5), example(2, 7), example(3, 5), example(4, 9)]
        self.assertEqual(unique_images(examples), [(5, "img5.jpg"), (7, "img7.jpg"),
                                                   (9, "img9.jpg")])
        self.assertEqual(unique_images(examples, 2), [(5, "img5.jpg"), (7, "img7.jpg")])

    def test_main_fails_fast_on_missing_images_before_loading_a_surrogate(self):
        manifest = self.root / "subset.json"
        save_subset_manifest([VQAExample(1, 10, "q?", ["a"] * 10, "dev", "missing.jpg")],
                             manifest)
        with self.assertRaisesRegex(SystemExit, "missing"):
            main(["--surrogate", "clip-vit-base-patch16", "--variant", "pooled",
                  "--split", "dev", "--subset-manifest", str(manifest),
                  "--images-dir", str(self.root), "--output-dir", str(self.out),
                  "--device", "cpu"])
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
