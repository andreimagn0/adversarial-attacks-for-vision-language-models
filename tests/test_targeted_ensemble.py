import tempfile
from pathlib import Path
import unittest

import numpy as np
from PIL import Image
import torch
from torch import nn

from src.attacks.targeted_ensemble import (
    TargetedEnsembleAttack, image_targets, save_adversarial_png,
)


def rgb(x):
    return x.mean(dim=(2, 3))


def wide(x):
    values = rgb(x)
    return torch.cat((values * torch.tensor([1., 2., 3.]), values[:, :2] ** 2), dim=1)


class TargetedTests(unittest.TestCase):
    def setUp(self):
        self.x = torch.tensor([.6, .3, .2]).view(1, 3, 1, 1).expand(1, 3, 3, 4).clone()
        self.goal = torch.tensor([.2, .4, .7]).view(1, 3, 1, 1).expand_as(self.x).clone()
        self.encoders = {"rgb": rgb, "wide": wide}
        self.targets = image_targets(self.encoders, self.goal)

    def test_target_similarity_increases_in_each_encoder_space(self):
        attack = TargetedEnsembleAttack(self.encoders, self.targets, eps=.3, steps=20)
        before = attack.similarity(self.x)
        adv = attack.run(self.x)
        after = attack.similarity(adv)
        for name in before:
            self.assertGreater(after[name], before[name] + .1)
        self.assertLessEqual((adv - self.x).abs().max().item(), .300001)
        self.assertFalse(adv.requires_grad)

    def test_step_averages_both_surrogate_gradients(self):
        # Different magnitudes and opposing directions: selecting just the first
        # member or averaging embeddings instead of cosine gradients is wrong.
        def first(x):
            v = x[:, 0].mean((1, 2)) * .1
            return torch.stack((v, torch.ones_like(v)), dim=1)
        def second(x):
            v = x[:, 0].mean((1, 2)) * 2
            return torch.stack((v, torch.ones_like(v)), dim=1)
        targets = {"a": torch.tensor([[1., 0.]]), "b": torch.tensor([[0., 1.]])}
        leaf = self.x.clone().requires_grad_()
        a = torch.nn.functional.cosine_similarity(first(leaf), targets["a"]).mean()
        b = torch.nn.functional.cosine_similarity(second(leaf), targets["b"]).mean()
        ga, = torch.autograd.grad(a, leaf, retain_graph=True)
        gb, = torch.autograd.grad(b, leaf)
        expected = self.x + .01 * ((ga + gb) / 2).sign()
        attack = TargetedEnsembleAttack({"a": first, "b": second}, targets, eps=.1, steps=1, step_size=.01)
        torch.testing.assert_close(attack.run(self.x), expected, rtol=0, atol=0)

    def test_projection_and_pixel_bounds_at_every_encoder_call(self):
        original = torch.tensor([0., 1., .5]).view(1, 3, 1, 1)
        seen = []
        def checked(x):
            seen.append(x.detach().clone())
            self.assertTrue(((x >= 0) & (x <= 1)).all())
            self.assertLessEqual((x - original).abs().max().item(), .020001)
            return rgb(x)
        attack = TargetedEnsembleAttack({"c": checked}, {"c": torch.ones(1, 3)}, eps=.02, steps=5, step_size=.2)
        adv = attack.run(original)
        self.assertEqual(len(seen), 5)
        self.assertLessEqual((adv - original).abs().max().item(), .020001)
        self.assertGreaterEqual(adv.min().item(), 0)
        self.assertLessEqual(adv.max().item(), 1)

    def test_no_input_target_parameter_or_grad_mutations(self):
        module = nn.Sequential(nn.Flatten(), nn.Linear(36, 4, bias=False))
        x = self.x.clone().requires_grad_()
        x.grad = torch.full_like(x, 7)
        target = torch.ones(1, 4, requires_grad=True)
        target.grad = torch.full_like(target, 8)
        parameter = next(module.parameters())
        parameter.grad = torch.full_like(parameter, 9)
        before = parameter.detach().clone()
        attack = TargetedEnsembleAttack({"m": module}, {"m": target}, eps=.1, steps=2)
        expected = TargetedEnsembleAttack({"m": module}, {"m": target.clone()}, eps=.1, steps=2).run(x)
        target.data.zero_()  # constructor snapshots caller-owned targets
        with torch.no_grad():
            adv = attack.run(x)
        torch.testing.assert_close(x, self.x)
        torch.testing.assert_close(x.grad, torch.full_like(x, 7))
        torch.testing.assert_close(target.grad, torch.full_like(target, 8))
        torch.testing.assert_close(parameter, before)
        torch.testing.assert_close(parameter.grad, torch.full_like(parameter, 9))
        torch.testing.assert_close(adv, expected, rtol=0, atol=0)
        self.assertFalse(torch.equal(adv, x))
        self.assertFalse(adv.requires_grad)

    def test_batch_and_broadcast_targets(self):
        x = torch.cat((self.x, self.x * .8))
        for targets in (self.targets, {k: v.expand(2, -1) for k, v in self.targets.items()}):
            adv = TargetedEnsembleAttack(self.encoders, targets, eps=.1).run(x)
            self.assertEqual(adv.shape, x.shape)
            for i in range(2):
                one = TargetedEnsembleAttack(self.encoders, self.targets, eps=.1).run(x[i:i+1])
                torch.testing.assert_close(adv[i:i+1], one)

    def test_zero_budget_returns_independent_unchanged_copy(self):
        adv = TargetedEnsembleAttack(self.encoders, self.targets, eps=0).run(self.x)
        torch.testing.assert_close(adv, self.x, atol=0, rtol=0)
        self.assertNotEqual(adv.data_ptr(), self.x.data_ptr())

    def test_dtypes_and_noncontiguous_images(self):
        for dtype in (torch.float32, torch.float64):
            x = self.x.to(dtype).transpose(2, 3)
            adv = TargetedEnsembleAttack(self.encoders, self.targets, eps=.1).run(x)
            self.assertEqual(adv.dtype, dtype)
            self.assertEqual(adv.device, x.device)

    def test_invalid_configuration(self):
        for kwargs in ({"eps":float("nan")},{"eps":-1},{"eps":True}, {"eps":2},
                       {"steps":0},{"steps":1.2},{"steps":True},
                       {"step_size":0},{"step_size":float("inf")},{"step_size":-1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                TargetedEnsembleAttack(self.encoders, self.targets, **kwargs)
        for encoders, targets in (({},{}),(self.encoders,{"rgb":torch.ones(1,3)}),
                                  ({"a":rgb},{"a":"wrong"}),({"a":rgb},{"a":torch.tensor(1.)}),
                                  ({"":rgb},{"":torch.ones(1,3)}),({"a":None},{"a":torch.ones(1,3)}),({"a":rgb},{"a":torch.zeros(1,3)})):
            with self.assertRaises(ValueError):
                TargetedEnsembleAttack(encoders, targets)

    def test_bad_images_features_and_broken_gradients(self):
        attack = TargetedEnsembleAttack(self.encoders, self.targets)
        for x in (self.x.long(), self.x.half(), self.x[0], self.x[:, :2], self.x * float("nan"), self.x + 1):
            with self.subTest(shape=x.shape), self.assertRaises((ValueError,TypeError)):
                attack.run(x)
        for encoder, target in ((lambda x: rgb(x).detach(), torch.ones(1,3)),
                                (lambda x: rgb(x).unsqueeze(1), torch.ones(1,3)),
                                (rgb, torch.ones(1,4)), (rgb, torch.ones(3,3)),
                                (lambda x: rgb(x)*float("inf"), torch.ones(1,3))):
            with self.assertRaises(ValueError):
                TargetedEnsembleAttack({"a":encoder},{"a":target}).run(self.x)

    def test_image_encoder_cannot_collapse_batch(self):
        attack = TargetedEnsembleAttack({"a": lambda x: rgb(x)[:1]}, {"a": torch.ones(1, 3)})
        with self.assertRaises(ValueError):
            attack.run(self.x.expand(2, -1, -1, -1))

    def test_png_round_trip_preserves_budget_and_exact_saved_pixels(self):
        clean = (self.x * 255).round() / 255
        attack = TargetedEnsembleAttack(self.encoders, self.targets, eps=2/255)
        adv = attack.run(clean)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "adv.png"
            saved = save_adversarial_png(adv, clean, path, eps=2/255)
            pixels = np.asarray(Image.open(path)).copy()
            loaded = torch.from_numpy(pixels).permute(2,0,1).unsqueeze(0).to(clean)/255
            torch.testing.assert_close(saved, loaded, atol=0, rtol=0)
            self.assertLessEqual((loaded-clean).abs().max().item(), 2/255 + 1e-7)
            self.assertGreater(sum(attack.similarity(loaded).values()), sum(attack.similarity(clean).values()))

    def test_png_reprojects_rounding_and_rejects_impossible_budget(self):
        clean = torch.full((1,3,1,1), .5)
        adv = torch.full_like(clean, .99)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"adv.png"
            saved = save_adversarial_png(adv, clean, path, eps=.01)
            self.assertLessEqual((saved-clean).abs().max().item(), .01)
            with self.assertRaises(ValueError):
                save_adversarial_png(clean, clean, path, eps=0)
            # Even a tiny off-grid reference cannot be saved with zero budget;
            # the broad floating output tolerance must not permit such a save.
            off_grid = torch.full_like(clean, 128 / 255) - 1e-7
            with self.assertRaises(ValueError):
                save_adversarial_png(off_grid, off_grid, path, eps=0)
            with self.assertRaises(ValueError):
                save_adversarial_png(adv.expand(2,-1,-1,-1),clean,path,eps=.1)

    def test_png_uses_valid_levels_near_off_grid_float64_bounds(self):
        eps = 4 / 255
        offset = 5e-6
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bounded.png"
            for reference_level, step, expected in [
                (126 - offset, eps, 129),
                (134 + offset, -eps, 131),
            ]:
                with self.subTest(reference_level=reference_level):
                    reference = torch.full((1, 3, 1, 1), reference_level / 255, dtype=torch.float64)
                    saved = save_adversarial_png(reference + step, reference, path, eps=eps)
                    self.assertTrue(torch.equal((saved * 255).round(), torch.full_like(saved, expected)))
                    self.assertLessEqual((saved - reference).abs().max().item(), eps)
                    with Image.open(path) as png:
                        self.assertEqual(png.getpixel((0, 0)), (expected,) * 3)

    def test_png_returns_decoded_pixels_when_quantization_changes_them(self):
        clean = torch.full((1, 3, 2, 3), .5)
        adversarial = clean + .004
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "quantized.png"
            saved = save_adversarial_png(adversarial, clean, path, eps=.01)
            with Image.open(path) as image:
                loaded = torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).unsqueeze(0).float() / 255
            torch.testing.assert_close(saved, loaded, rtol=0, atol=0)
            self.assertFalse(torch.equal(saved, adversarial))
            self.assertLessEqual((loaded - clean).abs().max().item(), .01)


if __name__ == "__main__":
    unittest.main()
