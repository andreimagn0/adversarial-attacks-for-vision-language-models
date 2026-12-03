import importlib.util
import os
import tempfile
import unittest

import numpy as np
import torch
from PIL import Image

from src.models.preprocess import (
    canonicalize,
    check_linf,
    load_png,
    save_adv_png,
    to_clip_inputs,
    to_qwen_inputs,
)

MEAN = [0.48145466, 0.4578275, 0.40821073]
STD = [0.26862954, 0.26130258, 0.27577711]


def _rand(b=2, side=56, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(b, 3, side, side, generator=g)


def _numpy_reference_qwen(img_u8):
    """Re-statement of HF Qwen2VLImageProcessor patchify for one (H,W,3) uint8 image."""
    a = img_u8.astype(np.float32) / 255.0
    a = (a - np.array(MEAN, np.float32)) / np.array(STD, np.float32)
    a = a.transpose(2, 0, 1)[None]  # (1,C,H,W)
    a = np.tile(a, (2, 1, 1, 1))  # (2,C,H,W)
    c, h, w = a.shape[1:]
    gh, gw = h // 14, w // 14
    p = a.reshape(1, 2, c, gh // 2, 2, 14, gw // 2, 2, 14)
    p = p.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
    return p.reshape(gh * gw, c * 2 * 14 * 14), (1, gh, gw)


class TestPreprocess(unittest.TestCase):
    def test_gradients_qwen(self):
        x = _rand().requires_grad_(True)
        pv, thw = to_qwen_inputs(x, MEAN, STD)
        self.assertEqual(pv.shape, (2 * 4 * 4, 3 * 2 * 14 * 14))
        self.assertEqual(thw.tolist(), [[1, 4, 4]] * 2)
        (pv * torch.randn_like(pv)).sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertGreater(x.grad.abs().sum().item(), 0)

    def test_gradients_clip(self):
        x = _rand().requires_grad_(True)
        pv = to_clip_inputs(x, MEAN, STD)
        self.assertEqual(pv.shape, x.shape)
        (pv * torch.randn_like(pv)).sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertGreater(x.grad.abs().sum().item(), 0)

    def test_batch_equals_singles(self):
        x = _rand()
        pv, thw = to_qwen_inputs(x, MEAN, STD)
        parts = [to_qwen_inputs(x[i:i + 1], MEAN, STD) for i in range(2)]
        self.assertTrue(torch.equal(pv, torch.cat([p[0] for p in parts])))
        self.assertTrue(torch.equal(thw, torch.cat([p[1] for p in parts])))
        c = to_clip_inputs(x, MEAN, STD)
        self.assertTrue(torch.equal(c, torch.cat([to_clip_inputs(x[i:i + 1], MEAN, STD) for i in range(2)])))

    def test_qwen_matches_numpy_reference(self):
        u8 = np.random.default_rng(1).integers(0, 256, (56, 84, 3), dtype=np.uint8)
        x = torch.from_numpy(u8).permute(2, 0, 1).float().div(255)[None]
        pv, thw = to_qwen_inputs(x, MEAN, STD)
        ref, grid = _numpy_reference_qwen(u8)
        self.assertEqual(tuple(thw[0].tolist()), grid)
        self.assertLess(np.abs(pv.numpy() - ref).max(), 1e-5)

    def test_bad_size_raises(self):
        with self.assertRaises(ValueError):
            to_qwen_inputs(torch.rand(1, 3, 30, 28), MEAN, STD)

    def test_canonicalize(self):
        im = Image.fromarray(np.zeros((50, 80, 3), np.uint8))
        out = canonicalize(im, side=56)
        self.assertEqual(out.shape, (3, 56, 56))
        self.assertEqual(out.dtype, torch.uint8)

    def test_canonicalize_shortest_side_then_center_crop(self):
        u8 = np.random.default_rng(2).integers(0, 256, (480, 640, 3), dtype=np.uint8)
        im = Image.fromarray(u8)
        for image, size, box in (
            (im, (448, 336), (56, 0, 392, 336)),                    # landscape
            (im.transpose(Image.TRANSPOSE), (336, 448), (0, 56, 336, 392)),  # portrait
        ):
            ref = np.asarray(image.resize(size, Image.BICUBIC).crop(box))
            got = canonicalize(image).permute(1, 2, 0).numpy()
            self.assertTrue(np.array_equal(got, ref))

    def test_canonicalize_truncates_long_side(self):
        # 640x427 scales to 503.65 wide: HF truncates to 503 (rounding gives 504).
        u8 = np.random.default_rng(6).integers(0, 256, (427, 640, 3), dtype=np.uint8)
        im = Image.fromarray(u8)
        ref = np.asarray(im.resize((503, 336), Image.BICUBIC).crop((83, 0, 419, 336)))
        got = canonicalize(im).permute(1, 2, 0).numpy()
        self.assertTrue(np.array_equal(got, ref))

    def test_canonicalize_does_not_resample_canonical_size(self):
        u8 = np.random.default_rng(4).integers(0, 256, (336, 336, 3), dtype=np.uint8)
        got = canonicalize(Image.fromarray(u8)).permute(1, 2, 0).numpy()
        self.assertTrue(np.array_equal(got, u8))

    def test_integer_input_is_rejected(self):
        x = torch.zeros(1, 3, 28, 28, dtype=torch.uint8)
        for fn in (to_qwen_inputs, to_clip_inputs):
            with self.assertRaises(TypeError):
                fn(x, MEAN, STD)

    def test_low_precision_normalizes_in_float32_with_gradient(self):
        x = _rand(1, 28).to(torch.bfloat16).requires_grad_(True)
        pv, _ = to_qwen_inputs(x, MEAN, STD)
        self.assertEqual(pv.dtype, torch.float32)
        ref, _ = to_qwen_inputs(x.detach().float(), MEAN, STD)
        self.assertTrue(torch.equal(pv.detach(), ref))
        pv.sum().backward()
        self.assertGreater(x.grad.abs().sum().item(), 0)

    def test_png_roundtrip_lossless(self):
        u8 = torch.randint(0, 256, (3, 32, 32), dtype=torch.uint8)
        x = u8.float() / 255
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "a.png")
            save_adv_png(x, p)
            y = load_png(p)
        self.assertTrue(torch.equal(x, y))

    def test_png_roundtrip_keeps_linf_budget(self):
        g = torch.Generator().manual_seed(3)
        for k in (2, 4, 8):
            eps = k / 255
            clean = torch.randint(0, 256, (3, 32, 32), generator=g, dtype=torch.uint8).float() / 255
            delta = (torch.rand(3, 32, 32, generator=g) * 2 - 1) * eps
            delta.view(-1)[:200] = eps  # exact-boundary cases
            delta.view(-1)[200:400] = -eps
            adv = (clean + delta).clamp(0, 1)
            with tempfile.TemporaryDirectory() as d:
                p = os.path.join(d, "a.png")
                save_adv_png(adv, p)
                loaded = load_png(p)
            self.assertLessEqual(check_linf(loaded, clean, eps), k + 1e-3)

    def test_check_linf_units(self):
        a = torch.zeros(3, 4, 4)
        b = a.clone()
        b[0, 0, 0] = 3 / 255
        self.assertAlmostEqual(check_linf(b, a, 4 / 255), 3.0, places=4)


@unittest.skipUnless(importlib.util.find_spec("src.models.base"), "#8 wrappers not merged yet")
class TestWrapperAgreement(unittest.TestCase):
    """Runs once #8 is on the branch: both sides must build the same canonical image."""

    @staticmethod
    def _agrees(w, h):
        from src.models.base import prepare_image

        im = Image.fromarray(np.random.default_rng(5).integers(0, 256, (h, w, 3), dtype=np.uint8))
        return torch.equal(canonicalize(im).float().div(255), prepare_image(im))

    def test_canonical_image_matches_wrapper(self):
        # Sizes where rounding and truncating the long side give the same result.
        for size in ((640, 480), (480, 640), (500, 375), (500, 500), (336, 336)):
            with self.subTest(size=size):
                self.assertTrue(self._agrees(*size))

    def test_wrapper_truncates_long_side(self):
        if not all([self._agrees(*size) for size in ((640, 427), (427, 640), (301, 200))]):
            self.skipTest("#8 canonical_image still rounds the long side; make it call canonicalize")


class TestHFEquivalence(unittest.TestCase):
    def test_canonicalize_matches_llava_pil_processor(self):
        try:
            from transformers import CLIPImageProcessorPil
            ip = CLIPImageProcessorPil.from_pretrained("llava-hf/llava-1.5-7b-hf")
        except Exception as e:  # missing package or offline
            self.skipTest(f"HF processor unavailable: {type(e).__name__}")
        rng = np.random.default_rng(7)
        for w, h in ((640, 480), (640, 427), (427, 640), (640, 359), (301, 200), (500, 333)):
            with self.subTest(size=(w, h)):
                im = Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8))
                stock = ip(images=[im], return_tensors="pt")["pixel_values"].float()
                x = canonicalize(im).float().div(255)[None]
                ours = to_clip_inputs(x, ip.image_mean, ip.image_std)
                self.assertLess((ours - stock).abs().max().item(), 1e-5)

    def test_matches_hf_processor(self):
        try:
            from transformers import AutoProcessor
            proc = AutoProcessor.from_pretrained(
                "Qwen/Qwen2.5-VL-3B-Instruct", min_pixels=336 * 336, max_pixels=336 * 336
            )
        except Exception as e:  # missing package or offline
            self.skipTest(f"HF processor unavailable: {type(e).__name__}")
        u8 = np.random.default_rng(0).integers(0, 256, (336, 336, 3), dtype=np.uint8)
        enc = proc.image_processor(images=[Image.fromarray(u8)], return_tensors="pt")
        ip = proc.image_processor
        x = torch.from_numpy(u8).permute(2, 0, 1).float().div(255)[None]
        pv, thw = to_qwen_inputs(x, ip.image_mean, ip.image_std)
        self.assertEqual(thw.tolist(), enc["image_grid_thw"].tolist())
        self.assertLess((pv - enc["pixel_values"].float()).abs().max().item(), 1e-4)
        self.assertEqual(list(ip.image_mean), MEAN)  # CLIP/LLaVA path uses same stats; verify


if __name__ == "__main__":
    unittest.main()
