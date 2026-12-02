"""Focused JPEG contract checks: python -m unittest discover -s tests -v."""

from io import BytesIO
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from src.defenses import Defense, JPEGDefense


def rgb_fixture(height=19, width=23):
    """Distinct deterministic channels, with texture JPEG cannot preserve exactly."""
    rows, cols = np.indices((height, width))
    return np.stack(
        ((rows * 43 + cols * 17) % 256,
         (rows * 11 + cols * 67 + 31) % 256,
         (rows * 97 + cols * 7 + 113) % 256),
        axis=-1,
    ).astype(np.uint8)


def pil_reference(pixels, quality):
    """Independent codec oracle, beginning with already quantized RGB pixels."""
    with BytesIO() as buffer:
        Image.fromarray(pixels).save(
            buffer, format="JPEG", quality=quality, subsampling=2,
            optimize=False, progressive=False,
        )
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            return np.array(decoded.convert("RGB"), copy=True)


def image_tensor(pixels, dtype=torch.float32):
    return torch.from_numpy(pixels.copy()).permute(2, 0, 1).to(dtype).div(255).unsqueeze(0)


class JPEGDefenseTests(unittest.TestCase):
    def test_required_qualities_match_independent_pil_reference(self):
        pixels = rgb_fixture()
        x = image_tensor(pixels)
        for quality in (50, 75, 90):
            with self.subTest(quality=quality):
                actual = JPEGDefense(quality=quality).defend(x)
                expected = image_tensor(pil_reference(pixels, quality))
                torch.testing.assert_close(actual, expected, rtol=0, atol=1e-7)
                self.assertEqual(actual.shape, x.shape)
                self.assertEqual(actual.dtype, x.dtype)
                self.assertEqual(actual.device, x.device)
                self.assertTrue(torch.isfinite(actual).all().item())
                self.assertGreaterEqual(actual.min().item(), 0)
                self.assertLessEqual(actual.max().item(), 1)
                self.assertFalse(torch.equal(actual, x), "JPEG must not be an identity")

    def test_default_quality_and_callable_alias(self):
        x = image_tensor(rgb_fixture())
        jpeg = JPEGDefense()
        defense: Defense = jpeg
        expected = JPEGDefense(quality=75).defend(x)
        torch.testing.assert_close(defense.defend(x), expected, rtol=0, atol=0)
        torch.testing.assert_close(jpeg(x), expected, rtol=0, atol=0)

    def test_batch_items_are_independent_and_input_is_unchanged(self):
        first = image_tensor(rgb_fixture())
        second = 1 - first
        x = torch.cat((first, second), dim=0)
        original = x.clone()
        defense = JPEGDefense(quality=50)
        actual = defense.defend(x)
        expected = torch.cat((defense.defend(first), defense.defend(second)), dim=0)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(x, original, rtol=0, atol=0)
        self.assertFalse(torch.equal(actual[0], actual[1]))
        actual.zero_()
        torch.testing.assert_close(x, original, rtol=0, atol=0)

    def test_supported_dtypes_preserve_contract(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                x = image_tensor(rgb_fixture(), dtype=dtype)
                actual = JPEGDefense().defend(x)
                self.assertEqual(actual.dtype, dtype)
                self.assertEqual(actual.shape, x.shape)
                self.assertEqual(actual.device, x.device)
                self.assertTrue(torch.isfinite(actual).all().item())
                self.assertGreaterEqual(actual.min().item(), 0)
                self.assertLessEqual(actual.max().item(), 1)
                # Decode bytes, then compare in float64 so output dtype rounding
                # cannot hide a one-level quantization or codec error.
                expected_pixels = pil_reference(rgb_fixture(), 75)
                expected = image_tensor(expected_pixels, dtype=torch.float64)
                tolerance = {torch.float16: 0.00025, torch.bfloat16: 0.002,
                             torch.float32: 1e-7, torch.float64: 1e-7}[dtype]
                torch.testing.assert_close(actual.double(), expected, rtol=0, atol=tolerance)

    def test_tiny_odd_and_nonsquare_images(self):
        for height, width in ((1, 1), (1, 9), (9, 1), (7, 13), (28, 56)):
            with self.subTest(height=height, width=width):
                pixels = rgb_fixture(height, width)
                actual = JPEGDefense().defend(image_tensor(pixels))
                expected = image_tensor(pil_reference(pixels, 75))
                torch.testing.assert_close(actual, expected, rtol=0, atol=1e-7)

    def test_noncontiguous_inputs(self):
        x = image_tensor(rgb_fixture()).transpose(2, 3)
        self.assertFalse(x.is_contiguous())
        defense = JPEGDefense()
        torch.testing.assert_close(
            defense.defend(x), defense.defend(x.contiguous()), rtol=0, atol=0,
        )

    def test_grad_enabled_input_is_accepted_without_fake_gradient(self):
        x = image_tensor(rgb_fixture()).requires_grad_()
        original = x.detach().clone()
        actual = JPEGDefense().defend(x)
        self.assertFalse(actual.requires_grad)
        self.assertIsNone(actual.grad_fn)
        self.assertTrue(x.requires_grad)
        self.assertIsNone(x.grad)
        torch.testing.assert_close(x.detach(), original, rtol=0, atol=0)

    def test_expanded_batch_with_zero_strides(self):
        # Expanded views are valid tensor inputs, but cannot be changed in place.
        image = image_tensor(rgb_fixture())
        x = image.expand(3, -1, -1, -1)
        self.assertEqual(x.stride(0), 0)
        original = image.clone()
        actual = JPEGDefense().defend(x)
        expected = image_tensor(pil_reference(rgb_fixture(), 75))
        torch.testing.assert_close(actual, expected.expand_as(actual), rtol=0, atol=1e-7)
        actual[0].zero_()
        torch.testing.assert_close(actual[1:], expected.expand(2, -1, -1, -1),
                                   rtol=0, atol=1e-7)
        torch.testing.assert_close(image, original, rtol=0, atol=0)

    def test_low_precision_quantization_promotes_before_multiplication(self):
        # Exact powers-of-two fractions make these expectations independent of
        # input conversion. Multiplying in bf16 can turn 126.50390625 into 126.5,
        # changing round-to-even from 127 to 126 before the JPEG encoder sees it.
        numerators = np.array([1, 3, 63, 127, 129, 191, 253, 255])
        expected = np.rint(numerators.astype(np.float64) * 255 / 256).astype(np.uint8)
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                x = torch.tensor(numerators, dtype=dtype).div(256)
                x = x.reshape(1, 1, 1, -1).expand(1, 3, 2, -1)
                original_fromarray = Image.fromarray
                with patch("src.defenses.jpeg.Image.fromarray", wraps=original_fromarray) as factory:
                    JPEGDefense().defend(x)
                np.testing.assert_array_equal(
                    factory.call_args.args[0],
                    np.tile(expected[None, :, None], (2, 1, 3)),
                )

    def test_sparse_layout_is_rejected_before_pixel_operations(self):
        x = torch.zeros((1, 3, 8, 8)).to_sparse()
        with self.assertRaisesRegex(TypeError, "strided"):
            JPEGDefense().defend(x)

    def test_quantization_endpoints_halfsteps_and_float64_precision(self):
        # These are codec inputs, not lossy decoded pixels: a JPEG oracle alone
        # cannot establish the rounding contract. Neighbors distinguish ties-even
        # from truncation and detect a premature float64 -> float32 conversion.
        levels = np.array([0, 0.49, 0.5, 0.51, 1.49, 1.5, 1.51,
                           2.5, 127.49999999, 127.50000001, 254.5, 255])
        x = torch.tensor(levels / 255, dtype=torch.float64).reshape(1, 1, 1, -1)
        x = x.repeat(1, 3, 2, 1)
        expected = np.array([0, 0, 0, 1, 1, 2, 2, 2, 127, 128, 254, 255],
                            dtype=np.uint8)
        original_fromarray = Image.fromarray
        with patch("src.defenses.jpeg.Image.fromarray", wraps=original_fromarray) as factory:
            JPEGDefense().defend(x)
        self.assertEqual(factory.call_count, 1)
        encoded_pixels = np.asarray(factory.call_args.args[0])
        self.assertEqual(encoded_pixels.dtype, np.uint8)
        np.testing.assert_array_equal(encoded_pixels, np.tile(expected[None, :, None], (2, 1, 3)))

    def test_invalid_types_and_dtypes(self):
        for x in (None, [[0.5]], np.zeros((1, 3, 8, 8)),
                  torch.zeros((1, 3, 8, 8), dtype=torch.uint8),
                  torch.zeros((1, 3, 8, 8), dtype=torch.int64),
                  torch.zeros((1, 3, 8, 8), dtype=torch.bool),
                  torch.zeros((1, 3, 8, 8), dtype=torch.complex64)):
            with self.subTest(input_type=type(x), dtype=getattr(x, "dtype", None)):
                with self.assertRaises(TypeError):
                    JPEGDefense().defend(x)

    def test_invalid_shapes(self):
        for shape in ((3, 8, 8), (1, 1, 8, 8), (1, 4, 8, 8), (0, 3, 8, 8),
                      (1, 3, 0, 8), (1, 3, 8, 0), (1, 3, 8, 8, 1)):
            with self.subTest(shape=shape):
                with self.assertRaises(ValueError):
                    JPEGDefense().defend(torch.zeros(shape))

    def test_invalid_pixel_values(self):
        for value in (-0.001, 1.001, float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value):
                x = torch.zeros((1, 3, 8, 8))
                x[0, 1, 3, 4] = value
                with self.assertRaises(ValueError):
                    JPEGDefense().defend(x)

    def test_quality_validation(self):
        for quality in (True, False, 75.0, "75", None):
            with self.subTest(quality=quality):
                with self.assertRaises(TypeError):
                    JPEGDefense(quality=quality)
        for quality in (0, -1, 101):
            with self.subTest(quality=quality):
                with self.assertRaises(ValueError):
                    JPEGDefense(quality=quality)
        for quality in (1, 100):
            with self.subTest(quality=quality):
                pixels = rgb_fixture()
                actual = JPEGDefense(quality=quality).defend(image_tensor(pixels))
                expected = image_tensor(pil_reference(pixels, quality))
                torch.testing.assert_close(actual, expected, rtol=0, atol=1e-7)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_preserves_device_and_matches_cpu(self):
        for dtype in (torch.float16, torch.float32):
            with self.subTest(dtype=dtype):
                cpu = image_tensor(rgb_fixture(), dtype=dtype)
                gpu = cpu.cuda().requires_grad_()
                original = gpu.detach().clone()
                actual = JPEGDefense().defend(gpu)
                self.assertEqual(actual.device, gpu.device)
                self.assertEqual(actual.dtype, gpu.dtype)
                self.assertFalse(actual.requires_grad)
                torch.testing.assert_close(actual.cpu(), JPEGDefense().defend(cpu), rtol=0, atol=0)
                torch.testing.assert_close(gpu.detach(), original, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
