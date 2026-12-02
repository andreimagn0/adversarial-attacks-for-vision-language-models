"""Discrete bit-depth defense checks using independently specified level grids."""

import unittest

import numpy as np
import torch

from src.defenses import BitDepthDefense, Defense


class BitDepthDefenseTests(unittest.TestCase):
    def test_presets_match_independent_grid_reference(self):
        values = np.linspace(0, 1, 3 * 7 * 11).reshape(1, 3, 7, 11)
        x = torch.from_numpy(values)
        for bits in (3, 4, 5):
            with self.subTest(bits=bits):
                levels = 2**bits - 1
                expected = torch.from_numpy(np.rint(values * levels) / levels)
                y = BitDepthDefense(bits)(x)
                torch.testing.assert_close(y, expected, rtol=0, atol=1e-15)
                self.assertFalse(torch.equal(y, x))
                scaled = y * levels
                torch.testing.assert_close(scaled, scaled.round(), rtol=0, atol=1e-14)

    def test_endpoints_exact_levels_and_ties_to_even(self):
        for bits in (3, 4, 5):
            with self.subTest(bits=bits):
                levels = 2**bits - 1
                exact = torch.arange(levels + 1, dtype=torch.float64) / levels
                x = exact.reshape(1, 1, 1, -1).expand(1, 3, 1, -1)
                torch.testing.assert_close(BitDepthDefense(bits)(x), x, rtol=0, atol=1e-15)
                center = torch.full((1, 3, 1, 1), 0.5, dtype=torch.float64)
                # The midpoint has an odd lower integer for all three presets;
                # ties-to-even must pick the upper even level.
                expected = ((levels + 1) // 2) / levels
                self.assertEqual(BitDepthDefense(bits)(center)[0, 0, 0, 0].item(), expected)
                self.assertEqual(BitDepthDefense(bits)(torch.zeros_like(center)).max().item(), 0)
                self.assertEqual(BitDepthDefense(bits)(torch.ones_like(center)).min().item(), 1)

    def test_midpoint_neighbors_go_to_opposite_levels(self):
        for bits in (3, 4, 5):
            with self.subTest(bits=bits):
                levels = 2**bits - 1
                x = torch.tensor([0.5 - 1e-10, 0.5 + 1e-10], dtype=torch.float64)
                x = x.reshape(1, 1, 1, 2).expand(1, 3, 1, 2)
                expected = torch.tensor([(levels // 2) / levels, (levels // 2 + 1) / levels], dtype=torch.float64)
                torch.testing.assert_close(BitDepthDefense(bits)(x)[0, 0, 0], expected, rtol=0, atol=0)

    def test_low_precision_promotes_before_scaling(self):
        numerators = np.arange(257, dtype=np.float64)
        for dtype in (torch.float16, torch.bfloat16):
            for bits in (3, 4, 5):
                with self.subTest(dtype=dtype, bits=bits):
                    levels = 2**bits - 1
                    x = torch.tensor(numerators / 256, dtype=dtype).reshape(1, 1, 1, -1).expand(1, 3, 1, -1)
                    expected = torch.tensor(np.rint(numerators * levels / 256) / levels, dtype=dtype)
                    torch.testing.assert_close(BitDepthDefense(bits)(x)[0, 0, 0], expected, rtol=0, atol=0)

    def test_default_callable_and_shared_interface(self):
        x = torch.full((1, 3, 2, 3), 0.36)
        quantizer = BitDepthDefense()
        defense: Defense = quantizer
        torch.testing.assert_close(defense.defend(x), BitDepthDefense(4)(x))
        torch.testing.assert_close(quantizer(x), defense.defend(x))

    def test_reapplying_quantization_does_not_move_level_values(self):
        # Representing k/(2**bits-1) in low precision is approximate. A second
        # application must still retain the same quantization level exactly.
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            for bits in (3, 4, 5):
                with self.subTest(dtype=dtype, bits=bits):
                    x = torch.linspace(0, 1, 1025, dtype=dtype).reshape(1, 1, 1, -1)
                    x = x.expand(1, 3, 1, -1)
                    defense = BitDepthDefense(bits)
                    once = defense(x)
                    twice = defense(once)
                    torch.testing.assert_close(twice, once, rtol=0, atol=0)

    def test_batch_channels_and_no_aliasing(self):
        x = torch.linspace(0, 1, 2 * 3 * 7 * 9).reshape(2, 3, 7, 9)
        before = x.clone()
        defense = BitDepthDefense(3)
        y = defense(x)
        expected = torch.cat([defense(image.unsqueeze(0)) for image in x])
        torch.testing.assert_close(y, expected, rtol=0, atol=0)
        # Pointwise changes in one channel must not alter the others.
        changed = x.clone()
        changed[:, 0] = 0
        torch.testing.assert_close(defense(changed)[:, 1:], y[:, 1:], rtol=0, atol=0)
        y.zero_()
        torch.testing.assert_close(x, before, rtol=0, atol=0)

    def test_dtype_device_range_and_small_shapes(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            for shape in ((1, 3, 1, 1), (1, 3, 1, 7), (1, 3, 7, 1), (2, 3, 3, 5)):
                with self.subTest(dtype=dtype, shape=shape):
                    x = torch.linspace(0, 1, int(np.prod(shape)), dtype=dtype).reshape(shape)
                    y = BitDepthDefense()(x)
                    self.assertEqual(y.dtype, dtype)
                    self.assertEqual(y.device, x.device)
                    self.assertEqual(y.shape, x.shape)
                    self.assertTrue(torch.isfinite(y).all().item())
                    self.assertGreaterEqual(y.min().item(), 0)
                    self.assertLessEqual(y.max().item(), 1)

    def test_noncontiguous_and_expanded_inputs(self):
        source = torch.linspace(0, 1, 3 * 3 * 7).reshape(1, 3, 3, 7)
        for x in (source.transpose(-1, -2), source.expand(3, -1, -1, -1)):
            with self.subTest(strides=x.stride()):
                self.assertFalse(x.is_contiguous())
                before = x.clone()
                torch.testing.assert_close(BitDepthDefense()(x), BitDepthDefense()(x.contiguous()), rtol=0, atol=0)
                torch.testing.assert_close(x, before, rtol=0, atol=0)

    def test_grad_enabled_input_has_no_fake_gradient(self):
        x = torch.full((1, 3, 3, 7), 0.4, requires_grad=True)
        before = x.detach().clone()
        y = BitDepthDefense()(x)
        self.assertFalse(y.requires_grad)
        self.assertIsNone(y.grad_fn)
        self.assertTrue(x.requires_grad)
        self.assertIsNone(x.grad)
        torch.testing.assert_close(x.detach(), before, rtol=0, atol=0)

    def test_parameter_validation(self):
        for bits in (True, False, "4", 4.0, None):
            with self.subTest(bits=bits), self.assertRaises(TypeError):
                BitDepthDefense(bits)
        for bits in (0, -1, 1, 2, 6, 8, 100):
            with self.subTest(bits=bits), self.assertRaises(ValueError):
                BitDepthDefense(bits)

    def test_input_validation(self):
        for x in (None, np.zeros((1, 3, 3, 3)), torch.zeros(1, 3, 3, 3, dtype=torch.int64),
                  torch.zeros(1, 3, 3, 3, dtype=torch.complex64), torch.zeros(1, 3, 3, 3).to_sparse()):
            with self.subTest(type=type(x)), self.assertRaises(TypeError):
                BitDepthDefense()(x)
        for shape in ((3, 3, 3), (1, 1, 3, 3), (0, 3, 3, 3), (1, 3, 0, 3), (1, 3, 3, 0)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                BitDepthDefense()(torch.zeros(shape))
        for value in (-0.01, 1.01, float("nan"), float("inf"), -float("inf")):
            x = torch.zeros(1, 3, 3, 3)
            x[0, 0, 0, 0] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                BitDepthDefense()(x)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_preserves_device_dtype_and_matches_cpu(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            for bits in (3, 4, 5):
                with self.subTest(dtype=dtype, bits=bits):
                    cpu = torch.linspace(0, 1, 3 * 7 * 9, dtype=dtype).reshape(1, 3, 7, 9)
                    x = cpu.cuda().requires_grad_()
                    before = x.detach().clone()
                    y = BitDepthDefense(bits)(x)
                    self.assertEqual(y.dtype, dtype)
                    self.assertEqual(y.device, x.device)
                    self.assertFalse(y.requires_grad)
                    expected = BitDepthDefense(bits)(cpu)
                    # CPU/CUDA scalar division can differ in the last bit even
                    # when rounding selected the same quantization level.
                    tolerance = torch.finfo(dtype).eps if dtype in (torch.float32, torch.float64) else 0
                    torch.testing.assert_close(y.cpu(), expected, rtol=0, atol=tolerance)
                    levels = 2**bits - 1
                    actual_bins = (y.cpu().double() * levels).round().long()
                    expected_bins = (expected.double() * levels).round().long()
                    torch.testing.assert_close(actual_bins, expected_bins, rtol=0, atol=0)
                    torch.testing.assert_close(x.detach(), before, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
