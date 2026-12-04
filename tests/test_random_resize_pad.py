"""Tests for RandomResizePadDefense (Issue #7)."""

from __future__ import annotations

import unittest

import torch

from src.defenses import Defense, RandomResizePadDefense


class RandomResizePadDefenseTests(unittest.TestCase):
    def test_shared_interface_shape_dtype_and_range(self):
        x = torch.rand(2, 3, 32, 40, dtype=torch.float32)
        defense = RandomResizePadDefense(seed=42)
        y = defense.defend(x)
        y_call = defense(x)
        self.assertEqual(y.shape, x.shape)
        self.assertEqual(y_call.shape, x.shape)
        self.assertEqual(y.dtype, x.dtype)
        self.assertEqual(y.device, x.device)
        self.assertGreaterEqual(y.min().item(), 0.0)
        self.assertLessEqual(y.max().item(), 1.0)
        self.assertTrue(callable(getattr(defense, "defend", None)))

    def test_seedability_and_reproducibility(self):
        x = torch.rand(2, 3, 64, 64, dtype=torch.float32)
        d1 = RandomResizePadDefense(scale_range=(0.9, 1.1), seed=123)
        d2 = RandomResizePadDefense(scale_range=(0.9, 1.1), seed=123)
        d3 = RandomResizePadDefense(scale_range=(0.9, 1.1), seed=999)

        y1 = d1(x)
        y2 = d2(x)
        y3 = d3(x)
        torch.testing.assert_close(y1, y2, rtol=0, atol=0)
        self.assertFalse(torch.equal(y1, y3))

        # Resetting seed reproduces the exact same sequence.
        d1.reset_seed()
        torch.testing.assert_close(d1(x), y1, rtol=0, atol=0)

    def test_336_target_size_and_padding_value(self):
        x = torch.ones(1, 3, 336, 336, dtype=torch.float32)
        defense = RandomResizePadDefense(
            scale_range=(0.9, 0.9), target_size=336, pad_value=0.0, seed=7
        )
        y = defense(x)
        self.assertEqual(y.shape, (1, 3, 336, 336))
        # Scaled down to 302x302 of 1.0s and zero-padded back to 336x336.
        self.assertEqual(y.min().item(), 0.0)
        self.assertEqual(y.max().item(), 1.0)
        nonzero_pixels = (y[0, 0] > 0.5).sum().item()
        self.assertEqual(nonzero_pixels, 302 * 302)

    def test_retains_real_gradients_for_eot(self):
        x = torch.rand(1, 3, 36, 36, dtype=torch.float32, requires_grad=True)
        defense = RandomResizePadDefense(scale_range=(0.9, 1.1), seed=42)
        y = defense(x)
        loss = y.sum()
        loss.backward()
        self.assertIsNotNone(x.grad)
        self.assertGreater(x.grad.abs().sum().item(), 0.0)

    def test_supported_dtypes_and_noncontiguous_inputs(self):
        base = torch.rand(1, 3, 24, 24, dtype=torch.float64)
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            x = base.to(dtype=dtype).expand(2, 3, 24, 24)
            y = RandomResizePadDefense(seed=11)(x)
            self.assertEqual(y.shape, (2, 3, 24, 24))
            self.assertEqual(y.dtype, dtype)

    def test_parameter_and_input_validation(self):
        with self.assertRaises(ValueError):
            RandomResizePadDefense(scale_range=(1.1, 0.9))
        with self.assertRaises(ValueError):
            RandomResizePadDefense(scale_range=(0.0, 1.0))
        with self.assertRaises(ValueError):
            RandomResizePadDefense(target_size=0)
        with self.assertRaises(ValueError):
            RandomResizePadDefense(pad_value=1.5)
        with self.assertRaises(TypeError):
            RandomResizePadDefense(seed=True)
        with self.assertRaises(TypeError):
            RandomResizePadDefense()(torch.zeros(1, 3, 16, 16, dtype=torch.uint8))


if __name__ == "__main__":
    unittest.main()
