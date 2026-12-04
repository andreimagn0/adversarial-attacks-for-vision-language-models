"""Gaussian-defense checks with an independent NumPy convolution reference."""

import math
import unittest

import numpy as np
import torch

from src.defenses import Defense, GaussianBlurDefense


def gaussian_reference(x, sigma):
    """Full 2-D convolution and edge replication, independent of torch conv2d."""
    radius = math.ceil(3 * sigma)
    axis = np.arange(-radius, radius + 1, dtype=np.float64)
    yy, xx = np.meshgrid(axis, axis, indexing="ij")
    kernel = np.exp(-(xx * xx + yy * yy) / (2 * sigma * sigma))
    kernel /= kernel.sum()
    padded = np.pad(x, ((0, 0), (0, 0), (radius, radius), (radius, radius)), mode="edge")
    result = np.zeros_like(x, dtype=np.float64)
    height, width = x.shape[-2:]
    for row in range(kernel.shape[0]):
        for col in range(kernel.shape[1]):
            result += kernel[row, col] * padded[:, :, row:row + height, col:col + width]
    return result


def fixture(dtype=torch.float64):
    return torch.linspace(0.05, 0.95, 2 * 3 * 5 * 9, dtype=dtype).reshape(2, 3, 5, 9)


class GaussianBlurDefenseTests(unittest.TestCase):
    def test_presets_match_numpy_reference_including_boundaries(self):
        x = fixture()
        for sigma in (0.5, 1.0, 1.5):
            with self.subTest(sigma=sigma):
                actual = GaussianBlurDefense(sigma).defend(x)
                expected = torch.from_numpy(gaussian_reference(x.numpy(), sigma))
                torch.testing.assert_close(actual, expected, rtol=0, atol=1e-12)
                self.assertFalse(torch.equal(actual, x))

    def test_default_callable_and_shared_interface(self):
        x = fixture()
        blur = GaussianBlurDefense()
        defense: Defense = blur
        torch.testing.assert_close(defense.defend(x), GaussianBlurDefense(1.0)(x))
        torch.testing.assert_close(blur(x), defense.defend(x))

    def test_impulse_has_derived_support_and_no_channel_leakage(self):
        for sigma in (0.5, 1.0, 1.5):
            with self.subTest(sigma=sigma):
                x = torch.zeros(1, 3, 21, 21, dtype=torch.float64)
                x[0, 0, 10, 10] = 1
                y = GaussianBlurDefense(sigma)(x)
                radius = math.ceil(3 * sigma)
                nonzero = torch.nonzero(y[0, 0])
                self.assertEqual(nonzero[:, 0].min().item(), 10 - radius)
                self.assertEqual(nonzero[:, 0].max().item(), 10 + radius)
                self.assertEqual(nonzero[:, 1].min().item(), 10 - radius)
                self.assertEqual(nonzero[:, 1].max().item(), 10 + radius)
                self.assertAlmostEqual(y[0, 0].sum().item(), 1, places=12)
                torch.testing.assert_close(y[0, 0], y[0, 0].flip(0), rtol=0, atol=1e-15)
                torch.testing.assert_close(y[0, 0], y[0, 0].flip(1), rtol=0, atol=1e-15)
                self.assertEqual(torch.count_nonzero(y[:, 1:]).item(), 0)

    def test_constants_and_tiny_dimensions_use_replicated_edges(self):
        for shape in ((1, 3, 1, 1), (1, 3, 1, 7), (1, 3, 7, 1), (1, 3, 3, 4)):
            for sigma in (0.5, 1.0, 1.5):
                with self.subTest(shape=shape, sigma=sigma):
                    x = torch.zeros(shape, dtype=torch.float64)
                    x[:, 1] = 0.5
                    x[:, 2] = 1
                    torch.testing.assert_close(GaussianBlurDefense(sigma)(x), x, rtol=0, atol=1e-12)

    def test_batch_independence_and_no_input_or_output_aliasing(self):
        x = fixture()
        before = x.clone()
        blur = GaussianBlurDefense(1.5)
        y = blur(x)
        expected = torch.cat([blur(item.unsqueeze(0)) for item in x])
        torch.testing.assert_close(y, expected, rtol=0, atol=1e-12)
        y.zero_()
        torch.testing.assert_close(x, before, rtol=0, atol=0)

    def test_noncontiguous_and_expanded_tensors(self):
        for x in (fixture().transpose(-1, -2), fixture()[:1].expand(3, -1, -1, -1)):
            with self.subTest(strides=x.stride()):
                self.assertFalse(x.is_contiguous())
                before = x.clone()
                torch.testing.assert_close(GaussianBlurDefense()(x), GaussianBlurDefense()(x.contiguous()))
                torch.testing.assert_close(x, before, rtol=0, atol=0)

    def test_dtype_shape_device_and_range(self):
        tolerances = {torch.float16: 0.0005, torch.bfloat16: 0.004,
                      torch.float32: 3e-7, torch.float64: 1e-12}
        for dtype, tolerance in tolerances.items():
            with self.subTest(dtype=dtype):
                x = fixture(dtype)
                y = GaussianBlurDefense()(x)
                expected = torch.from_numpy(gaussian_reference(x.double().numpy(), 1.0))
                self.assertEqual(y.shape, x.shape)
                self.assertEqual(y.dtype, dtype)
                self.assertEqual(y.device, x.device)
                self.assertTrue(torch.isfinite(y).all().item())
                self.assertGreaterEqual(y.min().item(), 0)
                self.assertLessEqual(y.max().item(), 1)
                torch.testing.assert_close(y.double(), expected, rtol=0, atol=tolerance)

    def test_gradient_is_real_nonzero_and_matches_finite_differences(self):
        x = fixture()[:1, :, :3, :4].clone().requires_grad_()
        blur = GaussianBlurDefense(0.5)
        y = blur(x)
        self.assertTrue(y.requires_grad)
        gradient, = torch.autograd.grad(y.square().sum(), x)
        self.assertTrue(torch.isfinite(gradient).all().item())
        self.assertGreater(gradient.abs().sum().item(), 0)
        self.assertTrue(torch.autograd.gradcheck(blur.defend, (x,), fast_mode=True))

    def test_gradient_matches_independent_boundary_adjoint_for_every_sigma(self):
        # Replicated boundary pixels contribute to several output positions.
        # Different output weights reveal incorrect edge gradients or a fake
        # identity backward path, even when the forward blur looks correct.
        x = torch.linspace(0.2, 0.8, 18, dtype=torch.float64).reshape(1, 3, 2, 3)
        x.requires_grad_()
        weights = torch.linspace(-0.7, 1.3, 18, dtype=torch.float64).reshape_as(x)
        for sigma in (0.5, 1.0, 1.5):
            with self.subTest(sigma=sigma):
                actual, = torch.autograd.grad((GaussianBlurDefense(sigma)(x) * weights).sum(), x)
                expected = np.zeros(x.shape, dtype=np.float64)
                for index in np.ndindex(x.shape):
                    basis = np.zeros(x.shape, dtype=np.float64)
                    basis[index] = 1
                    expected[index] = (gaussian_reference(basis, sigma) * weights.numpy()).sum()
                torch.testing.assert_close(actual, torch.from_numpy(expected), rtol=0, atol=1e-12)

    def test_endpoint_pixels_stay_in_range_at_every_working_precision(self):
        # Normalizing and convolving in float32 can overshoot one by an ulp;
        # the documented range contract also applies to endpoint-valued images.
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            for sigma in (0.5, 1.0, 1.5):
                with self.subTest(dtype=dtype, sigma=sigma):
                    x = torch.zeros(1, 3, 3, 7, dtype=dtype)
                    x[:, 1] = 1
                    x[:, 2] = torch.linspace(0, 1, 21, dtype=dtype).reshape(3, 7)
                    actual = GaussianBlurDefense(sigma)(x)
                    self.assertGreaterEqual(actual.min().item(), 0)
                    self.assertLessEqual(actual.max().item(), 1)
                    self.assertEqual(torch.count_nonzero(actual[:, 0]).item(), 0)
                    torch.testing.assert_close(actual[:, 1], x[:, 1], rtol=0, atol=3e-7)

    def test_cpu_autocast_does_not_change_float32_computation(self):
        x = fixture(torch.float32)
        expected = GaussianBlurDefense()(x)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            actual = GaussianBlurDefense()(x)
        self.assertEqual(actual.dtype, torch.float32)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_sigma_validation(self):
        for sigma in (True, False, "1", None, [1]):
            with self.subTest(sigma=sigma), self.assertRaises(TypeError):
                GaussianBlurDefense(sigma)
        for sigma in (0, -1, 0.7, 2, float("nan"), float("inf"), -float("inf")):
            with self.subTest(sigma=sigma), self.assertRaises(ValueError):
                GaussianBlurDefense(sigma)
        GaussianBlurDefense(1)

    def test_input_validation(self):
        for x in (None, np.zeros((1, 3, 3, 3)), torch.zeros(1, 3, 3, 3, dtype=torch.int64),
                  torch.zeros(1, 3, 3, 3, dtype=torch.complex64), torch.zeros(1, 3, 3, 3).to_sparse()):
            with self.subTest(type=type(x)), self.assertRaises(TypeError):
                GaussianBlurDefense()(x)
        for shape in ((3, 3, 3), (1, 1, 3, 3), (0, 3, 3, 3), (1, 3, 0, 3), (1, 3, 3, 0)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                GaussianBlurDefense()(torch.zeros(shape))
        for value in (-0.01, 1.01, float("nan"), float("inf"), -float("inf")):
            x = torch.zeros(1, 3, 3, 3)
            x[0, 0, 0, 0] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                GaussianBlurDefense()(x)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_autocast_does_not_change_float32_computation(self):
        x = fixture(torch.float32).cuda().requires_grad_()
        for sigma in (0.5, 1.0, 1.5):
            blur = GaussianBlurDefense(sigma)
            expected = blur(x)
            for autocast_dtype in (torch.float16, torch.bfloat16):
                with self.subTest(sigma=sigma, autocast_dtype=autocast_dtype):
                    with torch.autocast(device_type="cuda", dtype=autocast_dtype):
                        actual = blur(x)
                    self.assertEqual(actual.dtype, torch.float32)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    actual_gradient, = torch.autograd.grad(actual.square().sum(), x)
                    expected_gradient, = torch.autograd.grad(expected.square().sum(), x,
                                                             retain_graph=True)
                    # CUDA's replicated-padding backward can accumulate in
                    # different orders, so do not require bitwise gradients.
                    torch.testing.assert_close(actual_gradient, expected_gradient,
                                               rtol=1e-6, atol=1e-7)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_preserves_dtype_device_and_gradients(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            for sigma in (0.5, 1.0, 1.5):
                with self.subTest(dtype=dtype, sigma=sigma):
                    cpu = fixture(dtype)
                    x = cpu.cuda().requires_grad_()
                    before = x.detach().clone()
                    y = GaussianBlurDefense(sigma)(x)
                    self.assertEqual(y.dtype, dtype)
                    self.assertEqual(y.device, x.device)
                    self.assertEqual(y.shape, x.shape)
                    torch.testing.assert_close(y.cpu(), GaussianBlurDefense(sigma)(cpu),
                                               rtol=0, atol=0.004 if dtype==torch.bfloat16 else 5e-4)
                    y.float().square().sum().backward()
                    self.assertTrue(torch.isfinite(x.grad).all().item())
                    self.assertGreater(x.grad.abs().sum().item(), 0)
                    torch.testing.assert_close(x.detach(), before, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
