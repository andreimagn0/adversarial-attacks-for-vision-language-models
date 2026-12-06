"""Surrogate CLIP contract checks: python -m unittest discover -s tests -v.

Most tests use tiny randomly initialized encoders built from config, so they run
on CPU with no downloads. The final test loads the real
``openai/clip-vit-base-patch16`` (several hundred MB) and runs only with
``RUN_DOWNLOAD_TESTS=1``; ``scripts/check_surrogates.py`` is the full real-weights
check. Classes that need ``transformers`` or ``open_clip`` skip when it is not
installed.
"""

import importlib.util
import os
import unittest

import torch
from torch import nn

HAS_TRANSFORMERS = importlib.util.find_spec("transformers") is not None
HAS_OPEN_CLIP = importlib.util.find_spec("open_clip") is not None

if HAS_TRANSFORMERS:
    from transformers import CLIPVisionConfig, CLIPVisionModelWithProjection
if HAS_OPEN_CLIP:
    import open_clip
    from open_clip.transformer import VisionTransformer

from src.models.preprocess import to_clip_inputs
from src.attacks.surrogates import (
    BLACK_BOX,
    GRAY_BOX,
    LAION_MEAN,
    LAION_STD,
    OPENAI_MEAN,
    OPENAI_STD,
    REGISTRY,
    Surrogate,
    SurrogateSpec,
    differentiable_resize,
    load_surrogate,
)


def tiny_hf_spec(input_size=28):
    return SurrogateSpec(
        name="tiny-hf", threat_model=BLACK_BOX, input_size=input_size,
        backend="hf", source="", pretrained=None,
        mean=OPENAI_MEAN, std=OPENAI_STD,
    )


def tiny_open_clip_spec(input_size=28):
    return SurrogateSpec(
        name="tiny-open-clip", threat_model=BLACK_BOX, input_size=input_size,
        backend="open_clip", source="", pretrained=None,
        mean=LAION_MEAN, std=LAION_STD,
    )


def tiny_hf_surrogate(input_size=28, seed=0):
    torch.manual_seed(seed)
    config = CLIPVisionConfig(
        hidden_size=32, intermediate_size=37, num_hidden_layers=3,
        num_attention_heads=4, image_size=28, patch_size=14, projection_dim=16,
    )
    return Surrogate(tiny_hf_spec(input_size), CLIPVisionModelWithProjection(config))


class _TinyOpenCLIP(nn.Module):
    """Minimal stand-in exposing the open_clip attributes Surrogate touches."""

    def __init__(self):
        super().__init__()
        self.visual = VisionTransformer(
            image_size=28, patch_size=14, width=32, layers=3, heads=4,
            mlp_ratio=4.0, output_dim=16,
        )

    def encode_image(self, x):
        return self.visual(x)


def tiny_open_clip_surrogate(input_size=28, seed=0):
    torch.manual_seed(seed)
    return Surrogate(tiny_open_clip_spec(input_size), _TinyOpenCLIP())


def random_pixels(batch=2, size=32, seed=1):
    generator = torch.Generator().manual_seed(seed)
    return torch.rand(batch, 3, size, size, generator=generator)


class RegistryTests(unittest.TestCase):
    def test_registry_names_threat_models_and_sizes(self):
        self.assertEqual(
            {name: (s.threat_model, s.input_size) for name, s in REGISTRY.items()},
            {
                "clip-vit-large-patch14-336": (GRAY_BOX, 336),
                "clip-vit-base-patch16": (BLACK_BOX, 224),
                "open-clip-vit-l-14-laion2b": (BLACK_BOX, 224),
            },
        )

    def test_only_the_llava_tower_is_gray_box(self):
        gray = [s.source for s in REGISTRY.values() if s.threat_model == GRAY_BOX]
        self.assertEqual(gray, ["openai/clip-vit-large-patch14-336"])

    @unittest.skipUnless(HAS_OPEN_CLIP, "needs open_clip")
    def test_open_clip_tag_is_laion_l14(self):
        spec = REGISTRY["open-clip-vit-l-14-laion2b"]
        self.assertEqual((spec.source, spec.pretrained), ("ViT-L-14", "laion2b_s32b_b82k"))
        self.assertIn(
            "laion2b_s32b_b82k",
            [tag for name, tag in open_clip.list_pretrained() if name == "ViT-L-14"],
        )

    def test_unknown_name_raises_without_loading(self):
        with self.assertRaises(KeyError):
            load_surrogate("not-a-surrogate")


class ResizeTests(unittest.TestCase):
    def test_same_size_is_identity(self):
        x = random_pixels(size=28)
        self.assertIs(differentiable_resize(x, 28), x)

    def test_resize_shape_and_dtype(self):
        out = differentiable_resize(random_pixels(size=32), 28)
        self.assertEqual(tuple(out.shape), (2, 3, 28, 28))
        self.assertEqual(out.dtype, torch.float32)

    def test_resize_gradcheck_float64(self):
        x = random_pixels(batch=1, size=9).double().requires_grad_(True)
        self.assertTrue(
            torch.autograd.gradcheck(lambda t: differentiable_resize(t, 7), (x,))
        )

    def test_resize_gradient_is_nonzero(self):
        x = random_pixels(size=32).requires_grad_(True)
        differentiable_resize(x, 28).sum().backward()
        self.assertIsNotNone(x.grad)
        self.assertGreater(x.grad.abs().sum().item(), 0.0)


class _EncoderContract:
    """Shared checks; subclasses provide ``make_surrogate``."""

    def make_surrogate(self):
        raise NotImplementedError

    def test_embed_shape_and_unit_norm(self):
        s = self.make_surrogate()
        emb = s.embed(random_pixels(batch=3, size=32))
        self.assertEqual(tuple(emb.shape), (3, 16))
        torch.testing.assert_close(emb.norm(dim=-1), torch.ones(3), atol=1e-5, rtol=0)

    def test_patch_features_shape_drops_cls(self):
        s = self.make_surrogate()
        tokens = s.patch_features(random_pixels(batch=2, size=32))
        # 28 px / patch 14 -> 2x2 = 4 patches; CLS dropped; width 32.
        self.assertEqual(tuple(tokens.shape), (2, 4, 32))

    def test_embed_gradient_reaches_pixels(self):
        s = self.make_surrogate()
        x = random_pixels(batch=2, size=32).requires_grad_(True)
        w = torch.randn(2, 16, generator=torch.Generator().manual_seed(3))
        (s.embed(x) * w).sum().backward()
        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all().item())
        self.assertGreater(x.grad.abs().sum().item(), 0.0)

    def test_patch_gradient_reaches_pixels(self):
        s = self.make_surrogate()
        x = random_pixels(batch=2, size=32).requires_grad_(True)
        s.patch_features(x).square().sum().backward()
        self.assertIsNotNone(x.grad)
        self.assertGreater(x.grad.abs().sum().item(), 0.0)

    def test_parameters_are_frozen(self):
        s = self.make_surrogate()
        self.assertFalse(any(p.requires_grad for p in s.model.parameters()))
        self.assertFalse(s.model.training)

    def test_rejects_out_of_range_and_bad_shape(self):
        s = self.make_surrogate()
        with self.assertRaises(ValueError):
            s.embed(random_pixels(size=32) * 2.0)
        with self.assertRaises(ValueError):
            s.embed(torch.rand(2, 4, 32, 32))
        with self.assertRaises(TypeError):
            s.embed(torch.rand(2, 3, 32, 32, dtype=torch.float64).numpy())


@unittest.skipUnless(HAS_TRANSFORMERS, "needs transformers")
class HFTinyContractTests(_EncoderContract, unittest.TestCase):
    def make_surrogate(self):
        return tiny_hf_surrogate()

    def test_patch_features_match_hidden_states_minus_two(self):
        s = self.make_surrogate()
        x = random_pixels(batch=2, size=32)
        pixels = s.preprocess(x)
        with torch.no_grad():  # test oracle only, not the gradient path
            hidden = s.model(pixel_values=pixels, output_hidden_states=True).hidden_states
        torch.testing.assert_close(
            s.patch_features(x), hidden[-2][:, 1:, :], atol=1e-6, rtol=1e-5
        )


@unittest.skipUnless(HAS_OPEN_CLIP, "needs open_clip")
class OpenCLIPTinyContractTests(_EncoderContract, unittest.TestCase):
    def make_surrogate(self):
        return tiny_open_clip_surrogate()

    def test_patch_features_are_the_last_block_input(self):
        s = self.make_surrogate()
        x = random_pixels(batch=2, size=32)
        seen = []
        hook = s.model.visual.transformer.resblocks[-1].register_forward_pre_hook(
            lambda module, args: seen.append(args[0])
        )
        try:
            with torch.no_grad():  # test oracle only
                s.model.encode_image(s.preprocess(x))
        finally:
            hook.remove()
        torch.testing.assert_close(
            s.patch_features(x), seen[0][:, 1:, :], atol=1e-6, rtol=1e-5
        )

    def test_embed_matches_encode_image(self):
        s = self.make_surrogate()
        x = random_pixels(batch=2, size=32)
        with torch.no_grad():  # test oracle only
            expected = torch.nn.functional.normalize(
                s.model.encode_image(s.preprocess(x)), dim=-1
            )
        torch.testing.assert_close(s.embed(x), expected, atol=1e-6, rtol=1e-5)


@unittest.skipUnless(HAS_TRANSFORMERS, "needs transformers")
class PreprocessTests(unittest.TestCase):
    def test_matches_target_wrapper_at_336(self):
        # No resize at 336 px: the gray-box surrogate sees #12's CLIP input.
        s = tiny_hf_surrogate(input_size=336)
        x = random_pixels(batch=1, size=336)
        torch.testing.assert_close(
            s.preprocess(x), to_clip_inputs(x, OPENAI_MEAN, OPENAI_STD)
        )

    def test_normalized_range_matches_spec_constants(self):
        s = tiny_hf_surrogate(input_size=28)
        out = s.preprocess(torch.stack([torch.zeros(3, 28, 28), torch.ones(3, 28, 28)]))
        mean = torch.tensor(OPENAI_MEAN).view(1, 3, 1, 1)
        std = torch.tensor(OPENAI_STD).view(1, 3, 1, 1)
        torch.testing.assert_close(out[0:1], ((0 - mean) / std).expand(1, 3, 28, 28))
        torch.testing.assert_close(out[1:2], ((1 - mean) / std).expand(1, 3, 28, 28))

    def test_overshoot_is_clamped_before_normalization(self):
        # Bicubic overshoot on a step edge must not leave [0, 1] before normalizing.
        s = tiny_hf_surrogate(input_size=28)
        x = torch.zeros(1, 3, 32, 32)
        x[..., 16:] = 1.0
        out = s.preprocess(x)
        lo = ((0 - torch.tensor(OPENAI_MEAN)) / torch.tensor(OPENAI_STD)).min()
        hi = ((1 - torch.tensor(OPENAI_MEAN)) / torch.tensor(OPENAI_STD)).max()
        self.assertGreaterEqual(out.min().item(), lo.item() - 1e-5)
        self.assertLessEqual(out.max().item(), hi.item() + 1e-5)


@unittest.skipUnless(HAS_TRANSFORMERS, "needs transformers")
@unittest.skipUnless(
    os.environ.get("RUN_DOWNLOAD_TESTS") == "1",
    "downloads real weights; set RUN_DOWNLOAD_TESTS=1 to run",
)
class DownloadGatedTest(unittest.TestCase):
    def test_real_clip_vit_base_patch16_embed(self):
        try:
            s = load_surrogate("clip-vit-base-patch16", device="cpu")
        except OSError as error:
            self.skipTest(f"could not download openai/clip-vit-base-patch16: {error}")
        self.assertEqual(s.input_size, 224)
        self.assertEqual(s.threat_model, BLACK_BOX)
        x = random_pixels(batch=2, size=336).requires_grad_(True)
        emb = s.embed(x)
        self.assertEqual(tuple(emb.shape), (2, 512))
        torch.testing.assert_close(emb.norm(dim=-1), torch.ones(2), atol=1e-5, rtol=0)
        emb.sum().backward()
        self.assertGreater(x.grad.abs().sum().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
