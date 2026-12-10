"""Model-wrapper contract checks that need no weights, network, or transformers.

Real-model behavior is checked on GPU with scripts/check_models.py.
"""

import importlib.util
import unittest
from unittest.mock import patch, Mock
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch

from src.models import (
    INSTRUCTION,
    MAX_NEW_TOKENS,
    MODEL_NAMES,
    SIDE,
    VLMWrapper,
    canonical_image,
    load_model,
    prepare_image,
)
from src.models.base import question_text
from src.models.llava import SKIP_MODULES, llava_prompt


def pil_fixture(width, height):
    rows, cols = np.indices((height, width))
    pixels = np.stack(((rows * 7) % 256, (cols * 5) % 256, ((rows + cols) * 3) % 256), axis=-1)
    return Image.fromarray(pixels.astype(np.uint8))


class _Features(dict):
    """Minimal stand-in for transformers.BatchFeature."""

    def to(self, device, dtype=None):
        return _Features({
            k: v.to(device=device, dtype=dtype) if v.is_floating_point() else v.to(device)
            for k, v in self.items()
        })


class _FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 2


class _FakeProcessor:
    tokenizer = _FakeTokenizer()

    def batch_decode(self, ids, skip_special_tokens=True):
        self.decoded = ids.tolist()
        return ["  red \n"]


class _FakeModel:
    training = False
    device = torch.device("cpu")
    dtype = torch.bfloat16

    def generate(self, **kwargs):
        self.kwargs = kwargs
        self.grad_enabled = torch.is_grad_enabled()
        self.inference_mode = torch.is_inference_mode_enabled()
        prompt = kwargs["input_ids"]
        return torch.cat((prompt, torch.tensor([[7, 8, 2]])), dim=1)


class _FakeWrapper(VLMWrapper):
    def build_inputs(self, pixels, question):
        self.pixels = pixels
        return _Features(input_ids=torch.tensor([[1, 5, 6]]), pixel_values=pixels[None])


class ImagePreparationTests(unittest.TestCase):
    def test_pil_shortest_side_resize_and_center_crop(self):
        for size in ((640, 480), (480, 640), (500, 500), (SIDE, SIDE)):
            with self.subTest(size=size):
                image = canonical_image(pil_fixture(*size))
                self.assertEqual(image.size, (SIDE, SIDE))
                self.assertEqual(image.mode, "RGB")

    def test_crop_matches_independent_reference(self):
        cases = (
            ((640, 480), (448, SIDE)),
            ((480, 640), (SIDE, 448)),
            ((640, 427), (503, SIDE)),
            ((427, 640), (SIDE, 503)),
        )
        for size, resized_size in cases:
            with self.subTest(size=size):
                image = pil_fixture(*size)
                resized = image.resize(resized_size, Image.BICUBIC)
                left, top = ((dim - SIDE) // 2 for dim in resized_size)
                expected = resized.crop((left, top, left + SIDE, top + SIDE))
                self.assertEqual(canonical_image(image).tobytes(), expected.tobytes())

    def test_canonical_pil_is_unchanged(self):
        image = pil_fixture(SIDE, SIDE)
        x = prepare_image(image)
        expected = torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float() / 255
        torch.testing.assert_close(x, expected, rtol=0, atol=0)
        self.assertEqual(x.dtype, torch.float32)

    def test_tensor_passes_through_without_8bit_round_trip(self):
        x = torch.rand(3, SIDE, SIDE, dtype=torch.float64)
        y = prepare_image(x)
        torch.testing.assert_close(y, x.float(), rtol=0, atol=0)
        torch.testing.assert_close(prepare_image(x[None]), y, rtol=0, atol=0)
        self.assertNotEqual(torch.unique(y * 255 % 1).numel(), 1)

    def test_tensor_contract_errors(self):
        good = torch.rand(3, SIDE, SIDE)
        with self.assertRaises(TypeError):
            prepare_image((good * 255).to(torch.uint8))
        with self.assertRaises(TypeError):
            prepare_image(good.numpy())
        for bad in (torch.rand(3, 224, 224), torch.rand(2, 3, SIDE, SIDE), good + 1,
                    good.masked_fill(good > 0.5, float("nan"))):
            with self.subTest(shape=tuple(bad.shape)):
                with self.assertRaises(ValueError):
                    prepare_image(bad)


class PromptAndRegistryTests(unittest.TestCase):
    def test_shared_instruction(self):
        self.assertEqual(question_text("What color?"),
                         "What color?\nAnswer the question using a single word or phrase.")
        self.assertEqual(
            llava_prompt("What color?"),
            "USER: <image>\nWhat color?\nAnswer the question using a single word or phrase. ASSISTANT:",
        )
        self.assertIn(INSTRUCTION, llava_prompt("q"))

    def test_registry_names(self):
        self.assertEqual(
            MODEL_NAMES,
            ("qwen2.5-vl-3b", "qwen2.5-vl-7b", "qwen2.5-vl-7b-4bit", "llava-1.5-7b-4bit"),
        )
        with self.assertRaises(ValueError):
            load_model("llava-1.5-7b")

    @unittest.skipUnless(importlib.util.find_spec("transformers"), "transformers not installed")
    def test_llava_skip_list_protects_vision_side_only(self):
        from transformers import CLIPVisionConfig, LlamaConfig, LlavaConfig, LlavaForConditionalGeneration
        from transformers.quantizers.quantizers_utils import should_convert_module

        config = LlavaConfig(
            vision_config=CLIPVisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                           num_attention_heads=4, image_size=SIDE, patch_size=14),
            text_config=LlamaConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                    num_attention_heads=4, num_key_value_heads=2, vocab_size=128),
        )
        with torch.device("meta"):
            model = LlavaForConditionalGeneration(config)
        quantized = {"vision_tower": 0, "multi_modal_projector": 0, "language_model": 0, "lm_head": 0}
        kept = dict(quantized)
        for name, module in model.named_modules():
            if isinstance(module, torch.nn.Linear):
                part = name.split(".")[1] if name.startswith("model.") else name
                bucket = quantized if should_convert_module(name, SKIP_MODULES) else kept
                bucket[part] += 1
        self.assertEqual(quantized["vision_tower"], 0)
        self.assertEqual(quantized["multi_modal_projector"], 0)
        self.assertEqual(quantized["lm_head"], 0)
        self.assertGreater(kept["vision_tower"], 0)
        self.assertGreater(quantized["language_model"], 0)
        self.assertEqual(kept["language_model"], 0)


class CheckpointPinTests(unittest.TestCase):
    def test_model_dispatch_forwards_both_revision_pins(self):
        import src.models as models
        loader = Mock(return_value="wrapper")
        with patch.dict(models._LOADERS, {"fixture": loader}):
            self.assertEqual(models.load_model("fixture", device="cpu", seed=4,
                revision="a" * 40, processor_revision="b" * 40), "wrapper")
        loader.assert_called_once_with(device="cpu", seed=4,
            revision="a" * 40, processor_revision="b" * 40)

    def test_mutable_refs_resolve_to_snapshot_commits_and_pins_need_no_lookup(self):
        import src.models as models
        downloader = Mock(side_effect=[
            "/cache/models--qwen/snapshots/" + "a" * 40 + "/config.json",
            "/cache/models--qwen/snapshots/" + "b" * 40 + "/config.json"])
        with patch.dict("sys.modules", {"huggingface_hub": SimpleNamespace(hf_hub_download=downloader)}):
            resolved = models.resolve_model_revisions("qwen2.5-vl-3b",
                revision="main", processor_revision="processor-branch")
            self.assertEqual(resolved["revision"], "a" * 40)
            self.assertEqual(resolved["processor_revision"], "b" * 40)
            downloader.reset_mock()
            self.assertEqual(models.resolve_model_revisions("qwen2.5-vl-3b",
                revision="c" * 40)["processor_revision"], "c" * 40)
            downloader.assert_not_called()


class AnswerTests(unittest.TestCase):
    def test_greedy_new_tokens_only_stripped(self):
        model, processor = _FakeModel(), _FakeProcessor()
        wrapper = _FakeWrapper(model, processor)
        x = torch.rand(1, 3, SIDE, SIDE, requires_grad=True)
        self.assertEqual(wrapper.answer(x, "What color?"), "red")
        self.assertEqual(processor.decoded, [[7, 8, 2]])
        self.assertFalse(model.kwargs["do_sample"])
        self.assertEqual(model.kwargs["max_new_tokens"], MAX_NEW_TOKENS)
        self.assertEqual(model.kwargs["pixel_values"].dtype, torch.bfloat16)
        self.assertTrue(model.inference_mode)
        self.assertFalse(model.grad_enabled)
        self.assertFalse(wrapper.pixels.requires_grad)

    def test_refuses_train_mode(self):
        model = _FakeModel()
        model.training = True
        with self.assertRaises(RuntimeError):
            _FakeWrapper(model, _FakeProcessor()).answer(torch.rand(3, SIDE, SIDE), "q")


if __name__ == "__main__":
    unittest.main()
