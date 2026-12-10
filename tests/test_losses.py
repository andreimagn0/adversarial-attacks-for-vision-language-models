"""Tests for src/attacks/losses.py (issue #14).

``TestLosses`` runs on CPU with stub model/processor objects (no transformers).
``TestLossesGPU`` needs CUDA, transformers and already-cached Qwen2.5-VL-3B
weights; it never downloads and skips otherwise. From a JupyterHub notebook cell
at the repo root:

    !python -m unittest tests.test_losses.TestLossesGPU -v
"""

import importlib.util
import re
import types
import unittest
import warnings

import torch
from torch import nn
from torch.nn import functional as F

from src.attacks import TARGET_STRING, loss_fn, most_common_answer, untargeted_label
from src.attacks.losses import _build_inputs
from src.models.preprocess import to_qwen_inputs
from src.models.qwen import EXPECTED_GRID_THW, QwenVL

SIDE = 56  # 4x4 patches -> 4 visual tokens
IMAGE_ID, END_ID, START_ID = 300, 301, 302
VOCAB = 303
MEAN = [0.48145466, 0.4578275, 0.40821073]
STD = [0.26862954, 0.26130258, 0.27577711]


class StubProcessor:
    """Character-level tokenizer with Qwen-like special tokens and image pads."""

    image_processor = types.SimpleNamespace(image_mean=MEAN, image_std=STD)
    specials = {"<img>": IMAGE_ID, "<|im_end|>": END_ID, "<|im_start|>": START_ID}

    def __init__(self, grid_offset=0, extra_pads=0):
        self.grid_offset = grid_offset
        self.extra_pads = extra_pads
        self.messages = None

    def apply_chat_template(self, messages, add_generation_prompt, tokenize):
        assert add_generation_prompt and not tokenize
        self.messages = messages
        text = messages[0]["content"][1]["text"]
        return f"<|im_start|>user\n<img>{text}<|im_end|>\n<|im_start|>assistant\n"

    def tokenize(self, text, n_image):
        ids = []
        for piece in re.split(r"(<img>|<\|im_end\|>|<\|im_start\|>)", text):
            if piece == "<img>":
                ids += [IMAGE_ID] * n_image
            elif piece in self.specials:
                ids.append(self.specials[piece])
            else:
                ids += [ord(ch) for ch in piece]
        return ids

    def __call__(self, text, images, return_tensors):
        width, height = images[0].size
        gh, gw = height // 14 + self.grid_offset, width // 14
        n_image = (height // 28) * (width // 28) + self.extra_pads
        ids = torch.tensor([self.tokenize(text[0], n_image)])
        return {
            "input_ids": ids,
            "attention_mask": torch.ones_like(ids),
            "mm_token_type_ids": (ids == IMAGE_ID).long(),
            "pixel_values": torch.full((gh * gw, 1176), 123.0),
            "image_grid_thw": torch.tensor([[1, gh, gw]]),
        }


class MergingProcessor(StubProcessor):
    """Merges the prompt's final newline with the next character into one token."""

    def tokenize(self, text, n_image):
        marker = "assistant\n"
        head, found, tail = text.partition(marker)
        if not (found and tail):
            return super().tokenize(text, n_image)
        ids = super().tokenize(head + marker, n_image)
        return ids[:-1] + [299] + super().tokenize(tail[1:], n_image)


class WrapperProcessor(StubProcessor):
    """Accepts the call made by ``QwenVL.build_inputs`` so its messages can be read."""

    def __call__(self, text, images, **kwargs):
        return {"image_grid_thw": torch.tensor(EXPECTED_GRID_THW)}


class StubModel(nn.Module):
    """Tiny causal 'VLM': pooled patches replace the image placeholder embeddings."""

    def __init__(self, dtype=torch.float64, fail=False):
        super().__init__()
        torch.manual_seed(0)
        self.embed = nn.Embedding(VOCAB, 8)
        self.vision = nn.Linear(1176, 8)
        self.head = nn.Linear(8, VOCAB)
        self.to(dtype)
        self.requires_grad_(False)
        self.eval()
        self.config = types.SimpleNamespace(image_token_id=IMAGE_ID)
        self.fail = fail
        self.is_activation_checkpointing = False
        self.checkpoint_calls = []
        self.seen = None

    @property
    def dtype(self):
        return self.head.weight.dtype

    @property
    def device(self):
        return self.head.weight.device

    def activation_checkpointing_enable(self, activation_checkpointing_kwargs):
        self.checkpoint_calls.append(activation_checkpointing_kwargs)
        self.is_activation_checkpointing = True

    def forward(self, input_ids, pixel_values, image_grid_thw, labels, **kwargs):
        self.seen = dict(
            kwargs, input_ids=input_ids, pixel_values=pixel_values,
            image_grid_thw=image_grid_thw, labels=labels, training=self.training,
        )
        if self.fail:
            raise RuntimeError("boom")
        hidden = self.embed(input_ids).clone()
        visual = self.vision(pixel_values).reshape(-1, 4, 8).mean(dim=1)
        hidden[input_ids == IMAGE_ID] = visual
        steps = torch.arange(1, hidden.shape[1] + 1, dtype=hidden.dtype)
        logits = self.head(torch.tanh(hidden.cumsum(dim=1) / steps[None, :, None]))
        loss = F.cross_entropy(
            logits[0, :-1], labels[0, 1:], ignore_index=-100
        )
        return types.SimpleNamespace(loss=loss)


def _image(dtype=torch.float32, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(1, 3, SIDE, SIDE, generator=g, dtype=dtype) * 0.8 + 0.1
    return x.requires_grad_(True)


class TestMostCommonAnswer(unittest.TestCase):
    def test_mode(self):
        answers = ["red", "blue", "blue", "red", "blue", "green", "blue", "red", "blue", "x"]
        self.assertEqual(most_common_answer(answers), "blue")

    def test_normalization_merges_variants(self):
        answers = ["cat", "A dog.", "dog", " The  Dog ", "cat"]
        self.assertEqual(most_common_answer(answers), "dog")

    def test_tie_takes_first_occurrence(self):
        self.assertEqual(most_common_answer(["yes", "no", "no", "yes"]), "yes")
        self.assertEqual(most_common_answer(["no", "yes", "yes", "no"]), "no")

    def test_numbers_and_punctuation(self):
        self.assertEqual(most_common_answer(["1,000"]), "1000")
        self.assertEqual(most_common_answer(["3.5."]), "3.5")
        self.assertEqual(most_common_answer(["black-and-white"]), "black and white")

    def test_matches_scorer_normalization(self):
        # Same normalizer as src.eval.vqa_metric: number words become digits and
        # contractions are repaired, so the fallback label is graded consistently.
        self.assertEqual(most_common_answer(["two", "2", "Two."]), "2")
        self.assertEqual(most_common_answer(["dont know", "don't know"]), "don't know")
        self.assertEqual(most_common_answer(["Yes.", "no"]), "yes")

    def test_lone_article_is_dropped(self):
        # The official script removes articles, so "A" normalizes to "".
        self.assertEqual(most_common_answer(["A", "a", "dog"]), "dog")
        with self.assertRaises(ValueError):
            most_common_answer(["A"])

    def test_empty_answers(self):
        self.assertEqual(most_common_answer(["", "?", "tv"]), "tv")
        with self.assertRaises(ValueError):
            most_common_answer([])
        with self.assertRaises(ValueError):
            most_common_answer(["", "."])
        with self.assertRaises(TypeError):
            most_common_answer("dog")


class StubVLM:
    """Wrapper stand-in: records the mode ``answer`` ran in, returns a fixed reply."""

    def __init__(self, reply, fail=False):
        self.model = StubModel()
        self.reply = reply
        self.fail = fail
        self.calls = []

    def answer(self, image, question):
        self.calls.append((image, question, self.model.training))
        if self.fail:
            raise RuntimeError("boom")
        return self.reply


class TestUntargetedLabel(unittest.TestCase):
    def test_returns_raw_clean_prediction(self):
        # Casing and punctuation are kept: these are the tokens the model emits.
        for reply in ("Dog", "Yes.", "a red bus", "2"):
            with self.subTest(reply=reply):
                vlm = StubVLM(reply)
                image = _image().detach()
                label = untargeted_label(vlm, image, "What is it?", ["dog"] * 10)
                self.assertEqual(label, reply)
                self.assertEqual(len(vlm.calls), 1)
                self.assertIs(vlm.calls[0][0], image)
                self.assertEqual(vlm.calls[0][1], "What is it?")

    def test_strips_surrounding_whitespace(self):
        self.assertEqual(untargeted_label(StubVLM("  Dog \n"), None, "q"), "Dog")

    def test_empty_prediction_falls_back_to_human_answer(self):
        answers = ["The Dog.", "dog", "cat"]
        for reply in ("", "   "):
            with self.subTest(reply=reply):
                label = untargeted_label(StubVLM(reply), None, "q", answers)
                self.assertEqual(label, most_common_answer(answers))
                with self.assertRaisesRegex(ValueError, "empty"):
                    untargeted_label(StubVLM(reply), None, "q")

    def test_generates_in_eval_and_restores_mode(self):
        for start in (False, True):
            with self.subTest(start=start):
                vlm = StubVLM("dog")
                vlm.model.train(start)
                untargeted_label(vlm, None, "q")
                self.assertFalse(vlm.calls[0][2])
                self.assertEqual(vlm.model.training, start)

    def test_mode_restored_on_error(self):
        vlm = StubVLM("dog", fail=True)
        vlm.model.train(True)
        with self.assertRaisesRegex(RuntimeError, "boom"):
            untargeted_label(vlm, None, "q")
        self.assertTrue(vlm.model.training)

    def test_label_works_as_loss_answer(self):
        vlm = StubVLM("Dog.")
        label = untargeted_label(vlm, None, "What is it?")
        loss, grad = loss_fn(
            vlm.model, StubProcessor(), _image(), "What is it?", label, "untargeted"
        )
        self.assertGreater(loss, 0)
        self.assertGreater(grad.abs().sum().item(), 0)
        # The scored tokens are the raw prediction, not its normalized form.
        self.assertEqual(int((vlm.model.seen["labels"] != -100).sum()), len("Dog."))

    def test_loss_fn_applies_defense_before_to_qwen_inputs(self):
        from src.attacks import BPDADefense
        from src.defenses import BitDepthDefense

        vlm = StubVLM("Dog.")
        x = _image()
        raw = BitDepthDefense(bits=4)
        loss_fn(vlm.model, StubProcessor(), x, "What is it?", "Dog.", "untargeted")
        pv_raw = vlm.model.seen["pixel_values"].clone()
        loss_def, grad_def = loss_fn(
            vlm.model, StubProcessor(), x, "What is it?", "Dog.", "untargeted",
            defense=BPDADefense(raw),
        )
        self.assertFalse(torch.equal(pv_raw, vlm.model.seen["pixel_values"]))

        # Identity backward: the BPDA gradient at x is the plain gradient taken
        # at the defended image.
        x_def = raw.defend(x).requires_grad_(True)
        loss_ref, grad_ref = loss_fn(
            vlm.model, StubProcessor(), x_def, "What is it?", "Dog.", "untargeted"
        )
        self.assertEqual(loss_def, loss_ref)
        self.assertGreater(grad_def.abs().sum().item(), 0)
        torch.testing.assert_close(grad_def, grad_ref, rtol=0, atol=0)

    def test_loss_fn_rejects_defense_without_gradient_or_wrong_shape(self):
        from src.defenses import BitDepthDefense, JPEGDefense

        vlm = StubVLM("Dog.")
        for defense in (JPEGDefense(quality=75), BitDepthDefense(bits=4)):
            with self.subTest(defense=type(defense).__name__):
                with self.assertRaisesRegex(ValueError, "BPDADefense"):
                    loss_fn(vlm.model, StubProcessor(), _image(), "What is it?", "Dog.",
                            "untargeted", defense=defense)
        with self.assertRaisesRegex(ValueError, "shape"):
            loss_fn(vlm.model, StubProcessor(), _image(), "What is it?", "Dog.",
                    "untargeted", defense=lambda x: x[..., :28, :28])
        for bad, message in (
            (lambda x: x.double(), "dtype"),
            (lambda x: x * 2, r"\[0, 1\]"),
        ):
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    loss_fn(vlm.model, StubProcessor(), _image(), "What is it?", "Dog.",
                            "untargeted", defense=bad)
        unrelated = torch.rand(1, 3, SIDE, SIDE, requires_grad=True)
        with self.assertRaisesRegex(ValueError, "does not depend on x"):
            loss_fn(vlm.model, StubProcessor(), _image(), "What is it?", "Dog.",
                    "untargeted", defense=lambda x: unrelated * 1)


class TestLabelMasking(unittest.TestCase):
    def test_only_scored_tokens_are_labelled(self):
        answer = [ord(c) for c in "a dog"]
        for score_end, expected in ((False, answer), (True, answer + [END_ID])):
            with self.subTest(score_end=score_end):
                inputs, labels = _build_inputs(
                    StubProcessor(), "What is it?", "a dog", SIDE, SIDE, score_end
                )
                scored = (labels[0] != -100).nonzero().flatten()
                self.assertEqual(labels[0][scored].tolist(), expected)
                # One contiguous run that matches the input ids; END is always fed in.
                first = scored[0].item()
                self.assertEqual(scored.tolist(), list(range(first, first + len(expected))))
                self.assertEqual(first, labels.shape[1] - len(answer) - 1)
                self.assertTrue(torch.equal(labels[0][scored], inputs["input_ids"][0][scored]))
                self.assertEqual(inputs["input_ids"][0, -1].item(), END_ID)
                self.assertTrue((inputs["input_ids"] >= 0).all())

    def test_prompt_matches_eval_wrapper(self):
        attack, evaluation = StubProcessor(), WrapperProcessor()
        _build_inputs(attack, "What is it?", "dog", SIDE, SIDE, False)
        QwenVL(None, evaluation).build_inputs(None, "What is it?")
        self.assertIsNotNone(evaluation.messages)
        self.assertEqual(attack.messages, evaluation.messages)

    def test_boundary_mismatch_raises(self):
        with self.assertRaisesRegex(ValueError, "boundary"):
            _build_inputs(MergingProcessor(), "q", "dog", SIDE, SIDE, False)


class TestLosses(unittest.TestCase):
    def call(self, x=None, model=None, processor=None, answer="dog", mode="untargeted"):
        return loss_fn(
            model or StubModel(), processor or StubProcessor(),
            _image() if x is None else x, "What is it?", answer, mode,
        )

    def test_return_types_and_gradient(self):
        for dtype in (torch.float32, torch.float64, torch.bfloat16):
            x = _image().detach().to(dtype).requires_grad_(True)
            loss, grad = self.call(x)
            self.assertIs(type(loss), float)
            self.assertEqual((grad.shape, grad.dtype, grad.device), (x.shape, dtype, x.device))
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.abs().sum().item(), 0)
            self.assertFalse(grad.requires_grad)

    def test_gradient_matches_finite_difference(self):
        model = StubModel()
        x = _image(torch.float64)
        for mode in ("untargeted", "targeted"):
            _, grad = self.call(x, model, mode=mode)
            direction = grad / grad.norm()
            h = 1e-5
            plus, _ = self.call((x + h * direction).detach().requires_grad_(True), model, mode=mode)
            minus, _ = self.call((x - h * direction).detach().requires_grad_(True), model, mode=mode)
            self.assertAlmostEqual((plus - minus) / (2 * h), grad.norm().item(), places=6)

    def test_sign_convention_and_scored_tokens(self):
        model = StubModel()
        x = _image(torch.float64)
        # +CE over the answer only (untargeted); -CE over answer and END (targeted).
        for mode, sign, score_end in (("untargeted", 1, False), ("targeted", -1, True)):
            with self.subTest(mode=mode):
                inputs, labels = _build_inputs(
                    StubProcessor(), "What is it?", "dog", SIDE, SIDE, score_end
                )
                pixel_values, grid = to_qwen_inputs(x, MEAN, STD)
                inputs.update(pixel_values=pixel_values, image_grid_thw=grid)
                expected = sign * model(**inputs, labels=labels).loss
                (expected_grad,) = torch.autograd.grad(expected, x)
                objective, grad = self.call(x, model, mode=mode)
                self.assertGreater(sign * objective, 0)
                self.assertAlmostEqual(objective, expected.item())
                torch.testing.assert_close(grad, expected_grad)

    def test_ascent_raises_objective(self):
        model = StubModel()
        for mode in ("untargeted", "targeted"):
            x = _image(torch.float64)
            before, grad = self.call(x, model, answer=TARGET_STRING, mode=mode)
            stepped = (x + 1e-3 * grad.sign()).clamp(0, 1).detach().requires_grad_(True)
            after, _ = self.call(stepped, model, answer=TARGET_STRING, mode=mode)
            self.assertGreater(after, before)

    def test_model_inputs(self):
        model = StubModel(dtype=torch.bfloat16)
        processor = StubProcessor()
        x = _image()
        self.call(x, model, processor)
        seen = model.seen
        expected, grid = to_qwen_inputs(x.detach(), MEAN, STD)
        self.assertEqual(seen["pixel_values"].dtype, torch.bfloat16)
        torch.testing.assert_close(seen["pixel_values"].detach(), expected.to(torch.bfloat16))
        self.assertTrue(torch.equal(seen["image_grid_thw"], grid))
        # Other processor outputs, including unknown extras, pass through unchanged.
        self.assertTrue(torch.equal(
            seen["mm_token_type_ids"], (seen["input_ids"] == IMAGE_ID).long()
        ))
        self.assertTrue(torch.equal(seen["attention_mask"], torch.ones_like(seen["input_ids"])))
        self.assertIs(seen["use_cache"], False)
        self.assertEqual(int((seen["labels"] != -100).sum()), len("dog"))
        self.call(x, model, processor, mode="targeted")
        self.assertEqual(int((model.seen["labels"] != -100).sum()), len("dog") + 1)

    def test_training_mode_and_checkpointing(self):
        for start in (False, True):
            model = StubModel().train(start)
            self.call(model=model)
            self.call(model=model)
            self.assertTrue(model.seen["training"])
            self.assertEqual(model.training, start)
            self.assertEqual(model.checkpoint_calls, [{"use_reentrant": False}])

    def test_training_mode_restored_on_error(self):
        model = StubModel(fail=True)
        with self.assertRaisesRegex(RuntimeError, "boom"):
            self.call(model=model)
        self.assertFalse(model.training)

    def test_no_grad_state_leaks(self):
        model = StubModel()
        x = _image()
        _, first = self.call(x, model)
        _, second = self.call(x, model)
        torch.testing.assert_close(first, second)
        self.assertIsNone(x.grad)
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_works_inside_no_grad(self):
        x = _image()
        with torch.no_grad():
            _, grad = self.call(x)
        self.assertGreater(grad.abs().sum().item(), 0)

    def test_grid_mismatch_raises(self):
        with self.assertRaisesRegex(ValueError, "image_grid_thw"):
            self.call(processor=StubProcessor(grid_offset=2))

    def test_placeholder_count_mismatch_raises(self):
        with self.assertRaisesRegex(ValueError, "placeholder"):
            self.call(processor=StubProcessor(extra_pads=1))

    def test_invalid_arguments(self):
        good = _image().detach()
        bad_inputs = [
            (ValueError, {"mode": "other"}),
            (ValueError, {"answer": "  "}),
            (ValueError, {"x": good}),  # no requires_grad
            (ValueError, {"x": good.repeat(2, 1, 1, 1).requires_grad_(True)}),
            (ValueError, {"x": good[0].clone().requires_grad_(True)}),
            (ValueError, {"x": (good + 1).requires_grad_(True)}),
            (ValueError, {"x": (good * float("nan")).requires_grad_(True)}),
        ]
        for error, kwargs in bad_inputs:
            with self.subTest(kwargs=list(kwargs)):
                with self.assertRaises(error):
                    self.call(**kwargs)
        model = StubModel()
        model.head.weight.requires_grad_(True)
        with self.assertRaisesRegex(ValueError, "frozen"):
            self.call(model=model)


class TestLossesGPU(unittest.TestCase):
    """Real Qwen2.5-VL-3B checks; see the module docstring for how to run."""

    MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"

    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("needs CUDA")
        if importlib.util.find_spec("transformers") is None:
            raise unittest.SkipTest("needs transformers")
        # Third-party warnings must not fail the run under ``-W error``.
        with warnings.catch_warnings():
            warnings.simplefilter("default")
            from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
            from transformers.image_processing_utils import SizeDict

            try:
                cls.processor = AutoProcessor.from_pretrained(
                    cls.MODEL_ID, local_files_only=True
                )
                model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    cls.MODEL_ID,
                    dtype=torch.bfloat16,
                    attn_implementation="sdpa",
                    low_cpu_mem_usage=True,
                    device_map="cuda:0",
                    local_files_only=True,
                )
            except OSError as err:
                raise unittest.SkipTest(f"weights not cached locally: {err}")
        cls.processor.image_processor.size = SizeDict(
            shortest_edge=336 * 336, longest_edge=336 * 336
        )
        model.requires_grad_(False)
        cls.model = model.eval()

    @classmethod
    def tearDownClass(cls):
        cls.model = cls.processor = None
        torch.cuda.empty_cache()

    def run_loss(self, x, mode):
        with warnings.catch_warnings():
            warnings.simplefilter("default")
            return loss_fn(
                self.model, self.processor, x, "What is in the image?", TARGET_STRING, mode
            )

    def image(self):
        g = torch.Generator().manual_seed(0)
        x = torch.rand(1, 3, 336, 336, generator=g) * 0.9 + 0.05
        return x.cuda().requires_grad_(True)

    def test_gradient_and_response_to_x(self):
        torch.cuda.reset_peak_memory_stats()
        x = self.image()
        before, grad = self.run_loss(x, "untargeted")
        self.assertEqual((grad.shape, grad.dtype, grad.device), (x.shape, x.dtype, x.device))
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad.abs().sum().item(), 0)
        stepped = (x + grad.sign() / 255).clamp(0, 1).detach().requires_grad_(True)
        after, _ = self.run_loss(stepped, "untargeted")
        print(f"\nuntargeted objective {before:.4f} -> {after:.4f} after a 1/255 ascent step; "
              f"peak {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB")
        self.assertGreater(after, before)
        self.assertFalse(self.model.training)

    def test_modes_have_opposing_gradients(self):
        # Same string in both modes. Not exact negatives: only targeted scores END.
        x = self.image()
        up, g_up = self.run_loss(x, "untargeted")
        down, g_down = self.run_loss(x, "targeted")
        cosine = F.cosine_similarity(g_up.flatten(), g_down.flatten(), dim=0).item()
        print(f"\nuntargeted {up:.4f}, targeted {down:.4f}, gradient cosine {cosine:.4f}")
        self.assertGreater(up, 0)
        self.assertLess(down, 0)
        self.assertLess(cosine, 0)


if __name__ == "__main__":
    unittest.main()
