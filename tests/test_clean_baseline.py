"""CPU tests for scripts/run_clean_baseline.py: stub model, fake clock, no weights."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from scripts.run_clean_baseline import (
    VISION_ENCODERS,
    answer_flags,
    default_output,
    existing_example_ids,
    load_image_tensor,
    parse_args,
    run_clean_baseline,
    summarize,
)
from src.eval import OPTIONAL_RESULT_FIELDS, RESULT_FIELDS, VQAExample, append_result, load_results
from src.models import MODEL_NAMES

MODEL = "qwen2.5-vl-3b"
ENCODER = "qwen2.5-vl"


def make_examples(n: int, split: str = "eval", start: int = 1000) -> list[VQAExample]:
    return [
        VQAExample(
            image_id=i,
            question_id=start + i,
            question=f"What is object {i}?",
            answers=[f"thing{i}"] * 10,
            split=split,
            image_filename=f"img_{i}.jpg",
        )
        for i in range(n)
    ]


class Harness:
    """Stub model, scorer, image loader, sync and clock sharing one event log.

    Inference advances the fake clock by ``PREDICT_S``; image loading and
    scoring advance it by large amounts so any leak into the timer shows up.
    """

    PREDICT_S = 0.25
    LOAD_S = 5.0
    SCORE_S = 10.0

    def __init__(self):
        self.now = 100.0
        self.events: list[tuple] = []

    def clock(self):
        self.events.append(("clock",))
        return self.now

    def synchronize(self):
        self.events.append(("sync",))

    def load_image(self, ex):
        self.events.append(("load", ex.question_id))
        self.now += self.LOAD_S
        return torch.full((1, 3, 336, 336), 0.5)

    def predict(self, image, question):
        self.events.append(("predict", question))
        self.now += self.PREDICT_S
        return question.split()[-1].rstrip("?")

    def score(self, prediction, answers):
        self.events.append(("score", prediction))
        self.now += self.SCORE_S
        return 1.0 if prediction == "1" else 0.0

    def run(self, examples, output, **kwargs):
        params = dict(load_image=self.load_image, model=MODEL, vision_encoder=ENCODER,
                      seed=0, output=output, synchronize=self.synchronize,
                      score=self.score, clock=self.clock,
                      # Event-order tests below model one timed call per example;
                      # repetitions are covered by test_repetitions_*.
                      repetitions=1)
        params.update(kwargs)
        return run_clean_baseline(examples, self.predict, **params)

    def names(self):
        return [e[0] for e in self.events]


def clean_row(example_id, **overrides):
    row = dict(example_id=str(example_id), model=MODEL, vision_encoder=ENCODER,
               attack="none", eps=0.0, steps=0, defense="none", defense_params={},
               adaptive=False, prediction="x", vqa_acc=0.0, target_hit=None,
               latency_ms=1.0, seed=0)
    row.update(overrides)
    return row


class RunCleanBaselineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name) / "baseline" / "clean.jsonl"

    def test_rows_have_schema_fields_and_clean_values(self):
        h = Harness()
        examples = make_examples(3)
        rows = h.run(examples, self.out, seed=7)

        saved = load_results([self.out])
        self.assertEqual(len(saved), 3)
        for ex, row, saved_row in zip(examples, rows, saved):
            # Required fields in schema order; optional fields (e.g. target) may follow.
            self.assertEqual(tuple(row)[:len(RESULT_FIELDS)], tuple(RESULT_FIELDS))
            self.assertLessEqual(set(row) - set(RESULT_FIELDS), set(OPTIONAL_RESULT_FIELDS))
            self.assertIsNone(row.get("target"))
            self.assertEqual(saved_row.to_dict(), row)
            self.assertEqual(row["example_id"], str(ex.question_id))
            self.assertEqual(row["model"], MODEL)
            self.assertEqual(row["vision_encoder"], ENCODER)
            self.assertEqual(row["attack"], "none")
            self.assertEqual(row["eps"], 0.0)
            self.assertEqual(row["steps"], 0)
            self.assertEqual(row["defense"], "none")
            self.assertEqual(row["defense_params"], {})
            self.assertIs(row["adaptive"], False)
            self.assertIsNone(row["target_hit"])
            self.assertEqual(row["seed"], 7)
            self.assertEqual(row["prediction"], str(ex.image_id))
        self.assertEqual([r["vqa_acc"] for r in rows], [0.0, 1.0, 0.0])

    def test_latency_covers_only_the_model_call(self):
        h = Harness()
        rows = h.run(make_examples(3), self.out)
        for row in rows:
            self.assertAlmostEqual(row["latency_ms"], Harness.PREDICT_S * 1000)

    def test_warmup_runs_on_first_example_and_is_not_written(self):
        h = Harness()
        examples = make_examples(3)
        rows = h.run(examples, self.out, warmup=3)

        predicts = [e[1] for e in h.events if e[0] == "predict"]
        self.assertEqual(predicts[:3], [examples[0].question] * 3)
        self.assertEqual(predicts[3:], [ex.question for ex in examples])
        self.assertEqual(len(rows), 3)
        self.assertEqual(len(load_results([self.out])), 3)
        # Warm-up happens before the first clock read and is never scored.
        first_clock = h.names().index("clock")
        self.assertEqual(h.names()[:first_clock].count("predict"), 3)
        self.assertNotIn("score", h.names()[:first_clock])

    def test_sync_wraps_each_timed_call_and_scoring_is_outside(self):
        h = Harness()
        examples = make_examples(2)
        h.run(examples, self.out, warmup=1)

        names = h.names()
        timed = names[names.index("clock") - 1:]  # from the sync before the first timer
        # Image for example 0 was loaded before warm-up and is reused.
        per_example = [
            ["sync", "clock", "predict", "sync", "clock", "score"],
            ["load", "sync", "clock", "predict", "sync", "clock", "score"],
        ]
        self.assertEqual(timed, per_example[0] + per_example[1])
        self.assertEqual(names[:3], ["load", "predict", "sync"])

    def test_repetitions_report_median_and_score_first_prediction(self):
        h = Harness()
        # One warm-up call, then five timed calls.
        durations = iter([0.5, 0.1, 0.3, 0.9, 0.2, 0.4])
        answers = iter(["warm", "first", "b", "c", "d", "e"])

        def predict(image, question):
            h.events.append(("predict", question))
            h.now += next(durations)
            return next(answers)

        rows = run_clean_baseline(
            make_examples(1), predict, load_image=h.load_image, model=MODEL,
            vision_encoder=ENCODER, seed=0, output=self.out, synchronize=h.synchronize,
            score=h.score, clock=h.clock, warmup=1, repetitions=5,
        )
        self.assertAlmostEqual(rows[0]["latency_ms"], 300.0)  # median of .1 .3 .9 .2 .4 s
        self.assertEqual(rows[0]["prediction"], "first")
        self.assertEqual(h.names().count("score"), 1)

    def test_repetitions_default_is_five(self):
        h = Harness()
        examples = make_examples(2)
        h.run(examples, self.out, warmup=1, repetitions=5)
        predicts = [e[1] for e in h.events if e[0] == "predict"]
        self.assertEqual(predicts, [examples[0].question] * 6 + [examples[1].question] * 5)
        self.assertEqual(parse_args(["--model", MODEL]).repetitions, 5)
        with self.assertRaises(ValueError):
            h.run(examples, self.out, repetitions=0)

    def test_resume_skips_existing_ids(self):
        examples = make_examples(4)
        append_result(self.out, clean_row(examples[0].question_id))
        append_result(self.out, clean_row(examples[2].question_id))
        done = existing_example_ids(self.out, model=MODEL, vision_encoder=ENCODER, seed=0)
        self.assertEqual(done, {str(examples[0].question_id), str(examples[2].question_id)})

        h = Harness()
        rows = h.run(examples, self.out, skip_ids=done, warmup=2)

        self.assertEqual([r["example_id"] for r in rows],
                         [str(examples[1].question_id), str(examples[3].question_id)])
        predicts = [e[1] for e in h.events if e[0] == "predict"]
        self.assertEqual(predicts, [examples[1].question] * 3 + [examples[3].question])
        ids = [r.example_id for r in load_results([self.out])]
        self.assertEqual(sorted(ids), sorted(str(ex.question_id) for ex in examples))

    def test_nothing_pending_runs_nothing(self):
        examples = make_examples(2)
        h = Harness()
        rows = h.run(examples, self.out,
                     skip_ids={str(ex.question_id) for ex in examples})
        self.assertEqual(rows, [])
        self.assertEqual(h.events, [])
        self.assertFalse(self.out.exists())

    def test_rejects_non_string_prediction_and_bad_warmup(self):
        h = Harness()
        with self.assertRaises(ValueError):
            run_clean_baseline(make_examples(1), lambda image, q: None,
                               load_image=h.load_image, model=MODEL, vision_encoder=ENCODER,
                               seed=0, output=self.out, synchronize=h.synchronize)
        with self.assertRaises(ValueError):
            h.run(make_examples(1), self.out, warmup=0)
        self.assertFalse(self.out.exists())


class ExistingIdsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name) / "clean.jsonl"

    def ids(self, **kwargs):
        params = dict(model=MODEL, vision_encoder=ENCODER, seed=0)
        params.update(kwargs)
        return existing_example_ids(self.out, **params)

    def test_missing_file_is_empty(self):
        self.assertEqual(self.ids(), set())

    def test_refuses_mismatched_rows(self):
        cases = {
            "model": dict(model="llava-1.5-7b-4bit"),
            "encoder": dict(vision_encoder="clip-vit-l-336"),
            "seed": dict(seed=1),
            "attack": dict(attack="pgd", eps=8 / 255, steps=10),
            "defense": dict(defense="jpeg", defense_params={"quality": 75}),
            "adaptive": dict(adaptive=True),
        }
        for name, overrides in cases.items():
            with self.subTest(name):
                self.out.unlink(missing_ok=True)
                append_result(self.out, clean_row(1))
                append_result(self.out, clean_row(2, **overrides))
                with self.assertRaisesRegex(ValueError, "does not match"):
                    self.ids()

    def test_refuses_duplicate_ids(self):
        append_result(self.out, clean_row(1))
        append_result(self.out, clean_row(1))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.ids()

    def test_refuses_ids_outside_split(self):
        append_result(self.out, clean_row(1))
        self.assertEqual(self.ids(allowed_ids=["1", "2"]), {"1"})
        with self.assertRaisesRegex(ValueError, "not in the selected split"):
            self.ids(allowed_ids=["2", "3"])


class SummaryAndCliTests(unittest.TestCase):
    def test_summary_stats_and_flags(self):
        rows = [clean_row(i, vqa_acc=acc, latency_ms=lat, prediction=pred)
                for i, (acc, lat, pred) in enumerate([
                    (1.0, 10.0, "red"),
                    (0.0, 20.0, ""),
                    (0.3, 30.0, "Answer the question using a single word"),
                    (1.0, 40.0, "what color is it"),
                    (0.7, 1000.0, "blue"),
                ])]
        questions = {"3": "What color is it"}
        s = summarize(rows, questions)
        self.assertEqual(s.n, 5)
        self.assertAlmostEqual(s.mean_vqa_acc, 3.0 / 5)
        self.assertEqual(s.median_latency_ms, 30.0)
        self.assertEqual(s.p90_latency_ms, 1000.0)
        self.assertEqual(s.flagged, {"1": ["EMPTY"], "2": ["ECHO"], "3": ["ECHO"]})

    def test_answer_flags(self):
        self.assertEqual(answer_flags("red", "What color?"), [])
        self.assertEqual(answer_flags("  ", "What color?"), ["EMPTY"])
        self.assertEqual(answer_flags("ASSISTANT: red", "What color?"), ["ECHO"])

    def test_parse_args_defaults(self):
        args = parse_args(["--model", "llava-1.5-7b-4bit"])
        self.assertEqual(args.split, "eval")
        self.assertIsNone(args.n)
        self.assertEqual(args.seed, 0)
        self.assertEqual(args.warmup, 3)
        self.assertEqual(args.output, Path("results/baseline/clean_llava-1.5-7b-4bit.jsonl"))
        self.assertEqual(default_output(MODEL), Path("results/baseline/clean_qwen2.5-vl-3b.jsonl"))

    def test_vision_encoders_cover_all_models(self):
        self.assertEqual(set(VISION_ENCODERS), set(MODEL_NAMES))
        self.assertEqual(VISION_ENCODERS["qwen2.5-vl-3b"], "qwen2.5-vl")
        self.assertEqual(VISION_ENCODERS["llava-1.5-7b-4bit"], "clip-vit-l-336")

    def test_load_image_tensor_is_canonical(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "img.png"
            pixels = np.random.default_rng(0).integers(0, 256, (400, 500, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(path)
            x = load_image_tensor(path)
            self.assertEqual(tuple(x.shape), (1, 3, 336, 336))
            self.assertEqual(x.dtype, torch.float32)
            self.assertTrue(0.0 <= x.min().item() and x.max().item() <= 1.0)
            with self.assertRaises(FileNotFoundError):
                load_image_tensor(Path(tmp) / "missing.jpg")


if __name__ == "__main__":
    unittest.main()
