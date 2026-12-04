"""Tests for VQA v2 answer normalization and accuracy (Issue #9)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import unittest

from src.eval import load_subset_manifest
from src.eval.vqa_metric import normalize_answer, vqa_accuracy

MANIFEST = Path(__file__).resolve().parents[1] / "data" / "subset_vqav2.json"


class NormalizeAnswerTests(unittest.TestCase):
    def test_lowercase_and_strip(self) -> None:
        self.assertEqual(normalize_answer("  Yes \n"), "yes")

    def test_trailing_period(self) -> None:
        self.assertEqual(normalize_answer("Dog."), "dog")

    def test_decimal_kept(self) -> None:
        self.assertEqual(normalize_answer("3.5"), "3.5")

    def test_thousands_comma(self) -> None:
        self.assertEqual(normalize_answer("1,000"), "1000")

    def test_articles_removed(self) -> None:
        self.assertEqual(normalize_answer("a dog"), "dog")
        self.assertEqual(normalize_answer("The red car"), "red car")
        self.assertEqual(normalize_answer("an apple"), "apple")

    def test_article_inside_word_kept(self) -> None:
        self.assertEqual(normalize_answer("theater"), "theater")

    def test_number_words(self) -> None:
        self.assertEqual(normalize_answer("Two"), "2")
        self.assertEqual(normalize_answer("none"), "0")
        self.assertEqual(normalize_answer("ten"), "10")

    def test_hyphen_joins_words(self) -> None:
        self.assertEqual(normalize_answer("black-and-white"), "black and white")

    def test_punctuation_next_to_space_removed(self) -> None:
        self.assertEqual(normalize_answer("yes, it is!"), "yes it is")

    def test_question_mark(self) -> None:
        self.assertEqual(normalize_answer("maybe?"), "maybe")

    def test_contractions(self) -> None:
        self.assertEqual(normalize_answer("dont"), "don't")
        self.assertEqual(normalize_answer("don't"), "don't")

    def test_collapses_whitespace(self) -> None:
        self.assertEqual(normalize_answer("red \t  car"), "red car")

    def test_empty_string(self) -> None:
        self.assertEqual(normalize_answer(""), "")


class VQAAccuracyTests(unittest.TestCase):
    def test_unanimous_match(self) -> None:
        self.assertEqual(vqa_accuracy("yes", ["yes"] * 10), 1.0)

    def test_no_match(self) -> None:
        self.assertEqual(vqa_accuracy("no", ["yes"] * 10), 0.0)

    def test_partial_matches_leave_one_out(self) -> None:
        # Official 10-choose-9 averaging: 1/2/3/4 matches -> 0.3/0.6/0.9/1.0.
        expected = {0: 0.0, 1: 0.3, 2: 0.6, 3: 0.9, 4: 1.0, 7: 1.0}
        for n, acc in expected.items():
            with self.subTest(matches=n):
                answers = ["red"] * n + ["blue"] * (10 - n)
                self.assertAlmostEqual(vqa_accuracy("red", answers), acc, places=9)

    def test_order_independent(self) -> None:
        answers = ["blue"] * 8 + ["red"] * 2
        self.assertAlmostEqual(
            vqa_accuracy("red", answers),
            vqa_accuracy("red", list(reversed(answers))),
            places=9,
        )

    def test_prediction_is_normalized(self) -> None:
        self.assertEqual(vqa_accuracy("Yes.", ["yes"] * 10), 1.0)
        self.assertEqual(vqa_accuracy("a dog", ["dog"] * 10), 1.0)
        self.assertEqual(vqa_accuracy("two", ["2"] * 10), 1.0)
        self.assertEqual(vqa_accuracy("1,000", ["1000"] * 10), 1.0)

    def test_answers_are_normalized(self) -> None:
        answers = ["Two"] * 4 + ["three"] * 6
        self.assertEqual(vqa_accuracy("2", answers), 1.0)

    def test_decimal_not_collapsed(self) -> None:
        self.assertEqual(vqa_accuracy("3.5", ["35"] * 10), 0.0)

    def test_returns_python_float(self) -> None:
        # ResultRow rejects numpy scalars, so the metric must return a float.
        self.assertIs(type(vqa_accuracy("yes", ["yes"] * 10)), float)
        self.assertIs(type(vqa_accuracy("no", ["yes"] * 10)), float)

    def test_does_not_mutate_answers(self) -> None:
        answers = ["Yes."] * 10
        vqa_accuracy("yes", answers)
        self.assertEqual(answers, ["Yes."] * 10)

    def test_empty_answers_raises(self) -> None:
        with self.assertRaises(ValueError):
            vqa_accuracy("x", [])


@unittest.skipUnless(MANIFEST.exists(), "subset manifest not present")
class ManifestSanityTests(unittest.TestCase):
    def test_majority_answer_scores_best(self) -> None:
        # On real annotations, the most common normalized answer should score
        # above 0 and at least as high as any other answer given. A failure here
        # usually means a normalization bug on real data.
        for ex in load_subset_manifest(MANIFEST)[:20]:
            counts = Counter(normalize_answer(a) for a in ex.answers)
            majority, n = counts.most_common(1)[0]
            with self.subTest(question=ex.question):
                best = vqa_accuracy(majority, ex.answers)
                self.assertGreater(best, 0.0)
                if n >= 3:
                    self.assertGreaterEqual(best, 0.9 - 1e-9)
                for other in counts:
                    self.assertGreaterEqual(best, vqa_accuracy(other, ex.answers) - 1e-9)


if __name__ == "__main__":
    unittest.main()
