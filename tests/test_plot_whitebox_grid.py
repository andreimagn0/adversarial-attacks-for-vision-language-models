"""Tests for scripts/plot_whitebox_grid.py: which summary rows feed the two paper figures."""

import contextlib
import io
import json
import math
from pathlib import Path
import tempfile
import unittest

from scripts import plot_whitebox_grid as grid
from scripts.aggregate import SUMMARY_COLUMNS, write_summary_csv


def _row(attack, eps_255, defense="none", params=None, asr=0.5, num=None, adaptive=False, **changes):
    denom = 100
    row = dict.fromkeys(SUMMARY_COLUMNS, "")
    row.update(
        model="qwen2.5-vl-3b", attack=attack, eps=eps_255 / 255, steps=10, defense=defense,
        defense_params=json.dumps(params or {}, sort_keys=True, separators=(",", ":")),
        adaptive=adaptive, seed=42, n_examples=200, accuracy="0.700000", baseline="matched_defense",
        untargeted_asr="" if attack == "none" else f"{asr:.6f}",
        untargeted_asr_num="" if attack == "none" else (num if num is not None else round(asr * denom)),
        untargeted_asr_denom="" if attack == "none" else denom,
    )
    row.update(changes)
    return row


JPEG50 = {"defense": "jpeg", "params": {"quality": 50}}


class LabelAndOrderTests(unittest.TestCase):
    def test_labels_are_short_and_readable(self):
        cases = [
            ("none", {}, "None"),
            ("jpeg", {"quality": 50}, "JPEG q=50"),
            ("gaussian_blur", {"sigma": 1.5}, "Blur σ=1.5"),
            ("bit_depth", {"bits": 3}, "Bits=3"),
            ("random_resize_pad", {"scale_min": 0.9, "scale_max": 1.1, "target_size": 336},
             "Resize/pad 0.9–1.1"),
        ]
        for name, params, label in cases:
            with self.subTest(name=name):
                self.assertEqual(grid.defense_label(name, params), label)

    def test_unknown_defense_is_refused(self):
        with self.assertRaisesRegex(ValueError, "unknown defense"):
            grid.defense_label("median_filter", {})

    def test_order_runs_from_weak_to_strong_within_each_family(self):
        defenses = [
            ("bit_depth", {"bits": 3}), ("jpeg", {"quality": 50}), ("none", {}),
            ("gaussian_blur", {"sigma": 1.5}), ("jpeg", {"quality": 90}),
            ("random_resize_pad", {"scale_min": 0.9, "scale_max": 1.1}),
            ("gaussian_blur", {"sigma": 0.5}), ("bit_depth", {"bits": 5}),
        ]
        ordered = sorted(defenses, key=lambda d: grid.defense_order(*d))
        self.assertEqual(
            [grid.defense_label(*d) for d in ordered],
            ["None", "JPEG q=90", "JPEG q=50", "Blur σ=0.5", "Blur σ=1.5",
             "Bits=5", "Bits=3", "Resize/pad 0.9–1.1"],
        )


class WilsonTests(unittest.TestCase):
    def test_known_interval(self):
        low, high = grid.wilson(50, 100)
        self.assertAlmostEqual(low, 0.4038, places=3)
        self.assertAlmostEqual(high, 0.5962, places=3)

    def test_stays_inside_zero_and_one_at_the_extremes(self):
        low, high = grid.wilson(0, 40)
        self.assertEqual(low, 0.0)
        self.assertGreater(high, 0.0)
        low, high = grid.wilson(40, 40)
        self.assertLess(low, 1.0)
        self.assertEqual(high, 1.0)

    def test_empty_denominator_is_refused(self):
        with self.assertRaises(ValueError):
            grid.wilson(0, 0)


class GridTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.csv = self.dir / "summary.csv"

    def load(self, *rows):
        write_summary_csv(rows, self.csv)
        return grid.load_grid(self.csv)

    def test_refuses_points_from_two_models(self):
        with self.assertRaisesRegex(ValueError, "more than one model"):
            self.load(_row("pgd", 8), _row("pgd", 4, model="llava-1.5-7b-4bit"))

    def test_refuses_two_rows_for_one_condition(self):
        with self.assertRaisesRegex(ValueError, "two rows"):
            self.load(_row("pgd", 8), _row("pgd", 8, seed=1))

    def test_refuses_runs_on_different_examples(self):
        with self.assertRaisesRegex(ValueError, "same examples"):
            self.load(_row("none", 0), _row("pgd", 8, n_examples=37))

    def test_returns_the_model_for_titles(self):
        self.assertEqual(self.load(_row("pgd", 8)).model, "qwen2.5-vl-3b")

    def test_adaptive_pairs_use_pgd_at_eps8_and_keep_defense_order(self):
        pairs = self.load(
            _row("pgd", 8, **JPEG50, asr=0.3, num=30),
            _row("pgd", 8, **JPEG50, asr=0.7, num=70, adaptive=True),
            _row("pgd", 8, "gaussian_blur", {"sigma": 0.5}, asr=0.6),
            _row("pgd", 8, "gaussian_blur", {"sigma": 0.5}, asr=0.65, adaptive=True),
            _row("pgd", 8, asr=0.8),                    # undefended: reference, not a pair
            _row("pgd", 4, **JPEG50, asr=0.1),          # other eps
            _row("bim", 8, **JPEG50, asr=0.2),          # other attack
            _row("fgsm", 8, **JPEG50, asr=0.2),
        ).adaptive_pairs()
        self.assertEqual([p.label for p in pairs], ["JPEG q=50", "Blur σ=0.5"])
        jpeg = pairs[0]
        self.assertEqual((jpeg.standard.num, jpeg.standard.denom), (30, 100))
        self.assertEqual((jpeg.adaptive.num, jpeg.adaptive.denom), (70, 100))
        self.assertAlmostEqual(jpeg.adaptive.asr, 0.7)

    def test_undefended_reference_is_pgd_at_eps8(self):
        reference = self.load(_row("pgd", 8, asr=0.76, num=76), _row("pgd", 4, asr=0.3)).undefended_pgd()
        self.assertEqual((reference.num, reference.denom), (76, 100))

    def test_adaptive_row_without_its_standard_partner_is_refused(self):
        with self.assertRaisesRegex(ValueError, "no non-adaptive"):
            self.load(_row("pgd", 8, **JPEG50, adaptive=True)).adaptive_pairs()

    def test_nothing_adaptive_is_refused(self):
        with self.assertRaisesRegex(ValueError, "no adaptive"):
            self.load(_row("pgd", 8, **JPEG50)).adaptive_pairs()

    def test_heatmap_has_one_cell_per_defense_and_attack_eps(self):
        loaded = self.load(
            _row("none", 0),
            _row("fgsm", 2, asr=0.1), _row("fgsm", 8, asr=0.3),
            _row("pgd", 2, asr=0.4), _row("pgd", 8, asr=0.8),
            _row("pgd", 8, **JPEG50, asr=0.3),
            _row("pgd", 8, **JPEG50, asr=0.9, adaptive=True),  # adaptive rows are not in the heatmap
        )
        rows, columns, matrix = loaded.heatmap()
        self.assertEqual(rows, ["None", "JPEG q=50"])
        self.assertEqual(columns, [("fgsm", 2), ("fgsm", 8), ("pgd", 2), ("pgd", 8)])
        self.assertEqual(matrix[0], [0.1, 0.3, 0.4, 0.8])
        self.assertAlmostEqual(matrix[1][3], 0.3)
        # A condition that was not run is a gap, never a zero.
        self.assertTrue(math.isnan(matrix[1][0]))

    def test_clean_vs_robust_returns_defense_sweep(self):
        loaded = self.load(
            _row("none", 0, accuracy=0.78),
            _row("none", 0, **JPEG50, accuracy=0.70),
            _row("pgd", 8, asr=0.76, accuracy=0.20),
            _row("pgd", 8, **JPEG50, asr=0.28, accuracy=0.61),
            _row("pgd", 8, **JPEG50, asr=0.64, accuracy=0.31, adaptive=True),
        )
        points, undef_clean, undef_pgd = loaded.clean_vs_robust()
        self.assertAlmostEqual(undef_clean, 0.78)
        self.assertAlmostEqual(undef_pgd, 0.20)
        self.assertEqual(len(points), 1)
        self.assertEqual(points[0].label, "JPEG q=50")
        self.assertAlmostEqual(points[0].clean_acc, 0.70)
        self.assertAlmostEqual(points[0].standard_acc, 0.61)
        self.assertAlmostEqual(points[0].adaptive_acc, 0.31)

    def test_nothing_to_show_in_the_heatmap_is_refused(self):
        with self.assertRaisesRegex(ValueError, "nothing to plot"):
            self.load(_row("none", 0)).heatmap()


class MainTests(unittest.TestCase):
    def test_writes_both_figures(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            rows = [_row("none", 0, accuracy=0.78), _row("none", 0, **JPEG50, accuracy=0.70)]
            for attack in ("fgsm", "bim", "pgd"):
                for eps in (2, 4, 8):
                    rows += [
                        _row(attack, eps, asr=0.1 * eps, accuracy=0.7 - 0.05 * eps),
                        _row(attack, eps, **JPEG50, asr=0.05 * eps, accuracy=0.7 - 0.02 * eps),
                    ]
            rows.append(_row("pgd", 8, **JPEG50, asr=0.7, accuracy=0.3, adaptive=True))
            write_summary_csv(rows, tmp / "summary.csv")
            out = tmp / "figs"
            with contextlib.redirect_stdout(io.StringIO()) as printed:
                self.assertEqual(grid.main([str(tmp / "summary.csv"), "-o", str(out)]), 0)
            for name in ("adaptive_vs_standard", "asr_heatmap", "clean_vs_robust"):
                for suffix in (".png", ".pdf"):
                    self.assertGreater((out / (name + suffix)).stat().st_size, 1000)
            self.assertIn("JPEG q=50", printed.getvalue())


if __name__ == "__main__":
    unittest.main()
