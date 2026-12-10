"""Tests for scripts/plot_asr.py: which summary rows end up in the ASR-vs-eps plot."""

import contextlib
import io
from pathlib import Path
import tempfile
import unittest

from scripts import plot_asr
from scripts.aggregate import SUMMARY_COLUMNS, write_summary_csv


def _row(attack, eps_255, asr=0.5, **changes):
    row = dict.fromkeys(SUMMARY_COLUMNS, "")
    row.update(
        model="qwen2.5-vl-3b", attack=attack, eps=eps_255 / 255, steps=1, defense="none",
        defense_params="{}", adaptive=False, seed=0, n_examples=200,
        untargeted_asr="" if attack == "none" else f"{asr:.6f}",
        untargeted_asr_denom="" if attack == "none" else 150,
    )
    row.update(changes)
    return row


class PlotASRTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.csv = self.dir / "summary.csv"

    def series(self, *rows):
        write_summary_csv(rows, self.csv)
        model, series = plot_asr.load_series(self.csv)
        self.assertEqual(model, "qwen2.5-vl-3b")
        return series

    def test_one_sorted_line_per_attack(self):
        series = self.series(
            _row("none", 0), _row("pgd", 8, 0.8), _row("pgd", 2, 0.7),
            _row("fgsm", 4, 0.4), _row("fgsm", 0, 0.0), _row("bim", 2, 0.5),
        )
        self.assertEqual(list(series), ["fgsm", "bim", "pgd"])
        self.assertEqual([(round(e, 6), a) for e, a in series["pgd"]], [(2, 0.7), (8, 0.8)])
        # eps 0 is a pipeline check run for one attack only, so it is not plotted.
        self.assertEqual([(round(e, 6), a) for e, a in series["fgsm"]], [(4, 0.4)])

    def test_leaves_out_other_conditions(self):
        series = self.series(
            _row("pgd", 8, 0.8),
            _row("pgd_targeted", 8, 0.1),
            _row("pgd_alpha2", 8, 0.2),
            _row("pgd", 8, 0.3, defense="jpeg"),
            _row("pgd", 8, 0.4, adaptive=True),
        )
        self.assertEqual({k: [a for _, a in v] for k, v in series.items()}, {"pgd": [0.8]})

    def test_refuses_two_runs_for_one_point(self):
        for change in ({"steps": 50}, {"seed": 1}, {"model": "other"}):
            with self.subTest(change=change):
                with self.assertRaisesRegex(ValueError, "two rows"):
                    self.series(_row("pgd", 8), _row("pgd", 8, **change))

    def test_refuses_points_from_two_models(self):
        write_summary_csv([_row("pgd", 8), _row("pgd", 4, model="llava-1.5-7b-4bit")], self.csv)
        with self.assertRaisesRegex(ValueError, "more than one model"):
            plot_asr.load_series(self.csv)

    def test_returns_the_model_for_the_title(self):
        write_summary_csv([_row("pgd", 8, model="llava-1.5-7b-4bit")], self.csv)
        model, _ = plot_asr.load_series(self.csv)
        self.assertEqual(model, "llava-1.5-7b-4bit")

    def test_refuses_unfinished_or_mismatched_runs(self):
        for change in ({"n_examples": 37}, {"untargeted_asr_denom": 20}):
            with self.subTest(change=change):
                with self.assertRaisesRegex(ValueError, "same examples"):
                    self.series(_row("fgsm", 8), _row("pgd", 8, **change))

    def test_refuses_a_summary_with_nothing_to_plot(self):
        with self.assertRaisesRegex(ValueError, "nothing to plot"):
            self.series(_row("none", 0))

    def test_main_writes_the_plot_next_to_the_summary(self):
        write_summary_csv([_row("fgsm", 2, 0.4), _row("fgsm", 8, 0.5), _row("pgd", 8)], self.csv)
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            self.assertEqual(plot_asr.main([str(self.csv)]), 0)
        png = self.dir / "asr_vs_eps.png"
        self.assertEqual(png.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
        self.assertIn(str(png), printed.getvalue())


if __name__ == "__main__":
    unittest.main()
