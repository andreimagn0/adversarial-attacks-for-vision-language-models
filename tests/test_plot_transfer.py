"""Tests for scripts/plot_transfer.py: which summary rows end up in the transfer plot."""

import contextlib
import io
from pathlib import Path
import tempfile
import unittest

from scripts import plot_transfer
from scripts.aggregate import SUMMARY_COLUMNS, write_summary_csv

SHARED = plot_transfer.SHARED


def _row(attack, eps_255, asr=0.5, **changes):
    row = dict.fromkeys(SUMMARY_COLUMNS, "")
    row.update(
        model="llava-1.5-7b-4bit", attack=attack, eps=eps_255 / 255, steps=1, defense="none",
        defense_params="{}", adaptive=False, seed=0, n_examples=200,
        untargeted_asr="" if attack == "none" else f"{asr:.6f}",
        untargeted_asr_denom="" if attack == "none" else 135,
    )
    row.update(changes)
    return row


class PlotTransferTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.csv = self.dir / "summary.csv"

    def load(self, *rows):
        write_summary_csv(rows, self.csv)
        return plot_transfer.load_series(self.csv)

    def test_lines_are_sorted_in_percent_and_leave_out_other_rows(self):
        data = self.load(
            _row("none", 0), _row(f"embed_patch@{SHARED}", 8, 0.47), _row(f"embed_patch@{SHARED}", 2, 0.2),
            _row(f"embed_spectral@{SHARED}", 8, 0.38), _row("random_noise", 4, 0.02),
            _row("embed_other@x", 8, 0.9), _row("pgd", 8, 0.9),
            _row(f"embed_patch@{SHARED}", 8, 0.1, defense="jpeg"),
            _row(f"embed_patch@{SHARED}", 4, 0.1, adaptive=True),
            _row(f"embed_patch@{SHARED}", 0, 0.0),
        )
        series = data["llava-1.5-7b-4bit"]
        self.assertEqual(set(series), {("patch", SHARED), ("spectral", SHARED), ("noise", "")})
        self.assertEqual([(round(e, 6), round(a, 6)) for e, a in series[("patch", SHARED)]],
                         [(2, 20.0), (8, 47.0)])
        self.assertEqual(len(series[("spectral", SHARED)]), 1)

    def test_models_are_kept_apart(self):
        data = self.load(_row("random_noise", 8), _row("random_noise", 8, model="qwen2.5-vl-3b"))
        self.assertEqual(set(data), {"llava-1.5-7b-4bit", "qwen2.5-vl-3b"})

    def test_refuses_two_runs_for_one_point(self):
        for change in ({"steps": 50}, {"seed": 1}):
            with self.subTest(change=change):
                with self.assertRaisesRegex(ValueError, "two rows"):
                    self.load(_row(f"embed_patch@{SHARED}", 8), _row(f"embed_patch@{SHARED}", 8, **change))

    def test_refuses_points_from_different_examples(self):
        with self.assertRaisesRegex(ValueError, "same examples"):
            self.load(_row("random_noise", 2), _row("random_noise", 4, untargeted_asr_denom=100))

    def test_refuses_an_empty_plot(self):
        with self.assertRaisesRegex(ValueError, "nothing to plot"):
            self.load(_row("none", 0))

    def test_writes_png_and_pdf(self):
        write_summary_csv([_row(f"embed_patch@{SHARED}", 2), _row(f"embed_patch@{SHARED}", 8),
                           _row("random_noise", 8)], self.csv)
        out = self.dir / "figure.png"
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(plot_transfer.main([str(self.csv), "-o", str(out)]), 0)
        self.assertGreater(out.stat().st_size, 0)
        self.assertGreater(out.with_suffix(".pdf").stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
