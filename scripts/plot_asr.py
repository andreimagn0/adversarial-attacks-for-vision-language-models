"""Plot untargeted ASR against eps for FGSM, BIM and PGD with no defense (#18).

Reads the ``summary.csv`` that ``scripts/run_attack.py`` writes. Targeted,
defended, adaptive and non-default-alpha rows are left out, and so is eps 0: it
is a pipeline check run for one attack, not a point on the attack curves.

Usage (from the repo root):
    uv run python -m scripts.plot_asr                      # the committed eval sweep
    uv run python -m scripts.plot_asr path/to/summary.csv -o figure.pdf
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Optional, Sequence

import matplotlib

matplotlib.use("Agg")  # write files only; no display on JupyterHub scripts
import matplotlib.pyplot as plt

# The white-box sweep committed for #18: Qwen on the held-out eval split.
DEFAULT_SUMMARY = Path("results/whitebox_sweep/summary.csv")

# attack -> (label, color, marker). Fixed per attack; markers survive grayscale print.
STYLES = {
    "fgsm": ("FGSM", "#2a78d6", "o"),
    "bim": ("BIM", "#eb6834", "s"),
    "pgd": ("PGD", "#1baf7a", "^"),
}
# summary.csv model ID -> plot title name; an ID not listed is shown as is.
MODEL_NAMES = {
    "qwen2.5-vl-3b": "Qwen2.5-VL-3B",
    "llava-1.5-7b-4bit": "LLaVA-1.5-7B (4-bit)",
}
LABEL_GAP = 0.045  # minimum vertical distance between line-end labels, in ASR units

Series = dict[str, list[tuple[float, float]]]


def load_series(summary: Path) -> tuple[str, Series]:
    """The model ID and ``{attack: [(eps in 1/255, untargeted ASR), ...]}`` sorted by eps.

    Refuses summaries where one point has two rows (e.g. two seeds or step
    counts), where the points come from more than one model, or where they
    were not measured on the same examples.
    """
    points: dict[str, dict[float, float]] = {}
    models: set[str] = set()
    sizes: set[tuple[str, str]] = set()
    with Path(summary).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if (row["attack"] not in STYLES or row["defense"] != "none"
                    or row["adaptive"] != "False" or not row["untargeted_asr"]):
                continue
            eps = float(row["eps"]) * 255
            if eps == 0:
                continue
            line = points.setdefault(row["attack"], {})
            if eps in line:
                raise ValueError(f"{summary}: two rows for {row['attack']} at eps {eps:g}/255")
            line[eps] = float(row["untargeted_asr"])
            models.add(row["model"])
            sizes.add((row["n_examples"], row["untargeted_asr_denom"]))
    if not points:
        raise ValueError(f"{summary}: nothing to plot (no undefended fgsm, bim or pgd rows)")
    if len(models) > 1:
        raise ValueError(f"{summary}: rows from more than one model: {sorted(models)}")
    if len(sizes) > 1:
        raise ValueError(
            f"{summary}: rows were not measured on the same examples "
            f"(n_examples, ASR denominator): {sorted(sizes)}. Is a run unfinished?"
        )
    series = {name: sorted(points[name].items()) for name in STYLES if name in points}
    return models.pop(), series


def plot(series: Series, output: Path, model: str) -> None:
    """One line per attack, labeled at its right end and in the legend."""
    fig, ax = plt.subplots(figsize=(5.5, 3.8), dpi=200)
    for name, line in series.items():
        label, color, marker = STYLES[name]
        eps, asr = zip(*line)
        ax.plot(eps, asr, color=color, marker=marker, markersize=6, linewidth=2, label=label)

    # Label the line ends, pushing apart labels that would overlap.
    last_y = -1.0
    for name, line in sorted(series.items(), key=lambda item: item[1][-1][1]):
        x, y = line[-1]
        last_y = max(y, last_y + LABEL_GAP)
        ax.annotate(f"{STYLES[name][0]} {y:.2f}", (x, last_y), xytext=(8, 0),
                    textcoords="offset points", va="center", fontsize=8, color="#0b0b0b")

    ticks = sorted({eps for line in series.values() for eps, _ in line})
    ax.set_xticks(ticks, [f"{eps:g}" for eps in ticks])
    ax.set_xlim(min(ticks) - 0.4, max(ticks) + 1.8)  # room for the end labels
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel(r"$\epsilon$ (/255)")
    ax.set_ylabel("Untargeted attack success rate")
    ax.set_title(f"{MODEL_NAMES.get(model, model)}, no defense", fontsize=10)
    ax.grid(axis="y", color="#e5e4e0", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    plt.close(fig)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Plot untargeted ASR against eps.")
    ap.add_argument("summary", nargs="?", type=Path, default=DEFAULT_SUMMARY)
    ap.add_argument("-o", "--output", type=Path, default=None,
                    help="default: asr_vs_eps.png next to the summary")
    args = ap.parse_args(argv)
    output = args.output or args.summary.parent / "asr_vs_eps.png"
    model, series = load_series(args.summary)
    plot(series, output, model)
    for name, line in series.items():
        print(f"{STYLES[name][0]:<5} " + "  ".join(f"{eps:g}/255: {asr:.3f}" for eps, asr in line))
    print(f"Wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
