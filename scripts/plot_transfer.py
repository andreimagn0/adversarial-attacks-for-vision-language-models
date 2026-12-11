"""Plot untargeted ASR against eps for the CLIP-crafted transfer attacks (#21).

Reads the ``summary.csv`` that ``scripts/eval_transfer.py`` writes and draws one
panel per target model. In each panel the ViT-L/14-336 surrogate (LLaVA's own
vision encoder) gets one colored line per variant, the other two surrogates are
drawn as thin gray lines, and random noise of the same size is the dashed
baseline. Spectral was run at eps 8/255 only, so it is a single marker. Defended
and adaptive rows and eps 0 are left out.

Usage (from the repo root):
    uv run python -m scripts.plot_transfer                      # results/transfer
    uv run python -m scripts.plot_transfer path/to/summary.csv -o figure.pdf
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Optional, Sequence

import matplotlib

matplotlib.use("Agg")  # write files only; no display on JupyterHub scripts
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

DEFAULT_SUMMARY = Path("results/transfer/summary.csv")

# The surrogate that is LLaVA's own vision encoder.
SHARED = "clip-vit-large-patch14-336"
# variant -> (label, color, marker). Fixed per variant; markers survive grayscale print.
STYLES = {
    "patch": ("Patch", "#257de0", "o"),
    "pooled": ("Pooled", "#f47230", "s"),
    "spectral": ("Spectral", "#00b894", "D"),
}
OTHER_COLOR = "#9a9a9a"
NOISE_COLOR = "#191919"
# summary.csv model ID -> panel title; an ID not listed is shown as is.
PANELS = {
    "llava-1.5-7b-4bit": "LLaVA-1.5-7B (shared encoder)",
    "qwen2.5-vl-3b": "Qwen2.5-VL-3B (separate encoder)",
}
LABEL_GAP = 3.2  # minimum vertical distance between line-end labels, in ASR percent

# (variant, surrogate) -> [(eps in 1/255, ASR in percent), ...] sorted by eps.
# The random-noise baseline is ("noise", "").
Series = dict[tuple[str, str], list[tuple[float, float]]]


def load_series(summary: Path) -> dict[str, Series]:
    """``{model: series}`` from the undefended, non-adaptive rows of ``summary``.

    Refuses summaries where one point has two rows (e.g. two seeds or step
    counts) or where a model's points were not measured on the same examples.
    """
    points: dict[str, Series] = {}
    sizes: dict[str, set[tuple[str, str]]] = {}
    with Path(summary).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            attack = row["attack"]
            if row["defense"] != "none" or row["adaptive"] != "False" or not row["untargeted_asr"]:
                continue
            if attack == "random_noise":
                key = ("noise", "")
            elif attack.startswith("embed_") and "@" in attack:
                variant, surrogate = attack[len("embed_"):].split("@", 1)
                if variant not in STYLES:
                    continue
                key = (variant, surrogate)
            else:
                continue
            eps = round(float(row["eps"]) * 255, 6)
            if eps == 0:
                continue
            line = points.setdefault(row["model"], {}).setdefault(key, {})
            if eps in line:
                raise ValueError(f"{summary}: two rows for {row['model']} {attack} at eps {eps:g}/255")
            line[eps] = 100 * float(row["untargeted_asr"])
            sizes.setdefault(row["model"], set()).add(
                (row["n_examples"], row["untargeted_asr_denom"]))
    if not points:
        raise ValueError(f"{summary}: nothing to plot (no undefended embed_* or random_noise rows)")
    for model, found in sizes.items():
        if len(found) > 1:
            raise ValueError(
                f"{summary}: {model} rows were not measured on the same examples "
                f"(n_examples, ASR denominator): {sorted(found)}. Is a run unfinished?"
            )
    return {model: {key: sorted(line.items()) for key, line in series.items()}
            for model, series in points.items()}


def _spread(labels: list[tuple[float, str, str]]) -> list[tuple[float, str, str]]:
    """Push apart label positions (y, text, color) that would overlap."""
    placed, last = [], -1e9
    for y, text, color in sorted(labels):
        last = max(y, last + LABEL_GAP)
        placed.append((last, text, color))
    return placed


def plot(data: dict[str, Series], output: Path) -> None:
    """One panel per model, shared y axis; written to ``output`` and its other-format twin."""
    models = [m for m in PANELS if m in data] + [m for m in data if m not in PANELS]
    fig, axes = plt.subplots(1, len(models), figsize=(7.2, 3.0), dpi=200,
                             sharey=True, squeeze=False)
    top = max(asr for series in data.values() for line in series.values() for _, asr in line)
    for ax, model in zip(axes[0], models):
        series = data[model]
        labels = []
        for (variant, surrogate), line in series.items():
            eps, asr = zip(*line)
            if variant == "noise":
                ax.plot(eps, asr, color=NOISE_COLOR, linestyle="--", linewidth=1.3, zorder=2)
            elif surrogate != SHARED:
                ax.plot(eps, asr, color=OTHER_COLOR, linewidth=0.9, alpha=0.9, zorder=1)
            else:
                name, color, marker = STYLES[variant]
                ax.plot(eps, asr, color=color, marker=marker, markersize=5, linewidth=2,
                        zorder=3)
                labels.append((asr[-1], f"{name} {asr[-1]:.1f}", color))
        for y, text, color in _spread(labels):
            ax.annotate(text, (8, y), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=7.5, color="#0b0b0b")
        ax.set_xticks([2, 4, 8])
        ax.set_xlim(1.2, 10.8)  # room for the end labels
        ax.set_ylim(-1, top * 1.1)
        ax.set_xlabel(r"$\epsilon$ (/255)")
        ax.set_title(PANELS.get(model, model), fontsize=9)
        ax.grid(axis="y", color="#e5e4e0", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("Untargeted ASR (%)")
    handles = [Line2D([], [], color=STYLES[v][1], marker=STYLES[v][2], markersize=5,
                      linewidth=0 if v == "spectral" else 2, label=lab)
               for v, lab in (("patch", "Patch, ViT-L/14-336"),
                              ("pooled", "Pooled, ViT-L/14-336"),
                              ("spectral", "Spectral, ViT-L/14-336 (8/255 only)"))]
    handles += [Line2D([], [], color=OTHER_COLOR, linewidth=0.9, label="B/16 and LAION surrogates"),
                Line2D([], [], color=NOISE_COLOR, linestyle="--", linewidth=1.3,
                       label="Random noise")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=7.5,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    output.parent.mkdir(parents=True, exist_ok=True)
    for path in (output, output.with_suffix(".pdf" if output.suffix == ".png" else ".png")):
        fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Plot transfer-attack ASR against eps.")
    ap.add_argument("summary", nargs="?", type=Path, default=DEFAULT_SUMMARY)
    ap.add_argument("-o", "--output", type=Path, default=None,
                    help="default: asr_vs_eps.png next to the summary (a .pdf is written too)")
    args = ap.parse_args(argv)
    output = args.output or args.summary.parent / "asr_vs_eps.png"
    data = load_series(args.summary)
    plot(data, output)
    for model, series in data.items():
        for (variant, surrogate), line in series.items():
            print(f"{model:<18} {variant:<8} {surrogate or '-':<28} "
                  + "  ".join(f"{eps:g}/255: {asr:.1f}%" for eps, asr in line))
    print(f"Wrote {output} and its {'pdf' if output.suffix == '.png' else 'png'} copy")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
