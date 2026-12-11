"""Paper figures from the white-box grid summary (#29): adaptive vs standard PGD, and an ASR heatmap.

Reads the ``summary.csv`` that ``scripts/run_whitebox_grid.py`` writes and makes:

* ``adaptive_vs_standard``: untargeted ASR of PGD at eps = 8/255 for every defense
  setting, once defense-unaware (hollow marker) and once adaptive (filled marker),
  with Wilson 95% intervals and the undefended PGD ASR as a reference line.
* ``asr_heatmap``: untargeted ASR of every defense setting (rows) against FGSM, BIM
  and PGD at eps 2, 4, 8 (columns), defense-unaware attacks only.

ASR counts flips from the model's answer on the defended clean image, over the
questions it answered correctly there; the denominators differ per row, which is
why the intervals are drawn.

Usage (from the repo root):
    uv run python -m scripts.plot_whitebox_grid                      # results/whitebox/summary.csv
    uv run python -m scripts.plot_whitebox_grid path/to/summary.csv -o figures/
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Optional, Sequence

import matplotlib

matplotlib.use("Agg")  # write files only; no display on JupyterHub scripts
import matplotlib.pyplot as plt

DEFAULT_SUMMARY = Path("results/whitebox/summary.csv")
ATTACKS = ("fgsm", "bim", "pgd")
ATTACK_NAMES = {"fgsm": "FGSM", "bim": "BIM", "pgd": "PGD"}
ADAPTIVE_EPS = 8  # the grid runs adaptive attacks at eps = 8/255 only
MODEL_NAMES = {"qwen2.5-vl-3b": "Qwen2.5-VL-3B", "llava-1.5-7b-4bit": "LLaVA-1.5-7B (4-bit)"}
STANDARD_COLOR = "#2a78d6"
ADAPTIVE_COLOR = "#eb6834"
FORMATS = (".png", ".pdf")

# (family rank, strength) per defense: strength grows as the defense gets stronger,
# so each family reads weak to strong from left to right.
_FAMILIES = ("none", "jpeg", "gaussian_blur", "bit_depth", "random_resize_pad")


def defense_label(name: str, params: dict[str, Any]) -> str:
    if name == "none":
        return "None"
    if name == "jpeg":
        return f"JPEG q={params['quality']:g}"
    if name == "gaussian_blur":
        return f"Blur σ={params['sigma']:g}"
    if name == "bit_depth":
        return f"Bits={params['bits']:g}"
    if name == "random_resize_pad":
        return f"Resize/pad {params['scale_min']:g}–{params['scale_max']:g}"
    raise ValueError(f"unknown defense {name!r}")


def defense_order(name: str, params: dict[str, Any]) -> tuple[int, float]:
    if name not in _FAMILIES:
        raise ValueError(f"unknown defense {name!r}")
    strength = {
        "jpeg": lambda: -params["quality"],  # lower quality is stronger
        "gaussian_blur": lambda: params["sigma"],
        "bit_depth": lambda: -params["bits"],  # fewer bits is stronger
    }.get(name, lambda: 0.0)()
    return _FAMILIES.index(name), strength


def wilson(num: int, denom: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion; stays inside [0, 1]."""
    if denom <= 0:
        raise ValueError("cannot make an interval from an empty denominator")
    p = num / denom
    scale = 1 + z * z / denom
    centre = (p + z * z / (2 * denom)) / scale
    half = z * math.sqrt(p * (1 - p) / denom + z * z / (4 * denom * denom)) / scale
    return max(0.0, centre - half), min(1.0, centre + half)


@dataclass(frozen=True)
class Point:
    asr: float
    num: int
    denom: int


@dataclass(frozen=True)
class Record:
    attack: str
    eps: int  # in 1/255
    steps: int
    defense: str
    params: tuple[tuple[str, Any], ...]
    adaptive: bool
    accuracy: float
    point: Optional[Point]

    @property
    def label(self) -> str:
        return defense_label(self.defense, dict(self.params))

    @property
    def order(self) -> tuple[int, float]:
        return defense_order(self.defense, dict(self.params))


@dataclass(frozen=True)
class Pair:
    label: str
    standard: Point
    adaptive: Point


@dataclass(frozen=True)
class TradeoffPoint:
    label: str
    defense: str
    clean_acc: float
    standard_acc: float
    adaptive_acc: Optional[float]


class Grid:
    def __init__(self, model: str, records: list[Record]) -> None:
        self.model = model
        self.records = records

    def undefended_pgd(self) -> Point:
        found = [r.point for r in self.records
                 if r.attack == "pgd" and r.eps == ADAPTIVE_EPS and r.defense == "none"
                 and not r.adaptive and r.point is not None]
        if len(found) != 1:
            raise ValueError(f"expected one undefended pgd row at eps {ADAPTIVE_EPS}/255, found {len(found)}")
        return found[0]

    def adaptive_pairs(self) -> list[Pair]:
        """Adaptive PGD at eps 8 next to the defense-unaware PGD row for the same defense."""
        adaptive = [r for r in self.records
                    if r.attack == "pgd" and r.eps == ADAPTIVE_EPS and r.adaptive and r.point is not None]
        if not adaptive:
            raise ValueError("no adaptive pgd rows to plot")
        standard = {(r.steps, r.defense, r.params): r.point for r in self.records
                    if r.attack == "pgd" and r.eps == ADAPTIVE_EPS and not r.adaptive and r.point is not None}
        pairs = []
        for r in sorted(adaptive, key=lambda r: r.order):
            partner = standard.get((r.steps, r.defense, r.params))
            if partner is None:
                raise ValueError(f"no non-adaptive pgd row for {r.label} to pair with its adaptive row")
            pairs.append(Pair(r.label, partner, r.point))
        return pairs

    def heatmap(self) -> tuple[list[str], list[tuple[str, int]], list[list[float]]]:
        """Row labels, (attack, eps) columns and ASR cells; gaps are NaN."""
        cells = [r for r in self.records
                 if not r.adaptive and r.attack in ATTACKS and r.eps > 0 and r.point is not None]
        if not cells:
            raise ValueError("nothing to plot (no defense-unaware fgsm, bim or pgd rows)")
        columns = sorted({(r.attack, r.eps) for r in cells}, key=lambda c: (ATTACKS.index(c[0]), c[1]))
        defenses = sorted({(r.order, r.label) for r in cells})
        values = {(r.label, r.attack, r.eps): r.point.asr for r in cells}
        matrix = [[values.get((label, a, e), math.nan) for a, e in columns] for _, label in defenses]
        return [label for _, label in defenses], columns, matrix

    def clean_vs_robust(self) -> tuple[list[TradeoffPoint], float, float]:
        """Clean accuracy vs. robust accuracy under PGD eps=8/255 per defense setting."""
        clean = {(r.defense, r.params): r.accuracy for r in self.records if r.attack == "none"}
        if ("none", ()) not in clean:
            raise ValueError("missing undefended clean row for clean_vs_robust")
        std_pgd = {
            (r.defense, r.params): r.accuracy
            for r in self.records
            if r.attack == "pgd" and r.eps == ADAPTIVE_EPS and not r.adaptive
        }
        if ("none", ()) not in std_pgd:
            raise ValueError(f"missing undefended pgd row at eps {ADAPTIVE_EPS}/255")
        adp_pgd = {
            (r.defense, r.params): r.accuracy
            for r in self.records
            if r.attack == "pgd" and r.eps == ADAPTIVE_EPS and r.adaptive
        }
        defended = sorted(
            [r for r in self.records if r.attack == "none" and r.defense != "none"],
            key=lambda r: r.order,
        )
        points: list[TradeoffPoint] = []
        for r in defended:
            key = (r.defense, r.params)
            if key not in std_pgd:
                raise ValueError(f"no non-adaptive pgd row for {r.label} in clean_vs_robust")
            points.append(
                TradeoffPoint(
                    label=r.label,
                    defense=r.defense,
                    clean_acc=clean[key],
                    standard_acc=std_pgd[key],
                    adaptive_acc=adp_pgd.get(key),
                )
            )
        if not points:
            raise ValueError("no defended settings to plot in clean_vs_robust")
        return points, clean[("none", ())], std_pgd[("none", ())]


def load_grid(summary: Path) -> Grid:
    """Parse the summary, refusing mixed models, mismatched runs and repeated conditions."""
    records: list[Record] = []
    models: set[str] = set()
    sizes: set[str] = set()
    seen: set[tuple] = set()
    with Path(summary).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            models.add(row["model"])
            sizes.add(row["n_examples"])
            params = tuple(sorted(json.loads(row["defense_params"] or "{}").items()))
            eps = round(float(row["eps"]) * 255)
            adaptive = row["adaptive"] == "True"
            key = (row["attack"], eps, row["steps"], row["defense"], params, adaptive)
            if key in seen:
                raise ValueError(f"{summary}: two rows for {key}")
            seen.add(key)
            point = None
            if row["untargeted_asr"]:
                point = Point(float(row["untargeted_asr"]), int(float(row["untargeted_asr_num"])),
                              int(float(row["untargeted_asr_denom"])))
            records.append(Record(row["attack"], eps, int(row["steps"]), row["defense"], params,
                                  adaptive, float(row["accuracy"]), point))
    if not records:
        raise ValueError(f"{summary}: no rows")
    if len(models) > 1:
        raise ValueError(f"{summary}: rows from more than one model: {sorted(models)}")
    if len(sizes) > 1:
        raise ValueError(f"{summary}: rows were not measured on the same examples "
                         f"(n_examples {sorted(sizes)}). Is a run unfinished?")
    return Grid(models.pop(), records)


def _style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)


def plot_adaptive(pairs: list[Pair], undefended: Point, outputs: list[Path]) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 3.4), dpi=200)
    for i, pair in enumerate(pairs):
        ax.plot([i, i], [pair.standard.asr, pair.adaptive.asr], color="#9a9a96", linewidth=1.6, zorder=1)
    for attr, color, filled, label in (("standard", STANDARD_COLOR, False, "Defense-unaware PGD"),
                                       ("adaptive", ADAPTIVE_COLOR, True, "Adaptive PGD")):
        points = [getattr(p, attr) for p in pairs]
        bounds = [wilson(p.num, p.denom) for p in points]
        asr = [p.asr for p in points]
        ax.errorbar(range(len(pairs)), asr,
                    yerr=[[a - lo for a, (lo, _) in zip(asr, bounds)],
                          [hi - a for a, (_, hi) in zip(asr, bounds)]],
                    fmt="o", color=color, markerfacecolor=color if filled else "white",
                    markeredgewidth=1.6, markersize=7, capsize=2.5, elinewidth=1.1, label=label, zorder=3)
    ax.axhline(undefended.asr, color="#0b0b0b", linestyle="--", linewidth=1,
               label=f"No defense ({undefended.asr:.2f})", zorder=0)
    ax.set_xticks(range(len(pairs)), [p.label for p in pairs], rotation=35, ha="right", fontsize=8)
    ax.set_xlim(-0.6, len(pairs) - 0.4)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Untargeted attack success rate")
    ax.grid(axis="y", color="#e5e4e0", linewidth=0.8)
    ax.legend(frameon=False, fontsize=8, loc="lower left", ncol=3, bbox_to_anchor=(0, 1.0))
    _style(ax)
    fig.tight_layout()
    _save(fig, outputs)


def plot_heatmap(rows: list[str], columns: list[tuple[str, int]], matrix: list[list[float]],
                 outputs: list[Path]) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 0.42 * len(rows) + 1.3), dpi=200)
    cmap = plt.get_cmap("Blues").with_extremes(bad="#ededea")
    image = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i, line in enumerate(matrix):
        for j, value in enumerate(line):
            if not math.isnan(value):
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if value > 0.55 else "#0b0b0b")
    ax.set_xticks(range(len(columns)), [f"{ATTACK_NAMES[a]}\n{e}/255" for a, e in columns], fontsize=8)
    ax.set_yticks(range(len(rows)), rows, fontsize=8)
    for j in range(1, len(columns)):  # white rule between attacks
        if columns[j][0] != columns[j - 1][0]:
            ax.axvline(j - 0.5, color="white", linewidth=3)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.colorbar(image, ax=ax, label="Untargeted ASR", fraction=0.046, pad=0.03)
    fig.tight_layout()
    _save(fig, outputs)


def plot_clean_vs_robust(
    points: list[TradeoffPoint],
    undefended_clean: float,
    undefended_pgd: float,
    outputs: list[Path],
) -> None:
    """Plot clean accuracy vs. robust accuracy (PGD 8/255) across defense strengths."""
    fig, ax = plt.subplots(figsize=(6.8, 4.4), dpi=200)
    family_colors = {
        "jpeg": "#2a78d6",
        "gaussian_blur": "#2ca02c",
        "bit_depth": "#9467bd",
        "random_resize_pad": "#d95f02",
    }
    family_labels = {
        "jpeg": "JPEG (q=90→50)",
        "gaussian_blur": "Blur (σ=0.5→1.5)",
        "bit_depth": "Bit depth (5→3)",
        "random_resize_pad": "Resize/pad",
    }
    for family in ("jpeg", "gaussian_blur", "bit_depth", "random_resize_pad"):
        group = [p for p in points if p.defense == family]
        if not group:
            continue
        color = family_colors[family]
        xs = [p.clean_acc for p in group]
        ys_std = [p.standard_acc for p in group]
        ax.plot(xs, ys_std, "-", color=color, linewidth=1.3, alpha=0.75, zorder=2)
        ax.scatter(
            xs, ys_std, s=55, facecolors="white", edgecolors=color, linewidths=1.6,
            label=f"{family_labels[family]} (standard)", zorder=3,
        )
        adp_group = [p for p in group if p.adaptive_acc is not None]
        if adp_group:
            ax.plot(
                [p.clean_acc for p in adp_group],
                [p.adaptive_acc for p in adp_group],
                ":", color=color, linewidth=1.3, alpha=0.85, zorder=2,
            )
            ax.scatter(
                [p.clean_acc for p in adp_group],
                [p.adaptive_acc for p in adp_group],
                s=55, marker="^", facecolors=color, edgecolors=color,
                label=f"{family_labels[family]} (adaptive)", zorder=4,
            )
        for p in group:
            ax.annotate(
                p.label, (p.clean_acc, p.standard_acc),
                textcoords="offset points", xytext=(4, 4), fontsize=6.5, color="#333333",
            )

    ax.axvline(undefended_clean, color="#0b0b0b", linestyle="--", linewidth=1.0,
               label=f"Undefended clean ({undefended_clean:.2f})", zorder=0)
    ax.axhline(undefended_pgd, color="#666666", linestyle="-.", linewidth=1.0,
               label=f"Undefended PGD ({undefended_pgd:.2f})", zorder=0)
    ax.set_xlabel("Clean VQA accuracy (with defense)")
    ax.set_ylabel("Robust VQA accuracy (PGD eps=8/255)")
    ax.grid(True, color="#e5e4e0", linewidth=0.7)
    ax.legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    _style(ax)
    fig.tight_layout()
    _save(fig, outputs)


def _save(fig, outputs: list[Path]) -> None:
    for path in outputs:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
    plt.close(fig)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Paper figures from the white-box grid summary.")
    ap.add_argument("summary", nargs="?", type=Path, default=DEFAULT_SUMMARY)
    ap.add_argument("-o", "--output-dir", type=Path, default=None,
                    help="default: figures/ next to the summary")
    args = ap.parse_args(argv)
    out = args.output_dir or args.summary.parent / "figures"

    loaded = load_grid(args.summary)
    pairs, undefended = loaded.adaptive_pairs(), loaded.undefended_pgd()
    rows, columns, matrix = loaded.heatmap()
    tradeoff_points, undef_clean, undef_pgd_acc = loaded.clean_vs_robust()
    plot_adaptive(pairs, undefended, [out / ("adaptive_vs_standard" + s) for s in FORMATS])
    plot_heatmap(rows, columns, matrix, [out / ("asr_heatmap" + s) for s in FORMATS])
    plot_clean_vs_robust(
        tradeoff_points, undef_clean, undef_pgd_acc,
        [out / ("clean_vs_robust" + s) for s in FORMATS],
    )

    print(f"{MODEL_NAMES.get(loaded.model, loaded.model)}; PGD at {ADAPTIVE_EPS}/255, "
          f"no defense: {undefended.asr:.3f}")
    for pair in pairs:
        print(f"{pair.label:<22} defense-unaware {pair.standard.asr:.3f}  adaptive {pair.adaptive.asr:.3f}")
    print(f"Wrote {out}/adaptive_vs_standard, asr_heatmap, and clean_vs_robust ({', '.join(FORMATS)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
