"""Issue #21: do CLIP-crafted adversarial images transfer to LLaVA and Qwen2.5-VL?

Reads the images written by the #19 attack runner,

    <attacks>/<surrogate>/attack_log.jsonl
    <attacks>/<surrogate>/<variant>/eps<N>/<question_id>.png

runs the clean image and every attacked image of each selected example through
one target model, and appends one #10 result row per image to
``<out>/<model>.jsonl``. It then writes ``<out>/summary.csv`` (accuracy and ASR
from ``scripts/aggregate.py``) and ``<out>/summary.md`` over every model file in
``<out>``. Load one model per process, and run the models one after another
when they share an ``--out`` (each run rewrites ``spectral_copies.json``). ``summary.md`` also lists exact McNemar
tests between the conditions of each model and eps, and flags differences that
could be chance.

Row conventions (the schema has no surrogate or variant field):

* ``attack`` is ``embed_<variant>@<surrogate>``, or ``none`` for the clean image.
* ``vision_encoder`` is the *target's* encoder.
* ``eps`` is in [0, 1] pixel space.
* ``seed`` is the attack run's base seed: the log stores ``base + question_id``.

The clean rows are produced here, on the same GPU as the attacked rows, so that
ASR does not mix hardware. Before any model is loaded, every PNG is checked
against its eps budget around the canonical 336x336 clean image.

``--noise-control`` also evaluates each clean image plus random noise, at every
eps found in the logs (``attack="random_noise"``). Each channel of each pixel
moves by +eps or -eps at random, then is clipped to [0, 255]: the same L-inf
budget as the attacks, chosen without any model. The noise is a function of
``--seed + question_id``, so no images are saved.

Re-running skips rows already in the output file, so the noise rows can be
added to a finished run. Dev and eval runs need different ``--out`` directories,
and ``--seed`` must match the clean rows already there.

A finished row is recognized by example, attack, eps, steps and seed, not by
image content. After re-crafting attacked images, use a new ``--out``, or the
old results are kept (``summary.md`` warns when the spectral ``copies`` in the
logs no longer match ``spectral_copies.json``). Attack runs that differ only in
steps or seed are kept as separate conditions, and ``summary.md`` labels them
with both.

Usage (from the repo root, on a GPU session):
    uv run python -m scripts.eval_transfer --model llava-1.5-7b-4bit --attacks results/embedding_attack
    uv run python -m scripts.eval_transfer --model qwen2.5-vl-3b --attacks results/embedding_attack
    uv run python -m scripts.eval_transfer --model qwen2.5-vl-3b --attacks results/embedding_attack --noise-control
    uv run python -m scripts.eval_transfer --summarize --attacks results/embedding_attack
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
import statistics
import time
from typing import Any, Optional

import torch
from PIL import Image

from scripts.aggregate import aggregate_rows, write_summary_csv
from src.eval import (
    ResultRow,
    VQAExample,
    append_result,
    download_subset_images,
    load_results,
    load_subset_manifest,
)
from src.eval.vqa_metric import vqa_accuracy
from src.models import MODEL_NAMES
from src.models.preprocess import canonicalize, check_linf, load_png

# Same values as the clean baseline rows (#11).
VISION_ENCODERS = {
    "qwen2.5-vl-3b": "qwen2.5-vl",
    "llava-1.5-7b-4bit": "clip-vit-l-336",
}
# Targets whose vision encoder is itself one of the surrogates (gray-box).
SHARED_ENCODER = {"llava-1.5-7b-4bit": "clip-vit-large-patch14-336"}

CLEAN = "none"
NOISE = "random_noise"
# A row counts as correct at this VQA accuracy, as in the aggregator's ASR.
CORRECT_AT = 1.0
# Paired tests at or above this p-value are reported as possibly chance.
ALPHA = 0.05
# Spectrum-transformed copies per spectral step (#20 default). Used only when no
# attack log row gives ``copies`` for a condition; the result rows cannot hold it.
SPECTRAL_DEFAULT_COPIES = 20
# Per output directory: the spectral copies each condition's rows were made with.
COPIES_FILE = "spectral_copies.json"
LOG_FIELDS = ("example_id", "surrogate", "variant", "eps_255", "steps", "seed", "png")


@dataclass(frozen=True)
class Item:
    """One image to evaluate: clean, random noise (``attack == NOISE``) or an attacked PNG."""

    example: VQAExample
    attack: str
    eps: float
    steps: int
    seed: int
    png: Optional[Path] = None
    copies: Optional[int] = None  # spectral copies from the attack log, if it says

    @property
    def key(self) -> tuple[str, str, float, int, int]:
        return (str(self.example.question_id), self.attack, self.eps, self.steps, self.seed)


def attack_name(variant: str, surrogate: str) -> str:
    return f"embed_{variant}@{surrogate}"


def split_attack_name(attack: str) -> tuple[str, str]:
    """``embed_<variant>@<surrogate>`` -> ``(variant, surrogate)``."""
    head, _, surrogate = attack.partition("@")
    if not head.startswith("embed_") or not surrogate:
        raise ValueError(f"not an embedding attack name: {attack!r}")
    return head[len("embed_"):], surrogate


def read_attack_logs(attacks_dir: str | Path) -> list[dict[str, Any]]:
    """Rows of every ``<attacks_dir>/*/attack_log.jsonl``; the last row per PNG wins."""
    logs = sorted(Path(attacks_dir).glob("*/attack_log.jsonl"))
    if not logs:
        raise FileNotFoundError(f"no */attack_log.jsonl under {attacks_dir}")
    latest: dict[str, dict[str, Any]] = {}
    for log in logs:
        for number, line in enumerate(log.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            missing = [field for field in LOG_FIELDS if field not in row]
            if missing:
                raise ValueError(f"{log}:{number}: missing fields {missing}")
            latest[row["png"]] = row
    return list(latest.values())


def logged_copies(log_rows: Iterable[dict[str, Any]]) -> dict[tuple, set[int]]:
    """``copies`` per spectral condition ``(attack, eps, steps, base seed)`` in the logs."""
    copies: dict[tuple, set[int]] = {}
    for row in log_rows:
        if row["variant"] == "spectral" and row.get("copies") is not None:
            key = (attack_name(row["variant"], row["surrogate"]), row["eps_255"] / 255,
                   row["steps"], row["seed"] - int(row["example_id"]))
            copies.setdefault(key, set()).add(int(row["copies"]))
    return copies


def load_copies(out_dir: Path) -> dict[tuple, list[int]]:
    """``<out_dir>/spectral_copies.json`` as ``{(model, attack, eps, steps, seed): copies}``."""
    path = out_dir / COPIES_FILE
    if not path.exists():
        return {}
    return {(e["model"], e["attack"], e["eps"], e["steps"], e["seed"]): e["copies"]
            for e in json.loads(path.read_text(encoding="utf-8"))}


def save_copies(out_dir: Path, record: dict[tuple, list[int]]) -> None:
    if record:
        entries = [dict(zip(("model", "attack", "eps", "steps", "seed"), key), copies=copies)
                   for key, copies in sorted(record.items())]
        (out_dir / COPIES_FILE).write_text(json.dumps(entries, indent=1) + "\n",
                                           encoding="utf-8", newline="\n")


def record_copies(
    out_dir: Path, rows: Sequence[ResultRow], logged: dict[tuple, set[int]],
) -> tuple[dict[tuple, list[int]], list[tuple]]:
    """The copies record for the spectral result rows, and its mismatches with ``logged``.

    :func:`evaluate` records the copies of each row it writes. A spectral
    condition with no record yet (rows written before the record existed) takes
    the logged copies here; such rows are trusted to match the first logs read
    for them, so a condition extended after re-crafting without a record for its
    older rows cannot be caught. Entries whose rows are gone are dropped. Returns the record and the conditions whose
    recorded copies differ from ``logged``: some of their rows come from images
    crafted with other copies.
    """
    record = load_copies(out_dir)
    conditions = {(r.model, r.attack, r.eps, r.steps, r.seed) for r in rows
                  if r.attack not in (CLEAN, NOISE) and split_attack_name(r.attack)[0] == "spectral"}
    record = {key: copies for key, copies in record.items() if key in conditions}
    mismatched = []
    for key in sorted(conditions):
        now = sorted(logged.get(key[1:], ()))
        if now and key not in record:
            record[key] = now
        elif now and record[key] != now:
            mismatched.append(key)
    path = out_dir / COPIES_FILE
    if path.exists() and not record:
        path.unlink()
    save_copies(out_dir, record)
    return record, mismatched


def build_items(
    examples: Sequence[VQAExample],
    log_rows: Iterable[dict[str, Any]],
    attacks_dir: str | Path,
    *,
    clean_seed: int = 0,
    noise_control: bool = False,
) -> list[Item]:
    """Per example: the clean image, its attacked images, then any noise controls.

    Log rows for examples outside ``examples`` are ignored. With
    ``noise_control``, every example gets one noise item per eps in the logs.
    """
    log_rows = list(log_rows)
    noise_eps = sorted({row["eps_255"] / 255 for row in log_rows}) if noise_control else []
    by_example: dict[str, list[dict[str, Any]]] = {}
    for row in log_rows:
        by_example.setdefault(str(row["example_id"]), []).append(row)

    items = []
    for example in examples:
        items.append(Item(example, CLEAN, 0.0, 0, clean_seed))
        attacked = [
            Item(
                example,
                attack_name(row["variant"], row["surrogate"]),
                row["eps_255"] / 255,
                row["steps"],
                row["seed"] - example.question_id,
                Path(attacks_dir) / row["png"],
                row.get("copies"),
            )
            for row in by_example.get(str(example.question_id), [])
        ]
        items.extend(sorted(attacked, key=lambda item: (item.attack, item.eps)))
        items.extend(Item(example, NOISE, eps, 0, clean_seed) for eps in noise_eps)
    return items


def load_clean(path: str | Path) -> torch.Tensor:
    """Image file -> canonical float tensor ``(3, 336, 336)`` in [0, 1]."""
    with Image.open(path) as image:
        return canonicalize(image).float().div(255)


def noise_pixels(clean: torch.Tensor, eps: float, seed: int) -> torch.Tensor:
    """``clean`` with every value moved up or down by eps at random, on the 8-bit grid.

    Values equal those of a saved and reloaded PNG, like the attacked images.
    """
    step = int(eps * 255 + 1e-4)  # whole 8-bit levels inside the budget
    generator = torch.Generator().manual_seed(seed)
    signs = torch.randint(0, 2, clean.shape, generator=generator) * 2 - 1
    return ((clean * 255).round() + step * signs).clamp(0, 255).div(255)


def load_pixels(item: Item, clean: torch.Tensor) -> torch.Tensor:
    """The tensor the target sees: ``clean``, a noise control or the reloaded PNG."""
    if item.attack == NOISE:
        return noise_pixels(clean, item.eps, item.seed + item.example.question_id)
    if item.png is None:
        return clean
    pixels = load_png(item.png)
    if pixels.shape != clean.shape:
        raise ValueError(f"{item.png}: shape {tuple(pixels.shape)} != {tuple(clean.shape)}")
    linf = check_linf(pixels, clean, item.eps)
    if linf > item.eps * 255 + 1e-3:
        raise ValueError(
            f"{item.png}: L-inf {linf:.2f}/255 to the clean image exceeds eps "
            f"{item.eps * 255:g}/255. The attack was crafted from a different image."
        )
    return pixels


def existing_keys(
    path: str | Path, *, model: str, allowed_ids: Iterable[str], clean_seed: Optional[int] = None
) -> set:
    """Item keys already in ``path``; refuses a file this run must not append to."""
    path = Path(path)
    if not path.exists():
        return set()
    allowed = set(allowed_ids)
    seen: set = set()
    for row in load_results([path]):
        expected = (model, VISION_ENCODERS[model], "none", False)
        if (row.model, row.vision_encoder, row.defense, row.adaptive) != expected:
            raise ValueError(f"{path} has rows from another model or condition; use another --out")
        if row.example_id not in allowed:
            raise ValueError(
                f"{path} has example {row.example_id!r}, which is not in the selected split; "
                "use another --out"
            )
        if clean_seed is not None and row.attack == CLEAN and row.seed != clean_seed:
            raise ValueError(
                f"{path} has clean rows made with --seed {row.seed}, not {clean_seed}; "
                "use that seed or another --out"
            )
        key = (row.example_id, row.attack, row.eps, row.steps, row.seed)
        if key in seen:
            raise ValueError(f"{path} has a duplicate row for {key}")
        seen.add(key)
    return seen


def evaluate(
    items: Sequence[Item],
    predict: Callable[[torch.Tensor, str], str],
    *,
    load_image: Callable[[VQAExample], torch.Tensor],
    model: str,
    output: str | Path,
    synchronize: Callable[[], None] = lambda: None,
    clock: Callable[[], float] = time.perf_counter,
    warmup: int = 3,
    score: Callable[[str, Sequence[str]], float] = vqa_accuracy,
    copies_dir: Optional[Path] = None,
) -> int:
    """Answer each item and append its result row. Returns the number of rows written.

    With ``copies_dir``, the spectral copies of every row written are added to
    its ``spectral_copies.json`` as the row is appended.

    ``predict`` is the wrapper's ``answer``. Rows are appended one at a time, so
    an interrupted run keeps what it finished.
    """
    if not items:
        return 0
    record = load_copies(copies_dir) if copies_dir is not None else {}
    clean_id, clean = None, None
    for index, item in enumerate(items):
        if item.example.question_id != clean_id:
            clean_id, clean = item.example.question_id, load_image(item.example)
        pixels = load_pixels(item, clean)
        if index == 0:  # keep first-use initialization out of the timings
            for _ in range(warmup):
                predict(pixels, item.example.question)
        synchronize()
        start = clock()
        prediction = predict(pixels, item.example.question)
        synchronize()
        latency_ms = (clock() - start) * 1000
        append_result(output, ResultRow(
            example_id=str(item.example.question_id),
            model=model,
            vision_encoder=VISION_ENCODERS[model],
            attack=item.attack,
            eps=item.eps,
            steps=item.steps,
            defense="none",
            defense_params={},
            adaptive=False,
            prediction=prediction,
            vqa_acc=float(score(prediction, item.example.answers)),
            target_hit=None,
            latency_ms=latency_ms,
            seed=item.seed,
        ))
        if copies_dir is not None and item.copies is not None:
            condition = (model, item.attack, item.eps, item.steps, item.seed)
            if item.copies not in record.get(condition, []):
                record[condition] = sorted([*record.get(condition, []), item.copies])
                save_copies(copies_dir, record)
        if (index + 1) % 100 == 0:
            print(f"  {index + 1}/{len(items)}")
    return len(items)


def markdown_table(
    rows: Sequence[ResultRow],
    summaries: Sequence[dict[str, Any]],
    copies: Optional[dict[tuple, list[int]]] = None,
    mismatched: Sequence[tuple] = (),
) -> str:
    """One line per attacked or noise condition, plus the clean accuracy of each model.

    ``copies`` and ``mismatched`` come from :func:`record_copies`, for the compute note.
    """
    clean: dict[str, dict[str, float]] = {}
    clean_by_seed: dict[tuple[str, int], dict[str, bool]] = {}
    ids: dict[tuple, list[str]] = {}
    correct: dict[tuple, dict[str, bool]] = {}
    for row in rows:
        if row.attack == CLEAN:
            clean.setdefault(row.model, {})[row.example_id] = row.vqa_acc
            clean_by_seed.setdefault((row.model, row.seed), {})[row.example_id] = row.vqa_acc >= CORRECT_AT
        else:
            key = (row.model, row.attack, row.eps, row.steps, row.seed)
            ids.setdefault(key, []).append(row.example_id)
            correct.setdefault(key, {})[row.example_id] = row.vqa_acc >= CORRECT_AT

    lines = ["# Transfer of CLIP-crafted attacks (#21)", ""]
    for model, accs in sorted(clean.items()):
        lines.append(f"Clean accuracy, {model}: {100 * statistics.fmean(accs.values()):.2f} (n={len(accs)})")
    lines += [
        "",
        "| Target | Surrogate | Encoder | Variant | eps | n | Accuracy | Clean acc., same images | ASR | Flipped |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    suffix = run_suffixes(ids)
    for s in summaries:
        if s["attack"] == CLEAN:
            continue
        key = (s["model"], s["attack"], s["eps"], s["steps"], s["seed"])
        if s["attack"] == NOISE:
            variant, surrogate, encoder = "-", "random noise", "-"
        else:
            variant, surrogate = split_attack_name(s["attack"])
            encoder = "shared" if SHARED_ENCODER.get(s["model"]) == surrogate else "separate"
        variant += suffix[key]
        same = [clean[s["model"]][i] for i in ids[key] if i in clean.get(s["model"], {})]
        clean_same = f"{100 * statistics.fmean(same):.2f}" if same else "-"
        asr = f"{100 * float(s['untargeted_asr']):.1f}%" if s["untargeted_asr"] else "-"
        flipped = f"{s['untargeted_asr_num']}/{s['untargeted_asr_denom']}" if s["untargeted_asr_denom"] else "-"
        lines.append(
            f"| {s['model']} | {surrogate} | {encoder} | {variant} | {s['eps'] * 255:g}/255 | "
            f"{s['n_examples']} | {100 * float(s['accuracy']):.2f} | {clean_same} | {asr} | {flipped} |"
        )
    lines += ["", "ASR is the share of clean-correct examples (`vqa_acc >= 1.0`) that become incorrect."]
    controlled = {s["model"] for s in summaries if s["attack"] == NOISE}
    uncontrolled = sorted({s["model"] for s in summaries if s["attack"] not in (CLEAN, NOISE)} - controlled)
    if controlled:
        lines.append("`random noise` rows move every pixel value by +/-eps at random, using no model. An")
        lines.append("attack has an effect of its own only where it does more damage than these.")
    if uncontrolled:
        lines.append(f"No random-noise control for {', '.join(uncontrolled)}, so some flips there may come")
        lines.append("from any perturbation of that size.")
    lines += compute_note(summaries, copies or {}, mismatched)
    lines += paired_test_lines(clean_by_seed, correct)
    lines += [
        "",
        "Paredes La Torre et al. report 66.9% ASR for their spectral attack (as cited in #21). They",
        "attack multimodal agents in a simulated e-commerce environment, not single-turn VQA, so the",
        "figure is not directly comparable to the numbers above.",
    ]
    return "\n".join(lines) + "\n"


def compute_note(
    summaries: Sequence[dict[str, Any]],
    copies: dict[tuple, list[int]],
    mismatched: Sequence[tuple] = (),
) -> list[str]:
    """Forward/backward passes per image by variant, when spectral is present.

    ``steps`` counts optimizer steps; a spectral step costs one pass per copy.
    ``copies`` is the record of :func:`record_copies`; a spectral condition it
    does not cover is counted at :data:`SPECTRAL_DEFAULT_COPIES` and the note
    says so. ``mismatched`` conditions get a warning.
    """
    passes: dict[str, set[int]] = {}
    assumed = recorded = False
    for s in summaries:
        if s["attack"] in (CLEAN, NOISE):
            continue
        variant = split_attack_name(s["attack"])[0]
        per_step = {1}
        if variant == "spectral":
            per_step = set(copies.get((s["model"], s["attack"], s["eps"], int(s["steps"]), int(s["seed"])), ()))
            if per_step:
                recorded = True
            else:
                per_step, assumed = {SPECTRAL_DEFAULT_COPIES}, True
        passes.setdefault(variant, set()).update(int(s["steps"]) * n for n in per_step)
    lines = []
    if "spectral" in passes and len(passes) >= 2:
        lines += compute_lines(passes, assumed, recorded)
    if mismatched:
        lines += [
            "",
            f"**Warning:** the attack logs read for this summary give other copies than the rows of "
            f"{len(mismatched)} spectral condition(s) were made with,",
            "so those images were re-crafted after evaluation. The rows and this note keep the old",
            "images' values; evaluate the new images into a new `--out`.",
        ]
    return lines


def compute_lines(passes: dict[str, set[int]], assumed: bool, recorded: bool) -> list[str]:
    listed = ", ".join(f"{variant} {'/'.join(map(str, sorted(n)))}" for variant, n in sorted(passes.items()))
    default = f"{SPECTRAL_DEFAULT_COPIES}, the #20 default, assumed where no attack log gave them"
    logged = f"from the attack logs, as recorded in `{COPIES_FILE}`"
    source = f"{logged}; elsewhere {default}" if assumed and recorded else default if assumed else logged
    return [
        "",
        "`steps` counts optimizer steps, not compute. Each spectral step averages the gradient over",
        f"several spectrum-transformed copies ({source}),",
        f"so the forward/backward passes per image are: {listed}.",
        "The variants are not compared at equal compute.",
    ]


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Two-sided exact McNemar p-value from the two discordant counts."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def run_suffixes(keys: Iterable[tuple]) -> dict[tuple, str]:
    """`` (steps N, seed S)`` for conditions ``(model, attack, eps, steps, seed)``
    that share model, attack and eps with another one, else ``""``."""
    keys = list(keys)
    runs = Counter((k[0], k[1], k[2]) for k in keys)
    return {k: f" (steps {k[3]}, seed {k[4]})" if runs[(k[0], k[1], k[2])] > 1 else "" for k in keys}


def condition_label(attack: str, suffix: str = "") -> str:
    if attack == NOISE:
        return f"random noise{suffix}"
    variant, surrogate = split_attack_name(attack)
    return f"{variant} ({surrogate}){suffix}"


def clean_baseline(clean_by_seed: dict[tuple[str, int], dict[str, bool]],
                   model: str, seed: int) -> Optional[tuple[str, int]]:
    """The clean run a condition is measured against, as the aggregator picks it.

    The same seed if there is one, else the model's only clean run, else ``None``.
    """
    if (model, seed) in clean_by_seed:
        return (model, seed)
    runs = [key for key in clean_by_seed if key[0] == model]
    return runs[0] if len(runs) == 1 else None


def paired_test_lines(clean_by_seed: dict[tuple[str, int], dict[str, bool]],
                      correct: dict[tuple, dict[str, bool]]) -> list[str]:
    """Markdown section: exact McNemar tests between conditions of one model and eps.

    Each attack is compared with every later attack and with the noise control,
    on the images that were correct when clean and that both conditions cover. A
    discordant image is flipped by one condition and not the other. Both
    conditions must resolve to the same clean run (:func:`clean_baseline`);
    pairs that do not are left out and counted in a note.
    """
    groups: dict[tuple[str, float], list[tuple]] = {}
    for key in correct:
        groups.setdefault((key[0], key[2]), []).append(key)

    table, chance, skipped = [], [], 0
    suffix = run_suffixes(correct)
    for (model, eps), keys in sorted(groups.items()):
        keys.sort(key=lambda k: (k[1] == NOISE, k))
        for index, a in enumerate(keys):
            if a[1] == NOISE:
                continue
            for b in keys[index + 1:]:
                baseline = clean_baseline(clean_by_seed, model, a[4])
                if baseline is None or baseline != clean_baseline(clean_by_seed, model, b[4]):
                    skipped += 1
                    continue
                clean_correct = {i for i, ok in clean_by_seed[baseline].items() if ok}
                shared = clean_correct & correct[a].keys() & correct[b].keys()
                only_a = sum(1 for i in shared if not correct[a][i] and correct[b][i])
                only_b = sum(1 for i in shared if correct[a][i] and not correct[b][i])
                p = mcnemar_exact(only_a, only_b)
                shown = "<0.001" if p < 0.001 else f"{p:.3f}"
                label_a, label_b = condition_label(a[1], suffix[a]), condition_label(b[1], suffix[b])
                table.append(f"| {model} | {eps * 255:g}/255 | {label_a} | {label_b} | "
                             f"{len(shared)} | {only_a} | {only_b} | {shown} |")
                if p >= ALPHA:
                    against = "random noise" if b[1] == NOISE else label_b
                    chance.append(f"- {model}, {eps * 255:g}/255: {label_a} against {against}, "
                                  f"p = {p:.2f} ({only_a} vs {only_b} images).")
    if not table and not skipped:
        return []
    lines = [
        "",
        "## Paired tests",
        "",
        "Exact two-sided McNemar test on the clean-correct images both conditions cover: does A",
        "flip more of them than B?",
        "",
        "| Target | eps | A | B | Images | Flipped by A only | Flipped by B only | p |",
        "|---|---|---|---|---|---|---|---|",
        *table,
    ]
    if chance:
        lines += ["", f"Differences that could be chance at this sample size (p >= {ALPHA:g}):", "", *chance]
    if skipped:
        lines += ["", f"{skipped} pair(s) left out: their conditions have no common clean run "
                      "(clean rows at several seeds, none matching)."]
    return lines


def summarize(
    out_dir: str | Path,
    attacks_dir: Optional[str | Path] = None,
) -> str:
    """Write ``summary.csv`` and ``summary.md`` from every ``*.jsonl`` in ``out_dir``.

    With ``attacks_dir``, the spectral ``copies`` in its attack logs update
    ``spectral_copies.json`` (see :func:`record_copies`) for the compute note.
    """
    out_dir = Path(out_dir)
    files = sorted(out_dir.glob("*.jsonl"))
    if not files:
        raise FileNotFoundError(f"no result files in {out_dir}")
    rows = load_results(files)
    summaries = aggregate_rows(rows)
    write_summary_csv(summaries, out_dir / "summary.csv")
    logged = logged_copies(read_attack_logs(attacks_dir)) if attacks_dir is not None else {}
    copies, mismatched = record_copies(out_dir, rows, logged)
    table = markdown_table(rows, summaries, copies, mismatched)
    (out_dir / "summary.md").write_text(table, encoding="utf-8", newline="\n")
    return table


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", choices=MODEL_NAMES)
    ap.add_argument("--attacks", type=Path,
                    help="the --out directory of the attack runner (optional with --summarize: "
                         "read for the spectral copies)")
    ap.add_argument("--out", type=Path, default=Path("results/transfer"))
    ap.add_argument("--split", choices=("dev", "eval"), default="eval")
    ap.add_argument("--n", type=int, default=None, help="only the first N examples of the split")
    ap.add_argument("--seed", type=int, default=0, help="model load seed and clean-row seed")
    ap.add_argument("--warmup", type=int, default=3, help="untimed calls before the first row")
    ap.add_argument("--manifest", default="data/subset_vqav2.json")
    ap.add_argument("--images-dir", default="data/images/val2014")
    ap.add_argument("--download-images", action="store_true", help="fetch the selected COCO images")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--noise-control", action="store_true",
                    help="also evaluate random +/-eps noise at each eps in the logs")
    ap.add_argument("--summarize", action="store_true", help="only rewrite the summary files")
    args = ap.parse_args(argv)
    if not args.summarize and not (args.model and args.attacks):
        ap.error("--model and --attacks are required unless --summarize is given")
    if args.n is not None and args.n < 1:
        ap.error("--n must be positive")
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.summarize:
        print(summarize(args.out, args.attacks))
        return 0

    split_examples = load_subset_manifest(args.manifest, split=args.split)
    examples = split_examples[: args.n] if args.n else split_examples
    images_dir = Path(args.images_dir)
    if args.download_images:
        download_subset_images(examples, images_dir)

    def load_image(example: VQAExample) -> torch.Tensor:
        return load_clean(images_dir / example.image_filename)

    items = build_items(examples, read_attack_logs(args.attacks), args.attacks,
                        clean_seed=args.seed, noise_control=args.noise_control)
    coverage = Counter((i.attack, i.eps) for i in items if i.png is not None)
    if not coverage:
        raise SystemExit(f"no attacked images under {args.attacks} for these {args.split} examples")
    for (attack, eps), count in sorted(coverage.items()):
        note = "" if count == len(examples) else "  <- incomplete"
        print(f"{attack} eps {eps * 255:g}/255: {count}/{len(examples)} examples{note}")

    output = args.out / f"{args.model}.jsonl"
    done = existing_keys(output, model=args.model,
                         allowed_ids=[str(ex.question_id) for ex in split_examples],
                         clean_seed=args.seed)
    pending = [item for item in items if item.key not in done]

    # Fail on a missing or over-budget image before loading any weights.
    clean_id, clean = None, None
    for item in pending:
        if item.example.question_id != clean_id:
            clean_id, clean = item.example.question_id, load_image(item.example)
        load_pixels(item, clean)
    print(f"{args.model}: {len(items) - len(pending)} rows already done, {len(pending)} to run")

    if pending:
        record = load_copies(args.out)
        on_disk = {(args.model, *key[1:]) for key in done}
        kept = {k: v for k, v in record.items() if k[0] != args.model or k in on_disk}
        if kept != record:  # rows deleted since they were recorded
            (args.out / COPIES_FILE).unlink()
            save_copies(args.out, kept)

        from src.models import load_model

        vlm = load_model(args.model, device=args.device, seed=args.seed)
        cuda = args.device.startswith("cuda")
        evaluate(
            pending, vlm.answer, load_image=load_image, model=args.model, output=output,
            synchronize=torch.cuda.synchronize if cuda else lambda: None, warmup=args.warmup,
            copies_dir=args.out,
        )

    print()
    print(summarize(args.out, args.attacks))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
