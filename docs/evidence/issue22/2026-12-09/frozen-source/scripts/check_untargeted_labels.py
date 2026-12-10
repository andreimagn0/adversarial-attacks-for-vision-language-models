"""PR #52 review point 1: does the untargeted label match how Qwen answers?

Compares, on the first N examples of the VQA v2 **dev** split, the two candidate
untargeted labels for :func:`src.attacks.loss_fn`:

* ``human``: ``most_common_answer(answers)``, normalized (the old label);
* ``clean``: Qwen's raw clean prediction (``untargeted_label``, the new label).

For each example it reports whether the two strings match exactly, only up to
case, or only after VQA normalization; the clean prediction's VQA accuracy; the
teacher-forced CE of each label (a much higher CE for ``human`` means it scores
tokens the model would not produce); and the cosine between the two labels'
image gradients (low cosine: the attacks would push in different directions).

Optional ``--bim-steps K`` runs a rough K-step L-inf sign-gradient ascent
(eps ``--eps``/255, step ``--step``/255) with each label and reports how often
a clean-correct example becomes wrong. This is a quick check of whether the
label choice matters, not the #15-#17 attack implementation.

Needs a GPU, the cached Qwen2.5-VL-3B weights, and the subset images:

    python3 scripts/prepare_vqav2_subset.py --download-images   # once

Usage (from the repo root, on a GPU session):

    uv run python -m scripts.check_untargeted_labels
    uv run python -m scripts.check_untargeted_labels --n 20 --bim-steps 10
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from src.attacks import loss_fn, most_common_answer, untargeted_label
from src.eval.dataset import load_vqav2_subset
from src.eval.vqa_metric import normalize_answer, vqa_accuracy
from src.models import load_model
from src.models.preprocess import canonicalize

MODEL = "qwen2.5-vl-3b"
CORRECT = 1.0  # same default threshold as src.eval.asr.is_vqa_correct


def match_kind(clean: str, human: str) -> str:
    """How the two label strings relate, from strictest to loosest."""
    if clean == human:
        return "exact"
    if clean.lower() == human.lower():
        return "case_only"
    if normalize_answer(clean) == normalize_answer(human):
        return "normalized"
    return "different"


def ce_and_grad(vlm, x: torch.Tensor, question: str, label: str):
    """+CE of ``label`` (untargeted objective) and its gradient w.r.t. ``x``."""
    loss, grad = loss_fn(
        vlm.model, vlm.processor, x.detach().clone().requires_grad_(True),
        question, label, "untargeted",
    )
    return loss, grad


def bim(vlm, x: torch.Tensor, question: str, label: str, eps: float, step: float, steps: int):
    """Rough L-inf sign-gradient ascent on the untargeted objective for ``label``."""
    x_adv = x.detach().clone()
    for _ in range(steps):
        _, grad = ce_and_grad(vlm, x_adv, question, label)
        x_adv = x_adv + step * grad.sign()
        x_adv = torch.min(torch.max(x_adv, x - eps), x + eps).clamp(0, 1).detach()
    return x_adv


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=20, help="number of dev examples")
    ap.add_argument("--split", default="dev", help="manifest split (keep dev: eval is held out)")
    ap.add_argument("--manifest", default="data/subset_vqav2.json")
    ap.add_argument("--images-dir", default="data/images/val2014")
    ap.add_argument("--bim-steps", type=int, default=0, help="0 skips the attack check")
    ap.add_argument("--eps", type=float, default=8.0, help="L-inf budget in 1/255 units")
    ap.add_argument("--step", type=float, default=1.0, help="step size in 1/255 units")
    ap.add_argument("--out", default="results/check_untargeted_labels.jsonl")
    args = ap.parse_args()

    assert torch.cuda.is_available(), "No CUDA device visible"
    dataset = load_vqav2_subset(args.manifest, args.images_dir, split=args.split)
    n = min(args.n, len(dataset))
    print(f"torch {torch.__version__} | {torch.cuda.get_device_name(0)} | "
          f"{n} examples from split {args.split!r}")

    vlm = load_model(MODEL)
    device = vlm.device
    eps, step = args.eps / 255, args.step / 255
    rows = []
    t_start = time.perf_counter()

    for i in range(n):
        image, question, answers = dataset[i]
        meta = dataset.get_metadata(i)
        x = (canonicalize(image).float() / 255).unsqueeze(0).to(device)
        human = most_common_answer(answers)
        row = {"question_id": meta.question_id, "question": question, "human_label": human}
        try:
            clean = untargeted_label(vlm, x, question, answers)
            clean_acc = vqa_accuracy(clean, answers)
            ce_clean, g_clean = ce_and_grad(vlm, x, question, clean)
            ce_human, g_human = ce_and_grad(vlm, x, question, human)
            cosine = F.cosine_similarity(
                g_clean.flatten().float(), g_human.flatten().float(), dim=0
            ).item()
            row.update(
                clean_label=clean, match=match_kind(clean, human),
                clean_vqa_acc=clean_acc, clean_correct=clean_acc >= CORRECT,
                ce_clean_label=ce_clean, ce_human_label=ce_human, grad_cosine=cosine,
            )
            if args.bim_steps > 0:
                for name, label in (("clean", clean), ("human", human)):
                    x_adv = bim(vlm, x, question, label, eps, step, args.bim_steps)
                    adv_pred = vlm.answer(x_adv, question)
                    adv_acc = vqa_accuracy(adv_pred, answers)
                    row[f"bim_{name}_pred"] = adv_pred
                    row[f"bim_{name}_vqa_acc"] = adv_acc
                    row[f"bim_{name}_flipped"] = row["clean_correct"] and adv_acc < CORRECT
        except Exception as err:  # keep going; a failure here is itself a finding
            row["error"] = f"{type(err).__name__}: {err}"
        rows.append(row)

        if "error" in row:
            print(f"[{i:02d}] {question!r}: ERROR {row['error']}")
            continue
        line = (f"[{i:02d}] {question!r} -> clean {row['clean_label']!r} "
                f"(acc {row['clean_vqa_acc']:.2f}) | human {human!r} | {row['match']} | "
                f"CE clean {row['ce_clean_label']:.2f} vs human {row['ce_human_label']:.2f} | "
                f"cos {row['grad_cosine']:.2f}")
        if args.bim_steps > 0:
            line += (f" | BIM clean->{row['bim_clean_pred']!r} "
                     f"human->{row['bim_human_pred']!r}")
        print(line, flush=True)

    ok = [r for r in rows if "error" not in r]
    print(f"\n===== RESULTS: untargeted label check (paste into PR #52) =====")
    print(f"GPU: {torch.cuda.get_device_name(0)} | split {args.split} | "
          f"{len(ok)}/{len(rows)} examples ran | {time.perf_counter() - t_start:.0f}s")
    if len(ok) < len(rows):
        print(f"Errors: {len(rows) - len(ok)} (see the per-example lines above)")
    if ok:
        kinds = ("exact", "case_only", "normalized", "different")
        counts = {k: sum(r["match"] == k for r in ok) for k in kinds}
        print("Clean prediction vs human label: " +
              ", ".join(f"{k} {v}/{len(ok)}" for k, v in counts.items()))
        print(f"Clean-correct (vqa_acc >= {CORRECT:g}): "
              f"{sum(r['clean_correct'] for r in ok)}/{len(ok)}")
        mismatched = [r for r in ok if r["match"] != "exact"]
        print(f"Median CE: clean label {statistics.median(r['ce_clean_label'] for r in ok):.3f}, "
              f"human label {statistics.median(r['ce_human_label'] for r in ok):.3f}")
        if mismatched:
            gap = statistics.median(r["ce_human_label"] - r["ce_clean_label"] for r in mismatched)
            cos = statistics.median(r["grad_cosine"] for r in mismatched)
            print(f"On the {len(mismatched)} mismatched examples: median CE gap "
                  f"(human - clean) {gap:.3f}, median gradient cosine {cos:.3f}")
        if args.bim_steps > 0:
            correct = [r for r in ok if r["clean_correct"]]
            print(f"BIM ({args.bim_steps} steps, eps {args.eps:g}/255, step {args.step:g}/255) "
                  f"flips among {len(correct)} clean-correct examples:")
            for name in ("clean", "human"):
                flips = sum(r[f"bim_{name}_flipped"] for r in correct)
                rate = f"{flips / len(correct):.2f}" if correct else "n/a"
                print(f"  {name} label: {flips}/{len(correct)} ({rate})")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print(f"Per-example rows: {out}")


if __name__ == "__main__":
    main()
