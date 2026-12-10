"""Issue #19: craft CLIP embedding-disruption images on one surrogate (PGD).

For each example of the fixed VQA v2 subset (#3), each variant and each eps, the
attack perturbs the canonical 336x336 image on the surrogate, saves the result
as an 8-bit PNG and measures the cosine to the clean image on the *saved file*:

    <out>/<surrogate>/<variant>/eps<N>/<question_id>.png
    <out>/<surrogate>/attack_log.jsonl      one row per image

The PNGs feed the transfer evaluation (#21). Load one surrogate per process (the
memory budget is ~10 GB). Re-running skips images that already have a PNG and a
log row; it stops if the log holds rows of a requested variant written with another
``--steps``, ``--seed`` or ``--copies``, because the PNG paths do not record them.
``--variant both`` means pooled and patch; the spectral attack (#20) is asked for
by name and runs 10 steps unless ``--steps`` says otherwise. ``--copies`` is for
spectral only. Seeds are ``--seed + question_id``, so results do not depend on
order.

Usage (from the repo root, on a GPU session):
    uv run python -m scripts.run_embedding_attack --surrogate clip-vit-large-patch14-336 --split dev --n 10
    uv run python -m scripts.run_embedding_attack --surrogate clip-vit-base-patch16 --variant pooled --eps 8
    uv run python -m scripts.run_embedding_attack --surrogate clip-vit-large-patch14-336 --variant spectral --split eval --eps 8
Images are downloaded only with --download-images (the subset's COCO files).
"""

import argparse
import json
import statistics
from pathlib import Path

import torch

from src.attacks.embedding_attack import (
    DEFAULT_STEPS,
    SPECTRAL_COPIES,
    SPECTRAL_STEPS,
    VARIANTS,
    append_log,
    craft_and_save,
)
from src.attacks.surrogates import REGISTRY, load_surrogate
from src.eval.dataset import download_subset_images, load_vqav2_subset
from src.models.preprocess import canonicalize


def resume_keys(
    log_path: Path, out_dir: Path, steps: int, seed: int, wanted: set,
    variants: tuple, copies: int,
) -> set:
    """Keys ``(example_id, variant, eps_255)`` that are already done.

    Raises ``ValueError`` if the log holds a row of one of ``variants`` made with
    another ``steps``, base ``seed`` or (spectral) ``copies``, or two rows for one
    image: neither the key nor the PNG path records those settings, so resuming
    would mix or overwrite runs. A row in ``wanted`` whose PNG is gone is dropped
    from the log, so that recrafting the image does not leave a duplicate.
    """
    if not log_path.exists():
        return set()
    done, seen, kept = set(), set(), []
    lines = log_path.read_text(encoding="utf-8").splitlines()
    for line in lines:
        row = json.loads(line)
        key = (row["example_id"], row["variant"], row["eps_255"])
        base_seed = row["seed"] - int(row["example_id"])
        if row["variant"] in variants:
            if (row["steps"], base_seed) != (steps, seed):
                raise ValueError(
                    f"{log_path} was made with --steps {row['steps']} --seed {base_seed}, "
                    f"not --steps {steps} --seed {seed}. Use another --out."
                )
            if row["variant"] == "spectral" and row["copies"] != copies:
                raise ValueError(
                    f"{log_path} was made with --copies {row['copies']}, not {copies}. "
                    "Use another --out."
                )
        if key in seen:
            raise ValueError(
                f"{log_path} has two rows for {key}. Keep only the last one, or use another --out."
            )
        seen.add(key)
        if (out_dir / row["png"]).exists():
            done.add(key)
        elif key in wanted:
            continue
        kept.append(line)
    if len(kept) < len(lines):
        temporary = log_path.with_suffix(".tmp")
        temporary.write_text("".join(f"{line}\n" for line in kept), encoding="utf-8", newline="\n")
        temporary.replace(log_path)
    return done


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--surrogate", required=True, choices=sorted(REGISTRY))
    parser.add_argument("--variant", choices=(*VARIANTS, "both"), default="both",
                        help="both = pooled and patch")
    parser.add_argument("--eps", type=float, nargs="+", default=[2, 4, 8], help="in 1/255 units")
    parser.add_argument("--steps", type=int, default=None,
                        help=f"default {DEFAULT_STEPS}, or {SPECTRAL_STEPS} for spectral")
    parser.add_argument("--copies", type=int, default=None,
                        help=f"augmented images per step (spectral only), default {SPECTRAL_COPIES}")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split", choices=("dev", "eval"), default="dev")
    parser.add_argument("--n", type=int, default=None, help="first N examples of the split")
    parser.add_argument("--manifest", default="data/subset_vqav2.json")
    parser.add_argument("--images-dir", default="data/images/val2014")
    parser.add_argument("--download-images", action="store_true")
    parser.add_argument("--out", default="results/embedding_attack")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.copies is not None and args.variant != "spectral":
        parser.error("--copies applies to --variant spectral only")

    data = load_vqav2_subset(args.manifest, args.images_dir, split=args.split)
    indices = range(len(data) if args.n is None else min(args.n, len(data)))
    if args.download_images:
        download_subset_images([data.get_metadata(i) for i in indices], args.images_dir)

    variants = ("pooled", "patch") if args.variant == "both" else (args.variant,)
    if args.steps is None:
        args.steps = SPECTRAL_STEPS if args.variant == "spectral" else DEFAULT_STEPS
    if args.copies is None:
        args.copies = SPECTRAL_COPIES
    out_dir = Path(args.out)
    log_path = out_dir / args.surrogate / "attack_log.jsonl"
    wanted = {
        (str(data.get_metadata(i).question_id), variant, round(float(eps_255), 6))
        for i in indices for variant in variants for eps_255 in args.eps
    }
    finished = resume_keys(
        log_path, out_dir, args.steps, args.seed, wanted, variants, args.copies
    )

    if args.device.startswith("cuda"):
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats()
    surrogate = load_surrogate(args.surrogate, device=args.device)
    print(f"{surrogate.name} ({surrogate.threat_model}) on {args.device}: "
          f"{len(indices)} {args.split} examples, variants {list(variants)}, "
          f"eps {args.eps}/255, {args.steps} steps")

    rows = []
    for i in indices:
        meta = data.get_metadata(i)
        image, _, _ = data[i]
        example_id = str(meta.question_id)
        x = (canonicalize(image).float() / 255)[None].to(args.device)
        for variant in variants:
            for eps_255 in args.eps:
                if (example_id, variant, round(float(eps_255), 6)) in finished:
                    continue
                row = craft_and_save(
                    surrogate, x, out_dir, example_id, variant, eps_255 / 255,
                    steps=args.steps, seed=args.seed + meta.question_id, copies=args.copies,
                )
                append_log(log_path, row)
                rows.append(row)
        print(f"  {example_id}: done ({len(rows)} new images so far)")

    print(f"\nnew images: {len(rows)} (skipped {len(finished & wanted)} already done); log {log_path}")
    for variant in variants:
        for eps_255 in args.eps:
            group = [r for r in rows if r["variant"] == variant and r["eps_255"] == round(float(eps_255), 6)]
            if group:
                cos = [r["cos_png"] for r in group]
                print(f"  {variant:8} eps {eps_255:g}/255: n={len(group)}, cosine on PNG "
                      f"mean {statistics.fmean(cos):.4f} (min {min(cos):.4f}, max {max(cos):.4f}), "
                      f"random noise mean {statistics.fmean(r['cos_noise'] for r in group):.4f}, "
                      f"{statistics.median(r['seconds'] for r in group):.2f} s/image")
    if args.device.startswith("cuda"):
        print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB")


if __name__ == "__main__":
    main()
