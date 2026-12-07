"""Issue #19: craft embedding-disruption adversarial PNGs on one CLIP surrogate.

For each unique image of the VQA v2 subset split (crafted once per ``image_id``
and reused by every question on it), runs ``embedding_disruption_attack`` at each
eps, saves an 8-bit PNG, reloads it, checks its L-infinity budget with
``check_linf`` and measures the surrogate cosine on the **reloaded** PNG.

Output layout (one ``manifest.jsonl`` per directory)::

    <output-dir>/<surrogate>/<variant>/eps<k>/<image_id>.png

Resumable: an existing PNG is not crafted again. If its manifest row is missing
(the session died between saving and logging), the row is rebuilt by measuring
the existing PNG. One surrogate is loaded per process.

Usage (from the repo root, on a GPU session):
    uv run python -m scripts.run_embedding_attack --surrogate clip-vit-base-patch16 \\
        --variant pooled --eps 8 --split dev --n 5 --output-dir /tmp/smoke
    uv run python -m scripts.run_embedding_attack --surrogate clip-vit-large-patch14-336 --variant patch
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import json
import os
from pathlib import Path
import statistics
import subprocess
import time

from PIL import Image
import torch
from torch import Tensor

from src.attacks.embedding_disruption import (
    STEPS,
    VARIANTS,
    clean_features,
    default_step_size,
    embedding_disruption_attack,
    feature_cosine,
)
from src.attacks.surrogates import REGISTRY
from src.eval import load_subset_manifest
from src.models.preprocess import canonicalize, check_linf, load_png, save_adv_png

DEFAULT_OUTPUT = Path("results/adv/embed")
MANIFEST = "manifest.jsonl"
LINF_TOLERANCE = 1e-3  # in 1/255 units: float error only, far below one 8-bit level


def eps_dir(root: Path, surrogate: str, variant: str, eps_255: int) -> Path:
    """``<root>/<surrogate>/<variant>/eps<k>``."""
    return Path(root) / surrogate / variant / f"eps{eps_255}"


def unique_images(examples: Sequence, n: int | None = None) -> list[tuple[int, str]]:
    """First ``n`` distinct ``(image_id, image_filename)`` pairs, in manifest order."""
    seen: dict[int, str] = {}
    for example in examples:
        seen.setdefault(example.image_id, example.image_filename)
    images = list(seen.items())
    return images if n is None else images[:n]


def load_clean(path: Path) -> Tensor:
    """Canonical 336x336 image as float32 ``(1, 3, 336, 336)`` in [0, 1]."""
    with Image.open(path) as image:
        return canonicalize(image).float().div(255).unsqueeze(0)


def start_seed(seed: int, image_id: int, eps_255: int) -> int:
    """Per-(image, eps) seed so a resumed run draws the same random start."""
    return (seed * 1_000_003 + image_id * 257 + eps_255) % (2**63)


def read_manifest(path: Path) -> dict[int, dict]:
    """``image_id -> row`` for a ``manifest.jsonl``; empty if the file is missing."""
    rows: dict[int, dict] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                rows[int(row["image_id"])] = row
    return rows


def measure_png(
    path: Path,
    x_clean: Tensor,
    encode: Callable[[Tensor], Tensor],
    target: Tensor,
    eps_255: int,
) -> tuple[float, float]:
    """Reload ``path``; return ``(cosine to the clean features, L-inf in /255)``.

    Raises:
        ValueError: If the reloaded PNG exceeds ``eps_255`` (plus float tolerance).
    """
    loaded = load_png(path).unsqueeze(0).to(x_clean)
    linf = check_linf(loaded, x_clean, eps_255 / 255)
    if linf > eps_255 + LINF_TOLERANCE:
        raise ValueError(f"{path}: L-inf {linf:.4f}/255 exceeds budget {eps_255}/255")
    with torch.no_grad():
        cosine = feature_cosine(encode(loaded), target.to(loaded.device)).item()
    return cosine, linf


def run(
    images: Sequence[tuple[int, Path]],
    encode: Callable[[Tensor], Tensor],
    *,
    surrogate: str,
    variant: str,
    eps_255s: Sequence[int],
    output_root: Path,
    steps: int = STEPS,
    seed: int = 0,
    random_start: bool = True,
    device: str = "cpu",
    log: Callable[[str], None] = print,
) -> dict[str, int]:
    """Craft, save, verify and log every ``(image, eps)`` that is not done yet.

    Args:
        images: ``(image_id, path to the source image)`` pairs.
        encode: Differentiable surrogate encoder for ``variant``.

    Returns:
        Counts: ``crafted``, ``backfilled`` (PNG existed, row rebuilt) and
        ``skipped`` (PNG and row both existed).
    """
    counts = {"crafted": 0, "backfilled": 0, "skipped": 0}
    dirs = {k: eps_dir(output_root, surrogate, variant, k) for k in eps_255s}
    for directory in dirs.values():
        directory.mkdir(parents=True, exist_ok=True)
    done = {k: read_manifest(dirs[k] / MANIFEST) for k in eps_255s}

    for index, (image_id, source) in enumerate(images, start=1):
        pending = [
            k for k in eps_255s
            if not ((dirs[k] / f"{image_id}.png").exists() and image_id in done[k])
        ]
        counts["skipped"] += len(eps_255s) - len(pending)
        if not pending:
            continue
        x_clean = load_clean(source).to(device)
        target = clean_features(x_clean, encode, variant)
        with torch.no_grad():
            clean_cos = feature_cosine(encode(x_clean), target).item()

        for k in pending:
            path = dirs[k] / f"{image_id}.png"
            eps = k / 255
            step_size = default_step_size(eps, steps)
            if path.exists():
                cosine, linf = measure_png(path, x_clean, encode, target, k)
                counts["backfilled"] += 1
                action = "backfilled"
            else:
                generator = torch.Generator().manual_seed(start_seed(seed, image_id, k))
                adversarial = embedding_disruption_attack(
                    x_clean, encode, eps=eps, steps=steps, step_size=step_size,
                    variant=variant, random_start=random_start, generator=generator,
                )
                partial = path.with_name(f"{image_id}.png.partial")
                save_adv_png(adversarial, partial)
                try:
                    cosine, linf = measure_png(partial, x_clean, encode, target, k)
                except ValueError:
                    partial.unlink()
                    raise
                os.replace(partial, path)
                counts["crafted"] += 1
                action = "crafted"
            row = {
                "image_id": image_id,
                "surrogate": surrogate,
                "variant": variant,
                "eps": eps,
                "eps_255": k,
                "steps": steps,
                "step_size": step_size,
                "random_start": random_start,
                "clean_cos": clean_cos,
                "final_cos": cosine,
                "linf_255": linf,
                "seed": seed,
            }
            with (dirs[k] / MANIFEST).open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")
            done[k][image_id] = row
            log(f"[{index}/{len(images)}] image {image_id} eps {k}/255 {action}: "
                f"cos {cosine:.4f}, L-inf {linf:.2f}/255")
    return counts


def summarize(output_root: Path, surrogate: str, variant: str, eps_255s: Sequence[int]) -> str:
    """Markdown table of every row in the manifests (this run and earlier ones)."""
    lines = [
        "| surrogate | variant | eps | images | mean clean cos | mean adv cos | max L-inf (/255) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for k in eps_255s:
        rows = list(read_manifest(eps_dir(output_root, surrogate, variant, k) / MANIFEST).values())
        if not rows:
            continue
        lines.append(
            f"| {surrogate} | {variant} | {k}/255 | {len(rows)} | "
            f"{statistics.fmean(r['clean_cos'] for r in rows):.4f} | "
            f"{statistics.fmean(r['final_cos'] for r in rows):.4f} | "
            f"{max(r['linf_255'] for r in rows):.2f} |"
        )
    return "\n".join(lines)


def commit_sha() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return sha + ("-dirty" if dirty else "")


def eps_255_arg(value: str) -> int:
    k = int(value)
    if not 1 <= k <= 255:
        raise argparse.ArgumentTypeError("eps is an integer k in 1..255 meaning k/255")
    return k


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--surrogate", required=True, choices=sorted(REGISTRY))
    parser.add_argument("--variant", required=True, choices=VARIANTS)
    parser.add_argument("--eps", type=eps_255_arg, nargs="+", default=[2, 4, 8],
                        help="budgets in 1/255 units (default: 2 4 8)")
    parser.add_argument("--split", choices=("dev", "eval"), default="eval")
    parser.add_argument("--n", type=int, help="number of unique images (default: all)")
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--seed", type=int, default=0, help="random-start seed")
    parser.add_argument("--no-random-start", action="store_true",
                        help="start PGD at the clean image (the gradient is ~zero there)")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--subset-manifest", type=Path, default=Path("data/subset_vqav2.json"))
    parser.add_argument("--images-dir", type=Path, default=Path("data/images/val2014"))
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    if args.steps < 1:
        parser.error("--steps must be positive")
    if args.n is not None and args.n < 1:
        parser.error("--n must be positive")
    eps_255s = sorted(set(args.eps))

    examples = load_subset_manifest(args.subset_manifest, split=args.split)
    images = [(image_id, args.images_dir / name)
              for image_id, name in unique_images(examples, args.n)]
    missing = [str(path) for _, path in images if not path.exists()]
    if missing:
        raise SystemExit(
            f"{len(missing)} source image(s) missing, e.g. {missing[0]}. Run: "
            "uv run python scripts/prepare_vqav2_subset.py --download-images"
        )

    from src.attacks.surrogates import load_surrogate  # loads weights; keep after checks

    cuda = args.device.startswith("cuda")
    if cuda:
        # The device's caching allocator only exists after CUDA's first use there;
        # resetting its stats earlier raises "Invalid device argument".
        torch.zeros(1, device=args.device)
        torch.cuda.reset_peak_memory_stats(args.device)
    surrogate = load_surrogate(args.surrogate, device=args.device)
    encode = surrogate.embed if args.variant == "pooled" else surrogate.patch_features
    print(f"{args.surrogate} ({surrogate.threat_model}), variant {args.variant}, "
          f"eps {eps_255s}/255, {len(images)} images ({args.split}), steps {args.steps}, "
          f"random start {not args.no_random_start}, device {args.device}")

    start = time.perf_counter()
    counts = run(
        images, encode, surrogate=args.surrogate, variant=args.variant,
        eps_255s=eps_255s, output_root=args.output_dir, steps=args.steps,
        seed=args.seed, random_start=not args.no_random_start, device=args.device,
    )
    elapsed = time.perf_counter() - start

    print()
    print(summarize(args.output_dir, args.surrogate, args.variant, eps_255s))
    print()
    print(f"crafted {counts['crafted']}, backfilled {counts['backfilled']}, "
          f"skipped {counts['skipped']} (image, eps) pairs in {elapsed:.1f} s")
    if cuda:
        peak = torch.cuda.max_memory_allocated(args.device) / 1024**3
        print(f"peak GPU memory {peak:.2f} GB")
    print(f"commit {commit_sha()}")


if __name__ == "__main__":
    main()
