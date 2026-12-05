"""Prepare the seeded VQA v2 validation subset and/or download its images.

Usage (from repository root):
    # Download only the subset images for the committed manifest:
    python3 scripts/prepare_vqav2_subset.py --download-images

    # Regenerate data/subset_vqav2.json from local VQA v2 val JSON files:
    python3 scripts/prepare_vqav2_subset.py \\
        --questions-json /tmp/v2_OpenEnded_mscoco_val2014_questions.json \\
        --annotations-json /tmp/v2_mscoco_val2014_annotations.json
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import sys
from typing import Optional, Sequence
import urllib.request
import zipfile

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.eval.dataset import (
    VQA_VAL_ANNOTATIONS_URL,
    VQA_VAL_QUESTIONS_URL,
    download_subset_images,
    load_subset_manifest,
    sample_vqav2_subset,
    save_subset_manifest,
)


def _load_json_from_zip_url(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=60.0) as resp:
        data = resp.read()
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        json_names = [name for name in zf.namelist() if name.endswith(".json")]
        if not json_names:
            raise ValueError(f"No JSON file found inside {url}")
        return json.loads(zf.read(json_names[0]).decode("utf-8"))


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build data/subset_vqav2.json and/or download subset images."
    )
    parser.add_argument(
        "--manifest",
        default="data/subset_vqav2.json",
        help="Path to the VQA v2 subset manifest (default: data/subset_vqav2.json).",
    )
    parser.add_argument(
        "--images-dir",
        default="data/images/val2014",
        help="Directory to store downloaded subset images (default: data/images/val2014).",
    )
    parser.add_argument(
        "--n-eval",
        type=int,
        default=200,
        help="Number of experiment examples (default: 200).",
    )
    parser.add_argument(
        "--n-dev",
        type=int,
        default=50,
        help="Number of dev examples (default: 50).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for subset sampling (default: 42).",
    )
    parser.add_argument(
        "--questions-json",
        default=None,
        help="Optional local VQA v2 val questions JSON path.",
    )
    parser.add_argument(
        "--annotations-json",
        default=None,
        help="Optional local VQA v2 val annotations JSON path.",
    )
    parser.add_argument(
        "--rebuild-manifest",
        action="store_true",
        help="Force rebuilding the manifest even if it already exists.",
    )
    parser.add_argument(
        "--download-images",
        action="store_true",
        help="Download only the subset images individually into --images-dir.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    manifest_path = Path(args.manifest)

    if args.rebuild_manifest or not manifest_path.exists():
        if args.questions_json:
            questions = json.loads(Path(args.questions_json).read_text(encoding="utf-8"))
        else:
            questions = _load_json_from_zip_url(VQA_VAL_QUESTIONS_URL)

        if args.annotations_json:
            annotations = json.loads(Path(args.annotations_json).read_text(encoding="utf-8"))
        else:
            annotations = _load_json_from_zip_url(VQA_VAL_ANNOTATIONS_URL)

        examples = sample_vqav2_subset(
            questions,
            annotations,
            n_eval=args.n_eval,
            n_dev=args.n_dev,
            seed=args.seed,
        )
        save_subset_manifest(examples, manifest_path, seed=args.seed)
        print(
            f"Saved {len(examples)} examples (dev={args.n_dev}, eval={args.n_eval}) "
            f"to {manifest_path}"
        )
    else:
        examples = load_subset_manifest(manifest_path)
        print(f"Loaded {len(examples)} examples from existing {manifest_path}")

    if args.download_images:
        downloaded, skipped = download_subset_images(examples, args.images_dir)
        print(
            f"Subset images in {args.images_dir}: "
            f"downloaded={downloaded}, skipped_existing={skipped}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
