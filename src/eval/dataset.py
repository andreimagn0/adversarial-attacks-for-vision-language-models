"""VQA v2 validation subset manifest builder, image downloader, and loader."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import random
from typing import Any, Iterable, Mapping, Optional, Sequence, Tuple, Union
import urllib.request
import uuid

from PIL import Image

VQA_VAL_QUESTIONS_URL = (
    "https://s3.amazonaws.com/cvmlp/vqa/mscoco/vqa/v2_Questions_Val_mscoco.zip"
)
VQA_VAL_ANNOTATIONS_URL = (
    "https://s3.amazonaws.com/cvmlp/vqa/mscoco/vqa/v2_Annotations_Val_mscoco.zip"
)
COCO_VAL2014_BASE_URL = "https://s3.amazonaws.com/images.cocodataset.org/val2014"


@dataclass(frozen=True)
class VQAExample:
    """Single VQA v2 example stored in the committed subset manifest."""

    image_id: int
    question_id: int
    question: str
    answers: list[str]
    split: str
    image_filename: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> VQAExample:
        return cls(
            image_id=int(data["image_id"]),
            question_id=int(data["question_id"]),
            question=str(data["question"]),
            answers=[str(a) for a in data["answers"]],
            split=str(data["split"]),
            image_filename=str(
                data.get("image_filename")
                or coco_val2014_filename(int(data["image_id"]))
            ),
        )


def coco_val2014_filename(image_id: int) -> str:
    """Return the COCO val2014 filename for a given ``image_id``."""
    return f"COCO_val2014_{int(image_id):012d}.jpg"


def coco_val2014_url(image_id: int) -> str:
    """Return the individual COCO val2014 image URL for ``image_id``."""
    return f"{COCO_VAL2014_BASE_URL}/{coco_val2014_filename(image_id)}"


def sample_vqav2_subset(
    questions_payload: Mapping[str, Any],
    annotations_payload: Mapping[str, Any],
    *,
    n_eval: int = 200,
    n_dev: int = 50,
    seed: int = 42,
) -> list[VQAExample]:
    """Sample disjoint ``dev`` and ``eval`` VQA v2 splits deterministically."""
    if n_eval < 0 or n_dev < 0 or (n_eval + n_dev) == 0:
        raise ValueError("n_eval and n_dev must be non-negative with n_eval + n_dev > 0")

    questions_by_qid = {
        int(q["question_id"]): q for q in questions_payload["questions"]
    }
    annotations_by_qid = {
        int(a["question_id"]): a for a in annotations_payload["annotations"]
    }
    common_qids = sorted(set(questions_by_qid) & set(annotations_by_qid))
    total_needed = n_eval + n_dev
    if len(common_qids) < total_needed:
        raise ValueError(
            f"Requested {total_needed} examples, but only {len(common_qids)} available"
        )

    rng = random.Random(seed)
    sampled_qids = rng.sample(common_qids, total_needed)
    dev_qids = sampled_qids[:n_dev]
    eval_qids = sampled_qids[n_dev:]

    examples: list[VQAExample] = []
    for split_name, qid_group in (("dev", dev_qids), ("eval", eval_qids)):
        for qid in qid_group:
            q_rec = questions_by_qid[qid]
            a_rec = annotations_by_qid[qid]
            image_id = int(q_rec["image_id"])
            answers = [str(ans["answer"]) for ans in a_rec["answers"]]
            examples.append(
                VQAExample(
                    image_id=image_id,
                    question_id=qid,
                    question=str(q_rec["question"]),
                    answers=answers,
                    split=split_name,
                    image_filename=coco_val2014_filename(image_id),
                )
            )
    return examples


def save_subset_manifest(
    examples: Sequence[VQAExample],
    path: Union[str, Path],
    *,
    seed: int = 42,
) -> Path:
    """Write the VQA v2 subset manifest JSON (no image bytes)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_dev = sum(1 for ex in examples if ex.split == "dev")
    n_eval = sum(1 for ex in examples if ex.split == "eval")
    payload = {
        "dataset": "vqav2",
        "source_split": "val2014",
        "seed": seed,
        "n_dev": n_dev,
        "n_eval": n_eval,
        "examples": [ex.to_dict() for ex in examples],
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out_path


def load_subset_manifest(
    path: Union[str, Path],
    *,
    split: Optional[str] = None,
) -> list[VQAExample]:
    """Load ``VQAExample`` records from a subset manifest JSON file."""
    manifest_path = Path(path)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw_examples = payload["examples"] if isinstance(payload, Mapping) else payload
    examples = [VQAExample.from_dict(item) for item in raw_examples]
    if split is not None:
        if split not in ("dev", "eval"):
            raise ValueError(f"split must be 'dev', 'eval', or None (got {split!r})")
        examples = [ex for ex in examples if ex.split == split]
    return examples


def download_subset_images(
    examples: Iterable[VQAExample],
    images_dir: Union[str, Path],
    *,
    timeout: float = 30.0,
) -> tuple[int, int]:
    """Download only the subset COCO val2014 images individually.

    Returns:
        ``(downloaded_count, skipped_existing_count)``.
    """
    target_dir = Path(images_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    seen_ids: set[int] = set()
    downloaded = 0
    skipped = 0
    for ex in examples:
        if ex.image_id in seen_ids:
            continue
        seen_ids.add(ex.image_id)
        dest = target_dir / ex.image_filename
        if dest.exists() and dest.stat().st_size > 0:
            skipped += 1
            continue
        url = coco_val2014_url(ex.image_id)
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            data = resp.read()
        # A per-call name lets processes share images_dir: each publishes only
        # its own fully written file. "xb" keeps the default umask permissions.
        temporary = dest.with_name(f"{dest.name}.{os.getpid()}.{uuid.uuid4().hex}.download")
        try:
            with temporary.open("xb") as handle:
                handle.write(data)
            # verify() skips JPEG scan data, so a truncated body would pass it.
            # Decoding the pixels rejects partial downloads before publication.
            with Image.open(temporary) as image:
                image.load()
            temporary.replace(dest)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
        downloaded += 1
    return downloaded, skipped


class VQAv2Subset:
    """Dataset loader returning ``(image, question, answers)`` for the fixed subset."""

    def __init__(
        self,
        manifest_path: Union[str, Path] = "data/subset_vqav2.json",
        images_dir: Union[str, Path] = "data/images/val2014",
        *,
        split: Optional[str] = "eval",
        limit: Optional[int] = None,
    ) -> None:
        if limit is not None and limit < 1:
            raise ValueError(f"limit must be a positive integer or None (got {limit!r})")
        self.manifest_path = Path(manifest_path)
        self.images_dir = Path(images_dir)
        self.split = split
        self.examples = load_subset_manifest(self.manifest_path, split=split)[:limit]

    def __len__(self) -> int:
        return len(self.examples)

    def missing_images(self) -> list[Path]:
        """Return image paths the selected examples need but ``images_dir`` lacks."""
        paths = dict.fromkeys(self.images_dir / ex.image_filename for ex in self.examples)
        return [path for path in paths if not path.exists()]

    def get_metadata(self, idx: int) -> VQAExample:
        """Return the ``VQAExample`` metadata record for index ``idx``."""
        return self.examples[idx]

    def __getitem__(self, idx: int) -> Tuple[Image.Image, str, list[str]]:
        """Return ``(image, question, answers)`` for index ``idx``."""
        ex = self.examples[idx]
        image_path = self.images_dir / ex.image_filename
        if not image_path.exists():
            raise FileNotFoundError(
                f"Missing image {image_path}. Run scripts/prepare_vqav2_subset.py "
                "--download-images to fetch subset images."
            )
        with Image.open(image_path) as img:
            rgb_image = img.convert("RGB")
        return rgb_image, ex.question, list(ex.answers)


def load_vqav2_subset(
    manifest_path: Union[str, Path] = "data/subset_vqav2.json",
    images_dir: Union[str, Path] = "data/images/val2014",
    *,
    split: Optional[str] = "eval",
    limit: Optional[int] = None,
) -> VQAv2Subset:
    """Construct a ``VQAv2Subset`` loader returning ``(image, question, answers)``.

    ``limit`` keeps only the first ``limit`` examples of the split, in manifest order.
    """
    return VQAv2Subset(
        manifest_path=manifest_path,
        images_dir=images_dir,
        split=split,
        limit=limit,
    )
