"""Run real paired clean-defense costs for #23, with durable per-example resume.

Select settings on dev; evaluate only frozen selected settings on eval. Each
model runs separately. Model loading, canonical images and scoring are untimed.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import time

import torch
from PIL import Image

from src.defenses import JPEGDefense, GaussianBlurDefense, BitDepthDefense, RandomResizePadDefense
from src.eval.dataset import load_subset_manifest, download_subset_images
from src.eval.defense_costs import measure_clean_condition
from src.eval.logging import ResultRow
from src.eval.runner import _atomic_json, _single_writer, canonical, digest
from src.eval.vqa_metric import vqa_accuracy
from src.models import load_model, resolve_model_revisions
from src.models.base import prepare_image

ROOT = Path(__file__).resolve().parents[1]
ENCODERS = {"qwen2.5-vl-3b": "qwen2.5-vl", "llava-1.5-7b-4bit": "clip-vit-l-336"}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def default_settings():
    return ([{"defense": "jpeg", "defense_params": {"quality": q}} for q in (50, 75, 90)]
            + [{"defense": "gaussian_blur", "defense_params": {"sigma": s}} for s in (0.5, 1.0, 1.5)]
            + [{"defense": "bit_depth", "defense_params": {"bits": b}} for b in (3, 4, 5)]
            + [{"defense": "random_resize_pad", "defense_params": {"scale_range": [0.9, 1.1]}}])


def make_defense(setting, seed):
    name, params = setting["defense"], setting["defense_params"]
    if name == "none":
        if params:
            raise ValueError("none defense must have empty params")
        return None
    classes = {"jpeg": JPEGDefense, "gaussian_blur": GaussianBlurDefense,
               "bit_depth": BitDepthDefense, "random_resize_pad": RandomResizePadDefense}
    if name not in classes:
        raise ValueError(f"unknown defense {name}")
    if name == "random_resize_pad":
        return classes[name](**params, seed=seed).defend
    return classes[name](**params).defend


def read_progress(path, *, model, encoder, seed, settings, ids):
    """Validate every completed row before recovering an interrupted final append."""
    if not path.exists():
        return set()
    raw = path.read_bytes()
    *lines, tail = raw.split(b"\n")
    done = set()
    allowed = {canonical(s) for s in settings}
    for line in lines:
        row = ResultRow.from_dict(json.loads(line)).to_dict()
        setting = canonical({"defense": row["defense"], "defense_params": row["defense_params"]})
        if (row["model"] != model or row["vision_encoder"] != encoder or row["seed"] != seed
                or row["attack"] != "none" or row["eps"] != 0 or row["steps"] != 0
                or row["adaptive"] or row["target_hit"] is not None or row["target"] is not None
                or row["example_id"] not in ids or setting not in allowed):
            raise ValueError("existing result belongs to another study")
        key = (row["example_id"], setting)
        if key in done:
            raise ValueError("duplicate result")
        done.add(key)
    if tail:
        try:
            json.loads(tail)
        except (ValueError, UnicodeDecodeError):
            with path.open("r+b") as handle:
                handle.truncate(len(raw) - len(tail))
                handle.flush()
                os.fsync(handle.fileno())
        else:
            raise ValueError("complete row without newline requires inspection")
    return done


def run_study(args):
    if args.warmup < 1 or args.repetitions < 1 or args.n < 1:
        raise ValueError("n, warmup and repetitions must be positive")
    torch.set_num_threads(args.threads)
    settings = json.loads(args.settings.read_text()) if args.settings else default_settings()
    if not settings or len({canonical(s) for s in settings}) != len(settings):
        raise ValueError("settings must be nonempty and unique")
    for setting in settings:
        if set(setting) != {"defense", "defense_params"} or setting["defense"] == "none":
            raise ValueError("settings must contain only named defense/defense_params pairs")
        make_defense(setting, args.seed)
    if args.split == "eval" and not args.settings:
        raise ValueError("eval requires settings frozen from development selection")
    examples = load_subset_manifest(args.manifest, split=args.split)[:args.n]
    if len(examples) != args.n:
        raise ValueError("requested examples unavailable")
    download_subset_images(examples, args.images_dir, timeout=90)
    revisions = resolve_model_revisions(args.model, revision=args.revision,
                                        processor_revision=args.processor_revision)
    sources = [Path(__file__), *(ROOT / "src/models").glob("*.py"),
               *(ROOT / "src/defenses").glob("*.py"), ROOT / "src/eval/defense_costs.py",
               ROOT / "src/eval/vqa_metric.py", ROOT / "src/eval/logging.py",
               ROOT / "src/eval/dataset.py", ROOT / "src/eval/runner.py"]
    identity = {"model": args.model, "revisions": revisions, "split": args.split,
                "manifest_sha256": sha(args.manifest), "seed": args.seed,
                "warmup": args.warmup, "repetitions": args.repetitions,
                "settings": settings, "question_ids": [e.question_id for e in examples],
                "image_sha256": {str(e.question_id): sha(args.images_dir / e.image_filename) for e in examples},
                "source_sha256": {p.relative_to(ROOT).as_posix(): sha(p) for p in sources},
                "packages": {n: importlib.metadata.version(n) for n in ("torch", "transformers", "pillow", "numpy")},
                "rng_policy": "fixed transform per example: sha256(base seed,question ID); same draw for timing repetitions"}
    args.output.mkdir(parents=True, exist_ok=True)
    all_settings = [{"defense": "none", "defense_params": {}}, *settings]
    encoder = ENCODERS[args.model]
    ids = {str(e.question_id) for e in examples}
    results = args.output / "results.jsonl"
    with _single_writer(args.output):
        identity_path = args.output / "identity.json"
        if identity_path.exists():
            if canonical(json.loads(identity_path.read_text())) != canonical(identity):
                raise ValueError("study identity changed; use another output directory")
        elif results.exists():
            raise ValueError("results exist without identity")
        else:
            _atomic_json(identity_path, identity)
        done = read_progress(results, model=args.model, encoder=encoder, seed=args.seed,
                             settings=all_settings, ids=ids)
        expected = len(examples) * len(all_settings)
        if len(done) == expected:
            print("Wrote 0 new rows; study already complete", flush=True)
            return 0
        # Explicit revisions bind the model and processor to the identity above.
        wrapper = load_model(args.model, seed=args.seed, revision=revisions["revision"],
                             processor_revision=revisions["processor_revision"])
        device = str(wrapper.device)
        synchronize = (lambda: torch.cuda.synchronize(wrapper.device)) if device.startswith("cuda") else (lambda: None)
        samples = []
        for e in examples:
            with Image.open(args.images_dir / e.image_filename) as image:
                pixels = prepare_image(image).unsqueeze(0).to(wrapper.device)
            samples.append((str(e.question_id), pixels, e.question, e.answers))
        tensor_ids = {id(sample[1]): sample[0] for sample in samples}
        count = 0
        started = time.time()
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        for setting in all_settings:
            condition = canonical(setting)
            pending = [sample for sample in samples if (sample[0], condition) not in done]
            if not pending:
                continue
            print("CONDITION", condition, "pending", len(pending), flush=True)
            def defend(image):
                # Recreate the stochastic transform to make restart/ordering and
                # warmup independent. This evaluates one fixed draw per image.
                seed = int(digest([args.seed, tensor_ids[id(image)]])[:8], 16)
                return make_defense(setting, seed)(image)
            callback = None if setting["defense"] == "none" else defend
            for row in measure_clean_condition(pending, wrapper.answer, vqa_accuracy,
                    model=args.model, vision_encoder=encoder, seed=args.seed,
                    defense_name=setting["defense"], defense_params=setting["defense_params"],
                    defense=callback, synchronize=synchronize, warmup=args.warmup,
                    repetitions=args.repetitions):
                ResultRow.from_dict(row)
                with results.open("a") as handle:
                    handle.write(canonical(row) + "\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                done.add((row["example_id"], condition))
                count += 1
                print(json.dumps({"completed": len(done), "expected": expected,
                                  "condition": setting, "id": row["example_id"],
                                  "accuracy": row["vqa_acc"], "latency_ms": row["latency_ms"]}), flush=True)
        _atomic_json(args.output / "status.json", {"complete": len(done) == expected,
            "rows": len(done), "expected": expected, "new_rows": count,
            "wall_seconds_this_invocation": time.time()-started, "device": device,
            "gpu": torch.cuda.get_device_name() if device.startswith("cuda") else None,
            "peak_memory_bytes": torch.cuda.max_memory_allocated() if device.startswith("cuda") else None})
        _atomic_json(args.output / "expected_settings.json", settings)
        print(f"Wrote {count} new rows; {len(done)}/{expected} complete", flush=True)
        return count


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=tuple(ENCODERS), required=True)
    p.add_argument("--manifest", type=Path, default=Path("data/subset_vqav2.json"))
    p.add_argument("--images-dir", type=Path, default=Path("data/images/val2014"))
    p.add_argument("--split", choices=("dev", "eval"), default="dev")
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--settings", type=Path)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repetitions", type=int, default=5)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--revision")
    p.add_argument("--processor-revision")
    p.add_argument("--output", type=Path, required=True)
    run_study(p.parse_args())


if __name__ == "__main__":
    main()
