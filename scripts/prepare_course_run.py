"""Freeze one portable, nonadaptive real-model runner config for issue #24."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eval.course_backend import (ENCODERS, ROOT, attack_spec, file_hash,
                                     make_defense, portable_path, source_hashes, validate_saved_png)
from src.models.base import prepare_image
from src.eval.dataset import download_subset_images, load_subset_manifest
from src.eval.runner import _atomic_json, canonical, validate_config
from src.models import resolve_model_revisions


def selected_defenses(path, model, split="dev"):
    """Read #23's frozen selection manifest or its exported flat settings list."""
    if path is None:
        return [{"name": "none", "params": {}}]
    data = json.loads(Path(path).read_text())
    if isinstance(data, list):
        if split == "eval":
            raise ValueError("eval requires grouped settings frozen from development selection")
        settings = data
    else:
        if not isinstance(data, dict) or data.get("selection_split") != "dev":
            raise ValueError("frozen settings require selection_split == 'dev'")
        settings = [{"defense": group["defense"], "defense_params": params}
                    for group in data["groups"]
                    if group["model"] == model and group["vision_encoder"] == ENCODERS[model]
                    for params in group["settings"]]
    if not settings:
        raise ValueError("frozen selection has no eligible settings for this model")
    defenses = [{"name": "none", "params": {}}]
    for setting in settings:
        if set(setting) != {"defense", "defense_params"} or setting["defense"] == "none":
            raise ValueError("selection must contain only named defense/defense_params pairs")
        spec = {"name": setting["defense"], "params": setting["defense_params"]}
        make_defense(spec, 0)
        defenses.append(spec)
    if len({canonical(s) for s in defenses}) != len(defenses):
        raise ValueError("duplicate selected defense settings")
    return defenses


def prepare(args):
    if type(args.n) is not int or args.n < 1 or args.seed < 0:
        raise ValueError("n must be positive and seed nonnegative")
    attack = attack_spec(args.attack, eps=args.eps / 255, steps=args.steps,
                         alpha=None if args.alpha is None else args.alpha / 255)
    if args.attack != "none" and args.model != "qwen2.5-vl-3b":
        raise ValueError("LLaVA supports clean inference only in this backend")
    manifest = ROOT / args.manifest if not args.manifest.is_absolute() else args.manifest
    images_dir = ROOT / args.images_dir if not args.images_dir.is_absolute() else args.images_dir
    output = ROOT / args.output if not args.output.is_absolute() else args.output
    artifact_dir = ROOT / args.artifact_dir if args.artifact_dir else ROOT / "artifacts/issue24" / output.stem
    output_rel = portable_path(output)
    image_rel = portable_path(images_dir)
    artifact_rel = portable_path(artifact_dir)
    subset_path = artifact_dir / "subset.json"
    selected = load_subset_manifest(manifest, split=args.split)[:args.n]
    if len(selected) != args.n:
        raise ValueError("not enough examples in selected split")
    if args.download_images:
        download_subset_images(selected, images_dir, timeout=90)
    image_hashes = {}
    for e in selected:
        if Path(e.image_filename).name != e.image_filename:
            raise ValueError("source image names must be simple filenames")
        path = images_dir / e.image_filename
        if not path.exists():
            raise FileNotFoundError(f"missing {path}; rerun preparation with --download-images")
        image_hashes[str(e.question_id)] = file_hash(path)
    selection_path = None if args.selected_settings is None else ROOT / args.selected_settings
    defenses = selected_defenses(selection_path, args.model, args.split)
    imported = None
    if args.attack_images_dir is not None:
        if args.attack == "none":
            raise ValueError("saved attack images require a non-clean attack")
        if type(args.attack_seed) is not int or args.attack_seed < 0:
            raise ValueError("--attack-seed must identify the saved attack's nonnegative source seed")
        directory = ROOT / args.attack_images_dir
        imported = {"source_seed": args.attack_seed, "images": {}}
        for example in selected:
            path = directory / f"{example.question_id}.png"
            with Image.open(images_dir / example.image_filename) as image:
                clean = prepare_image(image).unsqueeze(0)
            validate_saved_png(path, clean, attack)
            imported["images"][str(example.question_id)] = {
                "path": portable_path(path), "sha256": file_hash(path)}
    elif args.attack_seed is not None:
        raise ValueError("--attack-seed requires --attack-images-dir")
    checkpoint = resolve_model_revisions(args.model, revision=args.revision,
                                         processor_revision=args.processor_revision)
    subset = {"dataset": "vqav2", "source_split": "val2014", "split": args.split,
              "source_manifest_sha256": file_hash(manifest), "n": len(selected),
              "examples": [e.to_dict() for e in selected]}
    # Do not silently rewrite an already prepared run's subset or settings.
    subset_bytes = (canonical(subset) + "\n").encode()
    if subset_path.exists() and subset_path.read_bytes() != subset_bytes:
        raise ValueError("prepared subset differs; choose a fresh output/artifact directory")
    provenance = {"checkpoint": checkpoint, "source_sha256": source_hashes(),
        "images_dir": image_rel, "subset_sha256": __import__("hashlib").sha256(subset_bytes).hexdigest(),
        "image_sha256": image_hashes, "question_ids": [str(e.question_id) for e in selected],
        "generation_log": artifact_rel + "/generation_timings.ndjson",
        "imported_attack": imported,
        "selection": None if selection_path is None else {
            "path": portable_path(selection_path), "sha256": file_hash(selection_path)},
        "rng_policy": ("imported PNGs retain source_seed; " if imported else "") +
                      "runner SHA256(run seed, example ID); fresh seeded transform per predict",
        "scope": "nonadaptive; BPDA/EOT not implemented by this adapter"}
    config = {"model": args.model, "vision_encoder": ENCODERS[args.model],
        "backend": "src.eval.course_backend:create", "provenance": canonical(provenance),
        "subset": artifact_rel + "/subset.json", "seed": args.seed, "adaptive": False,
        "attack": attack, "defenses": defenses}
    validate_config(config)
    import yaml
    payload = yaml.safe_dump(config, sort_keys=False, allow_unicode=True)
    if output.exists() and output.read_text() != payload:
        raise ValueError("prepared config differs; choose a fresh output path")
    artifact_dir.mkdir(parents=True, exist_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    _atomic_json(subset_path, subset)
    output.write_text(payload)
    print(f"Prepared {output_rel}: {len(selected)} examples x {len(defenses)} defense conditions")
    print(f"Run: python scripts/run_experiment.py --config {output_rel} --output-dir {artifact_rel}/run")
    print("Generation timings: " + provenance["generation_log"])
    return config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=tuple(ENCODERS), required=True)
    parser.add_argument("--split", choices=("dev", "eval"), required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--attack", choices=("none", "fgsm", "bim", "pgd"), required=True)
    parser.add_argument("--eps", type=int, choices=(0, 2, 4, 8), required=True, help="epsilon in 1/255 levels")
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--alpha", type=float, help="optional step size in 1/255 levels")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--manifest", type=Path, default=Path("data/subset_vqav2.json"))
    parser.add_argument("--images-dir", type=Path, default=Path("data/images/val2014"))
    parser.add_argument("--selected-settings", type=Path, help="frozen #23 selection JSON")
    parser.add_argument("--attack-images-dir", type=Path,
                        help="reuse run_attack.py condition directory containing <question_id>.png")
    parser.add_argument("--attack-seed", type=int,
                        help="source crafting seed, required with --attack-images-dir; distinct from defense --seed")
    parser.add_argument("--revision")
    parser.add_argument("--processor-revision")
    parser.add_argument("--output", type=Path, required=True, help="checkout-relative YAML path")
    parser.add_argument("--artifact-dir", type=Path)
    parser.add_argument("--download-images", action="store_true")
    args = parser.parse_args(argv)
    try:
        prepare(args)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
