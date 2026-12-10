"""Real CLIP generation and VLM transfer evaluation for issue #22.

Run generation and each target model in separate processes on the MIG slice.
Outputs are immutable once complete; a rerun validates and resumes each PNG.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import subprocess
import time

import torch
from PIL import Image

from src.attacks.surrogates import REGISTRY, load_surrogate
from src.attacks.targeted_ensemble import TargetedEnsembleAttack, image_targets, save_adversarial_png
from src.eval.dataset import download_subset_images, load_subset_manifest
from src.eval.ensemble_backend import EnsembleBackend, cached_revision, file_hash, validate_pixels
from src.eval.runner import _atomic_json, _single_writer, canonical, digest, run
from src.eval.vqa_metric import normalize_answer
from src.models.preprocess import load_png, save_adv_png
from src.models.base import prepare_image

ROOT = Path(__file__).resolve().parents[1]


# Project modules each stage executes. Unrelated modules stay out so that other
# PRs touching them do not invalidate a resumable run after a rebase.
SOURCES = {
    "generation": ("scripts/run_targeted_ensemble.py", "src/attacks/targeted_ensemble.py",
                   "src/attacks/surrogates.py", "src/models/base.py", "src/models/preprocess.py",
                   "src/eval/dataset.py", "src/eval/vqa_metric.py", "src/eval/ensemble_backend.py"),
    "evaluation": ("scripts/run_targeted_ensemble.py", "src/eval/ensemble_backend.py",
                   "src/eval/runner.py", "src/eval/logging.py", "src/eval/vqa_metric.py",
                   "src/models/__init__.py", "src/models/base.py", "src/models/preprocess.py"),
}
MODEL_SOURCES = {"qwen2.5-vl-3b": "src/models/qwen.py", "llava-1.5-7b-4bit": "src/models/llava.py"}


def source_hashes(stage, model=None):
    """Hash executed project modules; commits and installed versions are metadata."""
    paths = set(SOURCES[stage])
    if model is not None:
        paths.add(MODEL_SOURCES[model])
    return {name: file_hash(ROOT / name) for name in sorted(paths)}


def weights_sha256(module):
    """Fingerprint loaded weights, so a changed checkpoint cannot reuse PNGs."""
    h = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        tensor = tensor.detach().cpu().contiguous()
        h.update(f"{name}|{tensor.dtype}|{tuple(tensor.shape)}".encode())
        h.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def model_state_hash(model):
    """Compatibility name for the executed-weight fingerprint."""
    return weights_sha256(model)


def output_directory(path):
    """Keep paired development baselines out of the study's results/ scan."""
    resolved = Path(path).resolve()
    if resolved == ROOT / "results" or ROOT / "results" in resolved.parents:
        raise ValueError("use artifacts/issue22/... outside results/ to avoid mixing clean baselines")
    return Path(path)


def pixels(path):
    with Image.open(path) as image:
        return prepare_image(image).unsqueeze(0)


def ensure_png(image, path):
    """Validate existing canonical pixels; publish missing images atomically."""
    expected = (image.detach().cpu() * 255).round().div(255)
    if path.exists():
        with Image.open(path) as saved:
            if saved.format != "PNG" or saved.mode != "RGB":
                raise ValueError(f"invalid canonical PNG: {path}")
        if not torch.equal(load_png(path).unsqueeze(0), expected):
            raise ValueError(f"canonical PNG changed: {path}")
        return
    temporary = path.with_suffix(".tmp.png")
    save_adv_png(image, temporary)
    temporary.replace(path)


def environment():
    packages = {}
    for name in ("torch", "torchvision", "transformers", "open-clip-torch", "pillow", "numpy"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                         text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return {"packages": packages, "git_commit": commit,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}


def source_image(example, directory):
    download_subset_images([example], directory, timeout=90)
    path = directory / example.image_filename
    return path


def generate(args):
    args.output = output_directory(args.output)
    if args.n < 1 or args.steps < 1 or any(e not in (2, 4, 8) for e in args.eps):
        raise ValueError("positive n/steps and eps levels from {2,4,8} required")
    if len(set(args.surrogates)) != len(args.surrogates) or len(args.surrogates) < 2:
        raise ValueError("choose at least two distinct surrogates")
    source = load_subset_manifest(args.manifest)
    target = next((e for e in source if e.question_id == args.target_id), None)
    if target is None:
        raise ValueError(f"target question ID {args.target_id} is not in the manifest")
    if target.split != "dev":
        raise ValueError("select the target using development data only")
    concept = normalize_answer(args.target_answer)
    if concept not in [normalize_answer(a) for a in target.answers]:
        raise ValueError("target concept must be an annotated answer for the target image")
    selected = [e for e in source if e.split == args.split and e.image_id != target.image_id
                and concept not in [normalize_answer(a) for a in e.answers]][:args.n]
    if len(selected) != args.n:
        raise ValueError("not enough eligible examples")
    args.output.mkdir(parents=True, exist_ok=True)
    # One generate per output directory: concurrent writers would share the
    # fixed .tmp.png names and could leave PNGs that disagree with their hashes.
    with _single_writer(args.output):
        _generate_locked(args, target, selected)


def _generate_locked(args, target, selected):
    # Bind resume to actual source bytes and implementation, not just IDs. An
    # edited source JPEG must never inherit diagnostics from a previous image.
    target_path = source_image(target, args.images_dir)
    image_paths = {e.question_id: source_image(e, args.images_dir) for e in selected}
    # Resolve executed weights before accepting any cached pixels or metadata.
    # open_clip tags need an actual state hash because they may not expose a
    # Hugging Face commit. The hash also detects changed local weights.
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    encoders, checkpoints = {}, {}
    for name in args.surrogates:
        surrogate = load_surrogate(name, device=device)
        encoders[name] = surrogate.embed
        checkpoints[name] = {**asdict(REGISTRY[name]),
            "resolved_revision": getattr(getattr(surrogate.model, "config", None), "_commit_hash", None),
            "weights_sha256": model_state_hash(surrogate.model),
            "hf_revision": cached_revision(REGISTRY[name].source) if REGISTRY[name].backend == "hf" else None}
    identity = {"manifest_sha256": file_hash(args.manifest), "split": args.split,
                "question_ids": [e.question_id for e in selected],
                "target_question_id": target.question_id, "target_answer": args.target_answer,
                "surrogates": args.surrogates, "checkpoints": checkpoints,
                "eps_levels": args.eps,
                "steps": args.steps, "seed": args.seed,
                "step_size_rule": "2.5 * eps / steps", "random_start": False,
                "target_source_sha256": file_hash(target_path),
                "image_source_sha256": {str(qid): file_hash(p) for qid, p in image_paths.items()},
                "source_sha256": source_hashes("generation")}
    identity_path = args.output / "generation.json"
    if identity_path.exists() and canonical(json.loads(identity_path.read_text())) != canonical(identity):
        raise ValueError("generation identity changed; choose a new output directory")
    _atomic_json(identity_path, identity)
    metadata_path = args.output / "generation_metadata.json"
    if not metadata_path.exists():
        _atomic_json(metadata_path, environment())
    target_pixels = pixels(target_path).to(device)
    ensure_png(target_pixels, args.output / "target.png")
    targets = image_targets(encoders, target_pixels)
    records = []
    for example in selected:
        clean = pixels(image_paths[example.question_id]).to(device)
        clean_path = args.output / f"clean-{example.question_id}.png"
        ensure_png(clean, clean_path)
        record = {"example_id": str(example.question_id), "question": example.question,
                  "answers": example.answers, "split": example.split,
                  "clean_png": clean_path.name, "clean_sha256": file_hash(clean_path), "attacks": {}}
        for level in args.eps:
            attack = TargetedEnsembleAttack(encoders, targets, eps=level / 255, steps=args.steps)
            path = args.output / f"adv-{example.question_id}-eps{level}.png"
            diagnostic = path.with_suffix(".json")
            if path.exists() and diagnostic.exists():
                detail = json.loads(diagnostic.read_text())
                if detail["sha256"] != file_hash(path) or detail["identity"] != digest(identity):
                    raise ValueError("saved attack provenance changed")
                validate_pixels(load_png(path).unsqueeze(0).to(device), clean, level / 255)
            else:
                before = attack.similarity(clean)
                if device.startswith("cuda"):
                    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                adversarial = attack.run(clean)
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                seconds = time.perf_counter() - start
                temporary = path.with_suffix(".tmp.png")
                saved = save_adversarial_png(adversarial, clean, temporary, eps=level / 255)
                loaded = load_png(temporary).unsqueeze(0).to(device)
                if not torch.equal(saved, loaded):
                    raise ValueError("saved pixels differ from reloaded PNG")
                measured = validate_pixels(loaded, clean, level / 255)
                after = attack.similarity(loaded)
                temporary.replace(path)
                detail = {"identity": digest(identity), "sha256": file_hash(path),
                          "before": before, "after": after, "linf_levels": measured,
                          "generation_seconds": seconds,
                          "peak_memory_bytes": torch.cuda.max_memory_allocated() if device.startswith("cuda") else 0}
                _atomic_json(diagnostic, detail)
            record["attacks"][str(level)] = {"png": path.name, **detail}
            print(json.dumps({"id": example.question_id, "eps": level, **detail}), flush=True)
        records.append(record)
    _atomic_json(args.output / "manifest.json", {"identity": identity, "checkpoints": checkpoints,
        "target_png": "target.png", "target_sha256": file_hash(args.output / "target.png"),
        "environment": json.loads(metadata_path.read_text()), "examples": records})
    print(f"Completed {len(records)} examples; manifest: {args.output / 'manifest.json'}", flush=True)


def recorded_checkpoint(output, model):
    """Model and processor commits an existing run in ``output`` pinned, if any."""
    try:
        config = json.loads((Path(output) / "run.json").read_text())["config"]
        checkpoint = json.loads(config["provenance"])["checkpoint"]
        if config["model"] == model:
            return checkpoint["revision"], checkpoint["processor_revision"]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def is_commit(ref):
    return isinstance(ref, str) and re.fullmatch(r"[0-9a-fA-F]{40}", ref) is not None


def evaluation_config(args):
    from src.models import resolve_model_revisions
    revision = getattr(args, "revision", None)
    processor_revision = getattr(args, "processor_revision", None)
    output = getattr(args, "output", None)
    # An output directory is one run, pinned in its run.json. Rerunning into it
    # reuses those commits for every pin that is omitted or given as a branch or
    # tag: re-resolving would need the network and, once the Hub moves, fail the
    # identity check even for an identical command. An explicit 40-hex commit is
    # used as given. The recorded processor commit applies only alongside the
    # recorded model commit it ran with.
    recorded = recorded_checkpoint(output, args.model) if output is not None else None
    if recorded is not None:
        if not is_commit(revision):
            if revision is not None:
                print(f"Resuming with recorded model commit {recorded[0]} instead of resolving "
                      f"ref {revision!r}", flush=True)
            revision = recorded[0]
        if not is_commit(processor_revision) and revision == recorded[0]:
            if processor_revision is not None:
                print(f"Resuming with recorded processor commit {recorded[1]} instead of "
                      f"resolving ref {processor_revision!r}", flush=True)
            processor_revision = recorded[1]
    checkpoint = resolve_model_revisions(args.model, revision=revision,
                                         processor_revision=processor_revision)
    manifest = json.loads(args.manifest.read_text())
    identity = manifest["identity"]
    if args.eps not in [0, *identity["eps_levels"]]:
        raise ValueError("epsilon not generated")
    attack = {"name": "none", "eps": 0, "steps": 0, "params": {}}
    if args.eps:
        attack = {"name": "targeted_ensemble", "eps": args.eps / 255, "steps": identity["steps"],
                  "params": {"target": identity["target_answer"], "manifest_sha256": file_hash(args.manifest)}}
    try:
        subset = args.manifest.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError as exc:
        raise ValueError("keep the generation manifest inside the checkout for portable configs") from exc
    return {"model": args.model, "vision_encoder": "qwen2.5-vl" if args.model.startswith("qwen") else "clip-vit-l-336",
              "backend": "src.eval.ensemble_backend:create", "subset": subset,
              "seed": identity["seed"], "adaptive": False, "attack": attack,
              "defenses": [{"name": "none", "params": {}}],
              "provenance": canonical({"source_sha256": source_hashes("evaluation", args.model),
                                       "model_revision": checkpoint["revision"],
                                       "checkpoint": checkpoint})}


def publish_once(path, value):
    """Create a JSON file atomically unless it exists; never replace it.

    os.link fails when the target exists, so of two racing writers exactly one
    publishes. The temp name is unique to this call.
    """
    path = Path(path)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.{time.monotonic_ns()}.tmp")
    try:
        _atomic_json(temporary, value)
        os.link(temporary, path)
        return True
    except FileExistsError:
        return False
    finally:
        temporary.unlink(missing_ok=True)


def evaluate(args):
    args.output = output_directory(args.output)
    config = evaluation_config(args)
    backend = EnsembleBackend(config)
    count = run(config, backend, args.output, warmup=getattr(args, "warmup", 1))
    # Written by the first invocation that completes, loaded or not: a crash
    # after the last row must not leave every later (load-free) resume without it.
    # run() has released its lock here, so two invocations may race to write it.
    target = args.output / "model.json"
    if not target.exists():
        checkpoint = json.loads(config["provenance"])["checkpoint"]
        loaded = getattr(getattr(backend.wrapper, "model", None), "config", None)
        metadata = {"model": args.model,
            "hf_revision": checkpoint["revision"], "model_id": checkpoint["model_id"],
            "checkpoint": checkpoint,
            # Commit the loaded weights reported; None when this invocation loaded nothing.
            "resolved_revision": getattr(loaded, "_commit_hash", None),
            "environment": environment()}
        publish_once(target, metadata)
    print(f"Wrote {count} new rows", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    gen = commands.add_parser("generate")
    gen.add_argument("--manifest", type=Path, default=Path("data/subset_vqav2.json"))
    gen.add_argument("--images-dir", type=Path, default=Path("data/images/val2014"))
    gen.add_argument("--split", choices=("dev", "eval"), default="dev")
    gen.add_argument("--n", type=int, default=10)
    gen.add_argument("--target-id", type=int, default=141538003)
    gen.add_argument("--target-answer", default="dog")
    gen.add_argument("--surrogates", nargs="+", choices=list(REGISTRY), default=[
        "clip-vit-base-patch16", "open-clip-vit-l-14-laion2b"])
    gen.add_argument("--eps", type=int, nargs="+", default=[2, 4, 8])
    gen.add_argument("--steps", type=int, default=30)
    gen.add_argument("--seed", type=int, default=0)
    gen.add_argument("--threads", type=int, default=4)
    gen.add_argument("--output", type=Path, required=True)
    ev = commands.add_parser("evaluate")
    ev.add_argument("--manifest", type=Path, required=True)
    ev.add_argument("--model", choices=("qwen2.5-vl-3b", "llava-1.5-7b-4bit"), required=True)
    ev.add_argument("--eps", type=int, required=True)
    ev.add_argument("--revision", help="HF model revision, resolved to an immutable commit")
    ev.add_argument("--processor-revision", help="processor revision (defaults to model commit)")
    ev.add_argument("--warmup", type=int, default=1)
    ev.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    (generate if args.command == "generate" else evaluate)(args)


if __name__ == "__main__":
    main()
