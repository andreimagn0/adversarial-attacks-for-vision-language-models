"""Real nonadaptive course-model adapter for the durable #24 runner.

The preparation CLI freezes model/processor commits, source hashes, selected IDs
and pixels before a run. This backend rechecks them before using any cache. Sam's
adaptive BPDA/EOT integration remains separate and is deliberately rejected here.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import time

import torch
from PIL import Image

from src.defenses import (BitDepthDefense, GaussianBlurDefense, JPEGDefense,
                          RandomResizePadDefense)
from src.eval.dataset import load_subset_manifest
from src.eval.runner import canonical, digest, validate_config
from src.eval.vqa_metric import vqa_accuracy
from src.models.base import prepare_image
from src.models.preprocess import load_png, save_adv_png

ROOT = Path(__file__).resolve().parents[2]
ENCODERS = {"qwen2.5-vl-3b": "qwen2.5-vl", "llava-1.5-7b-4bit": "clip-vit-l-336"}


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pixel_hash(image):
    return hashlib.sha256((image.detach().cpu() * 255).round().byte().numpy().tobytes()).hexdigest()


def portable_path(path):
    """Keep configuration paths checkout-relative, including mounted data links."""
    path = Path(path)
    absolute = Path(os.path.abspath(path if path.is_absolute() else ROOT / path))
    try:
        return absolute.relative_to(ROOT.absolute()).as_posix()
    except ValueError as exc:
        raise ValueError("course run inputs and artifacts must be inside the checkout") from exc


def local_path(relative):
    if not isinstance(relative, str) or Path(relative).is_absolute() or ".." in Path(relative).parts:
        raise ValueError("course config paths must be relative without parent traversal")
    return ROOT / relative


def source_hashes():
    """Hash executed modules, not a Git commit that may omit working-tree edits."""
    files = {ROOT / "scripts/prepare_course_run.py", ROOT / "scripts/run_experiment.py"}
    for folder in ("src/models", "src/attacks", "src/defenses", "src/eval"):
        files.update((ROOT / folder).glob("*.py"))
    return {p.relative_to(ROOT).as_posix(): file_hash(p) for p in sorted(files)}


def make_defense(spec, seed):
    name, params = spec["name"], spec["params"]
    if name == "none":
        if params:
            raise ValueError("none defense requires empty params")
        return None
    factories = {"jpeg": JPEGDefense, "gaussian_blur": GaussianBlurDefense,
                 "bit_depth": BitDepthDefense, "random_resize_pad": RandomResizePadDefense}
    if name not in factories:
        raise ValueError(f"unsupported defense {name!r}")
    if name == "random_resize_pad":
        if "seed" in params:
            raise ValueError("random defense seed is derived per example by the runner")
        return factories[name](**params, seed=seed)
    return factories[name](**params)


def attack_spec(name, *, eps, steps, alpha=None):
    """Build the exact untargeted config used by the existing attack classes."""
    if name == "none":
        if eps != 0 or steps != 0 or alpha is not None:
            raise ValueError("none attack requires epsilon and steps zero and no alpha")
        return {"name": "none", "eps": 0, "steps": 0, "params": {}}
    if name not in ("fgsm", "bim", "pgd") or not math.isfinite(eps) or not 0 < eps <= 1:
        raise ValueError("choose fgsm/bim/pgd with positive pixel epsilon <= 1")
    if type(steps) is not int or steps < 1:
        raise ValueError("attack steps must be a positive integer")
    if name == "fgsm":
        if steps != 1 or alpha is not None:
            raise ValueError("FGSM requires one step and has no separate alpha")
        return {"name": name, "eps": eps, "steps": 1,
                "params": {"mode": "untargeted", "alpha": eps}}
    default = 1 / 255 if name == "bim" else 2.5 * eps / steps
    alpha = default if alpha is None else alpha
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(alpha) or not 0 < alpha <= 1:
        raise ValueError("alpha must be a positive finite pixel-space step <= 1")
    actual_name = name if math.isclose(alpha, default, rel_tol=0, abs_tol=1e-12) else f"{name}_alpha{alpha * 255:g}"
    return {"name": actual_name, "eps": eps, "steps": steps,
            "params": {"mode": "untargeted", "alpha": alpha}}


def validate_saved_png(path, clean, attack):
    """Check imported and cached pixels against the same canonical source budget."""
    with Image.open(path) as image:
        if image.format != "PNG" or image.mode != "RGB" or image.size != (336, 336):
            raise ValueError("expected a canonical 336x336 RGB PNG")
    decoded = load_png(path).unsqueeze(0)
    if decoded.shape != clean.shape or not torch.isfinite(decoded).all():
        raise ValueError("saved PNG shape/range invalid")
    delta = ((decoded * 255).round() - (clean * 255).round()).abs().max().item()
    if delta > attack["eps"] * 255 + 1e-6:
        raise ValueError("saved PNG exceeds the original pixel budget")
    if attack["name"] == "none" and not torch.equal(decoded, clean):
        raise ValueError("clean PNG does not match the canonical source image")
    return decoded


class CourseBackend:
    def __init__(self, config, *, wrapper=None):
        validate_config(config)
        if config["adaptive"]:
            raise ValueError("course backend supports nonadaptive runs only; BPDA/EOT remain separate")
        if config["model"] not in ENCODERS or config["vision_encoder"] != ENCODERS[config["model"]]:
            raise ValueError("unsupported course model or mismatched vision encoder")
        attack = config["attack"]
        base = attack["name"].split("_alpha", 1)[0]
        if base != "none" and config["model"] != "qwen2.5-vl-3b":
            raise ValueError("white-box gradients are supported only on bf16 Qwen 3B")
        if attack["params"].get("mode", "untargeted") != "untargeted" or attack["params"].get("target"):
            raise ValueError("course backend currently supports untargeted attacks only")
        alpha = attack["params"].get("alpha") if base in ("bim", "pgd") else None
        expected = attack_spec(base, eps=attack["eps"], steps=attack["steps"], alpha=alpha)
        if canonical(expected) != canonical(attack):
            raise ValueError("attack settings/name do not match the implemented algorithm")
        for defense in config["defenses"]:
            make_defense(defense, config["seed"])
        try:
            provenance = json.loads(config["provenance"])
            revisions = provenance["checkpoint"]
            if not all(isinstance(revisions[k], str) and re.fullmatch(r"[0-9a-f]{40}", revisions[k])
                       for k in ("revision", "processor_revision")):
                raise ValueError("immutable checkpoint revisions required")
            self.images_dir = local_path(provenance["images_dir"])
            self.timing_path = local_path(provenance["generation_log"])
            self.subset_path = local_path(config["subset"])
            if file_hash(self.subset_path) != provenance["subset_sha256"]:
                raise ValueError("selected subset changed")
            if source_hashes() != provenance["source_sha256"]:
                raise ValueError("executed project sources changed; prepare a fresh config")
            selection = provenance.get("selection")
            if selection and file_hash(local_path(selection["path"])) != selection["sha256"]:
                raise ValueError("frozen defense selection changed")
        except (KeyError, TypeError, json.JSONDecodeError) as exc:
            raise ValueError("invalid course run provenance; use prepare_course_run") from exc
        self.config, self.provenance, self.revisions = config, provenance, revisions
        self.imported = provenance.get("imported_attack")
        if self.imported is not None:
            if (base == "none" or type(self.imported.get("source_seed")) is not int
                    or self.imported["source_seed"] < 0
                    or set(self.imported["images"]) != set(provenance["question_ids"])):
                raise ValueError("invalid imported attack provenance")
        self.wrapper = wrapper
        self.device = str(wrapper.device) if wrapper is not None else ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.generation_events = []

    def examples(self, config):
        examples = []
        raw = load_subset_manifest(self.subset_path)
        if not raw:
            raise ValueError("selected subset is empty")
        expected_ids = self.provenance["question_ids"]
        if [str(e.question_id) for e in raw] != expected_ids:
            raise ValueError("selected question order changed")
        for example in raw:
            if Path(example.image_filename).name != example.image_filename:
                raise ValueError("source image names must be simple filenames")
            path = self.images_dir / example.image_filename
            if file_hash(path) != self.provenance["image_sha256"][str(example.question_id)]:
                raise ValueError("source image bytes changed")
            with Image.open(path) as image:
                clean = prepare_image(image).unsqueeze(0)
            if self.imported is not None:
                self._imported_image(str(example.question_id), clean)
            record = example.to_dict()
            examples.append({"example_id": str(example.question_id), "image": clean,
                "question": example.question, "answers": example.answers,
                "fingerprint": digest({"record": record, "canonical_pixels": pixel_hash(clean)})})
        return examples

    def _ensure_wrapper(self):
        if self.wrapper is None:
            from src.models import load_model
            self.wrapper = load_model(self.config["model"], device=self.device, seed=self.config["seed"],
                revision=self.revisions["revision"], processor_revision=self.revisions["processor_revision"])
            self.device = str(self.wrapper.device)

    def _imported_image(self, example_id, clean):
        source = self.imported["images"][example_id]
        path = local_path(source["path"])
        if file_hash(path) != source["sha256"]:
            raise ValueError("imported attack PNG bytes changed; prepare a fresh config")
        return validate_saved_png(path, clean, self.config["attack"])

    def _device_sync(self):
        if self.device.startswith("cuda"):
            torch.cuda.synchronize(self.device)

    def synchronize(self):
        # The runner calls this before its inference timer even at warmup zero.
        # Complete resumes do not synchronize and therefore do not load a model.
        self._ensure_wrapper()
        self._device_sync()

    def craft(self, example, attack, defense, seed):
        if defense is not None:
            raise ValueError("nonadaptive generation must not receive a defense")
        if attack["name"] == "none":
            return example["image"].clone()
        if self.imported is not None:
            return self._imported_image(example["example_id"], example["image"])
        self._ensure_wrapper()
        from src.attacks import FGSM, BIM, PGD
        base = attack["name"].split("_alpha", 1)[0]
        kwargs = {"eps": attack["eps"], "mode": "untargeted"}
        if base in ("bim", "pgd"):
            kwargs.update(alpha=attack["params"]["alpha"], steps=attack["steps"])
        if base == "pgd":
            kwargs["seed"] = seed
        implementation = {"fgsm": FGSM, "bim": BIM, "pgd": PGD}[base](self.wrapper, **kwargs)
        image = example["image"].to(self.device)
        self.wrapper.model.eval()
        self._device_sync()
        if self.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(self.device)
        devices = [torch.device(self.device).index or 0] if self.device.startswith("cuda") else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed)
            started = time.perf_counter()
            label = implementation.label(image, example["question"], example["answers"])
            self._device_sync()
            label_done = time.perf_counter()
            try:
                adversarial = implementation.run(image, example["question"], label)
                self._device_sync()
            finally:
                self.wrapper.model.eval()
            finished = time.perf_counter()
        if (adversarial.shape != image.shape or not torch.isfinite(adversarial).all()
                or (adversarial < 0).any() or (adversarial > 1).any()
                or (adversarial - image).abs().max().item() > attack["eps"] + 1e-6):
            raise ValueError("attack output violates the pixel-space contract")
        # Project rounded PNG levels into the original integer-pixel budget.
        clean_levels = (image.detach().double() * 255).round()
        budget = math.floor(attack["eps"] * 255 + 1e-6)
        levels = (adversarial.detach().double() * 255).round()
        levels = torch.maximum(clean_levels - budget, torch.minimum(clean_levels + budget, levels)).clamp(0, 255)
        saved = levels.to(device="cpu", dtype=torch.float32).div(255)
        event = {"example_id": example["example_id"], "config_sha256": digest(self.config),
                 "attack": attack, "derived_seed": seed, "label": label,
                 "label_seconds": label_done - started, "attack_seconds": finished - label_done,
                 "generation_seconds": finished - started, "gradient_evaluations": len(implementation.losses),
                 "peak_memory_bytes": torch.cuda.max_memory_allocated(self.device) if self.device.startswith("cuda") else 0,
                 "pixels_sha256": pixel_hash(saved)}
        self.generation_events.append(event)
        self.timing_path.parent.mkdir(parents=True, exist_ok=True)
        with self.timing_path.open("a") as handle:
            handle.write(canonical(event) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        return saved

    def save_png(self, image, path):
        save_adv_png(image, path)

    def load_png(self, path):
        return load_png(path).unsqueeze(0)

    def validate_png(self, path, example, attack):
        validate_saved_png(path, example["image"], attack)

    def predict(self, image, example, defense, seed):
        self._ensure_wrapper()
        devices = [torch.device(self.device).index or 0] if self.device.startswith("cuda") else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed)
            transform = make_defense(defense, seed)
            pixels = image.to(self.device)
            if transform is not None:
                pixels = transform.defend(pixels)
            self.wrapper.model.eval()
            return self.wrapper.answer(pixels, example["question"])

    def score(self, prediction, example):
        return vqa_accuracy(prediction, example["answers"]), None


def create(config):
    return CourseBackend(config)
