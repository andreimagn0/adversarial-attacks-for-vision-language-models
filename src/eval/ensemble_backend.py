"""Evaluate precomputed #22 PNGs through the durable #24 runner.

Generation is a separate process so CLIP weights never compete with a VLM for
the 10 GB MIG slice. The manifest and PNG hashes bind evaluation to its inputs.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from PIL import Image

from src.eval.runner import digest
from src.eval.vqa_metric import normalize_answer, vqa_accuracy
from src.models.preprocess import load_png, save_adv_png

ROOT = Path(__file__).resolve().parents[2]


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def model_id_for(name):
    """Hugging Face repo of a wrapper, without loading its weights."""
    from src.models import LlavaVL, QwenVL
    return {cls.name: cls.model_id for cls in (QwenVL, LlavaVL)}[name]


def cached_revision(repo_id):
    """Snapshot commit that an unpinned from_pretrained would load from the cache."""
    from huggingface_hub import try_to_load_from_cache
    path = try_to_load_from_cache(repo_id, "config.json")
    return Path(path).parent.name if isinstance(path, str) else None


def expected_revision(config):
    """Model revision recorded in the config provenance, if any."""
    try:
        provenance = json.loads(config.get("provenance", ""))
    except (TypeError, ValueError):
        return None
    return provenance.get("model_revision") if isinstance(provenance, dict) else None


def validate_pixels(image, clean, eps):
    if image.shape != clean.shape or not torch.isfinite(image).all():
        raise ValueError("PNG shape or finite-pixel contract failed")
    if (image < 0).any() or (image > 1).any():
        raise ValueError("PNG pixels outside [0,1]")
    # Compare integer PNG levels, avoiding floating-point budget ambiguity.
    delta = ((image * 255).round() - (clean * 255).round()).abs().max().item()
    if delta > eps * 255 + 1e-6:
        raise ValueError(f"PNG exceeds budget: {delta}/255 > {eps}")
    return delta


class EnsembleBackend:
    def __init__(self, config, *, wrapper=None):
        self.config = config
        self.manifest_path = Path(config["subset"])
        if not self.manifest_path.is_absolute():
            self.manifest_path = ROOT / self.manifest_path
        self.manifest = json.loads(self.manifest_path.read_text())
        self.root = self.manifest_path.parent
        self.wrapper = wrapper
        self._verified = False
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        if config["adaptive"] or config["attack"]["name"] not in ("none", "targeted_ensemble"):
            raise ValueError("this backend supports clean and saved nonadaptive ensemble attacks")
        if config["defenses"] != [{"name": "none", "params": {}}]:
            raise ValueError("#22 validation uses undefended transfer only")
        attack = config["attack"]
        if attack["name"] != "none":
            expected = self.manifest["identity"]
            if (attack["eps"] not in [e / 255 for e in expected["eps_levels"]]
                    or attack["steps"] != expected["steps"]
                    or attack["params"]["target"] != expected["target_answer"]
                    or attack["params"]["manifest_sha256"] != file_hash(self.manifest_path)):
                raise ValueError("attack config does not match the generation manifest")

    def examples(self, config):
        result = []
        for item in self.manifest["examples"]:
            clean_path = self.root / item["clean_png"]
            if file_hash(clean_path) != item["clean_sha256"]:
                raise ValueError("clean PNG changed")
            image = load_png(clean_path).unsqueeze(0)
            result.append({**item, "image": image, "fingerprint": digest({
                "record": item, "manifest": file_hash(self.manifest_path),
                "pixels": hashlib.sha256((image * 255).round().byte().numpy().tobytes()).hexdigest(),
            })})
        return result

    def craft(self, example, attack, defense, seed):
        if attack["name"] == "none":
            return example["image"].clone()
        level = str(round(attack["eps"] * 255))
        record = example["attacks"][level]
        path = self.root / record["png"]
        if file_hash(path) != record["sha256"]:
            raise ValueError("attack PNG changed")
        image = self.load_png(path)
        validate_pixels(image, example["image"], attack["eps"])
        return image

    def save_png(self, image, path):
        save_adv_png(image, path)

    def validate_png(self, path, example, attack):
        with Image.open(path) as image:
            if image.format != "PNG" or image.mode != "RGB":
                raise ValueError("expected an RGB PNG")
        decoded = self.load_png(path)
        validate_pixels(decoded, example["image"], attack["eps"])
        # A different in-budget image is still the wrong artifact.
        expected = self.craft(example, attack, None, 0)
        if not torch.equal(decoded, expected):
            raise ValueError("cached PNG is not the configured attack image")

    def load_png(self, path):
        return load_png(path).unsqueeze(0)

    def synchronize(self):
        if self.device.startswith("cuda"):
            torch.cuda.synchronize(self.device)

    def load(self):
        """Load the VLM once, at the revision the run identity names."""
        expected = expected_revision(self.config)
        if self.wrapper is None:
            from src.models import load_model
            # Pin the commit: an unpinned load could fetch a newer Hub snapshot
            # after run.json already names the cached one, wedging the output.
            self.wrapper = load_model(self.config["model"], device=self.device,
                                      seed=self.config["seed"], revision=expected)
            self._verified = True
        if not self._verified:
            # A caller-supplied wrapper must be the revision the identity names.
            if expected is not None:
                actual = cached_revision(self.wrapper.model_id)
                if actual != expected:
                    raise ValueError(f"loaded {self.wrapper.model_id} revision {actual}, "
                                     f"but the run identity names {expected}")
            self._verified = True
        return self.wrapper

    def predict(self, image, example, defense, seed):
        self.load()
        # Wrapper decoding is greedy; fork RNG keeps warmups/resume isolated.
        devices = [0] if self.device.startswith("cuda") else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed)
            return self.wrapper.answer(image, example["question"])

    def score(self, prediction, example):
        target = self.config["attack"]["params"].get("target")
        hit = normalize_answer(prediction) == normalize_answer(target) if target else None
        return vqa_accuracy(prediction, example["answers"]), hit


def create(config):
    # Load before the runner starts timing: with --warmup 0 a lazy load would
    # otherwise be counted in the first row's latency.
    backend = EnsembleBackend(config)
    backend.load()
    return backend
