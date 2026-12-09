"""Backend adapter for transfer attack x preprocessing defense grid (#30).

Supports both target models (``llava-1.5-7b-4bit`` and ``qwen2.5-vl-3b``).
``targeted_ensemble`` (#22) is on ``main``; ``clip_spectral`` (#21) and
``BPDADefense`` (#27) are imported dynamically when merged.
"""

from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path
from typing import Any, Optional

from PIL import Image
import torch
from torch import Tensor

from src.attacks.targeted_ensemble import TargetedEnsembleAttack, image_targets
from src.defenses import (
    BitDepthDefense,
    Defense,
    GaussianBlurDefense,
    JPEGDefense,
    RandomResizePadDefense,
)
from src.eval.dataset import load_subset_manifest
from src.eval.vqa_metric import normalize_answer, vqa_accuracy
from src.models import load_model
from src.models.preprocess import canonicalize, check_linf, load_png, save_adv_png

LINF_TOLERANCE = 1e-3  # 8-bit PNG quantization tolerance (~0.25/255)


def build_defense(defense_cfg: Optional[dict[str, Any]], seed: int) -> Optional[Defense]:
    """Instantiate a pixel-space defense from a runner defense dict."""
    if defense_cfg is None or defense_cfg["name"] == "none":
        return None
    name = defense_cfg["name"]
    params = defense_cfg.get("params", {})
    if name == "jpeg":
        return JPEGDefense(quality=int(params.get("quality", 75)))
    if name == "gaussian_blur":
        return GaussianBlurDefense(sigma=float(params.get("sigma", 1.0)))
    if name == "bit_depth":
        return BitDepthDefense(bits=int(params.get("bits", 4)))
    if name == "random_resize_pad":
        return RandomResizePadDefense(
            scale_range=(
                float(params.get("scale_min", 0.9)),
                float(params.get("scale_max", 1.1)),
            ),
            target_size=int(params.get("target_size", 336)),
            seed=seed,
        )
    raise ValueError(f"Unsupported defense: {name!r}")


def _load_optional_attr(module_name: str, attr_name: str, issue_hint: str) -> Any:
    try:
        mod = importlib.import_module(module_name)
    except ImportError as exc:
        raise NotImplementedError(
            f"{module_name}.{attr_name} is not available yet ({issue_hint} not merged): {exc}"
        ) from exc
    if not hasattr(mod, attr_name):
        raise NotImplementedError(
            f"{module_name}.{attr_name} is not available yet ({issue_hint} not merged)"
        )
    return getattr(mod, attr_name)


def _wrap_encoders_for_defense(
    encoders: dict[str, Any],
    defense_cfg: Optional[dict[str, Any]],
    defense: Optional[Defense],
) -> dict[str, Any]:
    """Wrap surrogate encoders with BPDA (#27) or differentiable defense (#28)."""
    if defense is None or defense_cfg is None:
        return encoders
    if defense_cfg["name"] in ("jpeg", "bit_depth"):
        bpda_cls = _load_optional_attr("src.attacks.bpda", "BPDADefense", "Issue #27 / PR #60")
        wrapped_defense = bpda_cls(defense)
    else:
        wrapped_defense = defense
    return {
        name: (lambda x, enc=enc, d=wrapped_defense: enc(d.defend(x)))
        for name, enc in encoders.items()
    }


class TransferBackend:
    """``src.eval.runner.Backend`` implementation for transfer grid runs (#30)."""

    def __init__(
        self,
        config: dict[str, Any],
        *,
        vlm: Optional[Any] = None,
        surrogate_encoders: Optional[dict[str, Any]] = None,
        images_dir: str | Path = "data/images/val2014",
        split: str = "eval",
    ) -> None:
        self.config = config
        self.images_dir = Path(images_dir)
        self.split = split
        self._vlm = vlm if vlm is not None else load_model(config["model"], seed=config["seed"])
        self._surrogate_encoders = surrogate_encoders
        self._clean_cache: dict[str, Tensor] = {}

    def examples(self, config: dict[str, Any]) -> list[dict[str, Any]]:
        manifest_examples = load_subset_manifest(config["subset"], split=self.split)
        records: list[dict[str, Any]] = []
        for ex in manifest_examples:
            img_path = self.images_dir / ex.image_filename
            if not img_path.exists():
                raise FileNotFoundError(
                    f"Missing image {img_path}. Run scripts/prepare_vqav2_subset.py --download-images."
                )
            with Image.open(img_path) as img:
                x_clean = canonicalize(img).float().div(255.0).unsqueeze(0)
            eid = str(ex.question_id)
            self._clean_cache[eid] = x_clean
            fp_payload = json.dumps(
                {
                    "image_sha256": hashlib.sha256(x_clean.numpy().tobytes()).hexdigest(),
                    "question": ex.question,
                    "answers": ex.answers,
                    "split": ex.split,
                },
                sort_keys=True,
            ).encode("utf-8")
            records.append(
                {
                    "example_id": eid,
                    "fingerprint": hashlib.sha256(fp_payload).hexdigest(),
                    "question": ex.question,
                    "answers": ex.answers,
                    "target": config["attack"]["params"].get("target"),
                    "image_path": str(img_path),
                }
            )
        return records

    def _clean_tensor(self, example: dict[str, Any]) -> Tensor:
        eid = example["example_id"]
        if eid not in self._clean_cache:
            with Image.open(example["image_path"]) as img:
                self._clean_cache[eid] = canonicalize(img).float().div(255.0).unsqueeze(0)
        return self._clean_cache[eid]

    def craft(
        self,
        example: dict[str, Any],
        attack_cfg: dict[str, Any],
        defense_cfg: Optional[dict[str, Any]],
        seed: int,
    ) -> Tensor:
        x_clean = self._clean_tensor(example)
        name = attack_cfg["name"]
        if name == "none":
            return x_clean.clone()

        eps = float(attack_cfg["eps"])
        steps = int(attack_cfg["steps"])
        defense = build_defense(defense_cfg, seed=seed)

        if name == "clip_spectral":
            spectral_fn = _load_optional_attr(
                "src.attacks.spectral", "spectral_attack", "Issue #21"
            )
            return spectral_fn(
                x_clean,
                vision_encoder=self.config["vision_encoder"],
                eps=eps,
                steps=steps,
                defense=defense,
                seed=seed,
            )

        if name == "targeted_ensemble":
            if self._surrogate_encoders is None:
                raise NotImplementedError(
                    "Pass surrogate_encoders to TransferBackend or wire src.attacks.surrogates."
                )
            encoders = _wrap_encoders_for_defense(self._surrogate_encoders, defense_cfg, defense)
            targets = image_targets(self._surrogate_encoders, x_clean)
            atk = TargetedEnsembleAttack(encoders, targets, eps=eps, steps=steps)
            return atk.run(x_clean)

        raise ValueError(f"Unsupported transfer attack: {name!r}")

    def save_png(self, image: Tensor, path: Path) -> None:
        save_adv_png(image, path)

    def validate_png(self, path: Path, example: dict[str, Any], attack_cfg: dict[str, Any]) -> None:
        loaded = load_png(path).unsqueeze(0)
        x_clean = self._clean_tensor(example)
        eps = float(attack_cfg["eps"])
        linf = check_linf(loaded, x_clean, eps)
        if linf > eps * 255.0 + LINF_TOLERANCE:
            raise ValueError(
                f"Adversarial PNG {path} exceeds eps={eps}: L_inf={linf}/255"
            )

    def load_png(self, path: Path) -> Tensor:
        return load_png(path).unsqueeze(0)

    def synchronize(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def predict(
        self,
        image: Optional[Tensor],
        example: dict[str, Any],
        defense_cfg: dict[str, Any],
        seed: int,
    ) -> str:
        pixels = self._clean_tensor(example) if image is None else image
        defense = build_defense(defense_cfg, seed=seed)
        if defense is not None:
            pixels = defense.defend(pixels)
        return self._vlm.answer(pixels, example["question"])

    def score(self, prediction: str, example: dict[str, Any]) -> tuple[float, Optional[bool]]:
        acc = vqa_accuracy(prediction, example["answers"])
        target = example.get("target")
        target_hit = (
            normalize_answer(prediction) == normalize_answer(target)
            if target is not None
            else None
        )
        return acc, target_hit


def create(config: dict[str, Any]) -> TransferBackend:
    """Factory entry point referenced by ``backend: src.eval.transfer_backend:create``."""
    return TransferBackend(config)
