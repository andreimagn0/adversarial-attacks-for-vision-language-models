"""Backend adapter wiring ``src.eval.runner`` to Qwen2.5-VL-3B, defenses, and attacks (#29).

FGSM, BIM, PGD and BPDAPGD (#27) are on ``main``. ``EOTPGD`` (#28, PR #71) is
imported when the random resize/pad adaptive condition is crafted and raises
``NotImplementedError`` until it merges.

Adaptive attacks (PGD at 8/255) by defense family, see :data:`ADAPTIVE_FAMILIES`:
    bpda      JPEG, bit depth: ``BPDAPGD`` (straight-through gradient).
    gradient  Gaussian blur: ``PGD(defense=...)`` through the real gradient; the
              blur is deterministic, so EOT would add nothing.
    eot       random resize/pad: ``EOTPGD`` over random draws.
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

from src.attacks import BIM, BPDAPGD, FGSM, PGD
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

# Adaptive attack family per defense name (module docstring).
ADAPTIVE_FAMILIES = {
    "jpeg": "bpda",
    "bit_depth": "bpda",
    "gaussian_blur": "gradient",
    "random_resize_pad": "eot",
}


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


class WhiteboxBackend:
    """``src.eval.runner.Backend`` implementation for white-box Qwen2.5-VL-3B grid runs."""

    def __init__(
        self,
        config: dict[str, Any],
        *,
        vlm: Optional[Any] = None,
        images_dir: str | Path = "data/images/val2014",
        split: str = "eval",
    ) -> None:
        self.config = config
        self.images_dir = Path(images_dir)
        self.split = split
        self._vlm = vlm if vlm is not None else load_model(config["model"], seed=config["seed"])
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
        params = attack_cfg.get("params", {})
        mode = "targeted" if params.get("target") is not None else "untargeted"

        defense = build_defense(defense_cfg, seed=seed)

        if name == "fgsm":
            if defense is not None:
                raise NotImplementedError("Adaptive FGSM is not part of #27/#28; use PGD.")
            atk = FGSM(self._vlm, eps=eps, mode=mode)
        elif name == "bim":
            if defense is not None:
                raise NotImplementedError("Adaptive BIM is not part of #27/#28; use PGD.")
            atk = BIM(self._vlm, eps=eps, steps=steps, mode=mode)
        elif name == "pgd":
            # ``seed`` is the runner's per-example seed: it fixes PGD's random
            # start, the same way for standard and adaptive runs.
            family = None if defense is None else ADAPTIVE_FAMILIES.get(defense_cfg["name"])
            if defense is None:
                atk = PGD(self._vlm, eps=eps, steps=steps, mode=mode, seed=seed)
            elif family == "bpda":
                atk = BPDAPGD(
                    self._vlm, eps=eps, steps=steps, mode=mode, defense=defense, seed=seed
                )
            elif family == "gradient":
                atk = PGD(self._vlm, eps=eps, steps=steps, mode=mode, defense=defense, seed=seed)
            elif family == "eot":
                eot_cls = _load_optional_attr("src.attacks.eot", "EOTPGD", "Issue #28 / PR #71")
                atk = eot_cls(
                    self._vlm,
                    eps=eps,
                    steps=steps,
                    mode=mode,
                    defense=defense,
                    eot_samples=int(params.get("eot_samples", 5)),
                    seed=seed,
                )
            else:
                raise ValueError(f"No adaptive attack for defense {defense_cfg['name']!r}")
        else:
            raise ValueError(f"Unsupported white-box attack: {name!r}")

        if mode == "targeted":
            label = str(params["target"])
        else:
            # atk.label() answers on the *defended* clean image when the attack
            # carries a defense (adaptive, #27/#28), so the attack moves the
            # defended model away from what it actually answers. Without a
            # defense it is the same as untargeted_label on x_clean.
            label = atk.label(x_clean, example["question"], example["answers"])
        return atk.run(x_clean, example["question"], label)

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


def create(config: dict[str, Any]) -> WhiteboxBackend:
    """Factory entry point referenced by ``backend: src.eval.whitebox_backend:create``."""
    return WhiteboxBackend(config)
