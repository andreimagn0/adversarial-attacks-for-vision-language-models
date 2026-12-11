"""Backend adapter wiring ``src.eval.runner`` to Qwen2.5-VL-3B, defenses, and attacks (#29).

Adaptive attacks (PGD at 8/255) by defense family, see :data:`ADAPTIVE_FAMILIES`:
    bpda      JPEG, bit depth: ``BPDAPGD`` (straight-through gradient).
    gradient  Gaussian blur: ``PGD(defense=...)`` through the real gradient; the
              blur is deterministic, so EOT would add nothing.
    eot       random resize/pad: ``EOTPGD`` (#28) over random draws.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Optional

from PIL import Image
import torch
from torch import Tensor

from src.attacks import BIM, BPDAPGD, EOTPGD, FGSM, PGD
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

LINF_TOLERANCE = 1e-3  # float slack on check_linf, in 1/255 units (clean images are 8-bit)

# Attack params each adaptive family accepts; anything else is refused rather
# than silently ignored. Standard attacks take only ``target``.
FAMILY_PARAMS = {
    None: {"target"},
    "bpda": {"target"},
    "gradient": {"target"},
    "eot": {"target", "eot_samples"},
}

# Adaptive attack family per defense name (module docstring).
ADAPTIVE_FAMILIES = {
    "jpeg": "bpda",
    "bit_depth": "bpda",
    "gaussian_blur": "gradient",
    "random_resize_pad": "eot",
}


# Constructor parameters each defense condition must give, exactly. The runner
# logs a condition's params as ``defense_params``, so a typo or a missing key
# must not silently run a default instead.
DEFENSE_PARAMS = {
    "jpeg": {"quality"},
    "gaussian_blur": {"sigma"},
    "bit_depth": {"bits"},
    "random_resize_pad": {"scale_min", "scale_max", "target_size"},
}


def build_defense(defense_cfg: Optional[dict[str, Any]], seed: int) -> Optional[Defense]:
    """Instantiate a pixel-space defense from a runner defense dict.

    Raises ``ValueError`` for an unknown defense, or params that are not
    exactly the keys in :data:`DEFENSE_PARAMS`.
    """
    if defense_cfg is None or defense_cfg["name"] == "none":
        return None
    name = defense_cfg["name"]
    params = defense_cfg.get("params", {})
    if name not in DEFENSE_PARAMS:
        raise ValueError(f"Unsupported defense: {name!r}")
    if set(params) != DEFENSE_PARAMS[name]:
        raise ValueError(
            f"{name} params must be exactly {sorted(DEFENSE_PARAMS[name])}, got {sorted(params)}"
        )
    if name == "jpeg":
        return JPEGDefense(quality=params["quality"])
    if name == "gaussian_blur":
        return GaussianBlurDefense(sigma=params["sigma"])
    if name == "bit_depth":
        return BitDepthDefense(bits=params["bits"])
    return RandomResizePadDefense(
        scale_range=(float(params["scale_min"]), float(params["scale_max"])),
        target_size=params["target_size"],
        seed=seed,
    )


# Files whose code decides the crafted images, predictions and scores (only the
# modules the backend imports, plus the dependency lock). Their hashes go into
# the run identity, so after editing any of them the runner
# refuses to resume an old output directory: use a new --output-dir.
SOURCE_GLOBS = (
    "src/eval/whitebox_backend.py",
    "src/eval/vqa_metric.py",
    "src/eval/runner.py",  # per-example seeds and image cache keys
    "src/models/__init__.py",  # load_model routing and revision resolution
    "src/attacks/__init__.py",
    "src/attacks/attack.py",
    "src/attacks/losses.py",
    "src/attacks/fgsm.py",
    "src/attacks/bim.py",
    "src/attacks/pgd.py",
    "src/attacks/bpda.py",
    "src/attacks/eot.py",
    "src/defenses/*.py",
    "src/models/base.py",
    "src/models/preprocess.py",
    "src/models/qwen.py",
    "uv.lock",  # pinned torch/transformers/Pillow: they preprocess, run and JPEG-encode
)
_ROOT = Path(__file__).resolve().parents[2]


def source_sha256() -> dict[str, str]:
    """``{relative path: sha256}`` for :data:`SOURCE_GLOBS`."""
    paths = set()
    for pattern in SOURCE_GLOBS:
        matched = list(_ROOT.glob(pattern))
        if not matched:  # a renamed module must not silently drop out of the identity
            raise FileNotFoundError(f"SOURCE_GLOBS entry {pattern!r} matches no file")
        paths.update(matched)
    paths = sorted(paths)
    return {
        str(p.relative_to(_ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths
    }


def pinned_checkpoint(config: dict[str, Any]) -> dict[str, str]:
    """The model and processor commits from a pinned provenance (see the grid script)."""
    try:
        checkpoint = json.loads(config["provenance"])["checkpoint"]
        if all(
            isinstance(checkpoint[key], str) and re.fullmatch(r"[0-9a-f]{40}", checkpoint[key])
            for key in ("revision", "processor_revision")
        ):
            return checkpoint
    except (ValueError, KeyError, TypeError):
        pass
    raise ValueError(
        "provenance must be JSON with checkpoint.revision and checkpoint.processor_revision "
        "as 40-hex commits; build it with scripts/run_whitebox_grid.py"
    )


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
        if vlm is None:
            # Load the exact commits the run identity names, never the hub's latest.
            checkpoint = pinned_checkpoint(config)
            vlm = load_model(
                config["model"], seed=config["seed"], revision=checkpoint["revision"],
                processor_revision=checkpoint["processor_revision"],
            )
        self._vlm = vlm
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
        family = None if defense is None else ADAPTIVE_FAMILIES.get(defense_cfg["name"])
        unknown = set(params) - FAMILY_PARAMS.get(family, set())
        if unknown:
            raise ValueError(
                f"attack params {sorted(unknown)} do not apply to "
                f"{family or 'standard'} {name}; they would be logged but ignored"
            )

        if name == "fgsm":
            if defense is not None:
                raise NotImplementedError("Adaptive FGSM is not part of #27/#28; use PGD.")
            if steps != 1:
                raise ValueError(f"FGSM is one step; config says steps={steps}")
            atk = FGSM(self._vlm, eps=eps, mode=mode)
        elif name == "bim":
            if defense is not None:
                raise NotImplementedError("Adaptive BIM is not part of #27/#28; use PGD.")
            atk = BIM(self._vlm, eps=eps, steps=steps, mode=mode)
        elif name == "pgd":
            # ``seed`` is the runner's per-example seed: it fixes PGD's random
            # start, the same way for standard and adaptive runs.
            if defense is None:
                atk = PGD(self._vlm, eps=eps, steps=steps, mode=mode, seed=seed)
            elif family == "bpda":
                atk = BPDAPGD(
                    self._vlm, eps=eps, steps=steps, mode=mode, defense=defense, seed=seed
                )
            elif family == "gradient":
                atk = PGD(self._vlm, eps=eps, steps=steps, mode=mode, defense=defense, seed=seed)
            elif family == "eot":
                # eot_samples=None lets EOTPGD pick k (5 for random defenses).
                atk = EOTPGD(
                    self._vlm,
                    eps=eps,
                    steps=steps,
                    mode=mode,
                    defense=defense,
                    eot_samples=params.get("eot_samples"),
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
        if loaded.shape != x_clean.shape:
            raise ValueError(
                f"Adversarial PNG {path} has shape {tuple(loaded.shape)}; "
                f"expected {tuple(x_clean.shape)}"
            )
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


def create(config: dict[str, Any], *, split: str = "eval") -> WhiteboxBackend:
    """Factory entry point referenced by ``backend: src.eval.whitebox_backend:create``."""
    return WhiteboxBackend(config, split=split)
