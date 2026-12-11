"""Backend adapter for the transfer attack x preprocessing defense grid (#30).

Attacks are crafted on CLIP surrogates (:mod:`src.attacks.surrogates`) and
evaluated on both target models (``llava-1.5-7b-4bit`` and ``qwen2.5-vl-3b``):

    clip_spectral      #20/#21 spectral embedding disruption
                       (:func:`src.attacks.embedding_attack.disrupt`, variant
                       ``"spectral"``) on the one surrogate the run's
                       ``vision_encoder`` names (HF id or registry name).
                       Untargeted: ``params.target`` must be null.
    targeted_ensemble  #22 :class:`~src.attacks.targeted_ensemble.TargetedEnsembleAttack`
                       on :data:`ENSEMBLE` (``vision_encoder: surrogate_ensemble``),
                       toward the image of the dev-split example
                       ``params.target_question_id``, whose annotated answers
                       must include ``params.target``. The surrogates have no
                       text encoder, so the target is an image, as in #22.

Adaptive runs put the defense inside every surrogate forward pass, picked by
:data:`src.eval.whitebox_backend.ADAPTIVE_FAMILIES`:

    jpeg, bit_depth    BPDA (#27): real defense forward, identity backward.
    gaussian_blur      the blur's real gradient.
    random_resize_pad  EOT (#28): every surrogate call takes fresh draws.
                       targeted_ensemble averages ``params.eot_samples``
                       draws (default 5) per surrogate and step;
                       clip_spectral gives each of its spectral copies its
                       own draw. The draws are seeded with
                       :func:`src.attacks.eot.eot_seed`, so the attack never
                       sees the draw the evaluation (seeded with the runner
                       seed) uses.

For clip_spectral the clean reference embedding also goes through the attack's
defense, so under random_resize_pad it is one draw of the clean image.

Surrogates are loaded lazily on ``device`` and kept for the backend's lifetime,
next to the target VLM.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Optional

from PIL import Image
import torch
from torch import Tensor

from src.attacks.bpda import BPDADefense
from src.attacks.embedding_attack import disrupt
from src.attacks.eot import DEFAULT_EOT_SAMPLES, eot_seed
from src.attacks.surrogates import REGISTRY, load_surrogate
from src.attacks.targeted_ensemble import TargetedEnsembleAttack, image_targets
from src.defenses import Defense
from src.eval.dataset import load_subset_manifest
from src.eval.vqa_metric import normalize_answer, vqa_accuracy
from src.eval.whitebox_backend import ADAPTIVE_FAMILIES, build_defense
from src.models import load_model
from src.models.preprocess import canonicalize, check_linf, load_png, save_adv_png

LINF_TOLERANCE = 1e-3  # 8-bit PNG quantization tolerance (~0.25/255)

# The #22 default ensemble: the two black-box surrogates. CLIP-L/336 is
# LLaVA's own vision tower, so including it would make the run gray-box.
ENSEMBLE = ("clip-vit-base-patch16", "open-clip-vit-l-14-laion2b")

# Attack params each attack accepts; anything else is refused rather than
# logged in the run identity and silently ignored.
ATTACK_PARAMS = {
    "none": set(),
    "clip_spectral": {"target"},
    "targeted_ensemble": {"target", "target_question_id", "eot_samples"},
}


def surrogate_names(attack_name: str, vision_encoder: str) -> tuple[str, ...]:
    """Registry names of the surrogates an attack runs on."""
    if attack_name == "targeted_ensemble":
        if vision_encoder != "surrogate_ensemble":
            raise ValueError(
                f"targeted_ensemble runs on {list(ENSEMBLE)}; set vision_encoder: "
                f"surrogate_ensemble, not {vision_encoder!r}"
            )
        return ENSEMBLE
    if attack_name == "clip_spectral":
        for spec in REGISTRY.values():
            if vision_encoder in (spec.name, spec.source):
                return (spec.name,)
        known = sorted(s.source for s in REGISTRY.values())
        raise ValueError(f"unknown surrogate {vision_encoder!r}; known: {known}")
    return ()


def check_config(config: dict[str, Any]) -> None:
    """Refuse a runner config this backend cannot run, before any model loads.

    The target example itself is checked against the manifest in
    :meth:`TransferBackend.examples`.
    """
    attack = config["attack"]
    name, params = attack["name"], attack["params"]
    if name not in ATTACK_PARAMS:
        raise ValueError(f"Unsupported transfer attack: {name!r}")
    surrogate_names(name, config["vision_encoder"])
    unknown = set(params) - ATTACK_PARAMS[name]
    if unknown:
        raise ValueError(f"{name} does not use params {sorted(unknown)}")
    if name == "clip_spectral" and params.get("target") is not None:
        raise ValueError("clip_spectral is untargeted; set params.target to null")
    if name == "targeted_ensemble":
        if not isinstance(params.get("target"), str) or not params["target"].strip():
            raise ValueError("targeted_ensemble needs params.target, the target answer")
        if type(params.get("target_question_id")) is not int:
            raise ValueError(
                "targeted_ensemble needs params.target_question_id, the dev example "
                "whose image is the target"
            )
        if "eot_samples" in params:
            k = params["eot_samples"]
            if type(k) is not int or k < 1:
                raise ValueError(f"eot_samples must be an integer >= 1, got {k!r}")
            if not config["adaptive"] or not any(
                ADAPTIVE_FAMILIES.get(d["name"]) == "eot" for d in config["defenses"]
            ):
                raise ValueError("eot_samples applies only to adaptive runs with a random defense")
    for defense in config["defenses"]:
        build_defense(defense, seed=0)  # unknown name or params raise here
        if config["adaptive"] and defense["name"] != "none" and defense["name"] not in ADAPTIVE_FAMILIES:
            raise ValueError(f"No adaptive attack for defense {defense['name']!r}")


def attack_defense(defense_cfg: Optional[dict[str, Any]], seed: int) -> Optional[Any]:
    """The defense as an adaptive attack sees it (module docstring); ``None`` if undefended."""
    if defense_cfg is None or defense_cfg["name"] == "none":
        return None
    family = ADAPTIVE_FAMILIES.get(defense_cfg["name"])
    if family == "eot":
        # Not the runner seed: predict() seeds the evaluation draw with that.
        return build_defense(defense_cfg, seed=eot_seed(seed))
    defense = build_defense(defense_cfg, seed=seed)
    if family == "bpda":
        return BPDADefense(defense)
    if family == "gradient":
        return defense
    raise ValueError(f"No adaptive attack for defense {defense_cfg['name']!r}")


class _DefendedSurrogate:
    """A surrogate whose ``embed`` sees the defended image (for ``disrupt``)."""

    def __init__(self, surrogate: Any, defense: Any) -> None:
        self.surrogate = surrogate
        self.defense = defense
        self.name = surrogate.name

    def embed(self, x: Tensor) -> Tensor:
        return self.surrogate.embed(self.defense.defend(x))


def _pixels(path: str | Path) -> Tensor:
    with Image.open(path) as img:
        return canonicalize(img).float().div(255.0).unsqueeze(0)


class TransferBackend:
    """``src.eval.runner.Backend`` implementation for transfer grid runs (#30).

    One backend serves every run of one target model; :meth:`examples` (which
    the runner calls first) selects the run whose attack :meth:`craft` crafts.
    """

    def __init__(
        self,
        config: dict[str, Any],
        *,
        vlm: Optional[Any] = None,
        surrogates: Optional[dict[str, Any]] = None,
        images_dir: str | Path = "data/images/val2014",
        split: str = "eval",
        device: Optional[str] = None,
    ) -> None:
        self.model = config["model"]
        self.images_dir = Path(images_dir)
        self.split = split
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self._vlm = vlm if vlm is not None else load_model(config["model"], seed=config["seed"])
        self._surrogates: dict[str, Any] = dict(surrogates or {})
        self._clean_cache: dict[str, Tensor] = {}
        self._active: Optional[dict[str, Any]] = None
        self._target_pixels: Optional[Tensor] = None
        self._target_features: dict[str, Tensor] = {}

    def _surrogate(self, name: str) -> Any:
        if name not in self._surrogates:
            self._surrogates[name] = load_surrogate(name, device=self.device)
        return self._surrogates[name]

    def _load_target(self, config: dict[str, Any], eval_examples: list[Any]) -> str:
        """Check the target example and load its image; return the image's sha256."""
        params = config["attack"]["params"]
        qid, answer = params["target_question_id"], params["target"]
        target = next(
            (e for e in load_subset_manifest(config["subset"]) if e.question_id == qid), None
        )
        if target is None:
            raise ValueError(f"target question {qid} is not in {config['subset']}")
        if target.split != "dev":
            raise ValueError(f"target question {qid} is in split {target.split!r}; use a dev example")
        if normalize_answer(answer) not in {normalize_answer(a) for a in target.answers}:
            raise ValueError(f"{answer!r} is not an annotated answer for target question {qid}")
        if any(e.image_id == target.image_id for e in eval_examples):
            raise ValueError(f"target image {target.image_id} is also an evaluation image")
        path = self.images_dir / target.image_filename
        if not path.exists():
            raise FileNotFoundError(
                f"Missing target image {path}. Run scripts/prepare_vqav2_subset.py --download-images."
            )
        pixels = _pixels(path)
        if self._target_pixels is None or not torch.equal(pixels, self._target_pixels):
            self._target_pixels = pixels
            self._target_features = {}
        return hashlib.sha256(pixels.numpy().tobytes()).hexdigest()

    def examples(self, config: dict[str, Any]) -> list[dict[str, Any]]:
        if config["model"] != self.model:
            raise ValueError(f"this backend serves {self.model}, not {config['model']}")
        check_config(config)
        manifest_examples = load_subset_manifest(config["subset"], split=self.split)
        target_sha256 = None
        if config["attack"]["name"] == "targeted_ensemble":
            target_sha256 = self._load_target(config, manifest_examples)
        records: list[dict[str, Any]] = []
        for ex in manifest_examples:
            img_path = self.images_dir / ex.image_filename
            if not img_path.exists():
                raise FileNotFoundError(
                    f"Missing image {img_path}. Run scripts/prepare_vqav2_subset.py --download-images."
                )
            x_clean = _pixels(img_path)
            eid = str(ex.question_id)
            self._clean_cache[eid] = x_clean
            fp = {
                "image_sha256": hashlib.sha256(x_clean.numpy().tobytes()).hexdigest(),
                "question": ex.question,
                "answers": ex.answers,
                "split": ex.split,
            }
            if target_sha256 is not None:
                # The target image decides the attack, so its bytes bind resume too.
                fp["target_image_sha256"] = target_sha256
            fp_payload = json.dumps(fp, sort_keys=True).encode("utf-8")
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
        self._active = config
        return records

    def _clean_tensor(self, example: dict[str, Any]) -> Tensor:
        eid = example["example_id"]
        if eid not in self._clean_cache:
            self._clean_cache[eid] = _pixels(example["image_path"])
        return self._clean_cache[eid]

    def _target(self, name: str) -> Tensor:
        """Target image features in surrogate ``name``'s own embedding space."""
        if name not in self._target_features:
            surrogate = self._surrogate(name)
            pixels = self._target_pixels.to(self.device)
            self._target_features[name] = image_targets({name: surrogate.embed}, pixels)[name]
        return self._target_features[name]

    def craft(
        self,
        example: dict[str, Any],
        attack_cfg: dict[str, Any],
        defense_cfg: Optional[dict[str, Any]],
        seed: int,
    ) -> Tensor:
        config = self._active
        if config is None or attack_cfg != config["attack"]:
            raise RuntimeError("call examples(config) for this run before craft()")
        x_clean = self._clean_tensor(example)
        name = attack_cfg["name"]
        if name == "none":
            return x_clean.clone()

        eps = float(attack_cfg["eps"])
        steps = int(attack_cfg["steps"])
        params = attack_cfg["params"]
        defense = attack_defense(defense_cfg, seed)
        x = x_clean.to(self.device)

        if name == "clip_spectral":
            (surrogate_name,) = surrogate_names(name, config["vision_encoder"])
            surrogate = self._surrogate(surrogate_name)
            if defense is not None:
                surrogate = _DefendedSurrogate(surrogate, defense)
            adversarial = disrupt(surrogate, x, eps, variant="spectral", steps=steps, seed=seed)
        elif name == "targeted_ensemble":
            draws = 1
            if defense_cfg is not None and ADAPTIVE_FAMILIES.get(defense_cfg["name"]) == "eot":
                draws = params.get("eot_samples", DEFAULT_EOT_SAMPLES)
            encoders: dict[str, Any] = {}
            targets: dict[str, Tensor] = {}
            for surrogate_name in ENSEMBLE:
                surrogate = self._surrogate(surrogate_name)
                for i in range(draws):
                    # One entry per draw: the attack averages gradients over
                    # entries, i.e. over surrogates and EOT draws alike.
                    key = surrogate_name if draws == 1 else f"{surrogate_name}/eot{i}"
                    if defense is None:
                        encoders[key] = surrogate.embed
                    else:
                        encoders[key] = lambda v, s=surrogate: s.embed(defense.defend(v))
                    targets[key] = self._target(surrogate_name)
            attack = TargetedEnsembleAttack(encoders, targets, eps=eps, steps=steps)
            adversarial = attack.run(x)
        else:
            raise ValueError(f"Unsupported transfer attack: {name!r}")
        return adversarial.to(device=x_clean.device, dtype=x_clean.dtype)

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
        defense: Optional[Defense] = build_defense(defense_cfg, seed=seed)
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
