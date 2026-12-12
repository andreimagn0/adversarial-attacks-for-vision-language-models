"""Transfer attack x preprocessing defense grid (#30): crafting and evaluation.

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

Two phases, so surrogate weights never share the ~10 GB MIG slice with a VLM:

1. :class:`Crafter` (surrogates only) writes every attack image into a
   :class:`CraftStore`, keyed by :func:`craft_key`. The key leaves out the
   target model, so both models are scored on the same PNGs.
2. :class:`TransferBackend` (VLM only) is the runner backend; its ``craft``
   reads the stored image and fails if it was never crafted.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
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
from src.eval.runner import _single_writer, digest
from src.eval.vqa_metric import normalize_answer, vqa_accuracy
from src.eval.whitebox_backend import ADAPTIVE_FAMILIES, build_defense, pinned_checkpoint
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

# Files whose code decides the crafted images, predictions and scores. Their
# hashes go into the run provenance (so the runner refuses to resume after an
# edit) and into every craft key (so stored images are recrafted).
SOURCE_GLOBS = (
    "src/eval/transfer_backend.py",
    "src/eval/whitebox_backend.py",  # build_defense, ADAPTIVE_FAMILIES
    "src/eval/dataset.py",
    "src/eval/vqa_metric.py",
    "src/eval/runner.py",  # per-example seeds and image cache keys
    "src/attacks/attack.py",
    "src/attacks/bpda.py",
    "src/attacks/eot.py",
    "src/attacks/embedding_attack.py",
    "src/attacks/surrogates.py",
    "src/attacks/targeted_ensemble.py",
    "src/defenses/*.py",
    "src/models/__init__.py",
    "src/models/base.py",
    "src/models/preprocess.py",
    "src/models/llava.py",
    "src/models/qwen.py",
    "uv.lock",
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
    return {
        str(p.relative_to(_ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(paths)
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
    :meth:`Crafter.examples` / :meth:`TransferBackend.examples`.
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


def runner_seed(config: dict[str, Any], example_id: str) -> int:
    """The per-example seed :func:`src.eval.runner.run` passes to ``craft``.

    Duplicated from the runner so images can be crafted before it runs. The
    seed is part of :func:`craft_key`, so if the two ever disagree the
    evaluation finds no stored image and fails, rather than using another one.
    """
    return int(digest([config["seed"], example_id])[:8], 16)


def craft_key(
    config: dict[str, Any],
    example: dict[str, Any],
    defense_cfg: Optional[dict[str, Any]],
    seed: int,
    sources: dict[str, str],
) -> str:
    """Identity of one attack image. ``defense_cfg`` is ``None`` for standard
    attacks, whose one image serves every defense; the target model is left out."""
    return digest({
        "sources": sources,
        "attack": config["attack"],
        "vision_encoder": config["vision_encoder"],
        "adaptive": config["adaptive"],
        "defense": defense_cfg,
        "example_id": example["example_id"],
        "fingerprint": example["fingerprint"],
        "seed": seed,
    })


def _check_png(path: Path, clean: Tensor, eps: float) -> Tensor:
    """Decode ``path`` and check shape and budget against ``clean``."""
    loaded = load_png(path).unsqueeze(0)
    if loaded.shape != clean.shape:
        raise ValueError(
            f"PNG {path} has shape {tuple(loaded.shape)}; expected {tuple(clean.shape)}"
        )
    linf = check_linf(loaded, clean, eps)
    if linf > eps * 255.0 + LINF_TOLERANCE:
        raise ValueError(f"PNG {path} exceeds eps={eps}: L_inf={linf}/255")
    return loaded


class CraftStore:
    """Attack PNGs by :func:`craft_key`, each with a ``{sha256}`` sidecar written last."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)

    def _paths(self, key: str) -> tuple[Path, Path]:
        return self.directory / f"{key}.png", self.directory / f"{key}.json"

    def has(self, key: str) -> bool:
        png, sidecar = self._paths(key)
        return png.exists() and sidecar.exists()

    def put(self, key: str, image: Tensor, clean: Tensor, eps: float) -> None:
        png, sidecar = self._paths(key)
        self.directory.mkdir(parents=True, exist_ok=True)
        temporary = png.with_suffix(".tmp.png")
        save_adv_png(image, temporary)
        _check_png(temporary, clean, eps)
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, png)
        sha = hashlib.sha256(png.read_bytes()).hexdigest()
        tmp_sidecar = sidecar.with_suffix(".tmp.json")
        tmp_sidecar.write_text(json.dumps({"sha256": sha}))
        os.replace(tmp_sidecar, sidecar)

    def get(self, key: str) -> Path:
        png, sidecar = self._paths(key)
        if not self.has(key):
            raise FileNotFoundError(
                f"no crafted image {png.name} in {self.directory}; run the craft phase "
                "first (scripts/run_transfer_grid.py does both phases)"
            )
        if json.loads(sidecar.read_text()) != {"sha256": hashlib.sha256(png.read_bytes()).hexdigest()}:
            raise ValueError(f"crafted image {png} does not match its checksum")
        return png


def _pixels(path: str | Path) -> Tensor:
    with Image.open(path) as img:
        return canonicalize(img).float().div(255.0).unsqueeze(0)


class _Examples:
    """Subset examples, clean pixels and the target image, shared by both phases."""

    def __init__(self, images_dir: str | Path, split: str) -> None:
        self.images_dir = Path(images_dir)
        self.split = split
        self._clean_cache: dict[str, Tensor] = {}
        self._target_pixels: Optional[Tensor] = None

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
        self._set_target(pixels)
        return hashlib.sha256(pixels.numpy().tobytes()).hexdigest()

    def _set_target(self, pixels: Tensor) -> None:
        self._target_pixels = pixels

    def examples(self, config: dict[str, Any]) -> list[dict[str, Any]]:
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
        return records

    def _clean_tensor(self, example: dict[str, Any]) -> Tensor:
        eid = example["example_id"]
        if eid not in self._clean_cache:
            self._clean_cache[eid] = _pixels(example["image_path"])
        return self._clean_cache[eid]


def _weights_sha256(module: Any) -> str:
    h = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        tensor = tensor.detach().cpu().contiguous()
        h.update(f"{name}|{tensor.dtype}|{tuple(tensor.shape)}".encode())
        h.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def surrogate_weights_sha256(names: Any) -> dict[str, str]:
    """Weight hashes of the named surrogates, loaded one at a time on the CPU.

    The surrogate loaders do not pin a revision, so the run provenance records
    these hashes, and :class:`Crafter` refuses weights that differ from them.
    """
    hashes = {}
    for name in sorted(set(names)):
        surrogate = load_surrogate(name, device="cpu")
        hashes[name] = _weights_sha256(surrogate.model)
        del surrogate
    return hashes


def _release_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class Crafter(_Examples):
    """Phase 1: craft attack images on the surrogates; no VLM is loaded.

    Surrogates load lazily on ``device``; :meth:`precraft` frees the ones its
    config does not use, so only one config's surrogates are on the GPU at a
    time. Weight hashes are recorded in ``<store>/surrogates.json`` on first
    load and checked on every later load, and against ``expected_weights``
    (the run provenance's), because the surrogate loaders do not pin a revision.
    """

    def __init__(
        self,
        store_dir: str | Path,
        *,
        surrogates: Optional[dict[str, Any]] = None,
        images_dir: str | Path = "data/images/val2014",
        split: str = "eval",
        device: Optional[str] = None,
        expected_weights: Optional[dict[str, str]] = None,
    ) -> None:
        super().__init__(images_dir, split)
        self.store = CraftStore(store_dir)
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self._injected = dict(surrogates or {})
        self._surrogates: dict[str, Any] = dict(self._injected)
        self._expected_weights = dict(expected_weights or {})
        self._target_features: dict[str, Tensor] = {}
        self._sources = source_sha256()

    def _set_target(self, pixels: Tensor) -> None:
        if self._target_pixels is None or not torch.equal(pixels, self._target_pixels):
            self._target_features = {}
        super()._set_target(pixels)

    def _surrogate(self, name: str) -> Any:
        if name not in self._surrogates:
            surrogate = load_surrogate(name, device=self.device)
            self._check_weights(name, _weights_sha256(surrogate.model))
            self._surrogates[name] = surrogate
        return self._surrogates[name]

    def _keep_only(self, names: tuple[str, ...]) -> None:
        """Free loaded surrogates (and their target features) not in ``names``."""
        dropped = [n for n in self._surrogates if n not in names and n not in self._injected]
        for name in dropped:
            del self._surrogates[name]
            self._target_features.pop(name, None)
        if dropped:
            _release_cuda()

    def _check_weights(self, name: str, sha: str) -> None:
        expected = self._expected_weights.get(name)
        if expected is not None and expected != sha:
            raise ValueError(
                f"{name} weights changed since the run provenance was built; rerun to rebuild it"
            )
        path = self.store.directory / "surrogates.json"
        recorded = json.loads(path.read_text()) if path.exists() else {}
        if name in recorded and recorded[name] != sha:
            raise ValueError(
                f"{name} weights changed since images in {self.store.directory} were "
                "crafted; use a new --output-dir"
            )
        if name not in recorded:
            recorded[name] = sha
            self.store.directory.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp.json")
            tmp.write_text(json.dumps(recorded, sort_keys=True, indent=1))
            os.replace(tmp, path)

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
        config: dict[str, Any],
        defense_cfg: Optional[dict[str, Any]],
        seed: int,
    ) -> Tensor:
        """One attack image for ``config``; :meth:`examples` must have run for it."""
        attack_cfg = config["attack"]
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

    def precraft(self, config: dict[str, Any]) -> int:
        """Craft every image ``config``'s run will ask for; return how many were new."""
        if config["attack"]["name"] == "none":
            return 0
        self._keep_only(surrogate_names(config["attack"]["name"], config["vision_encoder"]))
        self.store.directory.mkdir(parents=True, exist_ok=True)
        # One writer per store: two processes would share the .tmp names and
        # could leave a sidecar holding the other one's checksum.
        with _single_writer(self.store.directory):
            return self._precraft_locked(config)

    def _precraft_locked(self, config: dict[str, Any]) -> int:
        made = 0
        defenses = config["defenses"] if config["adaptive"] else [None]
        for example in self.examples(config):
            seed = runner_seed(config, example["example_id"])
            for defense_cfg in defenses:
                key = craft_key(config, example, defense_cfg, seed, self._sources)
                if self.store.has(key):
                    self.store.get(key)  # checksum
                    continue
                image = self.craft(example, config, defense_cfg, seed)
                self.store.put(key, image, self._clean_tensor(example), float(config["attack"]["eps"]))
                made += 1
        return made


class _DefendedSurrogate:
    """A surrogate whose ``embed`` sees the defended image (for ``disrupt``)."""

    def __init__(self, surrogate: Any, defense: Any) -> None:
        self.surrogate = surrogate
        self.defense = defense
        self.name = surrogate.name

    def embed(self, x: Tensor) -> Tensor:
        return self.surrogate.embed(self.defense.defend(x))


class TransferBackend(_Examples):
    """Phase 2: ``src.eval.runner.Backend`` for one target model.

    ``craft`` returns the image :class:`Crafter` stored for the same key. One
    backend serves every run of its model; :meth:`examples` (which the runner
    calls first) selects the run.
    """

    def __init__(
        self,
        config: dict[str, Any],
        *,
        store_dir: str | Path,
        vlm: Optional[Any] = None,
        images_dir: str | Path = "data/images/val2014",
        split: str = "eval",
    ) -> None:
        super().__init__(images_dir, split)
        self.model = config["model"]
        self.store = CraftStore(store_dir)
        if vlm is None:
            # Load the exact commits the run identity names, never the hub's latest.
            checkpoint = pinned_checkpoint(config)
            vlm = load_model(
                config["model"], seed=config["seed"], revision=checkpoint["revision"],
                processor_revision=checkpoint["processor_revision"],
            )
        self._vlm = vlm
        self._active: Optional[dict[str, Any]] = None
        self._sources = source_sha256()

    def examples(self, config: dict[str, Any]) -> list[dict[str, Any]]:
        if config["model"] != self.model:
            raise ValueError(f"this backend serves {self.model}, not {config['model']}")
        records = super().examples(config)
        self._active = config
        return records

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
        if attack_cfg["name"] == "none":
            return self._clean_tensor(example).clone()
        path = self.store.get(craft_key(config, example, defense_cfg, seed, self._sources))
        return _check_png(path, self._clean_tensor(example), float(attack_cfg["eps"]))

    def save_png(self, image: Tensor, path: Path) -> None:
        save_adv_png(image, path)

    def validate_png(self, path: Path, example: dict[str, Any], attack_cfg: dict[str, Any]) -> None:
        _check_png(path, self._clean_tensor(example), float(attack_cfg["eps"]))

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


def create(config: dict[str, Any], *, store_dir: str | Path) -> TransferBackend:
    """Factory entry point referenced by ``backend: src.eval.transfer_backend:create``."""
    return TransferBackend(config, store_dir=store_dir)
