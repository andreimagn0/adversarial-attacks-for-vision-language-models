"""Targeted cosine PGD over caller-supplied pooled surrogate encoders.

This is the simplified objective requested by #22, not a reproduction of Hu
et al.'s contrastive loss. See docs/targeted_ensemble.md for the distinction.
"""
from collections.abc import Callable, Mapping
import math
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import Tensor
import torch.nn.functional as F

Encoder = Callable[[Tensor], Tensor]


def _image(x: Tensor) -> None:
    if not isinstance(x, Tensor) or x.dtype not in (torch.float32, torch.float64):
        raise TypeError("images must be float32 or float64 tensors")
    if x.ndim != 4 or x.shape[1] != 3 or min(x.shape) < 1:
        raise ValueError("images must have shape (B,3,H,W) with positive dimensions")
    if not torch.isfinite(x).all() or (x < 0).any() or (x > 1).any():
        raise ValueError("image pixels must be finite and in [0,1]")


def _budget(eps: float) -> float:
    if (isinstance(eps, bool) or not isinstance(eps, (int, float))
            or not math.isfinite(eps) or not 0 <= eps <= 1):
        raise ValueError("eps must be finite and in [0,1]")
    return float(eps)


def _features(features: Tensor, batch: int) -> Tensor:
    if (not isinstance(features, Tensor) or features.ndim != 2
            or features.shape[0] not in (1, batch) or features.shape[1] == 0):
        raise ValueError("features must be pooled (B,D) tensors")
    if not features.is_floating_point() or not torch.isfinite(features).all() or (features.norm(dim=-1) == 0).any():
        raise ValueError("features must be finite, floating, and nonzero")
    return features


def image_targets(encoders: Mapping[str, Encoder], image: Tensor) -> dict[str, Tensor]:
    """Encode a target image separately in each surrogate's embedding space."""
    _image(image)
    # A target must be encoded in each model's own coordinate system; even
    # equal-sized feature vectors from two different models are not interchangeable.
    with torch.no_grad():
        return {name: _features(encode(image), len(image)).detach().clone()
                for name, encode in encoders.items()}


class TargetedEnsembleAttack:
    """Maximize mean per-surrogate target cosine using projected sign steps.

    Encoders accept unnormalized [0,1] RGB batches and own differentiable resize
    and normalization. They must return pooled (B,D) image embeddings in eval
    mode. Targets are image_targets(...) or text embeddings from the matching
    surrogate text encoder, keyed by the same names; never share embeddings
    between different encoders. Parameters and .grad fields are not changed.
    """

    def __init__(self, encoders: Mapping[str, Encoder], targets: Mapping[str, Tensor],
                 *, eps: float = 8 / 255, steps: int = 30,
                 step_size: float | None = None):
        if (not encoders or set(encoders) != set(targets)
                or any(not isinstance(name, str) or not name or not callable(encode)
                       for name, encode in encoders.items())):
            raise ValueError("provide a target for every nonempty named callable surrogate")
        self.encoders = dict(encoders)
        # Targets stay fixed during optimization. A detached copy also keeps later
        # caller edits and target-encoder gradients out of the attack objective.
        self.targets = {}
        for name, target in targets.items():
            batch = target.shape[0] if isinstance(target, Tensor) and target.ndim else 0
            self.targets[name] = _features(target, batch).detach().clone()
        self.eps = _budget(eps)
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
            raise ValueError("steps must be a positive integer")
        self.steps = steps
        self.step_size = 2.5 * self.eps / steps if step_size is None else step_size
        if (isinstance(self.step_size, bool) or not isinstance(self.step_size, (int, float))
                or not math.isfinite(self.step_size) or self.step_size < 0
                or (self.eps > 0 and self.step_size == 0)):
            raise ValueError("step_size must be finite and positive for a nonzero budget")

    def _similarity(self, name: str, x: Tensor) -> Tensor:
        features = _features(self.encoders[name](x), len(x))
        if features.shape[0] != len(x):
            raise ValueError("image encoder must preserve batch size")
        target = self.targets[name].to(device=features.device, dtype=features.dtype)
        if target.shape[0] not in (1, len(x)) or target.shape[1] != features.shape[1]:
            raise ValueError("target must match its surrogate's feature dimension and batch")
        # Compare directions within this encoder before combining scores. This
        # prevents a model's feature scale or dimension from dominating the ensemble.
        return F.cosine_similarity(features, target, dim=-1).mean()

    def similarity(self, x: Tensor) -> dict[str, float]:
        """Per-surrogate diagnostics, not a VQA success metric."""
        _image(x)
        with torch.no_grad():
            return {name: self._similarity(name, x).item() for name in self.encoders}

    def run(self, x: Tensor) -> Tensor:
        """Return a detached image inside the original pixel-space L-infinity ball."""
        _image(x)
        original = x.detach().clone()
        if self.eps == 0:
            return original
        # Keep these bounds anchored to the clean image for every step; centering
        # them on the previous iterate would let small updates exceed the budget.
        lower = (original - self.eps).clamp(0, 1)
        upper = (original + self.eps).clamp(0, 1)
        adversarial = original.clone()
        with torch.enable_grad():
            for _ in range(self.steps):
                gradient = torch.zeros_like(original)
                # Separate graphs avoid holding every surrogate activation at once,
                # so adding an encoder does not multiply peak activation memory.
                for name in self.encoders:
                    leaf = adversarial.detach().requires_grad_(True)
                    score = self._similarity(name, leaf)
                    if not score.requires_grad:
                        raise ValueError("surrogate must be differentiable with respect to pixels")
                    # We need pixel gradients only. Unlike backward(), this leaves
                    # the surrogate parameters' existing .grad fields untouched.
                    grad, = torch.autograd.grad(score, leaf, allow_unused=True)
                    if grad is None or not torch.isfinite(grad).all():
                        raise ValueError("surrogate must produce finite pixel gradients")
                    gradient.add_(grad / len(self.encoders))
                adversarial = torch.maximum(lower, torch.minimum(upper,
                    adversarial + self.step_size * gradient.sign())).detach()
        return adversarial


def save_adversarial_png(adversarial: Tensor, reference: Tensor, path: str | Path,
                         *, eps: float) -> Tensor:
    """Save one RGB image, preserving its budget even after 8-bit quantization.

    Returns the exact saved pixels in the reference dtype/device. A budget
    containing no uint8 value is rejected, rather than silently exceeded.
    """
    _image(adversarial)
    _image(reference)
    eps = _budget(eps)
    if adversarial.shape != reference.shape or len(reference) != 1:
        raise ValueError("PNG saving requires matching single-image batches")
    if adversarial.device != reference.device or adversarial.dtype != reference.dtype:
        raise ValueError("adversarial and reference must share dtype and device")
    # PNG stores integer pixel levels. Round the allowed interval inward so
    # quantization cannot move a saved pixel outside the original clean-image budget.
    # Scale the rounding allowance to the input dtype's precision so float64
    # bounds just inside a level do not admit a pixel outside the budget.
    tolerance = 2 * torch.finfo(reference.dtype).eps
    level_slack = min(1e-5, 255 * tolerance / 2)
    clean = reference.detach().double()
    lo = torch.ceil(((clean - eps).clamp(0, 1) * 255) - level_slack)
    hi = torch.floor(((clean + eps).clamp(0, 1) * 255) + level_slack)
    if (lo > hi).any():
        raise ValueError("budget contains no representable PNG pixel")
    pixels = torch.maximum(lo, torch.minimum(hi, (adversarial.detach().double() * 255).round()))
    # Return these exact saved levels: evaluating the unquantized attack tensor
    # would measure a different image from the PNG shared with the other models.
    decoded = (pixels / 255).to(reference)
    if (decoded - reference).abs().max().item() > eps + tolerance:
        raise ValueError("PNG round trip exceeds the perturbation budget")
    array = pixels[0].permute(1, 2, 0).to(device="cpu", dtype=torch.uint8).numpy()
    Image.fromarray(np.asarray(array)).save(path, format="PNG")
    return decoded
