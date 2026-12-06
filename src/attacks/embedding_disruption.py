"""Untargeted embedding-disruption PGD on a differentiable surrogate encoder (#19).

Pushes the surrogate's features of the perturbed image away from its features of
the clean image by maximizing ``1 - cos(f(x + delta), f(x))``, where ``f(x)`` is
computed once on the clean image and detached. The saved images are what #21
feeds to LLaVA and Qwen to measure transfer.

Variants (the ``encode`` callable decides which features are used):

* ``"pooled"``: ``encode`` returns ``(B, D)``, e.g. ``Surrogate.embed``.
* ``"patch"``: ``encode`` returns ``(B, N, C)``, e.g. ``Surrogate.patch_features``;
  the loss is the mean over the ``N`` tokens of the per-token ``1 - cos``.

Optimizer, matching PR #55 (``targeted_ensemble``): sign-gradient ascent,
30 steps, step size ``2.5 * eps / steps``, projection to the clean image's
L-infinity ball and to [0, 1] after every step.

**Random start (deviation from PR #55).** The clean image is a stationary point
of this objective: ``cos(f(x), f(x)) = 1`` is a maximum of the cosine, so the
gradient at ``delta = 0`` is zero up to float roundoff. From the clean image the
first sign step is then either no step at all (``sign(0) = 0``; a CPU check with
a small conv encoder gave an exactly zero pooled gradient, so that attack never
moves) or the sign of rounding noise, which depends on device and kernels. The
default therefore starts from ``x + U(-eps, eps)`` (clamped to [0, 1]), drawn
from a seeded generator. ``random_start=False`` reproduces PR #55's start.

Extension point for #20 (spectral attack): pass ``objective``, a callable
``(adv_features, clean_features) -> (B,)`` per-example loss to **maximize**. The
default is ``cosine_distance``.
"""

from __future__ import annotations

from collections.abc import Callable
import math

import torch
import torch.nn.functional as F
from torch import Tensor

Encoder = Callable[[Tensor], Tensor]
Objective = Callable[[Tensor, Tensor], Tensor]

VARIANTS = ("pooled", "patch")
STEPS = 30
_FEATURE_NDIM = {"pooled": 2, "patch": 3}


def default_step_size(eps: float, steps: int) -> float:
    """Project default from PR #55: ``2.5 * eps / steps``."""
    return 2.5 * eps / steps


def cosine_distance(adv_features: Tensor, clean_features: Tensor) -> Tensor:
    """Per-example ``1 - cos``, averaged over tokens for ``(B, N, C)`` features.

    Args:
        adv_features: ``(B, D)`` or ``(B, N, C)``.
        clean_features: Same shape as ``adv_features``.

    Returns:
        ``(B,)`` tensor in [0, 2].
    """
    distance = 1 - F.cosine_similarity(adv_features, clean_features, dim=-1)
    return distance.flatten(1).mean(dim=1) if distance.ndim > 1 else distance


def feature_cosine(adv_features: Tensor, clean_features: Tensor) -> Tensor:
    """Per-example cosine (token-averaged for patch features); ``1 - cosine_distance``."""
    return 1 - cosine_distance(adv_features, clean_features)


def _check_image(x: object) -> None:
    if not isinstance(x, Tensor) or x.dtype not in (torch.float32, torch.float64):
        raise TypeError("x must be a float32 or float64 tensor")
    if x.ndim != 4 or x.shape[1] != 3 or min(x.shape) < 1:
        raise ValueError("x must have shape (B, 3, H, W) with positive dimensions")
    if not torch.isfinite(x).all() or (x < 0).any() or (x > 1).any():
        raise ValueError("x must be finite and in [0, 1]")


def _check_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _features(features: object, variant: str, batch: int) -> Tensor:
    """Validate ``encode`` output for ``variant`` and batch size ``batch``."""
    ndim = _FEATURE_NDIM[variant]
    if not isinstance(features, Tensor) or not features.is_floating_point():
        raise ValueError("encode must return a floating-point tensor")
    if features.ndim != ndim or features.shape[0] != batch or min(features.shape) < 1:
        shape = "(B, D)" if variant == "pooled" else "(B, N, C)"
        raise ValueError(
            f"variant {variant!r} expects encode to return {shape} with B={batch}; "
            f"got {tuple(features.shape)}"
        )
    if not torch.isfinite(features).all():
        raise ValueError("encode returned non-finite features")
    return features


def clean_features(x: Tensor, encode: Encoder, variant: str = "pooled") -> Tensor:
    """Encode the clean image once, outside the autograd graph.

    Returns a detached copy, so the clean target can never receive gradients or
    change if the caller later edits ``x``.
    """
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
    _check_image(x)
    with torch.no_grad():
        return _features(encode(x.detach()), variant, len(x)).detach().clone()


def embedding_disruption_attack(
    x: Tensor,
    encode: Encoder,
    *,
    eps: float,
    steps: int = STEPS,
    step_size: float | None = None,
    variant: str = "pooled",
    objective: Objective | None = None,
    random_start: bool = True,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Return a detached adversarial image within ``eps`` of ``x`` (L-infinity).

    Args:
        x: ``(B, 3, H, W)`` float32/float64 clean images in [0, 1]. Not modified.
        encode: Differentiable map from [0, 1] pixels to features: ``(B, D)`` for
            ``variant="pooled"``, ``(B, N, C)`` for ``variant="patch"``. Its
            parameters should already be frozen; they are never updated and
            their ``.grad`` fields are left untouched.
        eps: L-infinity budget in [0, 1] pixel space, e.g. ``8 / 255``.
        steps: Number of PGD steps (positive).
        step_size: Per-step size; ``None`` means ``2.5 * eps / steps``.
        variant: ``"pooled"`` or ``"patch"``; checked against the feature shape.
        objective: ``(adv_features, clean_features) -> (B,)`` loss to maximize.
            Defaults to ``cosine_distance``. Extension point for #20.
        random_start: Start from ``x + U(-eps, eps)`` (see module docstring for
            why this is on by default). ``False`` starts from ``x``.
        generator: CPU ``torch.Generator`` for the random start; ``None`` uses the
            global RNG. The noise is drawn on CPU so a seed gives the same start
            on every device.

    Returns:
        Detached tensor with the dtype, device and shape of ``x``, inside
        ``[x - eps, x + eps]`` intersected with [0, 1] after every step.
    """
    _check_image(x)
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
    eps = _check_number(eps, "eps")
    if not 0 <= eps <= 1:
        raise ValueError("eps must be in [0, 1]")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError("steps must be a positive integer")
    step_size = default_step_size(eps, steps) if step_size is None else step_size
    step_size = _check_number(step_size, "step_size")
    if step_size < 0 or (eps > 0 and step_size == 0):
        raise ValueError("step_size must be positive for a nonzero budget")
    if not callable(encode):
        raise ValueError("encode must be callable")
    objective = cosine_distance if objective is None else objective

    original = x.detach().clone()
    if eps == 0:
        return original
    target = clean_features(original, encode, variant)
    # Bounds stay anchored to the clean image; centering them on the previous
    # iterate would let the perturbation drift past the budget.
    lower = (original - eps).clamp(0, 1)
    upper = (original + eps).clamp(0, 1)

    adversarial = original.clone()
    if random_start:
        noise = torch.empty(original.shape, dtype=original.dtype)
        noise.uniform_(-eps, eps, generator=generator)
        adversarial = torch.maximum(lower, torch.minimum(upper, original + noise.to(original)))

    # enable_grad: the attack still works if the caller wraps it in no_grad.
    with torch.enable_grad():
        for _ in range(steps):
            leaf = adversarial.detach().requires_grad_(True)
            features = _features(encode(leaf), variant, len(x))
            loss = objective(features, target.to(features))
            if not isinstance(loss, Tensor) or loss.shape != (len(x),):
                raise ValueError("objective must return a (B,) per-example loss")
            if not loss.requires_grad:
                raise ValueError("encode must be differentiable with respect to pixels")
            # Summing per-example losses keeps batch members independent. Unlike
            # backward(), autograd.grad leaves parameter .grad fields untouched.
            (grad,) = torch.autograd.grad(loss.sum(), leaf, allow_unused=True)
            if grad is None or not torch.isfinite(grad).all():
                raise ValueError("encode must produce finite pixel gradients")
            adversarial = torch.maximum(
                lower, torch.minimum(upper, adversarial + step_size * grad.sign())
            ).detach()
    return adversarial
