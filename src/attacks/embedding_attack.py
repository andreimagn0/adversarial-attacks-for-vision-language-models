"""CLIP embedding-disruption attack (#19) and its spectral variant (#20).

PGD in [0, 1] pixel space that pushes a surrogate's features of the image away
from the features of the clean image. The objective to **maximize** is

    1 - cos(f(x_adv), f(x_clean))

where ``f`` is one of these feature maps of a :class:`~src.attacks.surrogates.Surrogate`:

* ``"pooled"``: ``Surrogate.embed``, the ``(B, D)`` L2-normalized image embedding.
* ``"patch"``: ``Surrogate.patch_features``, the ``(B, N, C)`` penultimate-layer
  patch tokens (what LLaVA consumes). The cosine is taken per patch token and
  averaged over the ``N`` tokens.
* ``"spectral"``: the pooled embedding again, but the gradient is estimated in the
  frequency domain (see below).

The attack is crafted on the surrogate and later *transferred* to the VLMs (#21);
it never touches a target model.

Spectral variant (#20)
----------------------
Source: Paredes La Torre, arXiv:2603.16960v2, section 3.4. As written there: an
ensemble of four CLIP encoders (ViT-B/32, B/16, L/14, L/14-336) maximizes the
cosine distance between clean and perturbed image embeddings; the perturbation is
updated through the discrete cosine transform with "SSA-CommonWeakness";
L-infinity eps 16/255, step 1/255. The number of steps is not stated.

The released code (github.com/AlejandroParedesLT/vlm_attacks,
``agent_attack/agent_attack/attacks/clip_attack.py``) does not match that text: it
runs SSA-CommonWeakness *toward a target caption*, with 500 steps and, per model
and step, 20 copies built with noise sigma 16/255 and a spectrum mask uniform in
[0.5, 1.5].

Implemented here: each step averages the gradient over ``copies`` augmented images
``idct(dct(x + noise) * mask)`` (SSA, spectrum simulation), taken with respect to
the augmented image as in the released code, with that sigma and mask range. The
SSA authors' own code (github.com/yuyang-long/SSA) does the same, although
Algorithm 1 of their paper (arXiv:2207.05382) differentiates through the transform.
Differences from the paper, all deliberate:

* the paper's untargeted image-embedding objective, not the code's text target;
* one surrogate per run: no ensemble, hence no CommonWeakness step and no momentum;
* 10 steps and 20 copies by default (the code's SSA class defaults), not 500 steps;
* eps in {2, 4, 8}/255 with the sign step, random start and PNG path of #19;
* augmented images are clipped to [0, 1], which the surrogates require;
* a 2-D DCT per channel.

Its ASR is therefore not comparable with the paper's 66.9%, which was measured on
a shopping agent at eps 16/255.

Contract and assumptions:

* Images are float tensors ``(B, 3, H, W)`` in [0, 1]; ``eps`` is the L-infinity
  budget in that space (the white-box grid is ``EPS_GRID = {2, 4, 8} / 255``).
  The attack runs at the canonical 336x336 resolution; the surrogate resizes
  internally (differentiably) to its own input size.
* **Random start.** At ``x_adv == x_clean`` the cosine is at its maximum, so the
  gradient of the objective is zero there. PGD therefore starts from a uniform
  random point inside the eps-ball (seeded, see ``seed``).
* **Patch variant.** The issue does not say how to compare token maps. Averaging
  per-token cosines weights every patch equally; a cosine over the flattened map
  would let high-norm tokens dominate. This is an assumption.
* Sign steps of ``step_size = 2.5 * eps / steps`` (the usual PGD default), projected
  onto ``[x - eps, x + eps] and [0, 1]`` after every step. The last iterate is
  returned, not the best one.
* The success measure for this attack is the cosine on the saved PNG
  (:func:`craft_and_save`), not on the float tensor: attacked images are
  evaluated through the 8-bit PNG path.
* Random noise of the same size also lowers the cosine, so each saved image is
  compared with a noise baseline: every value moved by +eps or -eps at random.
* A seed gives different random starts on CPU and GPU, so the attack images are
  reproducible only on the same kind of device.
* Surrogate parameters are frozen, so only ``x`` receives gradients;
  ``torch.autograd.grad`` is used so no ``.grad`` state leaks. Only the clean
  reference features are computed under ``no_grad``; they are constants.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, Union

import torch
import torch.nn.functional as F
from torch import Tensor

from src.attacks.surrogates import Surrogate
from src.models.preprocess import check_linf, load_png, save_adv_png

VARIANTS = ("pooled", "patch", "spectral")
EPS_GRID = (2 / 255, 4 / 255, 8 / 255)
DEFAULT_STEPS = 30
SPECTRAL_STEPS = 10
SPECTRAL_COPIES = 20
SPECTRAL_SIGMA = 16 / 255
SPECTRAL_RHO = 0.5
_COPY_BATCH = 5  # augmented copies per forward pass, to fit a ~10 GB GPU slice
_GRID_TOLERANCE = 1e-4  # in 1/255 units, absorbs float32 rounding when quantizing


def _features(surrogate: Surrogate, x: Tensor, variant: str) -> Tensor:
    if variant == "patch":
        return surrogate.patch_features(x)
    if variant in ("pooled", "spectral"):
        return surrogate.embed(x)
    raise ValueError(f"no feature map for variant {variant!r}")


def _cosine(features: Tensor, reference: Tensor, variant: str) -> Tensor:
    """Per-example cosine, shape ``(B,)``."""
    cosine = F.cosine_similarity(features, reference, dim=-1)
    if variant == "patch":
        return cosine.mean(dim=-1)
    if variant in ("pooled", "spectral"):
        return cosine
    raise ValueError(f"no cosine reduction for variant {variant!r}")


def _check_variant(variant: str) -> None:
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")


def _check_eps(eps: float) -> float:
    if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not math.isfinite(eps):
        raise ValueError("eps must be a finite number")
    if not 0 <= eps <= 1:
        raise ValueError(f"eps must be in [0, 1], got {eps}")
    return float(eps)


def dct_matrix(size: int, like: Tensor) -> Tensor:
    """Orthonormal DCT-II matrix ``(size, size)`` with ``like``'s dtype and device."""
    position = torch.arange(size, dtype=torch.float64)
    matrix = torch.cos(math.pi * (2 * position + 1) * position[:, None] / (2 * size))
    matrix *= math.sqrt(2 / size)
    matrix[0] /= math.sqrt(2)
    return matrix.to(device=like.device, dtype=like.dtype)


def spectrum_augment(x: Tensor, generator: torch.Generator) -> Tensor:
    """One random frequency-domain copy of each image: ``idct(dct(x + noise) * mask)``.

    ``noise`` is Gaussian with sigma ``SPECTRAL_SIGMA`` and ``mask`` is uniform in
    ``1 +- SPECTRAL_RHO``, one value per coefficient. The result is clipped to [0, 1].
    """
    rows, columns = dct_matrix(x.shape[-2], x), dct_matrix(x.shape[-1], x)
    draw = dict(generator=generator, device=x.device, dtype=x.dtype)
    noisy = x + torch.randn(x.shape, **draw) * SPECTRAL_SIGMA
    mask = torch.rand(x.shape, **draw) * (2 * SPECTRAL_RHO) + 1 - SPECTRAL_RHO
    spectrum = rows @ noisy @ columns.T
    return (rows.T @ (spectrum * mask) @ columns).clamp(0, 1)


def _spectral_gradient(
    surrogate: Surrogate, x: Tensor, reference: Tensor, copies: int, generator: torch.Generator
) -> Tensor:
    """Mean over ``copies`` augmented images of the gradient of ``1 - cos``."""
    total = torch.zeros_like(x)
    for start in range(0, copies, _COPY_BATCH):
        count = min(_COPY_BATCH, copies - start)
        augmented = spectrum_augment(x.repeat(count, 1, 1, 1), generator).requires_grad_(True)
        cosine = _cosine(surrogate.embed(augmented), reference.repeat(count, 1), "spectral")
        (grad,) = torch.autograd.grad((1 - cosine).sum(), augmented)
        total += grad.reshape(count, *x.shape).sum(dim=0)
    return total / copies


def similarity(surrogate: Surrogate, x: Tensor, x_clean: Tensor, variant: str = "pooled") -> Tensor:
    """Cosine between the surrogate's features of ``x`` and of ``x_clean``.

    Args:
        surrogate: a loaded surrogate.
        x, x_clean: ``(B, 3, H, W)`` in [0, 1], same shape.
        variant: one of ``VARIANTS`` (see the module docstring).

    Returns:
        ``(B,)`` float tensor, 1.0 for identical features; not differentiable.
    """
    _check_variant(variant)
    if x.shape != x_clean.shape:
        raise ValueError(f"x and x_clean must have the same shape, got {tuple(x.shape)} and {tuple(x_clean.shape)}")
    with torch.no_grad():
        return _cosine(_features(surrogate, x, variant), _features(surrogate, x_clean, variant), variant)


def disrupt(
    surrogate: Surrogate,
    x: Tensor,
    eps: float,
    variant: str = "pooled",
    steps: int = DEFAULT_STEPS,
    step_size: float | None = None,
    seed: int = 0,
    copies: int = SPECTRAL_COPIES,
) -> Tensor:
    """PGD that minimizes the cosine between ``f(x_adv)`` and ``f(x)``.

    Args:
        surrogate: a loaded surrogate (frozen, ``eval()``).
        x: clean images ``(B, 3, H, W)``, floating, in [0, 1].
        eps: L-infinity budget in [0, 1] pixel space (e.g. ``8 / 255``).
        variant: one of ``VARIANTS``.
        steps: number of PGD steps (>= 1).
        step_size: sign-step size; default ``2.5 * eps / steps``.
        seed: seeds the random start (per call, on ``x``'s device).
        copies: augmented images per step; used by ``"spectral"`` only.

    Returns:
        Detached float tensor with ``x``'s shape, dtype and device, within
        ``eps`` of ``x`` and inside [0, 1]. ``eps == 0`` returns a copy of ``x``.
        Not yet 8-bit quantized; see :func:`quantize_to_budget`.
    """
    _check_variant(variant)
    eps = _check_eps(eps)
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError("steps must be a positive integer")
    if isinstance(copies, bool) or not isinstance(copies, int) or copies < 1:
        raise ValueError("copies must be a positive integer")
    step_size = 2.5 * eps / steps if step_size is None else step_size
    if not math.isfinite(step_size) or step_size < 0 or (eps > 0 and step_size == 0):
        raise ValueError("step_size must be finite and positive for a nonzero budget")

    if not isinstance(x, Tensor):
        raise TypeError("x must be a torch.Tensor")
    clean = x.detach()
    with torch.no_grad():  # constant reference; also validates x (shape, range, dtype)
        reference = _features(surrogate, clean, variant)
    if eps == 0:
        return clean.clone()

    lower, upper = (clean - eps).clamp(0, 1), (clean + eps).clamp(0, 1)
    generator = torch.Generator(device=clean.device).manual_seed(seed)
    noise = torch.rand(clean.shape, generator=generator, device=clean.device, dtype=clean.dtype)
    adversarial = torch.minimum(torch.maximum(clean + (2 * noise - 1) * eps, lower), upper)

    with torch.enable_grad():
        for _ in range(steps):
            if variant == "spectral":
                grad = _spectral_gradient(surrogate, adversarial, reference, copies, generator)
            else:
                leaf = adversarial.detach().requires_grad_(True)
                objective = (1 - _cosine(_features(surrogate, leaf, variant), reference, variant)).sum()
                (grad,) = torch.autograd.grad(objective, leaf)
            adversarial = torch.minimum(
                torch.maximum(adversarial + step_size * grad.sign(), lower), upper
            )
    return adversarial.detach()


def quantize_to_budget(x_adv: Tensor, x_clean: Tensor, eps: float) -> Tensor:
    """Round ``x_adv`` to the 8-bit grid without leaving the eps-ball around ``x_clean``.

    Plain rounding can step outside the budget when ``eps * 255`` is not an
    integer or ``x_clean`` is off the 8-bit grid, so each pixel is rounded and
    then clipped to the integer levels inside ``[x_clean - eps, x_clean + eps]``.

    Returns a tensor on the ``k / 255`` grid with ``x_adv``'s dtype and device.
    Raises ``ValueError`` if some pixel's budget contains no 8-bit level.
    """
    eps = _check_eps(eps)
    if x_adv.shape != x_clean.shape:
        raise ValueError("x_adv and x_clean must have the same shape")
    clean = x_clean.detach().double()
    low = torch.ceil((clean - eps).clamp(0, 1) * 255 - _GRID_TOLERANCE)
    high = torch.floor((clean + eps).clamp(0, 1) * 255 + _GRID_TOLERANCE)
    if (low > high).any():
        raise ValueError("the budget contains no 8-bit level for some pixel")
    levels = torch.minimum(torch.maximum((x_adv.detach().double() * 255).round(), low), high)
    return (levels / 255).to(device=x_adv.device, dtype=x_adv.dtype)


def sign_noise(x: Tensor, eps: float, seed: int = 0) -> Tensor:
    """``x`` moved by +eps or -eps at random in every value, on the 8-bit grid.

    The baseline for :func:`disrupt`: same budget, no optimization. The signs are
    drawn on the CPU, so a seed gives the same noise on every device.
    """
    eps = _check_eps(eps)
    generator = torch.Generator().manual_seed(seed)
    signs = torch.randint(0, 2, x.shape, generator=generator) * 2 - 1
    noisy = (x + eps * signs.to(device=x.device, dtype=x.dtype)).clamp(0, 1)
    return quantize_to_budget(noisy, x, eps)


def craft_and_save(
    surrogate: Surrogate,
    x: Tensor,
    out_dir: Union[str, Path],
    example_id: str,
    variant: str,
    eps: float,
    steps: int = DEFAULT_STEPS,
    seed: int = 0,
    copies: int = SPECTRAL_COPIES,
) -> Dict[str, Any]:
    """Attack one image, save it as an 8-bit PNG and measure the saved file.

    Args:
        surrogate: a loaded surrogate.
        x: one clean image ``(1, 3, H, W)`` on the 8-bit grid (a canonical image
            divided by 255), in [0, 1].
        out_dir: root directory; the PNG goes to
            ``out_dir/<surrogate>/<variant>/eps<eps*255>/<example_id>.png``.
        example_id: file stem, e.g. the VQA ``question_id`` as a string.
        variant, eps, steps, seed, copies: see :func:`disrupt`.

    Returns:
        A JSON-serializable log row: ``example_id``, ``surrogate``,
        ``threat_model``, ``variant``, ``eps_255``, ``steps``, ``seed``,
        ``cos_float`` (before quantization), ``cos_png`` (on the reloaded file),
        ``cos_noise`` (:func:`sign_noise` with the same ``eps`` and ``seed``),
        ``linf_255`` (measured on the file), ``seconds`` (attack time) and
        ``png`` (path relative to ``out_dir``). ``"spectral"`` rows also carry
        ``copies``.

    Raises ``AssertionError`` if the reloaded PNG is outside the budget.
    """
    if x.ndim != 4 or x.shape[0] != 1:
        raise ValueError(f"craft_and_save takes one image (1,3,H,W), got {tuple(x.shape)}")
    eps = _check_eps(eps)
    eps_255 = round(eps * 255, 6)  # (2/255)*255 is not exactly 2.0 in floating point
    relative = Path(surrogate.name) / variant / f"eps{eps_255:g}" / f"{example_id}.png"
    path = Path(out_dir) / relative
    path.parent.mkdir(parents=True, exist_ok=True)

    cuda = x.is_cuda
    if cuda:
        torch.cuda.synchronize(x.device)
    started = time.perf_counter()
    adversarial = disrupt(surrogate, x, eps, variant, steps=steps, seed=seed, copies=copies)
    if cuda:
        torch.cuda.synchronize(x.device)
    seconds = time.perf_counter() - started

    cos_float = similarity(surrogate, adversarial, x, variant).item()
    save_adv_png(quantize_to_budget(adversarial, x, eps), path)
    loaded = load_png(path)[None].to(device=x.device, dtype=x.dtype)
    linf_255 = check_linf(loaded, x, eps)
    assert linf_255 <= eps_255 + 1e-3, f"saved PNG exceeds the budget: {linf_255} > {eps_255}"
    row = {
        "example_id": str(example_id),
        "surrogate": surrogate.name,
        "threat_model": surrogate.threat_model,
        "variant": variant,
        "eps_255": eps_255,
        "steps": steps,
        "seed": seed,
        "cos_float": cos_float,
        "cos_png": similarity(surrogate, loaded, x, variant).item(),
        "cos_noise": similarity(surrogate, sign_noise(x, eps, seed), x, variant).item(),
        "linf_255": linf_255,
        "seconds": seconds,
        "png": relative.as_posix(),
    }
    if variant == "spectral":
        row["copies"] = copies
    return row


def append_log(path: Union[str, Path], row: Dict[str, Any]) -> None:
    """Append one JSON line to ``path`` (created with its parent directory)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")
