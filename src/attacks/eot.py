"""Expectation over Transformation (EOT) and differentiable-defense PGD (#28).

Supports:
- ``RandomResizePadDefense``: averages gradients over ``k`` random draws
  (default ``k = 5`` to fit the compute budget) via Expectation over Transformation.
- ``GaussianBlurDefense``: directly differentiable, so gradients flow through the
  blur transform in the forward pass (typically ``k = 1``).

Reuses :func:`src.attacks.losses.loss_fn` via a vector-Jacobian product (VJP)
through the differentiable defense so gradient checkpointing, EOS masking, and
clean-prediction untargeted labels match the main white-box attack pipeline.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

import torch
from torch import Tensor

from src.defenses.base import Defense, _validate_image_batch

from .attack import Attack
from .losses import loss_fn


def eot_gradient(
    vlm: Any,
    x: Tensor,
    question: str,
    answer: str,
    mode: str = "untargeted",
    *,
    defense: Optional[Defense] = None,
    k: int = 5,
) -> tuple[float, Tensor]:
    """Compute EOT objective and gradient w.r.t. ``x`` over ``k`` defense draws.

    When ``defense is None``, evaluates ``loss_fn`` once (ignoring ``k``).
    When ``defense`` is provided, ``defense.defend(x)`` must retain a gradient
    connection to ``x`` (e.g., ``GaussianBlurDefense`` or ``RandomResizePadDefense``);
    detaching defenses (JPEG, bit-depth) raise ``ValueError``.
    """
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"k must be an integer >= 1, got {k!r}")

    if defense is None:
        x_in = x.detach().clone().requires_grad_(True)
        return loss_fn(vlm.model, vlm.processor, x_in, question, answer, mode)

    total_loss = 0.0
    total_grad = torch.zeros_like(x, dtype=torch.float32)

    for _ in range(k):
        x_in = x.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            defended = defense.defend(x_in)
        if defended.grad_fn is None:
            raise ValueError(
                f"{type(defense).__name__} detached its output; EOT requires a "
                "differentiable defense (use BPDA for JPEG/bit-depth)."
            )
        loss, grad_defended = loss_fn(
            vlm.model,
            vlm.processor,
            defended.detach().requires_grad_(True),
            question,
            answer,
            mode,
        )
        (grad_x,) = torch.autograd.grad(
            defended, x_in, grad_outputs=grad_defended.to(dtype=defended.dtype)
        )
        total_loss += loss
        total_grad.add_(grad_x.detach().to(dtype=torch.float32))

    return total_loss / k, (total_grad / k).to(dtype=x.dtype)


class EOTPGD(Attack):
    """L_inf PGD-10 with Expectation over Transformation for differentiable defenses."""

    name = "pgd"

    def __init__(
        self,
        vlm: Any,
        eps: float = 8 / 255,
        alpha: Optional[float] = None,
        steps: int = 10,
        mode: str = "untargeted",
        *,
        defense: Optional[Defense] = None,
        eot_samples: int = 5,
        random_start: bool = True,
        seed: Optional[int] = 42,
    ) -> None:
        if isinstance(eot_samples, bool) or not isinstance(eot_samples, int) or eot_samples < 1:
            raise ValueError(f"eot_samples must be an integer >= 1, got {eot_samples!r}")
        step_size = (eps / 4.0) if alpha is None else alpha
        super().__init__(vlm, eps=eps, alpha=step_size, steps=steps, mode=mode)
        self.defense = defense
        self.eot_samples = eot_samples
        self.random_start = random_start
        self.seed = seed

    def config(self) -> dict[str, Any]:
        cfg = super().config()
        cfg["params"]["eot_samples"] = self.eot_samples
        cfg["params"]["random_start"] = self.random_start
        return cfg

    def run(self, x: Tensor, question: str, answer: str) -> Tensor:
        self.check_input(x)
        self.losses = []
        x_clean = x.detach()
        if self.eps == 0:
            return x_clean.clone()

        if self.random_start:
            gen: Optional[torch.Generator] = None
            if self.seed is not None:
                gen = torch.Generator(device="cpu")
                gen.manual_seed(self.seed)
            noise = torch.empty(x_clean.shape, dtype=x_clean.dtype, device="cpu").uniform_(
                -self.eps, self.eps, generator=gen
            )
            x_adv = self.project(x_clean + noise.to(device=x_clean.device), x_clean)
        else:
            x_adv = x_clean.clone()

        for _ in range(self.steps):
            loss, grad = eot_gradient(
                self.vlm,
                x_adv,
                question,
                answer,
                self.mode,
                defense=self.defense,
                k=self.eot_samples,
            )
            self.losses.append(loss)
            x_adv = self.project(x_adv + self.alpha * grad.sign(), x_clean)

        return x_adv.detach()


def eot_pgd_attack(
    scalar_loss_fn: Callable[[Tensor], Tensor],
    x: Tensor,
    defense: Defense,
    *,
    eps: float = 8 / 255,
    alpha: Optional[float] = None,
    steps: int = 10,
    eot_samples: int = 5,
    random_start: bool = True,
    seed: Optional[int] = None,
) -> Tensor:
    """Functional EOT-PGD-10 over ``eot_samples`` draws for scalar PyTorch losses."""
    _validate_image_batch(x)
    if eps < 0.0:
        raise ValueError("eps must be >= 0")
    if steps < 0:
        raise ValueError("steps must be >= 0")
    if isinstance(eot_samples, bool) or not isinstance(eot_samples, int) or eot_samples < 1:
        raise ValueError("eot_samples must be an integer >= 1")

    step_size = (eps / 4.0) if alpha is None else float(alpha)
    if step_size < 0.0:
        raise ValueError("alpha must be >= 0")

    x_clean = x.detach()
    if eps == 0.0 or steps == 0:
        return x_clean.clone()

    if random_start:
        gen: Optional[torch.Generator] = None
        if seed is not None:
            gen = torch.Generator(device="cpu")
            gen.manual_seed(seed)
        noise = torch.empty(x_clean.shape, dtype=x_clean.dtype, device="cpu").uniform_(
            -eps, eps, generator=gen
        )
        x_adv = (x_clean + noise.to(device=x_clean.device)).clamp(0.0, 1.0)
    else:
        x_adv = x_clean.clone()

    lower = (x_clean - eps).clamp(0.0, 1.0)
    upper = (x_clean + eps).clamp(0.0, 1.0)

    for _ in range(steps):
        grad_accum = torch.zeros_like(x_adv, dtype=torch.float32)
        for _ in range(eot_samples):
            x_in = x_adv.detach().requires_grad_(True)
            defended = defense.defend(x_in)
            if defended.grad_fn is None:
                raise ValueError(
                    f"{type(defense).__name__} detached its output; EOT requires a "
                    "differentiable defense."
                )
            loss = scalar_loss_fn(defended)
            (grad_x,) = torch.autograd.grad(loss, x_in)
            grad_accum.add_(grad_x.detach().to(dtype=torch.float32))
        with torch.no_grad():
            x_adv = x_adv + step_size * (grad_accum / eot_samples).to(dtype=x_adv.dtype).sign()
            x_adv = torch.max(torch.min(x_adv, upper), lower).clamp(0.0, 1.0)

    return x_adv.detach()
