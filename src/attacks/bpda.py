"""Backward Pass Differentiable Approximation (BPDA) wrapper (Athalye et al., 2018)."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from src.defenses.base import Defense, _validate_image_batch


class _BPDAStraightThrough(torch.autograd.Function):
    """Forward through a non-differentiable defense; backward as identity."""

    @staticmethod
    def forward(ctx: Any, x: Tensor, defense: Defense) -> Tensor:  # type: ignore[override]
        with torch.no_grad():
            defended = defense.defend(x.detach())
        return defended

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> tuple[Tensor, None]:  # type: ignore[override]
        return grad_output, None


def bpda_apply(defense: Defense, x: Tensor) -> Tensor:
    """Apply ``defense`` in the forward pass with straight-through identity gradients."""
    _validate_image_batch(x)
    return _BPDAStraightThrough.apply(x, defense)


class BPDADefense:
    """Wrap any ``Defense`` with straight-through BPDA gradients.

    Forward pass executes ``self.defense.defend(x)`` exactly; backward pass
    propagates gradients unchanged (identity Jacobian approximation). Pass an
    instance as ``defense=BPDADefense(...)`` into :class:`src.attacks.PGD` (or
    :func:`src.attacks.loss_fn`) for adaptive BPDA-PGD attacks.
    """

    def __init__(self, defense: Defense) -> None:
        if not callable(getattr(defense, "defend", None)):
            raise TypeError("defense must implement a callable defend(x) method")
        self.defense = defense

    def defend(self, x: Tensor) -> Tensor:
        """Apply wrapped defense with straight-through identity backward pass."""
        return bpda_apply(self.defense, x)

    def __call__(self, x: Tensor) -> Tensor:
        return self.defend(x)
