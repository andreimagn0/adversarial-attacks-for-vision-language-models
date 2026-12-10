"""Backward Pass Differentiable Approximation (BPDA) wrapper (Athalye et al., 2018).

JPEG compression and bit-depth reduction return detached pixels, so a plain
gradient attack cannot see through them. BPDA runs the real defense in the
forward pass and treats it as the identity in the backward pass.

``BPDAPGD`` is :class:`src.attacks.PGD` with a ``BPDADefense`` inside the loop;
it is the adaptive attack for #27. Its ``name`` stays ``"pgd"``: result rows
tell adaptive runs apart by ``adaptive=True`` and the defense fields, which the
#24 runner fills in from its config. BPDA is only used for defenses that detach
(JPEG, bit depth), so ``adaptive=True`` with ``defense="jpeg"`` or
``"bit_depth"`` always means BPDA; differentiable defenses are refused.
"""

from __future__ import annotations

from typing import Any, Optional

import torch
from torch import Tensor

from src.defenses.base import Defense, _validate_image_batch

from .attack import _nested_defenses, describe_defense
from .pgd import DEFAULT_STEPS, PGD


class _BPDAStraightThrough(torch.autograd.Function):
    """Forward through a non-differentiable defense; backward as identity."""

    @staticmethod
    def forward(ctx: Any, x: Tensor, defense: Defense) -> Tensor:  # type: ignore[override]
        with torch.no_grad():
            defended = defense.defend(x.detach())
        # The identity backward is only valid if the defense keeps the layout.
        if (defended.shape, defended.dtype, defended.device) != (x.shape, x.dtype, x.device):
            raise ValueError(
                f"BPDA needs {type(defense).__name__} to keep shape, dtype and device: "
                f"got {tuple(defended.shape)} {defended.dtype} {defended.device}, "
                f"expected {tuple(x.shape)} {x.dtype} {x.device}"
            )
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
    :func:`src.attacks.loss_fn`), or use :class:`BPDAPGD`.
    """

    # Marks gradients through this defense as approximate (Attack.config).
    gradient = "bpda"

    def __init__(self, defense: Defense) -> None:
        if not callable(getattr(defense, "defend", None)):
            raise TypeError("defense must implement a callable defend(x) method")
        self.defense = defense
        for d, _ in _nested_defenses(defense):
            if getattr(d, "differentiable", None) is True:
                raise ValueError(
                    f"{type(d).__name__} is differentiable; attack it through its "
                    "real gradient instead of BPDA"
                )

    def defend(self, x: Tensor) -> Tensor:
        """Apply wrapped defense with straight-through identity backward pass."""
        return bpda_apply(self.defense, x)

    def __call__(self, x: Tensor) -> Tensor:
        return self.defend(x)

    def __repr__(self) -> str:
        return f"BPDADefense({type(self.defense).__name__})"

    def describe(self) -> dict[str, Any]:
        """The wrapped defense's ``{name, params}``; ``gradient`` marks the BPDA."""
        return describe_defense(self.defense)


class BPDAPGD(PGD):
    """PGD through a non-differentiable defense via BPDA (#27).

    Same loop, step schedule and random start as :class:`PGD`; the only change
    is that ``loss_fn`` sees ``BPDADefense(defense)(x)``. Pass the raw defense,
    e.g. ``BPDAPGD(vlm, eps=8/255, steps=10, defense=JPEGDefense(75), seed=0)``.
    """

    def __init__(
        self,
        vlm: Any,
        eps: float,
        alpha: Optional[float] = None,
        steps: int = DEFAULT_STEPS,
        mode: str = "untargeted",
        seed: int = 0,
        *,
        defense: Defense,
    ) -> None:
        if isinstance(defense, BPDADefense):
            raise TypeError("pass the raw defense; BPDAPGD wraps it in BPDADefense")
        super().__init__(
            vlm, eps, alpha=alpha, steps=steps, mode=mode, seed=seed,
            defense=BPDADefense(defense),
        )
