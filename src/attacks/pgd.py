"""Projected Gradient Descent (Madry et al., 2018) with an L-inf budget (#17).

BIM with a uniform random start in the eps-ball:

    x_0     = clip_[0,1](x + u),   u ~ Uniform(-eps, eps) per value
    x_{t+1} = clip_{x, eps}(x_t + alpha * sign(grad_x L(x_t)))

``L`` is the objective from :func:`src.attacks.losses.loss_fn` (always to
maximize). There are no restarts and no early stopping, and the last iterate is
returned. Costs ``steps`` forward/backward passes per image.

Defaults are 20 steps and ``alpha = 2.5 * eps / steps``, so every budget is
covered in the same number of steps:

    eps (x/255)      2     4    8
    alpha (x/255)  0.25  0.5    1

The random start is drawn on the CPU from a generator reseeded with ``seed`` on
every call. It does not depend on which images ran before (so a resumed run
repeats it) and is the same on every device; images of one size therefore share
one noise pattern.

Paredes La Torre et al.'s reference ``pgd.py``
(github.com/AlejandroParedesLT/vlm_attacks) has the same random start, signed
step and projection, with alpha = 1/255 (ours at eps 8). We do not use their
eps = 16/255, 4000 iterations or evaluator-based early stopping, for the reasons
given in ``bim.py``.
"""

from __future__ import annotations

import math
from typing import Any, Optional

import torch
from torch import Tensor

from .attack import Attack

DEFAULT_STEPS = 20


class PGD(Attack):
    """Random start, then iterative L-inf steps with projection after each.

    Args:
        vlm: loaded wrapper from ``src.models.load_model("qwen2.5-vl-3b")``.
        eps: L-inf budget in [0, 1] pixel units.
        alpha: step size in the same units. Default ``2.5 * eps / steps``.
        steps: number of steps. Default 20.
        mode: ``"untargeted"`` (default) or ``"targeted"``.
        seed: seeds the random start.

    As in BIM, a non-default ``alpha`` changes ``name`` (e.g. ``pgd_alpha2``),
    because result rows have no alpha field.
    """

    name = "pgd"

    def __init__(
        self,
        vlm: Any,
        eps: float,
        alpha: Optional[float] = None,
        steps: int = DEFAULT_STEPS,
        mode: str = "untargeted",
        seed: int = 0,
        defense: Optional[Any] = None,
    ) -> None:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError(f"seed must be an integer, got {seed!r}")
        default_alpha = None  # stays None for bad eps or steps; the base class rejects those
        if isinstance(eps, (int, float)) and isinstance(steps, int) and steps >= 1:
            default_alpha = 2.5 * eps / steps
        super().__init__(
            vlm, eps=eps, alpha=default_alpha if alpha is None else alpha,
            steps=steps, mode=mode, defense=defense,
        )
        self.seed = seed
        if not math.isclose(self.alpha, default_alpha, rel_tol=0, abs_tol=1e-12):
            self.name = f"pgd_alpha{self.alpha * 255:g}"

    def config(self) -> dict[str, Any]:
        config = super().config()
        config["params"]["seed"] = self.seed
        return config

    def run(self, x: Tensor, question: str, answer: str) -> Tensor:
        self.check_input(x)
        self.losses = []
        self.reset_defense()
        x_clean = x.detach()
        if self.eps == 0:
            return x_clean.clone()
        generator = torch.Generator().manual_seed(self.seed)
        noise = torch.rand(x_clean.shape, generator=generator).to(x_clean)
        x_start = self.project(x_clean + (2 * noise - 1) * self.eps, x_clean)
        return self.ascend(x_start, x_clean, question, answer)
