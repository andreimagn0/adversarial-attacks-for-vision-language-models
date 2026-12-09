"""Basic Iterative Method (Kurakin et al., 2016) - BIM, a.k.a. iterative FGSM

Repeated FGSM steps of size alpha, each projected back into the eps-ball
around the clean image and into [0, 1]:

    x_0     = x
    x_{t+1} = clip_{x, eps}(x_t + alpha * sign(grad_x L(x_t)))

``L`` is the objective from :func:`src.attacks.losses.loss_fn` (always to
maximize), so the same ascent step serves both modes. The start is the clean
image (no random start; that is PGD, #17), there is no early stopping, and the
last iterate is returned. Costs ``steps`` forward/backward passes per image.

Defaults follow Kurakin et al.: ``alpha = 1/255`` and
``steps = floor(min(eps*255 + 4, 1.25 * eps*255))``, i.e.

    eps (x/255)   2   4   8
    steps         2   5  10

An ``alpha`` below 1/255 scales the default step count up by ``(1/255) / alpha``
(rounded up), so smaller steps cover as much distance. A larger ``alpha`` keeps
the counts above. An explicit ``steps`` is used as given.

Paredes La Torre et al.'s reference ``bim.py``
(github.com/AlejandroParedesLT/vlm_attacks) uses the same alpha = 1/255 and
the same projection (eps-ball, then [0, 1]), but eps = 16/255, 4000
iterations, and early stopping every 200 iterations on their own evaluator,
keeping the best delta. We keep Kurakin's schedule instead (decided in #16):
4000 iterations of Qwen2.5-VL-3B per image do not fit our MIG compute; with a
1/255 step the eps-ball is saturated after eps*255 steps anyway; and early
stopping on the model's answer would make this a different attack from the
fixed-budget one we compare with FGSM. ``steps`` and ``alpha`` can still be
overridden (``scripts/run_attack.py --steps/--alpha``).
"""

from __future__ import annotations

import math
from typing import Any, Optional

from torch import Tensor

from .attack import Attack

DEFAULT_ALPHA = 1 / 255


def kurakin_steps(eps: float) -> int:
    """Kurakin et al.'s step count ``floor(min(e + 4, 1.25 e))``, ``e = eps*255``.

    At least 1. A small tolerance absorbs float error (``8 / 255 * 255`` is not
    exactly 8).
    """
    e = eps * 255
    return max(1, math.floor(min(e + 4, 1.25 * e) + 1e-6))


class BIM(Attack):
    """Iterative L-inf attack with projection after every step.

    Args:
        vlm: loaded wrapper from ``src.models.load_model("qwen2.5-vl-3b")``.
        eps: L-inf budget in [0, 1] pixel units.
        alpha: step size in the same units. Default ``1/255``.
        steps: number of steps. Default :func:`kurakin_steps` of ``eps``,
            scaled up if ``alpha`` is below ``1/255``.
        mode: ``"untargeted"`` (default) or ``"targeted"``.

    A non-default ``alpha`` changes ``name`` (e.g. ``bim_alpha0.5``): result
    rows have no alpha field, so runs with different step sizes must not share
    a name, or they would resume into, and aggregate as, the same condition.
    """

    name = "bim"

    def __init__(
        self,
        vlm: Any,
        eps: float,
        alpha: float = DEFAULT_ALPHA,
        steps: Optional[int] = None,
        mode: str = "untargeted",
    ) -> None:
        if steps is None and isinstance(eps, (int, float)) and not isinstance(eps, bool):
            steps = kurakin_steps(eps)
            if isinstance(alpha, (int, float)) and 0 < alpha < DEFAULT_ALPHA:
                steps = math.ceil(steps * DEFAULT_ALPHA / alpha)
        super().__init__(vlm, eps=eps, alpha=alpha, steps=steps, mode=mode)
        if not math.isclose(self.alpha, DEFAULT_ALPHA, rel_tol=0, abs_tol=1e-12):
            self.name = f"bim_alpha{self.alpha * 255:g}"

    def run(self, x: Tensor, question: str, answer: str) -> Tensor:
        self.check_input(x)
        self.losses = []
        x_clean = x.detach()
        if self.eps == 0:
            return x_clean.clone()
        x_adv = x_clean.clone()
        for _ in range(self.steps):
            grad = self.gradient(x_adv, question, answer)
            x_adv = self.project(x_adv + self.alpha * grad.sign(), x_clean)
        return x_adv
