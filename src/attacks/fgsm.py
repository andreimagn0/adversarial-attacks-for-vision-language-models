"""Fast Gradient Sign Method (Goodfellow et al., 2015) - FGSM

One step of size eps along the sign of the objective's gradient:

    x_adv = clip(x + eps * sign(grad_x L), 0, 1)

``L`` is the objective from :func:`src.attacks.losses.loss_fn` (``+CE`` of the
clean prediction when untargeted, ``-CE`` of the target when targeted), so the
same ascent step serves both modes. Costs one forward/backward pass per image.
"""

from __future__ import annotations

from typing import Any

from torch import Tensor

from .attack import Attack


class FGSM(Attack):
    """Single-step L-inf attack: ``alpha = eps``, ``steps = 1``.

    Args:
        vlm: loaded wrapper from ``src.models.load_model("qwen2.5-vl-3b")``.
        eps: L-inf budget in [0, 1] pixel units.
        mode: ``"untargeted"`` (default) or ``"targeted"``.
    """

    name = "fgsm"

    def __init__(self, vlm: Any, eps: float, mode: str = "untargeted") -> None:
        super().__init__(vlm, eps=eps, alpha=eps, steps=1, mode=mode)

    def run(self, x: Tensor, question: str, answer: str) -> Tensor:
        self.check_input(x)
        self.losses = []
        x_clean = x.detach()
        if self.eps == 0:
            return x_clean.clone()
        grad = self.gradient(x_clean, question, answer)
        return self.project(x_clean + self.eps * grad.sign(), x_clean)
