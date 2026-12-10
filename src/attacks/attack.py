"""Shared L-inf attack interface for the gradient attacks on Qwen (#15-#17).

Every attack is constructed with the loaded VLM wrapper and the shared budget
parameters, then crafts one image at a time with ``run``::

    from src.attacks import FGSM
    from src.models import load_model

    vlm = load_model("qwen2.5-vl-3b")
    attack = FGSM(vlm, eps=8 / 255)                      # untargeted by default
    answer = attack.label(x, question, human_answers)   # once per example
    x_adv = attack.run(x, question, answer)

Contract (#12): ``x`` is a float tensor ``(1, 3, H, W)`` in [0, 1] pixel space,
H and W multiples of 28 (336x336 for the canonical image). ``eps`` and ``alpha``
are in the same [0, 1] units, e.g. ``8 / 255``. ``run`` returns a detached
tensor with ``x``'s shape, dtype and device, with ``||x_adv - x||_inf <= eps``
and values in [0, 1]. The input is never modified.

Sign convention: :func:`src.attacks.losses.loss_fn` returns an objective to
**maximize** in both modes, so every attack ascends (``x + alpha * sign(grad)``)
and none of them branch on ``mode``. ``mode`` only selects the loss and the
label (see :meth:`Attack.label`).

Adaptive attacks can pass an optional ``defense`` callable (such as
:class:`src.attacks.bpda.BPDADefense` for #27 or a differentiable defense for
#28) so gradients flow through the preprocessing step inside :func:`loss_fn`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional, Sequence

import torch
from torch import Tensor

from .losses import MODES, TARGET_STRING, loss_fn, untargeted_label


def describe_defense(defense: Any) -> dict[str, Any]:
    """JSON-ready ``{"name", "params"}`` for a defense, for :meth:`Attack.config`.

    Uses the defense's own ``describe()`` if it has one (wrappers such as
    ``BPDADefense`` do); otherwise its class name and public scalar attributes,
    e.g. ``{"name": "JPEGDefense", "params": {"quality": 75}}``.
    """
    describe = getattr(defense, "describe", None)
    if callable(describe):
        return describe()
    params: dict[str, Any] = {}
    for key, value in getattr(defense, "__dict__", {}).items():
        if key.startswith("_"):
            continue
        if isinstance(value, tuple):
            value = list(value)
        if isinstance(value, (bool, int, float, str)) or (
            isinstance(value, list)
            and all(isinstance(v, (bool, int, float, str)) for v in value)
        ):
            params[key] = value
    return {"name": type(defense).__name__, "params": params}


class Attack(ABC):
    """Base class: shared parameters, gradient, projection and logging.

    Args:
        vlm: loaded wrapper from ``src.models.load_model("qwen2.5-vl-3b")``.
            Its model must be frozen (``load_model`` already does this).
        eps: L-inf budget in [0, 1] pixel units, e.g. ``8 / 255``.
        alpha: step size in the same units. Defaults to ``eps`` (one full step).
        steps: number of gradient steps, at least 1.
        mode: ``"untargeted"`` or ``"targeted"``.
        defense: optional callable applied to the image inside :func:`loss_fn`,
            before the model's preprocessing. It must keep a gradient path to
            the image: wrap JPEG or bit-depth reduction in
            :class:`src.attacks.bpda.BPDADefense`. Recorded in :meth:`config`.

    Subclasses set ``name`` (the ``attack`` value in the results JSONL) and
    implement :meth:`run`. After each ``run``, ``losses`` holds the objective
    value at every gradient evaluation, for debugging and loss curves (#16, #17).
    """

    name: str = ""

    def __init__(
        self,
        vlm: Any,
        eps: float,
        alpha: Optional[float] = None,
        steps: int = 1,
        mode: str = "untargeted",
        defense: Optional[Any] = None,
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not 0 <= eps <= 1:
            raise ValueError(f"eps must be a number in [0, 1] (e.g. 8/255), got {eps!r}")
        alpha = eps if alpha is None else alpha
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not 0 <= alpha <= 1:
            raise ValueError(f"alpha must be a number in [0, 1], got {alpha!r}")
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
            raise ValueError(f"steps must be an integer >= 1, got {steps!r}")
        self.vlm = vlm
        self.eps = float(eps)
        self.alpha = float(alpha)
        self.steps = steps
        self.mode = mode
        self.defense = defense
        self.losses: list[float] = []

    @abstractmethod
    def run(self, x: Tensor, question: str, answer: str) -> Tensor:
        """Return the adversarial image for ``x``; see the module docstring.

        ``answer`` is the label from :meth:`label`: the model's clean
        prediction (untargeted) or the target string (targeted).
        """

    def label(
        self,
        x: Tensor,
        question: str,
        human_answers: Optional[Sequence[str]] = None,
    ) -> str:
        """The ``answer`` to pass to :meth:`run` for this attack's mode.

        Targeted: :data:`TARGET_STRING`. Untargeted: the model's raw clean
        prediction on ``x`` (:func:`untargeted_label`), falling back to the
        most common human answer if the prediction is empty. With a
        ``defense``, the prediction is on the defended clean image, i.e. what
        the defended model answers. Call once per example, before ``run``.
        """
        if self.mode == "targeted":
            return TARGET_STRING
        if self.defense is not None:
            with torch.no_grad():
                x = self.defense(x.detach())
        return untargeted_label(self.vlm, x, question, human_answers)

    def config(self) -> dict[str, Any]:
        """``{name, eps, steps, params}``, as the experiment runner (#24) expects."""
        params: dict[str, Any] = {"alpha": self.alpha, "mode": self.mode}
        if self.defense is not None:
            params["defense"] = describe_defense(self.defense)
        return {
            "name": self.name,
            "eps": self.eps,
            "steps": self.steps,
            "params": params,
        }

    # Helpers for subclasses -------------------------------------------------

    def gradient(self, x: Tensor, question: str, answer: str) -> Tensor:
        """Gradient of the objective (to maximize) at ``x``; logs the loss."""
        kwargs = {"defense": self.defense} if self.defense is not None else {}
        loss, grad = loss_fn(
            self.vlm.model,
            self.vlm.processor,
            x.detach().clone().requires_grad_(True),
            question,
            answer,
            self.mode,
            **kwargs,
        )
        self.losses.append(loss)
        return grad

    def project(self, x_adv: Tensor, x: Tensor) -> Tensor:
        """Clip ``x_adv`` into the eps-ball around ``x`` and into [0, 1].

        The result is detached, so it carries no autograd history.
        """
        x_adv = torch.max(torch.min(x_adv, x + self.eps), x - self.eps)
        return x_adv.clamp(0.0, 1.0).detach()

    def ascend(
        self, x_start: Tensor, x_clean: Tensor, question: str, answer: str
    ) -> Tensor:
        """``steps`` signed-gradient steps from ``x_start``, projected after each."""
        x_adv = x_start
        for _ in range(self.steps):
            grad = self.gradient(x_adv, question, answer)
            x_adv = self.project(x_adv + self.alpha * grad.sign(), x_clean)
        return x_adv

    @staticmethod
    def check_input(x: Tensor) -> None:
        """Validate the #12 pixel-space contract before any model call."""
        if not isinstance(x, Tensor):
            raise TypeError(f"x must be a torch.Tensor, got {type(x).__name__}")
        if x.ndim != 4 or x.shape[0] != 1 or x.shape[1] != 3:
            raise ValueError(f"expected x of shape (1, 3, H, W), got {tuple(x.shape)}")
        if not x.is_floating_point():
            raise TypeError(f"expected floating x in [0, 1], got {x.dtype}")
        low, high = x.detach().aminmax()
        if not (low.item() >= 0 and high.item() <= 1):  # also rejects NaN
            raise ValueError("x values must be finite and in [0, 1]")

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(eps={self.eps * 255:g}/255, "
            f"alpha={self.alpha * 255:g}/255, steps={self.steps}, mode={self.mode!r}"
            + (f", defense={describe_defense(self.defense)}" if self.defense is not None else "")
            + ")"
        )
