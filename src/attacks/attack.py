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

Adaptive attacks can pass an optional ``defense`` (such as
:class:`src.attacks.bpda.BPDADefense` around JPEG or bit depth for #27, or a
deterministic differentiable defense like Gaussian blur) so gradients flow
through the preprocessing step inside :func:`loss_fn`. Random defenses are
refused (:func:`check_defense`) except by attacks that set
``random_defenses = True``: :class:`src.attacks.eot.EOTPGD` (#28), which
averages the gradient over several draws.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import inspect
from typing import Any, Optional, Sequence

import torch
from torch import Tensor

from .losses import MODES, TARGET_STRING, loss_fn, untargeted_label


_SCALARS = (bool, int, float, str, type(None))


def _is_defense(value: Any) -> bool:
    return callable(getattr(value, "defend", None))


def _defense_class(defense: Any) -> str:
    return type(getattr(defense, "__self__", defense)).__name__


def describe_defense(defense: Any) -> dict[str, Any]:
    """``{"name", "params"}`` for a defense, in the #24 runner's condition format.

    Uses the defense's own ``describe()`` if it has one (``BPDADefense``
    describes the defense it wraps). Otherwise ``name`` is the defense's runner
    name (the ``defense`` field of result rows) and ``params`` its constructor
    arguments, read back from attributes of the same name, e.g.
    ``{"name": "jpeg", "params": {"quality": 75}}``.

    Raises ``TypeError`` rather than give two different defenses the same
    description: if a constructor argument has no matching attribute, or its
    value is not a scalar, a list of scalars, or another defense.
    """
    describe = getattr(defense, "describe", None)
    if callable(describe):
        return describe()
    if not _is_defense(defense):
        raise TypeError(f"defense must have a defend(x) method, got {defense!r}")
    params: dict[str, Any] = {}
    signature = inspect.signature(type(defense).__init__)
    for key, parameter in list(signature.parameters.items())[1:]:
        if parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
            continue
        if not hasattr(defense, key):
            raise TypeError(
                f"cannot record {type(defense).__name__}({key}=...): no attribute "
                f"{key!r}; give the defense a describe() method"
            )
        value = getattr(defense, key)
        if isinstance(value, tuple):
            value = list(value)
        if isinstance(value, _SCALARS) or (
            isinstance(value, list) and all(isinstance(v, _SCALARS) for v in value)
        ):
            params[key] = value
        elif _is_defense(value):
            params[key] = describe_defense(value)
        else:
            raise TypeError(
                f"cannot record {type(defense).__name__}.{key} "
                f"({type(value).__name__}); give the defense a describe() method"
            )
    return {"name": getattr(defense, "name", type(defense).__name__), "params": params}


def _nested_defenses(defense: Any, under_bpda: bool = False):
    """Yield ``(d, under_bpda)`` for ``defense`` and every defense it holds."""
    yield defense, under_bpda
    inside = under_bpda or getattr(defense, "gradient", None) == "bpda"
    for value in getattr(defense, "__dict__", {}).values():
        if _is_defense(value):
            yield from _nested_defenses(value, inside)


def check_defense(defense: Any, *, allow_random: bool = False) -> None:
    """Refuse a defense the gradient attacks cannot use or record correctly.

    Walks the defense and every defense it holds:

    - each must have a ``defend(x)`` method;
    - random defenses (those with ``reset_seed``, e.g. random resize/pad) are
      refused unless ``allow_random``: their draws need Expectation over
      Transformation (:class:`src.attacks.eot.EOTPGD`, #28);
    - defenses marked ``differentiable = False`` (JPEG, bit depth) are refused
      unless they sit inside :class:`src.attacks.bpda.BPDADefense`, and ones
      marked ``differentiable = True`` are refused inside it;
    - the defense must be describable (:func:`describe_defense`).
    """

    for d, under_bpda in _nested_defenses(defense):
        if not _is_defense(d):
            raise TypeError(f"defense must have a defend(x) method, got {type(d).__name__}")
        if not allow_random and callable(getattr(d, "reset_seed", None)):
            raise ValueError(
                f"{type(d).__name__} is random; random defenses need EOT "
                "(EOTPGD, #28), not this defense hook"
            )
        differentiable = getattr(d, "differentiable", None)
        if not under_bpda and differentiable is False:
            raise ValueError(
                f"{type(d).__name__} detaches its output, so no gradient reaches "
                "the image; wrap it in BPDADefense (or use BPDAPGD)"
            )
        if under_bpda and differentiable is True:
            raise ValueError(
                f"{type(d).__name__} is differentiable; attack it through its "
                "real gradient instead of BPDA"
            )
    describe_defense(defense)


class Attack(ABC):
    """Base class: shared parameters, gradient, projection and logging.

    Args:
        vlm: loaded wrapper from ``src.models.load_model("qwen2.5-vl-3b")``.
            Its model must be frozen (``load_model`` already does this).
        eps: L-inf budget in [0, 1] pixel units, e.g. ``8 / 255``.
        alpha: step size in the same units. Defaults to ``eps`` (one full step).
        steps: number of gradient steps, at least 1.
        mode: ``"untargeted"`` or ``"targeted"``.
        defense: optional defense (an object with ``defend(x)``) applied to the
            image inside :func:`loss_fn`, before the model's preprocessing.
            Checked by :func:`check_defense` when the attack is built: JPEG and
            bit depth must be wrapped in :class:`src.attacks.bpda.BPDADefense`,
            and random defenses are refused unless the class sets
            ``random_defenses = True`` (EOT, #28). Recorded in :meth:`config`.

    Subclasses set ``name`` (the ``attack`` value in the results JSONL) and
    implement :meth:`run`. After each ``run``, ``losses`` holds the objective
    value at every gradient evaluation, for debugging and loss curves (#16, #17).
    """

    name: str = ""
    # Whether check_defense lets random defenses through (only EOTPGD, #28).
    random_defenses: bool = False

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
        if defense is not None:
            check_defense(defense, allow_random=self.random_defenses)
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
                x = self.defense.defend(x.detach())
        return untargeted_label(self.vlm, x, question, human_answers)

    def config(self) -> dict[str, Any]:
        """``{name, eps, steps, params}``, as the experiment runner (#24) expects."""
        params: dict[str, Any] = {"alpha": self.alpha, "mode": self.mode}
        if self.defense is not None:
            params["defense"] = describe_defense(self.defense)
            # e.g. "bpda": the gradient is an approximation, at any nesting depth
            gradients = sorted({
                getattr(d, "gradient") for d, _ in _nested_defenses(self.defense)
                if getattr(d, "gradient", None) is not None
            })
            if gradients:
                params["defense_gradient"] = "+".join(gradients)
        return {
            "name": self.name,
            "eps": self.eps,
            "steps": self.steps,
            "params": params,
        }

    # Helpers for subclasses -------------------------------------------------

    def gradient(self, x: Tensor, question: str, answer: str) -> Tensor:
        """Gradient of the objective (to maximize) at ``x``; logs the loss."""
        kwargs = {"defense": self.defense.defend} if self.defense is not None else {}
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
            + (f", defense={self.defense!r}" if self.defense is not None else "")
            + ")"
        )
