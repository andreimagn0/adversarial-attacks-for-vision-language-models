"""Expectation over Transformation (EOT) PGD (Athalye et al., 2018) for #28.

Random resizing and padding draws a new transform on every call, so the
gradient of one draw says little about the next. ``EOTPGD`` is
:class:`src.attacks.PGD` whose gradient at each step is the mean of
``eot_samples`` gradients, each through a fresh draw of the defense:

    g_t = (1/k) * sum_i grad_x L(defense_i(x_t)),   x_{t+1} = clip(x_t + alpha * sign(g_t))

Each sample is one :func:`src.attacks.losses.loss_fn` call with the defense in
its forward pass, so checkpointing and the defense output checks are the same
as in every other attack. ``losses`` holds one value per step: the mean over
its samples.

Gaussian blur is deterministic and differentiable, so it is attacked through
its real gradient in the forward pass with ``eot_samples = 1`` (the default for
deterministic defenses). Asking for more samples of a deterministic defense is
refused, since every sample would be identical.

Reproducibility: the attack holds its own copy of the defense, so the caller's
defense object and its RNG are never advanced. The copy's random defenses are
reseeded at the start of every :meth:`EOTPGD.run` and :meth:`EOTPGD.label`, so
a result does not depend on which images ran before or on whether ``label`` was
called first, and a resumed run repeats it. As with PGD's random start, every
image therefore sees the same sequence of draws. ``label`` labels the first
draw of that sequence.

The draws are seeded with :func:`eot_seed`, a hash of the attack ``seed``, not
the seed itself. A runner that seeds the evaluation defense with the same run
seed would otherwise score ``x_adv`` on exactly the attack's first sample,
rather than on a draw the attack has not seen.

As in :class:`src.attacks.BPDAPGD`, ``name`` stays ``"pgd"``: result rows tell
adaptive runs apart by ``adaptive=True`` and the defense fields. With
``defense="random_resize_pad"``, ``adaptive=True`` means this attack. Gaussian
blur can run here with one sample, which is the same computation as
``PGD(defense=blur)``; JPEG and bit depth go through BPDA instead.
"""

from __future__ import annotations

import copy
import hashlib
from typing import Any, Optional, Sequence

import torch
from torch import Tensor

from .attack import _nested_defenses, check_defense
from .pgd import DEFAULT_STEPS, PGD

DEFAULT_EOT_SAMPLES = 5  # k for random defenses (#28 compute budget)


def eot_seed(seed: int, index: int = 0) -> int:
    """Seed for the draws of the ``index``-th random defense of an attack with ``seed``.

    A 32-bit hash (torch's CPU generator only uses the low 32 bits of a
    seed), so it does not coincide with the small seeds a runner gives its own
    (evaluation) defenses: for attack seeds 0 to 9999 it is never below 10**4.
    """
    digest = hashlib.sha256(f"eot/{seed}/{index}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


def _random_defenses(defense: Any) -> list[Any]:
    """Every defense in ``defense`` (itself included) that draws at random."""
    return [d for d, _ in _nested_defenses(defense) if callable(getattr(d, "reset_seed", None))]


class EOTPGD(PGD):
    """PGD whose gradient averages ``eot_samples`` draws of a random defense (#28).

    Args:
        vlm, eps, alpha, steps, mode, seed: as in :class:`src.attacks.PGD`
            (default 20 steps, ``alpha = 2.5 * eps / steps``). ``seed`` seeds
            the random start, and the defense's draws via :func:`eot_seed`.
        defense: a differentiable defense, random (random resize/pad) or
            deterministic (Gaussian blur). JPEG and bit depth detach their
            output: use :class:`src.attacks.BPDAPGD` for those.
        eot_samples: draws averaged per step. Default 5 for a random defense
            and 1 for a deterministic one, which must use 1.

    Example: ``EOTPGD(vlm, eps=8/255, steps=10, defense=RandomResizePadDefense(),
    seed=0)`` costs ``10 * 5`` forward/backward passes per image.
    """

    random_defenses = True

    def __init__(
        self,
        vlm: Any,
        eps: float,
        alpha: Optional[float] = None,
        steps: int = DEFAULT_STEPS,
        mode: str = "untargeted",
        seed: int = 0,
        *,
        defense: Any,
        eot_samples: Optional[int] = None,
    ) -> None:
        if defense is None:
            raise TypeError("EOTPGD needs a defense; use PGD for the undefended model")
        if any(getattr(d, "gradient", None) is not None for d, _ in _nested_defenses(defense)):
            raise TypeError(
                "EOTPGD attacks a defense through its real gradient; pass the raw "
                "defense, and use BPDAPGD for JPEG or bit depth"
            )
        # Before the eot_samples checks, so JPEG is told to use BPDA.
        check_defense(defense, allow_random=True)
        is_random = bool(_random_defenses(defense))
        if eot_samples is None:
            eot_samples = DEFAULT_EOT_SAMPLES if is_random else 1
        if isinstance(eot_samples, bool) or not isinstance(eot_samples, int) or eot_samples < 1:
            raise ValueError(f"eot_samples must be an integer >= 1, got {eot_samples!r}")
        if not is_random and eot_samples != 1:
            raise ValueError(
                f"{type(defense).__name__} is deterministic, so its {eot_samples} "
                "samples would be identical; use eot_samples=1"
            )
        # A private copy: reseeding it never advances the caller's defense RNG.
        super().__init__(
            vlm, eps, alpha=alpha, steps=steps, mode=mode, seed=seed,
            defense=copy.deepcopy(defense),
        )
        self.eot_samples = eot_samples
        self._reseed()

    def _reseed(self) -> None:
        """Restart every random defense's draws from :func:`eot_seed`.

        A defense with a ``seed`` attribute is given the seed that drives it,
        so :meth:`config` records the draws that were actually used.
        """
        for index, d in enumerate(_random_defenses(self.defense)):
            seed = eot_seed(self.seed, index)
            if hasattr(d, "seed"):
                d.seed = seed
            d.reset_seed(seed)

    def config(self) -> dict[str, Any]:
        config = super().config()
        config["params"]["eot_samples"] = self.eot_samples
        return config

    def label(
        self,
        x: Tensor,
        question: str,
        human_answers: Optional[Sequence[str]] = None,
    ) -> str:
        """As :meth:`Attack.label`, on the first draw of a random defense."""
        self._reseed()
        return super().label(x, question, human_answers)

    def run(self, x: Tensor, question: str, answer: str) -> Tensor:
        self._reseed()
        return super().run(x, question, answer)

    def gradient(self, x: Tensor, question: str, answer: str) -> Tensor:
        """Mean gradient over ``eot_samples`` draws; logs their mean loss."""
        start = len(self.losses)
        total = torch.zeros_like(x, dtype=torch.promote_types(x.dtype, torch.float32))
        for _ in range(self.eot_samples):
            total += super().gradient(x, question, answer)
        samples = self.losses[start:]
        del self.losses[start:]
        self.losses.append(sum(samples) / len(samples))
        return (total / self.eot_samples).to(dtype=x.dtype)

    def __repr__(self) -> str:
        return super().__repr__()[:-1] + f", eot_samples={self.eot_samples})"
