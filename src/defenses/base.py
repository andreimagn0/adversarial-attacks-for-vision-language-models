"""Shared image-space contract for preprocessing defenses."""

from typing import Protocol

from torch import Tensor


class Defense(Protocol):
    """Transform floating RGB batches in [0, 1], preserving shape/dtype/device."""

    def defend(self, x: Tensor) -> Tensor:
        """Return a defended image batch without changing the caller's tensor."""
        ...
