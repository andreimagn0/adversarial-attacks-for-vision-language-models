"""Image preprocessing defenses applied in [0, 1] pixel space."""

from .base import Defense
from .jpeg import JPEGDefense

__all__ = ["Defense", "JPEGDefense"]
