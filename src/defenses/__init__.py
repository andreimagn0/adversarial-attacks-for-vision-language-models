"""Image preprocessing defenses applied in [0, 1] pixel space."""

from .base import Defense
from .bit_depth import BitDepthDefense
from .gaussian import GaussianBlurDefense
from .jpeg import JPEGDefense

__all__ = ["Defense", "JPEGDefense", "GaussianBlurDefense", "BitDepthDefense"]
