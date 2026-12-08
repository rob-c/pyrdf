"""What a lazy frame refuses with, and the package's one refusal of its own."""

from __future__ import annotations

__all__ = ["UnsupportedFeatureError"]


class UnsupportedFeatureError(NotImplementedError):
    """Something this frame will not do, said by name with what to do instead."""
