"""What the actions of a lazy frame come back as: numbers, arrays, histograms.

Each result keeps the numbers it was computed from - a histogram's counts and
edges, the columns a ``Take`` picked out - and hands them to whichever of
NumPy, pandas and PyTorch is asked for, so a result is data to build on, not a
picture of data. Scalars are plain Python numbers, as NumPy would give them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from pyrootfile.rntuple.convert import convert

__all__ = ["Histogram", "Take", "to_pandas", "to_torch"]


class Histogram:
    """Counts over bins: one axis, or two, as the frame filled them.

    ``counts`` is a flat array over one axis and a rectangle over two, and
    ``edges`` one array per axis, as NumPy's own histogram keeps them.
    """

    __slots__ = ("counts", "edges")

    def __init__(self, counts: np.ndarray, edges: Sequence[np.ndarray]) -> None:
        self.counts = counts
        self.edges = [np.asarray(edge) for edge in edges]

    def __repr__(self) -> str:
        axes = " and ".join(f"{len(edge) - 1} bins" for edge in self.edges)
        return f"<Histogram of {axes} and {int(self.counts.sum())} entries>"

    def to_numpy(self) -> dict[str, Any]:
        """The counts and each edge array, keyed for whoever wants them."""
        return {"counts": self.counts, "edges": self.edges}

    def to_pandas(self) -> Any:
        """A row a bin: where each bin starts, where it ends, and what it holds."""
        import importlib

        pd = importlib.import_module("pandas")
        if len(self.edges) == 1:
            (edge,) = self.edges
            return pd.DataFrame({"left": edge[:-1], "right": edge[1:], "count": self.counts})
        across, up = self.edges
        return pd.DataFrame(
            {
                "left": np.tile(across[:-1], len(up) - 1),
                "right": np.tile(across[1:], len(up) - 1),
                "bottom": np.repeat(up[:-1], len(across) - 1),
                "top": np.repeat(up[1:], len(across) - 1),
                "count": self.counts.ravel(),
            }
        )  # fmt: skip

    def to_torch(self) -> dict[str, Any]:
        """The counts and the edges as tensors, in a dict."""
        torch = _torch()
        return {"counts": torch.from_numpy(self.counts),
                "edges": [torch.from_numpy(edge) for edge in self.edges]}  # fmt: skip


class Take:
    """The columns a ``Take`` picked out, over the rows that were left."""

    __slots__ = ("columns",)

    def __init__(self, columns: Mapping[str, Any]) -> None:
        self.columns = dict(columns)

    def to_numpy(self) -> dict[str, Any]:
        return dict(self.columns)

    def to_pandas(self) -> Any:
        return convert(self.columns, "pd")

    def to_torch(self) -> dict[str, Any]:
        return dict(convert(self.columns, "pt"))


def _torch() -> Any:
    """PyTorch, imported the first time a result is asked for as tensors."""
    try:
        import torch
    except ImportError:
        from .errors import UnsupportedFeatureError

        raise UnsupportedFeatureError(
            "a result as PyTorch tensors needs torch, which is not installed: "
            "pip install torch, or take the result as NumPy arrays"
        ) from None
    return torch


def to_pandas(columns: Mapping[str, Any]) -> Any:
    """Any mapping of columns as a pandas DataFrame, as the frame's export does."""
    return convert(columns, "pd")


def to_torch(columns: Mapping[str, Any]) -> dict[str, Any]:
    """Any mapping of columns as PyTorch tensors, as the frame's export does."""
    return dict(convert(columns, "pt"))
