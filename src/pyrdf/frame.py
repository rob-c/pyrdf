"""A lazy frame: columns defined and rows filtered as they are read, once.

This is the standalone half of a data frame - the part that is a frame,
rather than the part that is ROOT. A source names its columns and walks its
rows in batches; a frame defines new columns from old ones, filters rows by a
mask, and acts on what is left - counting, summing, histogramming - reading
the source once, in batches, and only the columns it needs. ROOT's formula
strings belong to the wider library this was cut from; here a definition or a
filter is a callable that takes the batch and gives a column or a mask, which
is what a compiled expression becomes anyway.

    >>> frame = RDataFrame.from_numpy({"pt": pt, "eta": eta})     # doctest: +SKIP
    >>> frame.Filter(lambda d: d["pt"] > 10).Count()             # doctest: +SKIP
    417
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from .errors import UnsupportedFeatureError
from .results import Histogram, Take
from .sources import STEP, NumpyColumns, Source

__all__ = ["RDataFrame"]


class RDataFrame:
    """Rows that are read once, through definitions and filters, into results."""

    __slots__ = ("_source", "_defines", "_filters")

    def __init__(self, source: Source) -> None:
        self._source = source
        self._defines: dict[str, Callable[[dict[str, Any]], Any]] = {}
        self._filters: list[Callable[[dict[str, Any]], Any]] = []

    # -- the constructors ----------------------------------------------------

    @classmethod
    def from_numpy(cls, columns: Mapping[str, Any]) -> RDataFrame:
        """A frame over a dict of equal-length arrays (or lists)."""
        return cls(NumpyColumns(columns))

    @classmethod
    def from_pandas(cls, frame: Any) -> RDataFrame:
        """A frame over a pandas DataFrame."""
        from .sources import PandasFrame

        return cls(PandasFrame(frame))

    @classmethod
    def from_pyntuple(cls, ntuple: Any) -> RDataFrame:
        """A frame over an RNTuple: ``RDataFrame.from_pyntuple(pyntuple.open(path))``."""
        from .sources import RNTupleRows

        return cls(RNTupleRows(ntuple))

    @classmethod
    def from_batches(cls, batches: Sequence[Mapping[str, Any]]) -> RDataFrame:
        """A frame over batches already in hand, as a list of dicts of arrays."""
        from .sources import Batches

        return cls(Batches(batches))

    # -- the lazy graph ------------------------------------------------------

    def _branch(self) -> RDataFrame:
        """A frame with this one's source, definitions and filters, ready to differ.

        A definition or a filter does not change the frame it is made from:
        each call hands back a frame of its own, as ROOT's own nodes do.
        """
        made = RDataFrame.__new__(RDataFrame)
        made._source = self._source
        made._defines = dict(self._defines)
        made._filters = list(self._filters)
        return made

    def Define(self, name: str, call: Callable[[dict[str, Any]], Any]) -> RDataFrame:
        """A new column, from a callable that takes the batch and gives the column.

        A later definition sees an earlier one, and nothing is computed until
        an action reads the rows.
        """
        if isinstance(call, str):
            raise UnsupportedFeatureError(
                f"the definition of {name!r} is a formula string, and the ROOT expression "
                "language belongs to the wider library this frame was cut from: give a "
                "callable instead - lambda d: d['pt'] * d['pt'] is what \"pt*pt\" compiles to"
            )
        made = self._branch()
        made._defines[name] = call
        return made

    def Filter(self, call: Callable[[dict[str, Any]], Any]) -> RDataFrame:
        """Keep the rows whose value is true, given a callable over the batch."""
        if isinstance(call, str):
            raise UnsupportedFeatureError(
                "a filter's formula string belongs to the wider library this frame was "
                "cut from: give a callable instead - lambda d: d['pt'] > 10 is what "
                "\"pt > 10\" compiles to"
            )
        made = self._branch()
        made._filters.append(call)
        return made

    def ColumnNames(self) -> list[str]:
        """Every column there is: the source's, and this frame's own definitions."""
        return [*self._source.names(), *self._defines]

    # -- one pass, every action fed from it ---------------------------------

    def _batches(
        self, names: Sequence[str], step: int = STEP
    ) -> Any:
        """The batches as the graph leaves them: defined, then filtered."""
        for batch in self._source.iterate(self._source.names(), step):
            for name, call in self._defines.items():
                batch[name] = call(batch)
            for call in self._filters:
                batch = _masked(batch, call(batch))
                if not batch:
                    break  # every row went: nothing later in this batch matters
            if batch:
                yield {name: batch[name] for name in names if name in batch}

    def _reduce(
        self, names: Sequence[str], first: Any, join: Callable[[Any, Any], Any]
    ) -> Any:
        """Fold ``join`` over the batches' columns, starting from ``first``."""
        for batch in self._batches(names):
            first = join(first, batch)
        return first

    def Count(self) -> int:
        """How many rows the filters left."""
        counted = self._source.names()[0]
        return int(self._reduce(
            [counted], 0, lambda total, batch: total + len(batch[counted])
        ))  # fmt: skip

    def Sum(self, column: str) -> float:
        """The total of one column's rows."""
        return float(
            self._reduce([column], 0.0, lambda total, batch: total + np.sum(batch[column]))
        )

    def Mean(self, column: str) -> float:
        """The mean of one column's rows, weighted by the batch sizes."""
        total, count = self._reduce(
            [column],
            (0.0, 0),
            lambda both, batch: (both[0] + np.sum(batch[column]), both[1] + len(batch[column])),
        )
        if not count:
            raise ValueError(f"column {column!r} has no rows to take the mean of")
        return float(total / count)

    def Std(self, column: str) -> float:
        """The standard deviation of one column's rows, as NumPy keeps it."""
        pieces = self._reduce([column], [], lambda kept, batch: [*kept, batch[column]])
        if not pieces:
            raise ValueError(f"column {column!r} has no rows to take the spread of")
        return float(np.std(np.concatenate(pieces)))

    def Min(self, column: str) -> float:
        """The least of one column's rows."""
        found = self._reduce([column], None, lambda kept, batch: _least(kept, batch, column, min))
        return _one(found, f"column {column!r} has no rows to take the least of")

    def Max(self, column: str) -> float:
        """The greatest of one column's rows."""
        found = self._reduce([column], None, lambda kept, batch: _least(kept, batch, column, max))
        return _one(found, f"column {column!r} has no rows to take the greatest of")

    def Take(self, names: Sequence[str] | None = None) -> Take:
        """The columns as arrays, over the rows the filters left."""
        wanted = list(names) if names is not None else self.ColumnNames()
        taken = self._reduce(wanted, {}, lambda kept, batch: _gathered(kept, batch, wanted))
        if set(wanted) - set(taken):
            raise ValueError(
                f"there is no column "
                f"{', '.join(sorted(set(wanted) - set(taken)))} to take; there is "
                f"{', '.join(self.ColumnNames())}"
            )
        return Take(taken)

    def Histogram1D(
        self, column: str, bins: int = 20, range: tuple[float, float] | None = None
    ) -> Histogram:
        """One column's rows counted into ``bins`` bins, as NumPy histograms them.

        With no ``range``, the bins are made from the rows themselves, which
        reads the column once more; with one, the counting is a single lazy
        pass over the batches.
        """
        if range is None:
            counts, edges = np.histogram(self.to_numpy([column])[column], bins=bins)
            return Histogram(counts, [edges])
        edges = np.linspace(range[0], range[1], bins + 1)
        counts = self._reduce(
            [column], np.zeros(bins, dtype=np.int64), _counter(column, edges)
        )
        return Histogram(counts, [edges])

    def Histogram2D(
        self,
        across: str,
        up: str,
        bins: tuple[int, int] | int = (20, 20),
        range: tuple[tuple[float, float], tuple[float, float]] | None = None,
    ) -> Histogram:
        """Two columns' rows counted into a grid of bins, axis by axis."""
        wide, high = bins if isinstance(bins, tuple) else (bins, bins)
        spans = range or ((0.0, 1.0), (0.0, 1.0))
        across_edges = np.linspace(spans[0][0], spans[0][1], wide + 1)
        up_edges = np.linspace(spans[1][0], spans[1][1], high + 1)
        counts = self._reduce(
            [across, up],
            np.zeros((high, wide), dtype=np.int64),
            _grid(across, up, across_edges, up_edges),
        )
        return Histogram(counts, [across_edges, up_edges])

    # -- the whole frame, as another library's table --------------------------

    def to_numpy(self, names: Sequence[str] | None = None) -> dict[str, Any]:
        """The frame's columns as arrays, over the rows the filters left."""
        return dict(self.Take(names).to_numpy())

    def to_pandas(self, names: Sequence[str] | None = None) -> Any:
        """The frame as a pandas DataFrame."""
        return self.Take(names).to_pandas()

    def to_torch(self, names: Sequence[str] | None = None) -> dict[str, Any]:
        """The frame's columns as PyTorch tensors."""
        return self.Take(names).to_torch()


def _picked(values: Any, keep: Any) -> Any:
    """A plain list's rows where the mask is true: lists cannot be indexed by one."""
    return [row for row, yes in zip(values, keep, strict=True) if yes]


def _masked(batch: dict[str, Any], mask: Any) -> dict[str, Any]:
    """The batch's rows where the mask is true, whatever shape the mask came in.

    A column can be an array or a plain list - strings and objects stay lists
    - so the array is indexed by the mask and the list picked out of it. A
    mask that keeps nothing leaves no batch at all, not an empty one.
    """
    keep = (
        mask if isinstance(mask, np.ndarray) and mask.dtype == bool else [bool(one) for one in mask]
    )  # fmt: skip
    kept = {
        name: values[keep] if isinstance(values, np.ndarray) else _picked(values, keep)
        for name, values in batch.items()
    }  # fmt: skip
    first = next(iter(kept.values()), None)
    return kept if first is None or len(first) else {}


def _least(kept: Any, batch: dict[str, Any], column: str, pick: Any) -> Any:
    """The least - or the greatest - of what has been seen and what is here."""
    found = float(pick(batch[column]))
    return pick(kept, found) if kept is not None else found


def _one(found: Any, message: str) -> float:
    """A number that has to be there, with the sentence that says why not."""
    if found is None:
        raise ValueError(message)
    return float(found)


def _gathered(kept: dict[str, Any], batch: dict[str, Any], wanted: Sequence[str]) -> dict[str, Any]:
    """One batch's columns added to the take, column by column."""
    for name in wanted:
        if name in batch:
            held = kept.get(name)
            kept[name] = batch[name] if held is None else _joined(held, batch[name])
    return kept


def _joined(before: Any, after: Any) -> Any:
    """Two pieces of one column, one array, or a plain list if the values are."""
    if isinstance(before, np.ndarray) and isinstance(after, np.ndarray):
        return np.concatenate([before, after])
    return [*before, *after]


def _counter(column: str, edges: np.ndarray) -> Any:
    """One batch's rows added into the bins the edges make."""
    def add(counts: np.ndarray, batch: dict[str, Any]) -> np.ndarray:
        return counts + np.histogram(batch[column], bins=edges)[0]

    return add


def _grid(across: str, up: str, across_edges: np.ndarray, up_edges: np.ndarray) -> Any:
    """One batch's rows added into the grid the two axes make."""
    def add(counts: np.ndarray, batch: dict[str, Any]) -> np.ndarray:
        return counts + np.histogram2d(
            batch[up], batch[across], bins=(up_edges, across_edges)
        )[0]  # fmt: skip

    return add
