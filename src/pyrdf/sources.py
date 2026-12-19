"""Where a lazy frame's columns come from: a small protocol, four adapters.

A source is anything that names its columns and walks the rows in batches of
NumPy arrays - which is what each adapter makes of what it is given, and what
the wider library this package was cut from makes of a TTree. Nothing is a
dependency: pandas is imported when a frame is made from one and refused by
name if it is missing, and an RNTuple is duck-read - anything with
``readable()`` and ``iterate()`` works, which is what :mod:`pyntuple` has.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from typing import Any, Protocol

import numpy as np

from .errors import UnsupportedFeatureError

__all__ = [
    "Source",
    "Batches",
    "NumpyColumns",
    "PandasFrame",
    "RNTupleRows",
    "from_batches",
    "from_numpy",
    "from_pandas",
    "from_pyntuple",
]

#: Rows per batch when nobody says otherwise: enough to be worth the loop,
#: few enough that a batch of ragged rows stays a small allocation.
STEP = 100_000


class Source(Protocol):
    """The two things a lazy frame asks of wherever its columns come from."""

    def names(self) -> list[str]:
        """Every column the rows hold."""
        ...  # pragma: no cover - the protocol's shape, not its body

    def iterate(self, names: Sequence[str], step: int) -> Iterator[dict[str, Any]]:
        """The named columns, in batches of ``step`` rows, as NumPy arrays."""
        ...  # pragma: no cover


def _sliced(values: Any, lo: int, hi: int) -> Any:
    """One column's rows ``lo`` to ``hi``, plain for a list, sliced for an array."""
    return values[lo:hi] if isinstance(values, np.ndarray) else list(values[lo:hi])


class NumpyColumns:
    """A dict of equal-length arrays (or lists), walked a batch at a time."""

    __slots__ = ("columns",)

    def __init__(self, columns: Mapping[str, Any]) -> None:
        if not columns:
            raise ValueError("a frame's source needs at least one column")
        lengths = {len(np.asarray(values) if not isinstance(values, list) else values)
                   for values in columns.values()}  # fmt: skip
        if len(lengths) != 1:
            raise ValueError(
                "the columns of a frame are all one length, and these are "
                + ", ".join(f"{name}: {len(values)}" for name, values in columns.items())
            )
        self.columns = dict(columns)

    def names(self) -> list[str]:
        return list(self.columns)

    def iterate(self, names: Sequence[str], step: int) -> Iterator[dict[str, Any]]:
        total = len(next(iter(self.columns.values())))
        for lo in range(0, total, step):
            hi = min(lo + step, total)
            yield {name: _sliced(self.columns[name], lo, hi) for name in names}


class PandasFrame:
    """A pandas DataFrame, read a batch at a time without copying it."""

    __slots__ = ("frame",)

    def __init__(self, frame: Any) -> None:
        try:
            import importlib

            importlib.import_module("pandas")  # the frame's type, checked here
        except ImportError:
            raise UnsupportedFeatureError(
                "a frame from a pandas DataFrame needs pandas, which is not installed: "
                "pip install pandas, or make the frame from a dict of NumPy arrays"
            ) from None
        self.frame = frame

    def names(self) -> list[str]:
        return [str(name) for name in self.frame.columns]

    def iterate(self, names: Sequence[str], step: int) -> Iterator[dict[str, Any]]:
        for lo in range(0, len(self.frame), step):
            hi = min(lo + step, len(self.frame))
            yield {name: self.frame[name].to_numpy()[lo:hi] for name in names}


class RNTupleRows:
    """An RNTuple - ``pyntuple``'s, or anything shaped like one - read lazily.

    An RNTuple reads only the clusters a range touches, so a lazy frame over
    one pays for what the columns it asks about actually cost, which is the
    point of the format.
    """

    __slots__ = ("rows",)

    def __init__(self, rows: Any) -> None:
        if not callable(getattr(rows, "iterate", None)):
            raise UnsupportedFeatureError(
                f"a frame's RNTuple source needs an object with readable() and iterate(), "
                f"and this is {type(rows).__name__}; pyntuple.open(...) gives one"
            )
        self.rows = rows

    def names(self) -> list[str]:
        from .record_columns import columns

        return columns(self.rows, self.rows.readable())

    def iterate(self, names: Sequence[str], step: int) -> Iterator[dict[str, Any]]:
        from pyrootfile.rntuple import RNTuple

        from .record_columns import column

        if isinstance(self.rows, RNTuple) and any(name not in self.rows for name in names):
            fields = {name: column(self.rows, name) for name in names}
            for start in range(0, len(self.rows), step):
                stop = min(len(self.rows), start + step)
                yield {name: field.array(start, stop) for name, field in fields.items()}
            return
        yield from self.rows.iterate(list(names), step=step, library="np")


class Batches:
    """Batches already in hand, given as a list of dicts of arrays."""

    __slots__ = ("given",)

    def __init__(self, given: Sequence[Mapping[str, Any]]) -> None:
        if not given:
            raise ValueError("a frame's source needs at least one batch")
        self.given = list(given)

    def names(self) -> list[str]:
        return list(self.given[0])

    def iterate(self, names: Sequence[str], step: int) -> Iterator[dict[str, Any]]:
        for batch in self.given:
            yield {name: batch[name] for name in names}


def from_numpy(columns: Mapping[str, Any]) -> NumpyColumns:
    """A source over a dict of equal-length arrays."""
    return NumpyColumns(columns)


def from_pandas(frame: Any) -> PandasFrame:
    """A source over a pandas DataFrame."""
    return PandasFrame(frame)


def from_pyntuple(ntuple: Any) -> RNTupleRows:
    """A source over an RNTuple: ``pyrdf.from_pyntuple(pyntuple.open(path))``."""
    return RNTupleRows(ntuple)


def from_batches(batches: Sequence[Mapping[str, Any]]) -> Batches:
    """A source over batches already in hand, as a list of dicts of arrays."""
    return Batches(batches)
