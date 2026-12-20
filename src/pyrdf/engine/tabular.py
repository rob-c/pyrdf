"""A frame's entries from columns already read: what a CSV file or an SQLite query gave.

Both are read whole when the frame is made, as ROOT's ``RCsvDS`` reads its
file into memory, and kept as a column of values each - a NumPy array of
numbers, or of Python objects for strings and blobs - with the C++ type the
source says each is. A file named by an ``http://`` or ``https://`` URL is
fetched first, as ROOT's raw-file layer fetches one.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from . import hooks as _hooks
from .sources import SampleInfo, Source

__all__ = ["Columns", "REMOTE", "fetch"]

REMOTE = ("http://", "https://")


def fetch(*args: Any, **kwargs: Any) -> Any:
    return _hooks.remote_fetch(*args, **kwargs)

class Columns(Source):
    """Named columns of equal length, each with its C++ type."""

    #: What ROOT warns of about the data as it reads it, when anything.
    warning: str | None = None

    def __init__(
        self,
        columns: dict[str, Any],
        types: dict[str, str],
        label: str,
        data_source: str | None = None,
    ) -> None:
        self.columns = {name: np.asarray(values) for name, values in columns.items()}
        self.types = dict(types)
        self.label = label
        self.data_source = data_source or label
        self.entries = len(next(iter(self.columns.values()))) if self.columns else 0

    def __len__(self) -> int:
        return self.entries

    def names(self) -> list[str]:
        return list(self.columns)

    def read(self, name: str, start: int, stop: int) -> Any:
        return self.columns[name][start:stop]

    def cxx_type(self, name: str) -> str | None:
        return self.types.get(name)

    def told(
        self, index: int, start: int, stop: int, window: tuple[int, int] | None = None
    ) -> SampleInfo:
        """What a ``DefinePerSample`` function is told of columns in memory is what ROOT
        tells one of a data source: nothing, whichever entries are about to be read."""
        return self.sample(index)

    def spans(self, low: int, high: int, step: int, slots: int) -> list[tuple[int, int]]:
        """With threads ROOT's data sources give each slot a range of the entries, whatever
        a batch is: the entries divided by the slots, and what is left over to the last
        (``RTrivialDS::GetEntryRanges``, and ``RCsvDS``'s and ``RLazyDS``'s the same). Fewer
        entries than slots are the one range that is not empty."""
        each = (high - low) // slots
        if slots == 1 or each == 0:
            return super().spans(low, high, step, slots)
        found = [(low + number * each, low + (number + 1) * each) for number in range(slots)]
        found[-1] = (found[-1][0], high)
        return found

    def describe(self) -> str:
        return self.label


class Cached(Columns):
    """Book the parent loop once, retaining the column objects and the requested labels.

    The source count belongs to the same loop as the column reads. It also gives
    the right number of rows for an empty selection of columns.
    """

    def __init__(self, labels: list[str], data: Any, count: Any,
                 type_of: Callable[[str], str]) -> None:
        super().__init__({}, {}, "a cache of columns in memory", "LazyDS")
        self._labels = dict.fromkeys(labels)
        self._data = data
        self._count = count
        self._type_of = type_of

    def __len__(self) -> int:
        return int(self._count.GetValue())

    def names(self) -> list[str]:
        return list(self._labels)

    def read(self, name: str, start: int, stop: int) -> Any:
        # np.asarray would expand iterable objects and lose variable-length rows.
        values = self._data.GetValue()[name]
        if isinstance(values, tuple):
            return tuple(part[start:stop] for part in values)
        return values[start:stop]

    def cxx_type(self, name: str) -> str | None:
        if name not in self._labels:
            return None
        if name not in self.types:
            self.types[name] = self._type_of(name)
        return self.types[name]
