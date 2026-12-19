"""``Snapshot``: the entries that reach a node, and the columns asked for, written to a file.

What ROOT's ``Snapshot`` writes, this writes with :func:`xrdroot.create` - or
:func:`xrdroot.update`, for ``mode="UPDATE"`` - as a ``TTree`` or, with
``rntuple=True``, an RNTuple: a column per column, numbers as numbers,
collections as rows of their own length, strings as strings. Each batch is
written as the loop comes to it, in the order of the entries, so a snapshot
far larger than memory costs one batch of it; the columns are declared from
the first batch that has anything in it.

If the loop fails the file is abandoned rather than closed, which leaves the
place it was going as it was: no file is better than half of one.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from pyrootfile.jagged import take
from pyrootfile.rntuple.writer import spec_of as field_of

from . import hooks as _hooks
from .actions import Action
from .graph import Definition, Selector
from .hooks import create_root as create
from .hooks import tree_spec_of as column_of
from .hooks import update_root as update
from .hooks import vector_branch as Vector
from .values import Objects

if TYPE_CHECKING:
    from .loop import Batch

__all__ = ["Snapshot", "MODES"]

#: The :mod:`array` code of each number a ``std::vector`` branch holds, by NumPy's name.
VECTOR_CODES = {
    "int8": "b",
    "uint8": "B",
    "int16": "h",
    "uint16": "H",
    "int32": "i",
    "uint32": "I",
    "int64": "q",
    "uint64": "Q",
    "float32": "f",
    "float64": "d",
    "bool": "?",
}

#: What ``mode`` may be, as ROOT's ``RSnapshotOptions::fMode`` spells it.
MODES = ("RECREATE", "UPDATE")


class _Writing:
    """The file being written, and the tree or RNTuple in it once it is declared."""

    __slots__ = ("file", "table", "last", "written")

    def __init__(self, file: Any) -> None:
        self.file = file
        self.table: Any = None
        #: How many entries have gone in so far.
        self.written = 0
        #: The latest batch, kept when it held nothing, to declare the columns from at the end.
        self.last: dict[str, Any] | None = None


class Snapshot(Action):
    """Writes each batch's columns out as it comes; its result is where they went."""

    kind = "Snapshot"

    def __init__(
        self,
        node: Selector,
        inputs: Sequence[Definition],
        target: tuple[str, str],
        rntuple: bool,
        compression: str | None,
        mode: str,
        auto_flush: int = 0,
        vector_factory: Callable[[str], Any] | None = None,
        level: int | None = None,
        ntuple_options: dict[str, Any] | None = None,
        overwrite: bool | None = None,
    ) -> None:
        super().__init__(node, inputs)
        self.tree_name, self.filename = target
        self.rntuple = rntuple
        self.declared: dict[str, Any] = {}
        self._inferred: dict[str, Any] = {}
        self.converters: dict[str, Callable[[Any], Any]] = {}
        self.compression = compression
        self.level = level
        self.ntuple_options = dict(ntuple_options or {})
        self.overwrite = overwrite
        self.output_names = [
            each.name.replace(".", "_") if rntuple else each.name for each in inputs
        ]
        if len(set(self.output_names)) != len(inputs):
            raise ValueError("Snapshot needs distinct output column names after renaming.")
        self.mode = mode
        #: ``RSnapshotOptions::fAutoFlush``: entries per cluster of a tree, when positive.
        self.auto_flush = auto_flush
        self.vector_factory = Vector if vector_factory is None else vector_factory

    def anew(self, node: Selector, inputs: Sequence[Definition], key: str) -> Action:
        """A file is written once: its variations are branches of it, which the options ask
        for (``fIncludeVariations``), and not other files."""
        raise _hooks.unvariable("Snapshot")

    def partial(self, batch: Batch) -> Any:
        part = dict(zip(self.output_names, self.columns(batch), strict=True))
        for name, convert in self.converters.items():
            rows = convert(part[name])
            if len(rows) != len(part[name]):
                raise ValueError(f"Snapshot converter for {name!r} changed the entry count")
            part[name] = rows
        return part

    def _open(self) -> _Writing:
        opener = update if self.mode == "UPDATE" else create
        options = {} if self.level is None else {"level": self.level}
        return _Writing(opener(self.filename, compression=self.compression, **options))

    def _declare(self, writing: _Writing, part: dict[str, Any]) -> None:
        target_dir, leaf_name = _target_dir(writing.file, self.tree_name)
        if self.mode == "UPDATE" and self.overwrite is not None:
            if target_dir.classname_of(leaf_name) is not None:
                if not self.overwrite:
                    raise ValueError(
                        f'Snapshot: object "{self.tree_name}" already present in file '
                        f'"{self.filename}". If you want to delete the original object and write '
                        "another, please set the 'fOverwriteIfExists' option to true "
                        "in RSnapshotOptions."
                    )
                target_dir.delete(leaf_name)
        if self.rntuple:
            specs = self._inferred | self.declared
            fields = {
                name: specs[name] if name in specs else field_of(name, values)
                for name, values in part.items()
            }
            writing.table = target_dir.rntuple(leaf_name, fields, **self.ntuple_options)
        else:
            columns = {
                name: _tree_spec(name, values, self.vector_factory) for name, values in part.items()
            }
            writing.table = target_dir.tree(leaf_name, columns)

    def merge(self, acc: Any, part: Any) -> Any:
        if acc is not None:
            return self._append(acc, part)
        writing = self._open()
        try:
            return self._append(writing, part)
        except BaseException:
            # The loop cannot abort a writer it has not received yet.
            self.abort(writing)
            raise

    def _object_fields(self, part: dict[str, Any]) -> None:
        """A computed object column can supply its schema and serialise one selected batch.

        Resolve this on the writing thread. Explicit field declarations have priority,
        and the file keeps the schema of its first non-empty batch.
        """
        for name, values in part.items():
            if not isinstance(values, Objects) or name in self.declared:
                continue
            adapter = getattr(values.kind, "ntuple_field", None)
            if adapter is None:
                continue
            spec, rows = adapter(values.rows)
            if len(rows) != len(values):
                raise ValueError(f"Snapshot adapter for {name!r} changed the entry count")
            self._inferred[name] = spec
            part[name] = rows

    def _append(self, writing: _Writing, part: dict[str, Any]) -> _Writing:
        if self.rntuple:
            self._object_fields(part)
        count = len(next(iter(part.values()))) if part else 0
        if not count:
            writing.last = part
            return writing
        if writing.table is None:
            self._declare(writing, part)
        columns = _expanded(part, self.rntuple)
        if self.auto_flush > 0 and not self.rntuple:
            self._clustered(writing, columns, count)
        else:
            writing.table.extend(columns)
        return writing

    def _clustered(self, writing: _Writing, part: dict[str, Any], count: int) -> None:
        """A batch written in pieces that end where each cluster of ``auto_flush`` entries
        does, each cluster's baskets flushed as it closes, as ROOT's ``fAutoFlush`` has it."""
        start = 0
        while start < count:
            stop = min(count, start + self.auto_flush - writing.written % self.auto_flush)
            rows = np.arange(start, stop)
            writing.table.extend({name: take(values, rows) for name, values in part.items()})
            writing.written += stop - start
            if writing.written % self.auto_flush == 0:
                writing.table.flush()
            start = stop

    def finish(self, acc: Any, flow: dict[int, tuple[int, int]]) -> Any:
        if acc.table is None and acc.last is not None:
            self._declare(acc, acc.last)  # nothing passed: the columns, and no entries
        acc.file.close()
        return self.tree_name, self.filename

    def abort(self, acc: Any) -> None:
        if acc is not None:
            acc.file.__exit__(RuntimeError, None, None)


def _target_dir(file: Any, tree_name: str) -> tuple[Any, str]:
    """Resolve subdirectory paths in ``tree_name`` (e.g. ``'dir/sub/t'``), creating them."""
    parent, sep, leaf = tree_name.strip("/").rpartition("/")
    if not sep:
        return file, leaf
    return file.mkdir(parent), leaf


def _tree_spec(name: str, values: Any, vector: Callable[[str], Any] = Vector) -> Any:
    """A column's branch: a collection of numbers per entry - an ``RVec`` - is the
    ``std::vector`` branch ROOT's ``Snapshot`` writes it as, not a counted array, and a
    collection of objects or declared C++ class is written through its object kind."""
    if isinstance(values, Objects):
        return values.kind.spec(name)
    spec = column_of(name, values)
    if isinstance(spec, tuple) and spec[1] is None:
        return vector(VECTOR_CODES[np.dtype(spec[0]).name])
    return spec


def _expanded(part: dict[str, Any], rntuple: bool) -> dict[str, Any]:
    """A batch's columns as a tree takes them: a collection of objects is the branch of
    objects ROOT writes, so one column becomes each column under it."""
    if rntuple:
        return part
    columns: dict[str, Any] = {}
    for name, values in part.items():
        if isinstance(values, Objects):
            columns.update(values.kind.columns(name, values.rows))
        else:
            columns[name] = values
    return columns
