"""Where a frame's entries come from: a tree, a chain, an RNTuple, or nothing at all.

Every source answers the same few questions - how many entries, which
columns, a column's values for a range of entries, where one file ends and
the next begins - so the event loop never asks which kind it has. A range is
read with the branch's own ``array``, which reads the baskets (or pages) that
hold it and keeps the last one, so consecutive batches never read a basket
twice. A source also pickles, so that a worker process can open it again:
a tree or a chain by where its files are, an RNTuple the same way.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

import numpy as np
from pyrootfile.jagged import concatenate
from pyrootfile.rntuple import RNTuple

from ..record_columns import column, columns, declaration, sizes
from . import hooks as _hooks
from .hooks import expand_chain as _expanded
from .hooks import open_root
from .hooks import tree_names_cls as _tree_names_cls
from .values import Objects, objects_column

Chain: Any = _hooks._CHAIN_CLS

__all__ = [
    "Source", "Table", "Empty", "Joined", "SampleInfo", "open_named", "holds_ntuple", "wrap",
]  # fmt: skip


#: ROOT's ``std::logic_error`` for a sample's name or metadata asked of data without samples.
NO_SAMPLE = "RSampleInfo: sample data was requested but no samples are available."


class SampleInfo:
    """``rdfsampleinfo_``: which file of the data a batch of entries is from.

    What a ``DefinePerSample`` callable is given: ``id`` is the file and the
    tree, ``"file.root/Events"``, as ROOT spells it, and ``entries`` the range
    of entries the loop is about to read of it - counted within the file, as
    ROOT's ``EntryRange()`` counts them, so that every file of a chain read
    whole is ``(0, its entries)``. ``sample`` is the named sample the file is
    part of, when the data was made from a specification of samples
    (:attr:`Source.samples`): whatever says its name, its number and its
    metadata as ROOT's ``RSample`` does.
    """

    __slots__ = ("id", "entries", "sample")

    def __init__(self, id: str, entries: tuple[int, int], sample: Any = None) -> None:
        self.id = id
        self.entries = entries
        self.sample = sample

    def __repr__(self) -> str:
        return f"<SampleInfo {self.id!r} entries {self.entries[0]} to {self.entries[1]}>"

    def __eq__(self, other: object) -> bool:
        """Two are the same when they are of the same file and tree, as ROOT compares them."""
        return isinstance(other, SampleInfo) and other.id == self.id

    def __hash__(self) -> int:
        return hash(self.id)

    def AsString(self) -> str:
        return self.id

    def Contains(self, text: Any) -> bool:
        """Is ``text`` part of the file's and tree's name? Whatever spells a string is
        taken - a translated C++ program's ``std::string`` is not Python's ``str``."""
        return str(text) in self.id

    def Empty(self) -> bool:
        return not self.id

    def EntryRange(self) -> tuple[int, int]:
        return self.entries

    def NEntries(self) -> int:
        return self.entries[1] - self.entries[0]

    def _sampled(self) -> Any:
        if self.sample is None:
            raise RuntimeError(NO_SAMPLE)
        return self.sample

    def GetSampleName(self) -> str:
        return str(self._sampled().GetSampleName())

    def GetSampleId(self) -> int:
        return int(self._sampled().GetSampleId())

    def GetI(self, key: Any) -> int:
        return int(self._sampled().GetMetaData().GetI(key))

    def GetD(self, key: Any) -> float:
        return float(self._sampled().GetMetaData().GetD(key))

    def GetS(self, key: Any) -> str:
        return str(self._sampled().GetMetaData().GetS(key))

    as_string = AsString
    contains = Contains
    entry_range = EntryRange


#: What ROOT calls the data source a frame reads trees through.
TREES = "TTreeDS"


class Source:
    """What an event loop reads from."""

    #: What ROOT calls the data source it reads this through: in a drawing of the graph, and
    #: for anything but trees in ``Describe``'s first line.
    data_source = TREES

    #: Whether closing the frame closes this: true for files the frame opened.
    owned = False

    #: The named sample each file of the data is part of, in the files' order, when the
    #: data was made from a specification of samples; none when it was not.
    samples: Sequence[Any] = ()

    def begin_loop(self) -> None:
        """Notify a source once per run, independently of planning and worker count."""

    def __len__(self) -> int:
        raise NotImplementedError

    def names(self) -> list[str]:
        """Every column a frame over this can use, by name."""
        raise NotImplementedError

    def readable(self) -> list[str]:
        """The columns read when nobody says which: ``AsNumpy()``, ``Snapshot``."""
        return self.names()

    def read(self, name: str, start: int, stop: int) -> Any:
        """One column's values for the entries from ``start`` up to ``stop``."""
        raise NotImplementedError

    def expect(self, names: Sequence[str], entry: int) -> None:
        """A loop is about to read these columns in order, from ``entry`` on: a source far
        away may send for them all at once, rather than for each as it is first asked."""

    def available(self, name: str, start: int, stop: int) -> Any:
        """Which of entries ``start`` to ``stop`` have a value of ``name``, as truths - or
        ``None``, as for every source but a patchwork of trees, when every entry has one."""
        return None

    def boundaries(self) -> list[int]:
        """Where each file's entries start, and where the last one's stop."""
        return [0, len(self)]

    def sample(self, index: int) -> SampleInfo:
        """What the file at ``index`` of :meth:`boundaries` is, and the entries it holds
        counted from its own first. Data of no file is of no sample to ROOT, which says
        nothing of it: no name, and no entries."""
        return SampleInfo("", (0, 0))

    def held(self, index: int) -> tuple[int, int]:
        """The entries of the file at ``index``, numbered within the file."""
        bounds = self.boundaries()
        return 0, bounds[index + 1] - bounds[index]

    def told(
        self, index: int, start: int, stop: int, window: tuple[int, int] | None = None
    ) -> SampleInfo:
        """:meth:`sample` as a loop tells a ``DefinePerSample`` callable of the entries from
        ``start`` up to ``stop`` it is about to read of that file: those entries counted
        within the file, and the named sample the file is part of, for its metadata.

        ``window`` is the range of the data a frame was told to read, when it was told
        one. ROOT gives a tree's reader that range, and what the reader says of every file
        it gets to is the range itself - the same two numbers, whatever the file holds.
        """
        low = self.boundaries()[index]
        found = self.sample(index)
        found.entries = (start - low, stop - low) if window is None else window
        if index < len(self.samples):
            found.sample = self.samples[index]
        return found

    def spans(self, low: int, high: int, step: int, slots: int) -> list[tuple[int, int]]:
        """The tasks the entries from ``low`` up to ``high`` of one file are read in:
        ``step`` entries each, however many ``slots`` there are to read them."""
        return [(at, min(at + step, high)) for at in range(low, high, step)]

    def size_columns(self) -> list[str]:
        """Virtual columns available to expressions and explicit selections."""
        return []

    def ntuple_spec(self, name: str) -> Any:
        """A declaration supplied by the original file, if available."""
        return None

    def cxx_type(self, name: str) -> str | None:
        """The C++ type the data declares a column as, when it says so itself."""
        raise NotImplementedError

    def describe(self) -> str:
        """What the data is, in words, for ``Describe`` and a frame's ``repr``."""
        raise NotImplementedError

    def root_description(self) -> str:
        """``Describe``'s first line, ROOT's ``GetDataSourceDescription``."""
        if self.data_source == TREES:
            return f"Dataframe from {self.describe()}"
        return f"Dataframe from datasource {self.data_source}"

    def close(self) -> None:
        """Close what this opened; asked only of a source that is :attr:`owned`."""
        raise NotImplementedError


#: What ROOT reads RNTuples through, in one file or several.
NTUPLES = "RNTupleDS"


def _tree_file(tree: Any) -> str:
    return str(tree._source.name)


class Table(Source):
    """A tree, a chain of them, or an RNTuple: anything read a column at a time by name."""

    def __init__(self, table: Any, owned: bool = False, file: Any = None) -> None:
        self.table = table
        self.owned = owned
        #: The file this opened to find the table in, closed with it.
        self.file = file
        if isinstance(table, RNTuple):
            self.data_source = NTUPLES
        #: Each column that is a collection of objects, and how ROOT's layer reads it.
        self._objects: dict[str, Any] = {}

    def __len__(self) -> int:
        return len(self.table)

    def names(self) -> list[str]:
        if isinstance(self.table, RNTuple):
            return columns(self.table, self.table.keys())
        return _tree_names_cls()(self.table).names

    def readable(self) -> list[str]:
        return columns(self.table, self.table.readable())

    def read(self, name: str, start: int, stop: int) -> Any:
        if isinstance(self.table, RNTuple):
            return column(self.table, name).array(start, stop)
        objects = self.objects(name)
        if objects is None:
            return self.table[name].array(start, stop)
        return Objects(objects, objects.read(self.table[name].array(start, stop)))

    def expect(self, names: Sequence[str], entry: int) -> None:
        expect = getattr(self.table, "expect", None)
        if expect is not None:
            expect(names, entry)

    def objects(self, name: str) -> Any:
        """How ROOT's layer reads the column ``name`` as a collection of objects, if it is
        one; asked once per column."""
        if isinstance(self.table, RNTuple):
            return None
        if name not in self._objects:
            self._objects[name] = objects_column(self.table, name)
        return self._objects[name]

    def boundaries(self) -> list[int]:
        if isinstance(self.table, _hooks.chain_types()):
            return list(self.table.starts())
        return [0, len(self.table)]

    def sample(self, index: int) -> SampleInfo:
        where = (
            self.table.files[index]
            if isinstance(self.table, _hooks.chain_types())
            else self._file()
        )
        return SampleInfo(f"{where}/{self.table.name}", self.held(index))

    def _file(self) -> str:
        if isinstance(self.table, _hooks.tree_types()):
            return _tree_file(self.table)
        return str(self.table._store.source.name)

    def size_columns(self) -> list[str]:
        return sizes(self.table) if isinstance(self.table, RNTuple) else []

    def ntuple_spec(self, name: str) -> Any:
        if isinstance(self.table, RNTuple):
            return declaration(column(self.table, name).node)
        return None

    def cxx_type(self, name: str) -> str | None:
        if isinstance(self.table, RNTuple):
            try:
                kind = column(self.table, name).cxx_type
                if kind.startswith("ROOT::RNTupleCardinality<"):
                    return kind.partition("<")[2][:-1]
                return kind
            except KeyError:
                return None
        objects = self.objects(name)
        return None if objects is None else objects.column_type()

    def describe(self) -> str:
        kind = type(self.table).__name__
        if isinstance(self.table, _hooks.chain_types()):
            return f"{kind} {self.table.name!r} of " + ", ".join(self.table.files)
        return f"{kind} {self.table.name!r} in {self._file()}"

    def root_description(self) -> str:
        """``Dataframe from TChain Events in file f.root`` - or ``in files``, each on a line
        of its own - as ROOT says it of a tree, which a frame of a name and files reads as
        a ``TChain``."""
        if self.data_source != TREES:
            return super().root_description()
        chain = isinstance(self.table, _hooks.chain_types())
        files = list(self.table.files) if chain else [self._file()]
        where = f" in file {files[0]}" if len(files) == 1 else " in files\n" + "\n".join(
            f"  {name}" for name in files
        )
        return f"Dataframe from {'TChain' if chain else 'TTree'} {self.table.name}{where}"

    def close(self) -> None:
        if isinstance(self.table, _hooks.chain_types()):
            self.table.close()
        if self.file is not None:
            self.file.close()


class Empty(Source):
    """``RDataFrame(n)``: ``n`` entries with no columns, for ``Define`` to fill in."""

    def __init__(self, entries: int) -> None:
        if isinstance(entries, bool) or entries < 0:
            raise ValueError(f"an empty frame has a number of entries, and {entries!r} is not one")
        self.entries = int(entries)

    def __len__(self) -> int:
        return self.entries

    def names(self) -> list[str]:
        return []

    def describe(self) -> str:
        return f"{self.entries} empty entries"

    def root_description(self) -> str:
        return f"Empty dataframe filling {self.entries} row{'' if self.entries == 1 else 's'}"

    def sample(self, index: int) -> SampleInfo:
        return self.told(index, 0, self.entries)

    def told(
        self, index: int, start: int, stop: int, window: tuple[int, int] | None = None
    ) -> SampleInfo:
        """What has no file ROOT names by the entries made: ``Empty source, range: {0, 5}``.
        No reader is given a window on them, so a task is told its own entries always."""
        return SampleInfo(f"Empty source, range: {{{start}, {stop}}}", (start, stop))

    def spans(self, low: int, high: int, step: int, slots: int) -> list[tuple[int, int]]:
        """With threads ROOT makes the entries in about two tasks a slot, whatever a batch
        is (``RLoopManager::RunEmptySourceMT``): the end divided by twice the slots, and
        the remainder an entry more to each of the first tasks."""
        if slots == 1:
            return super().spans(low, high, step, slots)
        each, extra = divmod(high, slots * 2)
        found, begin = [], low
        while begin < high:
            end = min(begin + each + (extra > 0), high)
            found.append((begin, end))
            begin, extra = end, extra - 1
        return found


class Joined(Source):
    """RNTuples of one name in several files, read end to end as a chain reads trees."""

    owned = True
    data_source = NTUPLES

    def __init__(self, name: str, targets: Sequence[str]) -> None:
        self.name = name
        self.targets = list(targets)
        self._parts: list[Table] = []

    def __getstate__(self) -> dict[str, Any]:
        return {"name": self.name, "targets": self.targets}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__init__(state["name"], state["targets"])  # type: ignore[misc]

    def parts(self) -> list[Table]:
        """Every file's RNTuple, opened the first time anything is asked."""
        if not self._parts:
            for target in self.targets:
                file = open_root(target)
                self._parts.append(Table(file[self.name], owned=True, file=file))
        return self._parts

    def __len__(self) -> int:
        return sum(len(part) for part in self.parts())

    def names(self) -> list[str]:
        return self.parts()[0].names()

    def readable(self) -> list[str]:
        return self.parts()[0].readable()

    def size_columns(self) -> list[str]:
        return self.parts()[0].size_columns()

    def ntuple_spec(self, name: str) -> Any:
        return self.parts()[0].ntuple_spec(name)

    def cxx_type(self, name: str) -> str | None:
        return self.parts()[0].cxx_type(name)

    def boundaries(self) -> list[int]:
        counts = [len(part) for part in self.parts()]
        return [0, *np.cumsum(counts).tolist()]

    def read(self, name: str, start: int, stop: int) -> Any:
        bounds = self.boundaries()
        pieces = [
            part.read(name, max(start, low) - low, min(stop, high) - low)
            for part, low, high in zip(self.parts(), bounds, bounds[1:], strict=False)
            if max(start, low) < min(stop, high)
        ]
        return concatenate(pieces) if pieces else self.parts()[0].read(name, 0, 0)

    def sample(self, index: int) -> SampleInfo:
        return SampleInfo(f"{self.targets[index]}/{self.name}", self.held(index))

    def describe(self) -> str:
        return f"RNTuple {self.name!r} of " + ", ".join(self.targets)

    def close(self) -> None:
        for part in self._parts:
            part.close()
        self._parts = []


def _targets(files: Any) -> list[str]:
    if isinstance(files, (str, os.PathLike)):
        files = [files]
    found = [str(target) for source in files for target in _expanded(source)]
    if not found:
        raise ValueError("an RDataFrame of a tree by name needs at least one file to find it in")
    return found


def _is_ntuple(name: str, file: Any) -> bool:
    if "/" in name:
        try:
            return bool(file.key(name).classname == "ROOT::RNTuple")
        except KeyError:
            return False
    return file.classnames().get(name.rpartition(";")[0] or name) == "ROOT::RNTuple"


def holds_ntuple(name: str, files: Any) -> bool:
    """Is what the first of ``files`` calls ``name`` an RNTuple? ROOT looks no further to
    tell data that is RNTuples from data that is trees, and takes the rest to be the same."""
    with open_root(_targets(files)[0]) as first:
        return _is_ntuple(name, first)


def open_named(name: str, files: Any) -> Source:
    """The tree or RNTuple called ``name`` in ``files``: a path, a URL, a glob, or several."""
    targets = _targets(files)
    first = open_root(targets[0])
    source: Table | None = None
    try:
        if not _is_ntuple(name, first):
            source = _tree_source(name, targets, first)
    finally:
        if source is None:
            first.close()
    return Joined(name, targets) if source is None else source


def _tree_source(name: str, targets: list[str], first: Any) -> Table:
    chain = Chain(name, targets)
    # Preserve the original target and ownership so closing and worker reopening agree.
    chain._links[0].file = first
    return Table(chain, owned=True)


def wrap(data: Any) -> Source:
    """A tree, chain or RNTuple handed over as it is, which the frame leaves open."""
    if isinstance(data, Source):
        return data
    if isinstance(data, (*_hooks.tree_types(), *_hooks.chain_types(), RNTuple)):
        return Table(data)
    raise _hooks.unsupported_error(
        f"an RDataFrame is made from a TTree, a Chain, an RNTuple, a tree's name and its "
        f"files, or a number of empty entries, and not from a {type(data).__name__}"
    )
