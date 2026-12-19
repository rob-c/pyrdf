"""The event loop: one pass over the data that computes every booked result at once.

The entries are cut into *tasks* - ``step`` consecutive entries each, never
straddling two files - and a task is one batch: every column any result
needs is read for it once, every filter is evaluated once over its whole
batch, and every defined column is computed once, for exactly the entries
that reach the node it was defined at. Each result turns a batch into a
*partial* - a histogram of that batch, a sum, a run of values - and the
partials are added up in the order of the tasks.

That order is what makes the answer the same however many processes compute
it. With ``workers=1`` the tasks run here, one after another. With more,
they run in a pool of worker processes - each opening the files again for
itself, as a chain or a tree pickled from its URL does - and come back in
task order, where they are added up exactly as they would have been here:
the same partials, merged the same way, give the same bits.

What depends on the order entries arrive in cannot be split up like that: a
``Range`` counts the entries that reached it, and a ``Foreach`` runs for its
side effects, which a worker process would have on its own copy of the
world. Those are refused with more than one worker, by name.
"""

from __future__ import annotations

import importlib
import itertools
import multiprocessing
import pickle
from collections.abc import Callable, Iterator, Sequence
from functools import partial
from typing import Any, cast

import numpy as np
from pyrootfile.jagged import Jagged, take

from . import hooks as _hooks
from .expression import Expression, Scope
from .graph import (
    Availability,
    Defined,
    Definition,
    EntryColumn,
    Filter,
    PerSample,
    Range,
    RawColumn,
    Selector,
    SlotColumn,
    SourceColumn,
    Varied,
    chain_of,
    read_by,
)
from .partway import Callback, Watch
from .sources import SampleInfo, Source
from .values import from_column, objects_from, to_column, truth

__all__ = ["Batch", "Plan", "execute", "accumulate", "run_task", "column_of"]

Array = Any

#: Entries per task, when a frame is not told otherwise.
DEFAULT_STEP = 100_000


def _positions(inner: Array | None, outer: Array | None) -> Array | None:
    """Where the rows of a node sit among the rows of a node above it."""
    if outer is None:
        return inner
    assert inner is not None  # a node below never lets through more than one above it
    return np.searchsorted(outer, inner)


def column_of(values: Any, count: int) -> Any:
    """One value an entry, as a column: an array of numbers, a collection of objects or of
    numbers, or a list of anything else."""
    if isinstance(values, np.ndarray):
        return values
    if count and all(isinstance(v, (int, float, np.number, np.bool_)) for v in values):
        return np.asarray(values)
    listed = list(values)
    found = objects_from(listed) or _collections(listed)
    return listed if found is None else found


def _collections(values: list[Any]) -> Jagged | None:
    """A run of numbers an entry - the ``RVec`` a callable gives back for each - as the
    collections a column of them is, or ``None`` for anything else. What is a run of numbers
    says so by NumPy's array interface, as an array does and a vector of ROOT's layer."""
    if not values or not all(hasattr(value, "__array_interface__") for value in values):
        return None
    rows = [np.asarray(value) for value in values]
    if any(row.ndim != 1 or row.dtype.kind not in "biuf" for row in rows):
        return None
    offsets = np.zeros(len(rows) + 1, dtype=np.int64)
    np.cumsum([len(row) for row in rows], out=offsets[1:])
    return Jagged(np.concatenate(rows), offsets)


def _checked(name: str, out: Any, count: int) -> Any:
    """What a callable gave for a batch, if it is one value (or collection) per entry."""
    objects = objects_from(out)
    return _sized(name, out, count) if objects is None else objects


def _sized(name: str, out: Any, count: int) -> Any:
    """The same, checked to be one value per entry: an array, a ``Jagged`` or a list."""
    sized = isinstance(out, (Jagged, list)) or (isinstance(out, np.ndarray) and out.ndim > 0)
    if sized and len(out) == count:
        return out
    if isinstance(out, tuple) and all(isinstance(item, Jagged) for item in out):
        return out
    size = f"{len(out)} values" if hasattr(out, "__len__") else f"a {type(out).__name__}"
    raise ValueError(
        f"{name} is given a batch of {count} entries at a time and has to give back one "
        f"value per entry - an array, a Jagged or a list of {count} - and gave {size}"
    )


class Block:
    """The entries a loop reads of one file before it turns to another: ROOT's data block.

    ROOT runs every ``DefinePerSample`` function when a block starts, whether a result reads
    its column or not - a function that counts its calls shows it - and what the function
    gave is the column's value at every entry of the block.
    """

    __slots__ = ("info", "values")

    def __init__(self, info: SampleInfo) -> None:
        self.info = info
        self.values: dict[int, Any] = {}

    def value(self, definition: PerSample) -> Any:
        key = id(definition)
        if key not in self.values:
            self.values[key] = np.asarray(definition.compute(self.info))
        return self.values[key]


class Batch:
    """One task's entries, and everything worked out for them so far."""

    def __init__(
        self,
        source: Source,
        span: tuple[int, int],
        slot: int,
        block: Block | None,
        ranges: dict[int, int],
        required: dict[int, int] | None = None,
    ) -> None:
        self.source = source
        self.start, self.stop = span
        self.count = self.stop - self.start
        self.slot = slot
        self.block = block
        #: How many entries each ``Range`` has seen, carried from one batch to the next.
        self.ranges = ranges
        self.required = required
        #: Each named filter's entries seen and passed in this batch.
        self.counts: dict[int, tuple[int, int]] = {}
        self._read: dict[str, Any] = {}
        self._rows: dict[int, Array | None] = {}
        self._values: dict[tuple[int, int], Any] = {}

    # -- which entries reach a node --------------------------------------------------

    def rows(self, node: Selector) -> Array | None:
        """The rows of the batch that reach ``node``; ``None`` for every row."""
        key = id(node)
        if key not in self._rows:
            self._rows[key] = self._select(node)
        return self._rows[key]

    def size(self, node: Selector) -> int:
        rows = self.rows(node)
        return self.count if rows is None else len(rows)

    def entries(self, node: Selector) -> Array:
        """The entry numbers of the rows that reach ``node``."""
        numbers = np.arange(self.start, self.stop, dtype=np.int64)
        rows = self.rows(node)
        return numbers if rows is None else numbers[rows]

    def _select(self, node: Selector) -> Array | None:
        if isinstance(node, Filter):
            return self._filter(node)
        if isinstance(node, Range):
            return self._range(node)
        return None

    def _kept(self, parent: Selector, keep: Array) -> Array | None:
        rows = self.rows(parent)
        if keep.all():
            return rows
        return np.flatnonzero(keep) if rows is None else rows[keep]

    def _filter(self, node: Filter) -> Array | None:
        assert node.parent is not None
        seen = self.size(node.parent)
        keep = self._condition(node, seen) if seen else np.zeros(0, np.bool_)
        self.counts[id(node)] = (seen, int(np.count_nonzero(keep)))
        return self._kept(node.parent, keep)

    def _condition(self, node: Filter, seen: int) -> Array:
        assert node.parent is not None
        if isinstance(node.condition, Expression):
            value = node.condition.evaluate(self._scope(node.inputs, node.parent))
            if value.offsets is not None or value.items is not None:
                raise ValueError(
                    f"Filter({node.condition.text!r}) gives a collection per entry - an RVec "
                    f"- rather than one answer; reduce it to one, with Any(...), All(...), "
                    f"Sum(...) or .size()"
                )
            data = value.data
        else:
            columns = [self.column(each, node.parent) for each in node.inputs.values()]
            data = _checked("a Filter's callable", node.condition(*columns), seen)
        return np.broadcast_to(truth(data, "Filter"), (seen,))

    def _range(self, node: Range) -> Array | None:
        assert node.parent is not None
        seen = self.size(node.parent)
        before = self.ranges.get(id(node), 0)
        self.ranges[id(node)] = before + seen
        counted = before + np.arange(seen, dtype=np.int64)
        keep = (counted >= node.begin) & ((counted - node.begin) % node.stride == 0)
        if node.end is not None:
            keep &= counted < node.end
        return self._kept(node.parent, keep)

    # -- the columns ---------------------------------------------------------------

    def column(self, definition: Definition, node: Selector) -> Any:
        """One column's values for the rows that reach ``node``."""
        key = (id(definition), id(node))
        if key not in self._values:
            self._values[key] = self._compute(definition, node)
        return self._values[key]

    def _scope(self, inputs: dict[str, Definition], node: Selector) -> Scope:
        def fetch(name: str) -> Any:
            return from_column(name, self.column(inputs[name], node))

        return Scope(fetch, self.size(node), self.entries(node))

    def _compute(self, definition: Definition, node: Selector) -> Any:
        if isinstance(definition, Defined):
            return self._defined(definition, node)
        if isinstance(definition, Varied):
            return self.column(definition.nominal, node)
        count = self.size(node)
        if isinstance(definition, SourceColumn):
            values = self._source(definition.name, node, count)
            if count and not isinstance(definition, RawColumn):
                self._check_available(definition.name, node)
            return values
        if isinstance(definition, Availability):
            return self._available(definition.name, node, count)
        if isinstance(definition, EntryColumn):
            return self.entries(node).astype(np.uint64)
        if isinstance(definition, SlotColumn):
            return np.full(count, self.slot, np.uint32)
        assert isinstance(definition, PerSample)
        return self._per_sample(definition, count)

    def _per_sample(self, definition: PerSample, count: int) -> Any:
        """One value for every entry of the batch: its block's.

        A batch of no entries is of no file, so nothing is asked: ROOT calls a
        ``DefinePerSample`` function when its loop gets to a file, and a loop over nothing
        gets to none - a function that reads its sample's metadata has none to read.
        """
        if self.block is None:
            return np.zeros(0)
        value = self.block.value(definition)
        return np.full(count, value, dtype=value.dtype)

    def _source(self, name: str, node: Selector, count: int) -> Any:
        if not count:  # nothing reaches here: the right type, for nothing read
            return self.source.read(name, 0, 0)  # at the start, so no basket is touched
        if name not in self._read:
            self._read[name] = self.source.read(name, self.start, self.stop)
        rows = self.rows(node)
        return self._read[name] if rows is None else take(self._read[name], rows)

    def _have(self, name: str) -> Array | None:
        """Which entries of the batch have a value of the data's column ``name``; ``None``
        for all of them."""
        key = f"\0{name}"  # no column's name: where what it reads is kept, beside the values
        if key not in self._read:
            self._read[key] = self.source.available(name, self.start, self.stop)
        return cast("Array | None", self._read[key])

    def _available(self, name: str, node: Selector, count: int) -> Array:
        have = self._have(name)
        if have is None:
            return np.ones(count, np.bool_)
        rows = self.rows(node)
        return have if rows is None else have[rows]

    def _check_available(self, name: str, node: Selector) -> None:
        """Refuse a value an entry does not have, as ROOT does, rather than read a zero."""
        have = self._have(name)
        if have is None:
            return
        rows = self.rows(node)
        missing = np.flatnonzero(~(have if rows is None else have[rows]))
        if len(missing):
            at = int(missing[0] if rows is None else rows[missing[0]])
            raise LookupError(
                f"entry {self.start + at} has no value of the column {name!r} - its file's "
                f"tree has no such branch, or a friend has no entry to match it; give it one "
                f"with DefaultValueFor, or keep only the entries that have it with FilterAvailable"
            )

    def _defined(self, definition: Defined, node: Selector) -> Any:
        home = definition.selector
        if node is not home:
            values = self.column(definition, home)
            where = _positions(self.rows(node), self.rows(home))
            return values if where is None else take(values, where)
        count = self.size(home)
        if isinstance(definition.compute, Expression):
            value = definition.compute.evaluate(self._scope(definition.inputs, home))
            return to_column(value, count)
        if definition.group:
            return self._each_entry(definition, home, count)
        columns = [self.column(each, home) for each in definition.inputs.values()]
        name = f"the callable defining {definition.name!r}"
        return _checked(name, definition.compute(*columns), count)

    def _each_entry(self, definition: Defined, home: Selector, count: int) -> Any:
        """A callable called once an entry as ROOT calls it - and the others defined with it
        at this node each in turn for every entry, since what one of them changes the next
        may read, and what one draws from a generator the next does not. Only definitions
        requested by the booked results run; each is kept for when it is asked for."""
        waiting = [d for d in definition.group if (id(d), id(home)) not in self._values
                   and (d is definition or self.required is None or id(d) in self.required)]
        places = self.required or {}
        waiting.sort(key=lambda d: places.get(id(d), len(places)))
        for d, column in zip(waiting, self._called_in_turn(waiting, home, count), strict=True):
            self._values[(id(d), id(home))] = column
        return self._values[(id(definition), id(home))]

    def _called_in_turn(self, waiting: list[Defined], home: Selector, count: int) -> list[Any]:
        """Each callable's column for ``count`` entries, the callables called in turn each entry:
        with what those before it answered, and the rows of the columns made already."""
        batched = _batched_calls(waiting, count)
        if batched is not None:
            return [column_of(values, count) for values in batched]
        made: dict[int, list[Any]] = {id(d): [] for d in waiting}

        def column(d: Defined, each: Definition) -> list[Any]:
            found = made.get(id(each))
            return _rows(d, self.column(each, home)) if found is None else found

        calls = [(_one_entry(d), [column(d, each) for each in d.inputs.values()], made[id(d)])
                 for d in waiting]
        _in_turn(calls, count)
        return [_answered(d, made[id(d)], count) for d in waiting]


def _in_turn(
    calls: list[tuple[Callable[..., Any], list[list[Any]], list[Any]]], count: int
) -> None:
    """Every function called for an entry before any is for the next: each with its columns'
    values there, its answer put last in the list that comes with it."""
    for at in range(count):
        for call, given, answers in calls:
            answers.append(call(*(rows[at] for rows in given)))


def _one_entry(definition: Defined) -> Callable[..., Any]:
    """The function of one entry's values a callable of a group is."""
    by_entry = definition.by_entry
    return cast("Callable[..., Any]", definition.compute) if by_entry is None else by_entry.call


def _rows(definition: Defined, column: Any) -> list[Any]:
    """A column's values as the callable that reads them takes them, one an entry."""
    assert definition.by_entry is not None  # a callable of no columns reads none
    return definition.by_entry.rows(column)


def _answered(definition: Defined, answers: list[Any], count: int) -> Any:
    """A callable's answers as the column they make."""
    by_entry = definition.by_entry
    if by_entry is None:
        return column_of(answers, count)
    return _checked(f"the callable defining {definition.name!r}", by_entry.column(answers), count)


def _batched_calls(waiting: list[Defined], count: int) -> list[Any] | None:
    """A compatible group can draw a batch without changing its per-entry call order."""
    calls = [d.compute for d in waiting]
    batcher = getattr(calls[0], "_rdf_draw_group", None) if calls else None
    return None if batcher is None else batcher(calls, count)


class Plan:
    """One event loop's work: where the entries come from, and what to make of them."""

    def __init__(
        self,
        source: Source,
        actions: Sequence[Any],
        filters: Sequence[Filter],
        step: int,
        workers: int,
        sampled: Sequence[PerSample] = (),
    ) -> None:
        self.source = source
        self.actions = list(actions)
        #: Every ``DefinePerSample`` column of the graph, whose function a block runs when
        #: it starts - the ones no result reads too.
        self.sampled = list(sampled)
        #: The named filters, counted for ``Report`` whether a result needs them or not.
        self.filters = list(filters)
        self.step = step
        self.workers = workers
        #: Whether the workers are ``EnableImplicitMT``'s: the loop then runs here, cut into
        #: the tasks ROOT's threads would take, and never in other processes.
        self.implicit = False
        #: What looks at a result while the loop fills it.
        self.callbacks: list[Callback] = []
        self.required = _required(self.actions, self.filters)
        #: The data's own columns the loop reads.
        self.reads = _read_of_the_data(self.actions, self.filters)

    def __getstate__(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "actions": self.actions,
            "filters": self.filters,
            "step": self.step,
            "sampled": self.sampled,
            "implicit": self.implicit,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__init__(  # type: ignore[misc]
            state["source"], state["actions"], state["filters"], state["step"], 1, state["sampled"]
        )
        self.implicit = state["implicit"]

    def leaves(self) -> list[Selector]:
        return [action.node for action in self.actions] + list(self.filters)

    def limit(self) -> int | None:
        """How far into the data any result needs to read, when a ``Range`` says."""
        bounds = []
        for leaf in self.leaves():
            chain = chain_of(leaf)
            first = chain[1] if len(chain) > 1 else None
            if not isinstance(first, Range) or first.end is None:
                return None
            bounds.append(first.end)
        return max(bounds, default=None)

    def tasks(self) -> list[tuple[int, int, int]]:
        """Every task's first entry, one past its last, and the file it is in: cut as ROOT
        cuts them for its threads, when the workers are ``EnableImplicitMT``'s."""
        return self._cut(self.workers if self.implicit else 1)

    def several(self) -> bool:
        """Is there more than a batch to read - work worth sending to other processes?
        Counted in batches whatever the tasks are: the two tasks a slot that ROOT makes of
        a frame of a few entries are run here, as its one batch always was."""
        return len(self._cut(1)) > 1

    def _cut(self, slots: int) -> list[tuple[int, int, int]]:
        bounds = self.source.boundaries()
        limit = self.limit()
        stop = bounds[-1] if limit is None else min(bounds[-1], limit)
        found = []
        for index, (low, high) in enumerate(itertools.pairwise(bounds)):
            for start, end in self.source.spans(low, min(high, stop), self.step, slots):
                found.append((start, end, index))
        return found or [(0, 0, 0)]

    def ranges(self) -> list[Range]:
        return [
            node for leaf in self.leaves() for node in chain_of(leaf) if isinstance(node, Range)
        ]


def _required(actions: Sequence[Any], filters: Sequence[Filter]) -> dict[int, int]:
    """The definitions the booked results and their filters ask for, each with its place in the
    order an entry has them made in: for each result in turn the filters it is under, from the
    first, and then what it reads - and before any of these the columns that one is made from.

    Only these may be made at all, as making one may have an effect besides its value.
    """
    found: dict[int, int] = {}
    for action in actions:
        _ask(_tested(action.node), found)
        _ask(action.inputs, found)
    for leaf in filters:
        _ask(_tested(leaf), found)
    return found


def _read_of_the_data(actions: Sequence[Any], filters: Sequence[Filter]) -> list[str]:
    """The columns of the data that the results and the filters are made from, by name."""
    pending = [definition for action in actions for definition in action.inputs]
    for leaf in [*(action.node for action in actions), *filters]:
        pending.extend(_tested(leaf))
    seen: set[int] = set()
    names: dict[str, None] = {}
    while pending:
        definition = pending.pop()
        if id(definition) in seen:
            continue
        seen.add(id(definition))
        if isinstance(definition, SourceColumn):
            names[definition.name] = None
        pending.extend(read_by(definition))
    return list(names)


def _tested(leaf: Selector) -> list[Definition]:
    """What the filters down to ``leaf`` read, the first filter's first."""
    tests = [node for node in chain_of(leaf) if isinstance(node, Filter)]
    return [definition for test in tests for definition in test.inputs.values()]


def _ask(wanted: Sequence[Definition], found: dict[int, int]) -> None:
    """``wanted`` in turn put in ``found``, each after what it is made from."""
    pending = [(definition, False) for definition in reversed(wanted)]
    while pending:
        definition, ready = pending.pop()
        if ready:
            found.setdefault(id(definition), len(found))
        elif id(definition) not in found:
            pending.append((definition, True))
            pending.extend((each, False) for each in reversed(read_by(definition)))


def started(plan: Plan, index: int, span: tuple[int, int], slot: int = 0) -> Block | None:
    """The block of the entries ``span`` of the file at ``index``, every ``DefinePerSample``
    function run for it and every action told of it: none, where there are no entries - a
    loop over nothing gets to no file, and ROOT asks nothing of a function then."""
    if span[1] <= span[0]:
        return None
    block = Block(plan.source.told(index, *span))
    for definition in plan.sampled:
        block.value(definition)
    for action in plan.actions:
        action.told(slot, block.info)
    return block


class Files:
    """The blocks of a loop that runs here, one task after another: a file is one block,
    however many batches it is read in, as it is to ROOT's loop of one thread."""

    def __init__(self, plan: Plan) -> None:
        self.plan = plan
        self.bounds = plan.source.boundaries()
        self.at = -1
        self.block: Block | None = None

    def of(self, task: tuple[int, int, int]) -> Block | None:
        start, stop, index = task
        if stop <= start:
            return None
        if index != self.at:
            span = (self.bounds[index], self.bounds[index + 1])
            self.at, self.block = index, started(self.plan, index, span)
        return self.block


class OneTask(Files):
    """The block of one of ``EnableImplicitMT``'s tasks, however many pieces it is read in."""

    def __init__(self, plan: Plan, task: tuple[int, int, int]) -> None:
        self.block = started(plan, task[2], task[:2])

    def of(self, task: tuple[int, int, int]) -> Block | None:
        return self.block


def run_task(
    plan: Plan,
    task: tuple[int, int, int],
    slot: int = 0,
    ranges: dict[int, int] | None = None,
    files: Files | None = None,
) -> tuple[list[Any], list[tuple[int, int]]]:
    """One batch: each result's partial, and each named filter's counts.

    Without ``files`` the task is a block of its own, as each of ROOT's threads' tasks is:
    it is told the entries it reads, and every ``DefinePerSample`` function is run for it.
    """
    start, stop, index = task
    block = started(plan, index, (start, stop), slot) if files is None else files.of(task)
    batch = Batch(plan.source, (start, stop), slot, block, {} if ranges is None else ranges,
                  plan.required)
    for node in plan.filters:
        batch.rows(node)
    parts = [action.partial(batch) for action in plan.actions]
    return parts, [batch.counts.get(id(node), (0, 0)) for node in plan.filters]


def _exhausted(plan: Plan, ranges: dict[int, int], accs: list[Any]) -> bool:
    """Is nothing left to do: every result filled, or past the end of a ``Range`` above it?"""
    for number, leaf in enumerate(plan.leaves()):
        spans = [node for node in chain_of(leaf) if isinstance(node, Range)]
        over = any(node.end is not None and ranges.get(id(node), 0) >= node.end for node in spans)
        done = number < len(accs) and plan.actions[number].done(accs[number])
        if not (over or done):
            return False
    return True


def _serial(plan: Plan, tasks: list[tuple[int, int, int]], accs: list[Any]) -> Iterator[Any]:
    ranges: dict[int, int] = {}
    files = Files(plan) if plan.workers == 1 else None
    watch = Watch(plan.callbacks, plan.actions)
    reading = None
    for task in tasks:
        if task[2] != reading:  # once a file: what it then reads, and how fast, it learns
            reading = task[2]
            plan.source.expect(plan.reads, task[0])
        watch.first(partial(_nothing, plan, task[0]))
        within = OneTask(plan, task) if watch.repeated and files is None else files
        for piece in watch.pieces(task):
            yield run_task(plan, piece, 0, ranges, within)
            watch.passed(piece, accs)
            if _exhausted(plan, ranges, accs):
                return


def _nothing(plan: Plan, entry: int, action: Any) -> Any:
    """What an action has added up where the loop is to start, at ``entry``."""
    batch = Batch(plan.source, (entry, entry), 0, None, {}, plan.required)
    return action.merge(action.start(), action.partial(batch))


#: The plan a worker process runs, and the slot it is, once it has been started.
_INSTALLED: list[Any] = []


def install(payload: bytes, slots: Any, bootstrap: str | None = None) -> None:
    """Start a worker: bootstrap host hooks, unpack the plan, and take a slot number."""
    if bootstrap:
        importlib.import_module(bootstrap)
    _INSTALLED[:] = [pickle.loads(payload), slots.get()]


def work(task: tuple[int, int, int]) -> tuple[list[Any], list[tuple[int, int]]]:
    """One task, in a worker process."""
    plan, slot = _INSTALLED
    return run_task(plan, task, slot)


def _refuse_ordered(plan: Plan) -> None:
    if plan.callbacks:
        raise _hooks.unsupported_error(
            "a partial result is looked at in the process that fills it, and with workers "
            "several do, none of them this one; run this frame with workers=1"
        )
    if plan.ranges():
        raise _hooks.unsupported_error(
            "Range counts the entries that reach it in the order they arrive, which "
            "workers processing parts of the data side by side cannot do; run this frame "
            "with workers=1, as ROOT refuses Range with implicit multithreading"
        )
    for action in plan.actions:
        if not action.parallel:
            raise _hooks.unsupported_error(
                f"{action.kind} is run for what it does rather than for a result, and in a "
                f"worker process it would do it to that process's copy of everything; run "
                f"with workers=1, or use Aggregate, whose result comes back"
            )


def _payload(plan: Plan) -> bytes:
    try:
        return pickle.dumps(plan)
    except Exception as why:
        raise _hooks.unsupported_error(
            f"workers={plan.workers} sends the frame's work to other processes, and it "
            f"could not be sent: {why}. A lambda, or a function defined inside another, "
            f"cannot be; define callables at the top level of a module, use string "
            f"expressions, or run with workers=1"
        ) from None


def _parallel(plan: Plan, tasks: list[tuple[int, int, int]]) -> Iterator[Any]:
    _refuse_ordered(plan)
    payload = _payload(plan)
    context = multiprocessing.get_context()
    slots = context.Queue()
    for slot in range(plan.workers):
        slots.put(slot)
    # Looked up as the pool is made rather than when this module was: a process
    # started with ``spawn`` pickles the pool's worker function by its module's
    # name, and a harness that imports that module afresh - coverage under
    # pytest-xdist does - would otherwise leave us holding the old one's.
    pools = importlib.import_module("concurrent.futures.process").ProcessPoolExecutor
    with pools(
        plan.workers,
        mp_context=context,
        initializer=install,
        initargs=(payload, slots, _hooks.worker_bootstrap()),
    ) as pool:
        yield from pool.map(work, tasks)


def _add_counts(totals: list[list[int]], counts: list[tuple[int, int]]) -> None:
    for total, (seen, passed) in zip(totals, counts, strict=False):
        total[0] += seen
        total[1] += passed


def execute(plan: Plan) -> list[Any]:
    """Run the loop, and give every action's result, in the order of ``plan.actions``."""
    accs, flow = accumulate(plan)
    return [action.finish(acc, flow) for action, acc in zip(plan.actions, accs, strict=False)]


def accumulate(plan: Plan) -> tuple[list[Any], dict[int, tuple[int, int]]]:
    """Run the loop, and give every action's partials added up - not yet finished into its
    result - and each named filter's entries seen and passed, by the filter's ``id``.

    Distributed ``RDataFrame`` runs a loop per range of entries and adds
    what each range's loop accumulated before finishing it, as ROOT's
    mergeable values are added before their result is read.
    """
    accs = [action.start() for action in plan.actions]
    totals = [[0, 0] for _ in plan.filters]
    try:
        _fold(plan, accs, totals)
    except BaseException:
        for action, acc in zip(plan.actions, accs, strict=False):
            action.abort(acc)
        raise
    flow = {
        id(node): (total[0], total[1]) for node, total in zip(plan.filters, totals, strict=False)
    }
    return accs, flow


def _fold(plan: Plan, accs: list[Any], totals: list[list[int]]) -> None:
    """Every task's partials, added up in task order into ``accs``, in place."""
    plan.source.begin_loop()
    tasks = plan.tasks()
    # Implicit multithreading asks for threads, not processes: a process started beside a
    # script runs that script again to find its functions, and the script asked for neither.
    parallel = plan.workers > 1 and not plan.implicit and plan.several()
    for parts, counts in _parallel(plan, tasks) if parallel else _serial(plan, tasks, accs):
        for at, (action, part) in enumerate(zip(plan.actions, parts, strict=False)):
            accs[at] = action.merge(accs[at], part)
        _add_counts(totals, counts)
