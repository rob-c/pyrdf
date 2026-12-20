"""``RDataFrame``: ROOT's declarative analysis, lazily, in one pass, a batch at a time.

    >>> df = RDataFrame("Events", "events.root")                        # doctest: +SKIP
    >>> two = df.Filter("nMuon == 2", "two muons")                      # doctest: +SKIP
    >>> mass = two.Define("m", "InvariantMass(Muon_pt, Muon_eta, Muon_phi, Muon_mass)")
    >>> h = mass.Histo1D(("m", "dimuon mass", 300, 0.25, 300), "m")     # doctest: +SKIP
    >>> h.GetValue().plot()                                             # doctest: +SKIP

Nothing is read until a result is asked for. ``Define`` and ``Filter``
describe a graph; ``Histo1D``, ``Count``, ``Sum`` and the other actions book
results on it and hand back a :class:`Result`, a promise of the value; the
first one asked for runs one event loop that fills every result booked so
far, reading each column once. The difference from ROOT is what a batch is:
ROOT calls the code of a ``Define`` or ``Filter`` once per entry, and here
expressions - and callables - work on a whole batch of entries at once, as
NumPy arrays and :class:`~xrdroot.Jagged` collections, so nothing loops over
entries in Python.

Every method has ROOT's name, and a snake_case one beside it: ``Define`` and
``define``, ``Histo1D`` and ``histo1d``, ``AsNumpy`` and ``as_numpy``.
"""

from __future__ import annotations

import inspect
import re
import weakref
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import Any, cast

import numpy as np
from pyhist.hist import Histogram
from pyrootfile.rntuple.convert import convert

from ..record_columns import SIZE_PREFIX
from . import actions
from . import hooks as _hooks
from .asked import asked
from .expression import Expression
from .graph import (
    Defined,
    Definition,
    EntryColumn,
    Filter,
    PerSample,
    Range,
    Root,
    Selector,
    SlotColumn,
    SourceColumn,
    Varied,
    chain_of,
    named_filters,
    plain,
)
from .loop import DEFAULT_STEP, Batch, Plan, execute
from .models import is_model, many_axes, model_of, split_arguments, unbraced, unranged
from .parallel import configured_workers
from .partway import Callback, on_partial_result
from .snapshot import MODES, Snapshot
from .sources import Empty, Source, open_named, wrap
from .values import NoDefaultColumns
from .variations import Universe, Variation, reaching

__all__ = [
    "RDataFrame",
    "RNode",
    "Result",
    "RunGraphs",
    "EnableImplicitMT",
    "DisableImplicitMT",
    "IsImplicitMTEnabled",
    "GetThreadPoolSize",
]

#: The number of worker processes a frame uses when it is not told: ``EnableImplicitMT`` sets it.
_IMPLICIT = [0]

#: The columns every frame has, that ROOT's ``GetColumnNames`` leaves out: the entry's
#: number and the slot at work - and the names they had when ROOT's frame was TDataFrame,
#: which it keeps as aliases of them.
SPECIAL = {"rdfentry_": EntryColumn("rdfentry_"), "rdfslot_": SlotColumn("rdfslot_")}
SPECIAL.update(tdfentry_=SPECIAL["rdfentry_"], tdfslot_=SPECIAL["rdfslot_"])

#: What a name ``Define`` makes may look like: C++'s identifiers.
IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
#: A column's name as it may be given for one that is not there: a C++ name, or names
#: joined by dots as a friend's and a member's are. Anything else given is an expression.
DOTTED = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*")
#: C++'s reserved words, which no column may be called; Python's - ``def``, ``lambda`` - may.
CPP_KEYWORDS = frozenset("""alignas alignof and and_eq asm auto bitand bitor bool break case catch
char char8_t char16_t char32_t class compl concept const consteval constexpr constinit const_cast
continue co_await co_return co_yield decltype default delete do double dynamic_cast else enum
explicit export extern false float for friend goto if inline int long mutable namespace new
noexcept not not_eq nullptr operator or or_eq private protected public register
reinterpret_cast requires return short signed sizeof static static_assert static_cast struct
switch template this thread_local throw true try typedef typeid typename union unsigned using
virtual void volatile wchar_t while xor xor_eq""".split())


def EnableImplicitMT(workers: int = 0) -> None:
    """``ROOT::EnableImplicitMT``: frames made from now on use this many worker processes.

    A first call chooses the requested count, bounded by hardware and
    ``ROOT_MAX_THREADS``; later calls keep that pool until it is disabled.
    Here workers are processes, so callables still have to be picklable.
    """
    if not IsImplicitMTEnabled():
        _IMPLICIT[0] = configured_workers(workers)


def DisableImplicitMT() -> None:
    """``ROOT::DisableImplicitMT``: back to one process, the deterministic default."""
    _IMPLICIT[0] = 0


def IsImplicitMTEnabled() -> bool:
    return _IMPLICIT[0] > 0


def GetThreadPoolSize() -> int:
    """The active implicit pool size, or zero while disabled; frames then use one."""
    return _IMPLICIT[0]


#: The columns a frame has defined, in the order it defined them: each name and how it is made.
Defines = tuple[tuple[str, Definition], ...]


#: The actions ROOT never writes code for, whatever their booking says of types.
TYPED = frozenset(
    {"Count", "Report", "Take", "AsNumpy", "Reduce", "Aggregate", "Foreach", "Fill", "Book"}
)


class Result:
    """``RResultPtr``: a result booked on a frame, computed the first time it is asked for.

        >>> n = df.Count()                         # doctest: +SKIP
        >>> n.GetValue()                           # runs the event loop, once
        >>> int(n), n.value                        # there already

    Asking for the value - :meth:`GetValue`, :attr:`value`, ``float()``,
    ``int()``, iterating, indexing, or any attribute of the value itself -
    runs the frame's event loop if it has not run since the result was
    booked, and that one loop computes every result booked so far.
    """

    __slots__ = (
        "__weakref__", "_graph", "_action", "_value", "_ready", "_error", "_partial", "_defined",
        "typed",
    )  # fmt: skip

    def __init__(self, graph: _Graph, action: actions.Action) -> None:
        self._graph = graph
        self._action = action
        self._value: Any = None
        self._ready = False
        #: Why the loop computing this failed, raised again whenever it is asked for.
        self._error: BaseException | None = None
        #: What a distributed task's loop left of this: its partial, not yet finished (see
        #: :mod:`.distributed`).
        self._partial: Any = None
        #: The columns defined by the frame it was booked on, for a drawing of the graph; of a
        #: varied result, which no frame booked, ``None``.
        self._defined: Defines | None = None
        #: Whether the booking said the types it works on, so that ROOT has no code to write
        #: for it when the loop starts - and puts it before those it has.
        self.typed = action.kind in TYPED

    def __repr__(self) -> str:
        if not self._ready:
            return f"<Result of {self._action.kind}, not yet computed>"
        return f"<Result of {self._action.kind}: {self._value!r}>"

    def IsReady(self) -> bool:
        """Has the loop that computes this run yet?"""
        return self._ready

    def GetValue(self) -> Any:
        """The value, running the event loop first if it has not run yet."""
        if self._error is not None:
            raise self._error
        if not self._ready:
            self._graph.run()
        return self._value

    @property
    def value(self) -> Any:
        return self.GetValue()

    def OnPartialResult(self, every: int, callback: Callable[[Any], Any]) -> Result:
        """Have the event loop call ``callback(so_far)`` with this result as it stands after
        every ``every`` entries, or once before the loop starts where ``every`` is 0."""
        on_partial_result(self, every, lambda slot, value: callback(value))
        return self

    def OnPartialResultSlot(self, every: int, callback: Callable[[int, Any], Any]) -> Result:
        """The same of ``callback(slot, so_far)``, the slot being the one that filled it."""
        on_partial_result(self, every, callback)
        return self

    def _set(self, value: Any) -> None:
        self._value = value
        self._ready = True

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        return getattr(self.GetValue(), name)

    def __float__(self) -> float:
        return float(self.GetValue())

    def __int__(self) -> int:
        return int(self.GetValue())

    def __index__(self) -> int:
        return int(self.GetValue())

    def __iter__(self) -> Iterator[Any]:
        return iter(self.GetValue())

    def __len__(self) -> int:
        return len(self.GetValue())

    def __getitem__(self, key: Any) -> Any:
        return self.GetValue()[key]

    def __str__(self) -> str:
        return str(self.GetValue())

    def __array__(self, dtype: Any = None, copy: Any = None) -> Any:
        return np.asarray(self.GetValue(), dtype=dtype)

    get_value = GetValue
    is_ready = IsReady


class _Graph:
    """What every frame derived from one ``RDataFrame`` shares: the data and the bookings."""

    def __init__(self, source: Source, workers: int, step: int) -> None:
        if step <= 0:
            raise ValueError("step must be at least one entry")
        if workers < 1:
            raise ValueError("workers must be at least one process")
        self.source = source
        self.sizes: set[str] = set()
        self.workers = workers
        #: Whether the workers are ``EnableImplicitMT``'s rather than this frame's own ask.
        self.implicit = False
        self.step = step
        self.root = Root()
        #: The results booked since the loop last ran.
        self.pending: list[Result] = []
        #: What looks at a result while the loop that is to run fills it: for that loop only.
        self.callbacks: list[Callback] = []
        #: Every named filter, in the order they were made.
        self.filters: list[Filter] = []
        self.runs = 0
        #: The columns an action or a callable reads when given none: ``RDataFrame``'s last
        #: argument, ``defaultColumns``.
        self.defaults: list[str] = []
        #: The graph as it is with each tag of each variation a result was asked for under,
        #: and the named filters made again there, which the loop counts with ``filters``.
        self.universes: dict[tuple[int, int], Universe] = {}
        self.varied_filters: list[Filter] = []
        #: Every ``DefinePerSample`` column, in the order they were made, for as long as a
        #: frame or a result still has it: ROOT runs each one's function whenever a loop
        #: gets to a file, whether a result of that loop reads the column or not.
        self.per_sample: list[weakref.ref[PerSample]] = []
        #: Whether the frame everything here is made from is one a program made of some data,
        #: which is drawn with all that was made from it, and not a snapshot's or a cache's.
        self.whole = True
        #: The snapshot that wrote the data, which is had for as long as a frame over it is.
        self.written: Result | None = None
        #: Every filter and range some frame or result still has, in the order they were made,
        #: with the columns defined above it; and every result still had, in the order booked.
        self.nodes: weakref.WeakKeyDictionary[Selector, Defines] = weakref.WeakKeyDictionary()
        self.booked: list[weakref.ref[Result]] = []
        #: The ones of them ROOT has written the code of, in the order it has them in then.
        self.settled: list[weakref.ref[Result]] = []

    def sampled(self) -> list[PerSample]:
        """The ``DefinePerSample`` columns still had by something."""
        alive = [(made, made()) for made in self.per_sample]
        self.per_sample = [made for made, found in alive if found is not None]
        return [found for _, found in alive if found is not None]

    def universe(self, variation: Variation, tag: int) -> Universe:
        """The one universe of a variation's tag, which every result varied by it shares."""
        key = (id(variation), tag)
        if key not in self.universes:
            self.universes[key] = Universe(variation, tag, self.varied_filters)
        return self.universes[key]

    def counted(self) -> list[Filter]:
        """Every filter the loop keeps the counts of: the named ones, and those of them
        made again in a universe."""
        return [*self.filters, *self.varied_filters]

    def book(self, action: actions.Action) -> Result:
        result = Result(self, action)
        self.pending.append(result)
        self.booked.append(weakref.ref(result))
        return result

    def settle(self) -> list[Result]:
        """Every result still had, in ROOT's order: at each loop, and each drawing of the graph,
        those booked since the last go after the rest, the ones that said their types first."""
        fresh = [made for made in (each() for each in self.booked) if made is not None]
        fresh.sort(key=lambda result: not result.typed)
        before = [made for made in (each() for each in self.settled) if made is not None]
        self.booked = []
        self.settled = [weakref.ref(result) for result in (*before, *fresh)]
        return [*before, *fresh]

    def run(self) -> None:
        """One event loop: every result booked since the last."""
        _run_together([self])


def _run_together(graphs: Sequence[_Graph]) -> None:
    """One loop over the data several graphs share, filling what each has booked."""
    pending = [result for graph in graphs for result in graph.pending]
    for graph in graphs:
        graph.settle()
        graph.pending = []
    values = _computed(graphs, pending)
    for graph in graphs:
        graph.runs += 1
    for result, value in zip(pending, values, strict=False):
        result._set(value)


def _computed(graphs: Sequence[_Graph], pending: list[Result]) -> list[Any]:
    """Every pending result's value; if the loop fails, it has failed for every one of them."""
    try:
        return execute(_plan_of(graphs, pending))
    except Exception as why:
        for result in pending:
            result._error = why
        raise


def _plan_of(graphs: Sequence[_Graph], pending: list[Result]) -> Plan:
    first = graphs[0]
    filters = [node for graph in graphs for node in graph.counted()]
    work = [result._action for result in pending]
    sampled = [made for graph in graphs for made in graph.sampled()]
    plan = Plan(first.source, work, filters, first.step, first.workers, sampled)
    plan.implicit = all(graph.implicit for graph in graphs)
    for graph in graphs:
        plan.callbacks += graph.callbacks
        graph.callbacks = []
    return plan


def _sharing(graph: _Graph) -> tuple[int, int, int]:
    source = graph.source
    underlying = getattr(source, "table", source)
    return id(underlying), graph.step, graph.workers


def RunGraphs(results: Iterable[Result]) -> int:
    """``ROOT::RDF::RunGraphs``: compute these results, in as few event loops as there can be.

    Results of one frame come from one loop, as always. Frames made
    separately over the very same tree, chain or RNTuple object - with the
    same ``step`` and ``workers`` - share one loop too, reading each column
    once for all of them. Gives the number of loops run.
    """
    graphs: dict[int, _Graph] = {}
    for result in results:
        if not result._ready:
            graphs.setdefault(id(result._graph), result._graph)
    groups: dict[tuple[int, int, int], list[_Graph]] = {}
    for graph in graphs.values():
        groups.setdefault(_sharing(graph), []).append(graph)
    for group in groups.values():
        _run_together(group)
    return len(groups)


def _source_of(args: tuple[Any, ...]) -> Source:
    if len(args) == 1 and isinstance(args[0], (int, np.integer)) and not isinstance(args[0], bool):
        return Empty(int(args[0]))
    if len(args) == 2 and isinstance(args[0], str):
        return open_named(args[0], args[1])
    if len(args) == 1:
        return wrap(args[0])
    raise TypeError(
        "an RDataFrame is made from a TTree, Chain or RNTuple; from a tree's name and a "
        "file, a list of them or a glob; or from a number of empty entries"
    )


def _defaults_of(args: tuple[Any, ...]) -> tuple[tuple[Any, ...], list[str]]:
    """The arguments that say where the data is, and the default columns after them:
    ``(tree name, files, columns)`` or ``(tree, columns)``."""
    named = len(args) == 3 and isinstance(args[0], str)
    handed = len(args) == 2 and not isinstance(args[0], str)
    if (named or handed) and isinstance(args[-1], (list, tuple)):
        return args[:-1], [str(each) for each in args[-1]]
    return args, []


def _parameters(function: Callable[..., Any], what: str) -> list[str]:
    """The columns a callable reads, when not told: the names of its parameters."""
    try:
        found = inspect.signature(function).parameters.values()
    except (TypeError, ValueError):
        found = None
    plain = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    if found is None or any(each.kind not in plain for each in found):
        raise TypeError(
            f"{what} was given a callable without the columns it reads, and they cannot be "
            f"read off its parameters; give columns=[...]"
        )
    return [each.name for each in found]


def _as_names(columns: Any) -> list[str]:
    if isinstance(columns, str):
        return [columns]
    return list(columns)


def _weighted_names(names: list[str], axes: int, weight: str | None, what: str) -> list[str]:
    """The columns a histogram of ``axes`` axes is filled from, its weight's last when it
    has one - refused in ROOT's words, which are its ``std::invalid_argument``'s."""
    extra = len(names) - axes
    if weight and extra == 1:
        raise ValueError(
            "The weight column was passed as an argument and at the same time the list of "
            "input columns contains one column more than the number of dimensions of the "
            f"histogram. Call as '{what}(model, cols, weightCol)'."
        )
    if extra not in (0, 1):
        raise ValueError("Wrong number of columns for the specified number of histogram axes.")
    return [*names, weight] if weight else names


def _histogram_action(node: Any, inputs: list[Any], booking: Any, what: str) -> actions.Action:
    """What fills a histogram from a model - ``booking`` is the model, its shape, the first
    column and whether it is weighted: the model's own bins, or, for a ``Histo1D`` model
    of no range, the bins its buffer finds, as ROOT's ``TH1`` of no range does."""
    model, shape, column, weighted = booking
    empty = unranged(model, column) if what == "Histo1D" else None
    if empty is not None:
        return actions.AutoHisto(node, inputs, weighted, empty)
    dimensions, profile = shape
    booked = model_of(model, dimensions, profile, column, what)
    return actions.Histo(node, inputs, booked, weighted, what)


class RDataFrame:
    """ROOT's ``RDataFrame``, over a tree, a chain, an RNTuple, or empty entries.

        >>> RDataFrame(tree)                                  # doctest: +SKIP
        >>> RDataFrame("Events", "events.root")               # doctest: +SKIP
        >>> RDataFrame("Events", ["a.root", "run2/*.root"])   # doctest: +SKIP
        >>> RDataFrame(1_000_000).Define("x", "rdfentry_ * 2.")   # doctest: +SKIP

    ``workers`` is the number of processes the event loop is shared across -
    :func:`EnableImplicitMT` sets what it is when not given, and it is one
    unless that was called - and ``step`` the number of entries in a batch.
    A frame made from a tree's name and files opens them, and closes them
    with :meth:`close` or a ``with`` block; one handed a tree leaves it be.

    Every transformation gives a new frame, sharing the graph with this one:
    ``Define``, ``Redefine``, ``DefinePerSample``, ``Alias``, ``Filter`` and
    ``Range``. Every action books a result and gives a :class:`Result`.
    """

    _graph: _Graph
    _node: Selector
    _columns: dict[str, Definition]
    _defined: list[str]

    def __init__(self, *args: Any, workers: int | None = None, step: int = DEFAULT_STEP) -> None:
        args, defaults = _defaults_of(args)
        source = _source_of(args)
        try:
            self._initialize(source, defaults, workers, step)
        except BaseException:
            if source.owned:
                source.close()
            raise

    def _initialize(self, source: Source, defaults: list[str],
                    workers: int | None, step: int) -> None:
        graph = _Graph(source, (_IMPLICIT[0] or 1) if workers is None else int(workers), step)
        graph.implicit = workers is None  # EnableImplicitMT's, not asked for by this frame
        graph.defaults = defaults
        columns: dict[str, Definition] = {name: SourceColumn(name) for name in source.names()}
        for size in source.size_columns():
            alias = "#" + size[len(SIZE_PREFIX):]
            graph.sizes.update((size, alias))
            columns[size] = columns[alias] = SourceColumn(size)
        self._set(graph, graph.root, {**columns, **SPECIAL}, [])

    def _set(
        self, graph: _Graph, node: Selector, columns: dict[str, Definition], defined: list[str]
    ) -> None:
        self._graph = graph
        self._node = node
        self._columns = columns
        self._defined = defined
        #: The columns ``Vary`` gave variations to, by column name, and every ``Vary`` made.
        self._varied: dict[str, Variation] = {}
        self._variations: list[Variation] = []

    def _derived(
        self,
        node: Selector | None = None,
        columns: dict[str, Definition] | None = None,
        defined: list[str] | None = None,
    ) -> RDataFrame:
        made = object.__new__(RDataFrame)
        made._set(
            self._graph,
            self._node if node is None else node,
            self._columns if columns is None else columns,
            self._defined if defined is None else defined,
        )
        made._varied = dict(self._varied)
        made._variations = list(self._variations)
        return made

    def __repr__(self) -> str:
        kind = "RDataFrame" if isinstance(self._node, Root) else "RNode"
        return (
            f"<{kind} over {self._graph.source.describe()}, {len(self.GetColumnNames())} columns>"
        )

    def close(self) -> None:
        """Close the files this frame opened itself; a tree it was handed is left open."""
        if self._graph.source.owned:
            self._graph.source.close()

    def __enter__(self) -> RDataFrame:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- columns -------------------------------------------------------------------

    def _column(self, name: str, what: str) -> Definition:
        """A column by name, or - as ROOT's actions do not, but it costs nothing - an expression."""
        found = self._columns.get(name)
        if found is not None:
            return found
        compiled = Expression(name, list(self._columns))
        return Defined(name, compiled, self._inputs(compiled), self._node)

    def _columns_of(self, names: Sequence[str], what: str) -> list[Definition]:
        """Each of ``names`` as :meth:`_column` finds it. The names among them that are
        no column's - names, and not expressions - are refused together, as ROOT refuses
        every unknown column of a call at once."""
        found: list[Definition] = []
        unknown: dict[str, str] = {}
        for name in names:
            try:
                found.append(self._column(name, what))
            except _hooks.formula_error_types() as why:
                if not DOTTED.fullmatch(name):
                    raise
                unknown.setdefault(name, str(why))
        if unknown:
            raise _hooks.unknown_columns(list(unknown), next(iter(unknown.values())))
        return found

    def _inputs(self, expression: Expression) -> dict[str, Definition]:
        """The columns an expression reads, in the order ROOT's has them made."""
        return {name: self._columns[name] for name in asked(expression.columns)}

    def _compute(
        self, compute: str | Callable[..., Any], columns: Sequence[str] | None, what: str
    ) -> tuple[Any, dict[str, Definition]]:
        if isinstance(compute, str):
            if columns is not None:
                raise TypeError(f"{what} reads the columns its expression names; give no columns")
            compiled = Expression(compute, list(self._columns))
            return compiled, self._inputs(compiled)
        if not callable(compute):
            raise TypeError(
                f"{what} takes an expression or a callable, not {type(compute).__name__}"
            )
        return compute, self._named(compute, columns, what)

    def _named(
        self, compute: Callable[..., Any], columns: Sequence[str] | None, what: str
    ) -> dict[str, Definition]:
        """The columns a callable reads, in the order it takes them: named, or its parameters'.

        They are keyed by position, since a callable may be given one column twice.
        """
        names = self._read_by(compute, what) if columns is None else _as_names(columns)
        missing = [name for name in names if name not in self._columns]
        if missing:
            raise KeyError(
                f"{what} reads {', '.join(map(repr, missing))}, which this frame has no column "
                f"called; there is {', '.join(self.GetColumnNames()) or 'none'}"
            )
        return {str(at): self._columns[name] for at, name in enumerate(names)}

    def _read_by(self, compute: Callable[..., Any], what: str, skip: int = 0) -> list[str]:
        """The columns a callable given none reads: as many default columns as it takes
        arguments, if the frame has that many, else those its parameters are named."""
        names = _parameters(compute, what)[skip:]
        defaults = self._graph.defaults
        return defaults[: len(names)] if len(defaults) >= len(names) else names

    def _check_new(self, name: str, what: str, *, callable_only: bool = False) -> None:
        reserved = not callable_only and isinstance(name, str) and name in CPP_KEYWORDS
        if not isinstance(name, str) or not IDENTIFIER.fullmatch(name) or reserved:
            raise ValueError(f"{what} makes a column called {name!r}, which is not a C++ name")
        if name in SPECIAL or name.startswith("rdf"):
            raise ValueError(f"{what} cannot make {name!r}: names beginning rdf are ROOT's own")
        if name in self._columns:
            raise ValueError(
                f"{what} makes {name!r}, and this frame has a column called that already; "
                f"Redefine replaces one"
            )

    def Define(
        self, name: str, expression: str | Callable[..., Any], columns: Sequence[str] | None = None
    ) -> RDataFrame:
        """A new column, made from others by a C++ expression or a Python callable.

            >>> df.Define("pt2", "pt * pt")                              # doctest: +SKIP
            >>> df.Define("good", "jet_pt[jet_pt > 30]")                 # doctest: +SKIP
            >>> df.Define("r", lambda x, y: np.hypot(x, y))              # doctest: +SKIP
            >>> df.Define("r", np.hypot, ["x", "y"])                     # doctest: +SKIP

        A callable is given the columns a batch at a time - NumPy arrays,
        :class:`~xrdroot.Jagged` collections, lists of strings - in the
        order of ``columns``, or of its own parameters' names when that is
        not given, and gives back one value per entry of the batch: an
        array, a ``Jagged`` of a collection per entry, or a list.
        """
        # A compiled callable accepts a column label without parsing it as C++ source.
        self._check_new(name, "Define", callable_only=getattr(expression, "_rdf_compiled", False))
        return self._defining(name, expression, columns, "Define")

    def DefineSlot(
        self, name: str, function: Callable[..., Any], columns: Sequence[str] | None = None
    ) -> RDataFrame:
        """A new column made by a callable that is told which slot is at work.

            >>> df.DefineSlot("r", lambda slot, x: drawn[slot].random(len(x)))  # doctest: +SKIP

        ``function`` is given the slot - the worker's number, one for a whole batch and
        zero where there is one worker - and then its columns a batch at a time, as
        :meth:`Define` gives them: for a callable that keeps something of its own for each
        worker. Given no ``columns`` it reads those its parameters after the first name.
        """
        self._check_new(name, "DefineSlot")
        return self._slotted(name, function, columns, [], "DefineSlot")

    def DefineSlotEntry(
        self, name: str, function: Callable[..., Any], columns: Sequence[str] | None = None
    ) -> RDataFrame:
        """:meth:`DefineSlot`, with the entries' numbers given after the slot:
        ``function(slot, entries, *columns)``."""
        self._check_new(name, "DefineSlotEntry")
        return self._slotted(name, function, columns, ["rdfentry_"], "DefineSlotEntry")

    def _slotted(
        self,
        name: str,
        function: Callable[..., Any],
        columns: Sequence[str] | None,
        first: list[str],
        what: str,
    ) -> RDataFrame:
        """A column of a callable given the slot, then the columns ``first``, then its own."""
        if isinstance(function, str) or not callable(function):
            raise TypeError(
                f"{what} takes a callable, which is given the slot, and not "
                f"{type(function).__name__}: an expression reads the slot as rdfslot_"
            )
        if columns is None:
            columns = self._read_by(function, what, 1 + len(first))

        def compute(slots: Any, *given: Any) -> Any:
            # one slot reads a whole batch; of no entries there is none to say which
            return function(int(slots[0]) if len(slots) else 0, *given)

        return self._defining(name, compute, ["rdfslot_", *first, *_as_names(columns)], what)

    def _defining(
        self,
        name: str,
        expression: str | Callable[..., Any],
        columns: Sequence[str] | None,
        what: str,
    ) -> RDataFrame:
        compute, inputs = self._compute(expression, columns, f"{what}({name!r})")
        made = Defined(name, compute, inputs, self._node)
        for earlier in reversed(self._defined):
            if made.joins(self._columns.get(earlier)):
                break
        defined = self._defined if name in self._defined else [*self._defined, name]
        return self._derived(columns={**self._columns, name: made}, defined=defined)

    def Vary(
        self,
        name: str | Sequence[str],
        expression: str | Callable[..., Any],
        variationTags: Sequence[str] | None = None,
        variationName: str = "",
        nVariations: int = 0,
        columns: Sequence[str] | None = None,
    ) -> RDataFrame:
        """Systematic variations of a column: one value per tag, from ``expression``.

            >>> varied = df.Vary("pt", scaled, ["down", "up"], columns=["pt"])  # doctest: +SKIP
            >>> variations_for(varied.Histo1D("pt")).keys()                     # doctest: +SKIP
            ['nominal', 'pt:down', 'pt:up']

        ``expression`` makes a collection per entry with one element per tag, in the tags'
        order - or, of several columns varied together, a collection per column of them -
        and the column keeps the values it had as the nominal. What is defined from it, or
        filtered on it, after this follows each tag in the results
        :func:`~.variations.variations_for` books; those are called ``<variationName>:<tag>``,
        by the column's name when the variation is given none. A ``Snapshot`` asked to include
        variations (``RSnapshotOptions.fIncludeVariations``) writes each tag as a branch of
        its own, ``<column>:<name>:<tag>``.
        """
        names = self._to_vary(name, variationName)
        tags = (
            tuple(str(tag) for tag in variationTags)
            if variationTags
            else tuple(str(index) for index in range(int(nVariations)))
        )
        if not tags:
            raise ValueError(
                "Vary needs the tags of its variations - variationTags=['down', 'up'] - or "
                "nVariations, and it was given neither"
            )
        compute, inputs = self._compute(expression, columns, f"Vary({name!r})")
        made = Defined(names[0], compute, inputs, self._node)
        return self._varying(Variation(str(variationName), names, tags, made))

    def _to_vary(self, name: str | Sequence[str], called: str) -> list[str]:
        """The columns a ``Vary`` names, each one this frame has and named once."""
        names = [name] if isinstance(name, str) else [str(each) for each in name]
        for each in names:
            if each not in self._columns:
                raise ValueError(
                    f"Vary varies a column this frame has, and it has none called {each!r}: "
                    "Define it before varying it"
                )
            if self.alias_of(each):
                raise ValueError(
                    f"Vary cannot vary {each!r}, which is another name for the column "
                    f"{self.alias_of(each)!r}: vary the column itself"
                )
        if len(set(names)) != len(names):
            raise ValueError(f"Vary was given a column more than once: {', '.join(names)}")
        if len(names) > 1 and not called:
            raise ValueError(
                f"Vary of several columns together - {', '.join(names)} - needs a name for "
                "the variation, which its results are called by: give variationName"
            )
        return names

    def _varying(self, variation: Variation) -> RDataFrame:
        """This frame with ``variation``'s columns marked as varied - under every name they
        go by, an alias being the column itself - for what is made from them after this."""
        columns = dict(self._columns)
        for name in variation.columns:
            nominal = self._columns[name]
            marked = Varied(nominal, variation, name)
            for known, definition in self._columns.items():
                if definition is nominal:
                    columns[known] = marked
        made = self._derived(columns=columns)
        made._varied = {**self._varied, **dict.fromkeys(variation.columns, variation)}
        made._variations = [*self._variations, variation]
        return made

    def alias_of(self, name: str) -> str | None:
        """The column ``name`` is another name for - what ``Alias`` gave it to - or ``None``
        for a column's own name."""
        found = self._columns[name].name
        return None if found == name else found

    def variations(self) -> list[Variation]:
        """Every ``Vary`` this frame's columns are under, in the order they were made."""
        return list(self._variations)

    def _varied_branch(self, name: str, column: str, variation: Variation, tag: int) -> RDataFrame:
        """A column a ``Vary`` writes but nobody names: ROOT's ``<column>:<name>:<tag>``.

        Its value is what the variation's expression makes of ``column`` for tag number
        ``tag`` - one number for a scalar column, one collection for a collection of them.
        """
        made = variation.picked(column, tag, called=name)
        return self._derived(columns={**self._columns, name: made})

    def Redefine(
        self, name: str, expression: str | Callable[..., Any], columns: Sequence[str] | None = None
    ) -> RDataFrame:
        """``Define`` of a column that is there already, which nodes after this see instead."""
        self._check_replaced(name, "Redefine")
        return self._defining(name, expression, columns, "Redefine")

    def RedefineSlot(
        self, name: str, function: Callable[..., Any], columns: Sequence[str] | None = None
    ) -> RDataFrame:
        """:meth:`DefineSlot` of a column that is there already."""
        self._check_replaced(name, "RedefineSlot")
        return self._slotted(name, function, columns, [], "RedefineSlot")

    def RedefineSlotEntry(
        self, name: str, function: Callable[..., Any], columns: Sequence[str] | None = None
    ) -> RDataFrame:
        """:meth:`DefineSlotEntry` of a column that is there already."""
        self._check_replaced(name, "RedefineSlotEntry")
        return self._slotted(name, function, columns, ["rdfentry_"], "RedefineSlotEntry")

    def _check_replaced(self, name: str, what: str) -> None:
        if name not in self._columns or name in SPECIAL:
            raise ValueError(f"{what} replaces a column, and this frame has none called {name!r}")
        if self.varying(name):
            raise ValueError(
                f"{what} cannot replace {name!r}, which depends on the variations "
                f"{', '.join(self.varying(name))}: redefine the column before it is varied"
            )

    def varying(self, name: str) -> list[str]:
        """The keys of the variations the column ``name`` depends on: its own, and those of
        the columns it is made from."""
        return sorted(reaching([self._columns[name]]))

    def DefinePerSample(self, name: str, function: Callable[[Any], Any]) -> RDataFrame:
        """A column of one value per file, from what ``function`` makes of the file.

        ``function`` is given a :class:`~.sources.SampleInfo` - ``id``,
        ``Contains(text)``, ``EntryRange()`` - and gives back a number. It is run as
        ROOT runs it: whenever a loop gets to a file, once for the file however many
        batches that is read in, and whether or not a result of that loop reads the
        column. With workers each task is told of its own entries instead, as each of
        ROOT's threads' tasks is.
        """
        self._check_new(name, "DefinePerSample")
        if not callable(function) or isinstance(function, str):
            raise _hooks.unsupported_error(
                "DefinePerSample takes a callable of the sample's information; a string "
                "expression is not given the sample to look at"
            )
        made = PerSample(name, function)
        self._graph.per_sample.append(weakref.ref(made))
        return self._derived(columns={**self._columns, name: made}, defined=[*self._defined, name])

    def Alias(self, alias: str, column: str) -> RDataFrame:
        """Another name for a column, which expressions and actions after this may use."""
        self._check_new(alias, "Alias")
        if column not in self._columns:
            raise KeyError(f"Alias names {column!r}, which this frame has no column called")
        columns = {**self._columns, alias: self._columns[column]}
        return self._derived(columns=columns, defined=[*self._defined, alias])

    def Filter(
        self,
        condition: str | Callable[..., Any],
        columns: Sequence[str] | str | None = None,
        name: str = "",
    ) -> RDataFrame:
        """Only the entries for which ``condition`` is true go on.

            >>> df.Filter("nMuon == 2", "two muons")                     # doctest: +SKIP
            >>> df.Filter(lambda pt: pt.max() > 30)                      # doctest: +SKIP

        As in ROOT, a string condition's second argument is the filter's
        name, which ``Report`` counts it under; a callable's is its columns.
        """
        if isinstance(columns, str):
            name, columns = columns, None
        compute, inputs = self._compute(condition, columns, "Filter")
        node = Filter(self._node, compute, inputs, name)
        self._graph.nodes[node] = self._defines()
        if name:
            self._graph.filters.append(node)
        return self._derived(node=node)

    def Range(self, begin: int, end: int | None = None, stride: int = 1) -> RDataFrame:
        """``Range(end)`` or ``Range(begin, end, stride)``: a span of the entries reaching here.

        ``end`` of ``0`` or ``None`` is no end. Once every result is past the
        end of a ``Range`` above it, the loop stops, reading no further.
        """
        if end is None:
            begin, end = 0, begin
        if begin < 0 or end < 0 or stride < 1 or (end and end < begin):
            raise ValueError(
                f"Range({begin}, {end}, {stride}) is not a span: begin and end are counts from "
                f"zero, end after begin, and the stride at least one"
            )
        node = Range(self._node, begin, end or None, stride)
        self._graph.nodes[node] = self._defines()
        return self._derived(node=node)

    def DefaultValueFor(self, column: str, value: Any) -> RDataFrame:
        """The data's ``column``, and ``value`` in each entry that has none of it - a file whose
        tree has no such branch, a friend with no entry to match (see :mod:`.missing`)."""
        from .missing import default_value_for

        return cast(RDataFrame, default_value_for(self, column, value))

    def FilterAvailable(self, column: str) -> RDataFrame:
        """Only the entries that have a value of the data's ``column`` go on."""
        from .missing import filter_available

        return cast(RDataFrame, filter_available(self, column))

    def FilterMissing(self, column: str) -> RDataFrame:
        """Only the entries that have no value of the data's ``column`` go on."""
        from .missing import filter_available

        return cast(RDataFrame, filter_available(self, column, missing=True))

    # -- what there is ---------------------------------------------------------------

    def GetColumnNames(self) -> list[str]:
        """Every column this frame can use, defined or the data's, in alphabetical order.

        ROOT gathers the names into a set and sorts them, so this order - and
        so the order of ``Display``, ``AsNumpy`` and ``Snapshot`` when not
        told which columns - is by name, not by when a column was defined.
        """
        return sorted(self._in_order())

    def _in_order(self) -> list[str]:
        """Every column: those defined here first, in turn, then the data's - as ``Snapshot``."""
        mine = [name for name in self._defined if name in self._columns]
        return mine + [name for name in self._columns if name not in SPECIAL and name not in mine
                       and name not in self._graph.sizes]

    @property
    def columns(self) -> list[str]:
        return self.GetColumnNames()

    def GetDefinedColumnNames(self) -> list[str]:
        return [name for name in self._defined if self._columns[name].name == name]

    def HasColumn(self, name: str) -> bool:
        return name in self._columns

    def GetFilterNames(self) -> list[str]:
        """The names of the named filters between the head of the graph and here."""
        return [node.name for node in named_filters(chain_of(self._node))]

    def GetNRuns(self) -> int:
        """How many event loops the graph has run."""
        return self._graph.runs

    def GetNSlots(self) -> int:
        """How many worker processes the loop is shared across."""
        return self._graph.workers

    def GetColumnType(self, name: str) -> str:
        """A column's C++ type, as ROOT names it: ``Float_t``, ``ROOT::VecOps::RVec<double>``."""
        from .types import cxx_type

        found = self._columns.get(name)
        if found is None:
            raise KeyError(f"this frame has no column called {name!r}")
        definition = plain(found)  # a varied column is of the type it was
        result_type: str | None = getattr(
            getattr(definition, "compute", None), "_rdf_return_type", None
        )
        declared = (self._graph.source.cxx_type(definition.name)
                    if isinstance(definition, SourceColumn) else result_type)
        if declared:
            return declared
        probe = Batch(self._graph.source, (0, 0), 0, None, {})
        return cxx_type(definition, probe.column(definition, self._node))

    def Describe(self) -> Any:
        """A description of the frame: its data, its columns and where each comes from."""
        from .types import describe

        return describe(self)

    # -- actions ---------------------------------------------------------------------

    def _book(self, action: actions.Action) -> Result:
        action.kept = [made for made in self._columns.values() if isinstance(made, PerSample)]
        result = self._graph.book(action)
        result._defined = self._defines()
        return result

    def _defines(self) -> Defines:
        """The columns defined so far and how each is made, an alias being none of them."""
        made = ((name, plain(self._columns[name])) for name in self._defined)
        return tuple((name, definition) for name, definition in made if definition.name == name)

    def _single(self, column: str | None, what: str) -> list[Definition]:
        if column is None or column == "":
            column = self._default_columns(1, what)[0]
        if not isinstance(column, str):
            raise TypeError(f"{what} takes the name of one column, not {type(column).__name__}")
        return self._columns_of([column], what)

    def _default_columns(self, count: int, what: str) -> list[str]:
        """The first ``count`` default columns, for an action given no column."""
        if len(self._graph.defaults) < count:
            raise NoDefaultColumns(
                f"{what} was given no column, and the frame has no default column for it: "
                f"name one, or make the frame with RDataFrame(tree, files, ['column'])",
                count, len(self._graph.defaults),
            )  # fmt: skip
        return self._graph.defaults[:count]

    def _or_defaults(self, args: tuple[Any, ...], model: Any, count: int, what: str) -> Any:
        """A histogram's arguments, the default columns after the model where ROOT takes
        them: when a column's name is left out or empty every column is the frame's, its
        first in turn - and the weight the one after, when its place was given a name."""
        first = list(args[:1]) if args and model is None and is_model(args[0]) else []
        names = unbraced(list(args[len(first):]))
        if len(names) > count + 1 or (len(names) >= count and all(names)):
            return args
        wanted = count + (len(names) > count)
        if any(names) and len(self._graph.defaults) < wanted:
            return args  # too few names and no default columns to be them: refused as given
        return (*first, *self._default_columns(wanted, what))

    def Count(self) -> Result:
        """How many entries reach here."""
        return self._book(actions.Count(self._node, []))


    def Sum(self, column: str | None = None, initial: Any = 0) -> Result:
        """Every value of a column added up; every element, of a collection - and
        ``initial`` with them, which is what ROOT's ``Sum<T>(column, initValue)`` starts at."""
        return self._book(actions.Sum(self._node, self._single(column, "Sum"), initial))

    def Mean(self, column: str | None = None) -> Result:
        return self._book(actions.Mean(self._node, self._single(column, "Mean")))

    def Min(self, column: str | None = None) -> Result:
        return self._book(actions.Extreme(self._node, self._single(column, "Min"), largest=False))

    def Max(self, column: str | None = None) -> Result:
        return self._book(actions.Extreme(self._node, self._single(column, "Max"), largest=True))

    def StdDev(self, column: str | None = None) -> Result:
        return self._book(actions.StdDev(self._node, self._single(column, "StdDev")))

    def Stats(self, column: str | None = None, weight: str | None = None) -> Result:
        """A ``TStatistic`` of a column: count, mean, spread, least and greatest."""
        inputs = self._single(column, "Stats") + (
            [] if weight is None else self._single(weight, "Stats")
        )
        return self._book(actions.Stats(self._node, inputs))

    def _histogram(
        self,
        args: tuple[Any, ...],
        model: Any,
        weight: str | None,
        shape: tuple[int, bool],
        what: str,
    ) -> Result:
        dimensions, profile = shape
        count = dimensions + (1 if profile else 0)
        model, names, weighted = split_arguments(self._or_defaults(args, model, count, what),
                                                 model, count, what)  # fmt: skip
        weight = weighted if weight is None else weight
        inputs = self._columns_of([*names, *([] if weight is None else [weight])], what)
        if model is None and what == "Histo1D":
            return self._book(actions.AutoHisto(self._node, inputs, weight is not None))
        if model is None:
            raise TypeError(
                f"{what} needs a model: ('name', 'title', bins...) or a booked histogram"
            )
        booking = (model, shape, names[0], weight is not None)
        return self._book(_histogram_action(self._node, inputs, booking, what))

    def Histo1D(self, *args: Any, model: Any = None, weight: str | None = None) -> Result:
        """A histogram of a column: ``Histo1D(model, column, weight)``, or ``Histo1D(column)``.

        A model is ``("name", "title", nbins, low, high)`` - or edges for the
        binning, or a booked :class:`~xrdroot.Histogram`; without one, 128
        bins spanning every value filled, as ROOT books them.
        """
        return self._histogram(args, model, weight, (1, False), "Histo1D")

    def Histo2D(self, *args: Any, model: Any = None, weight: str | None = None) -> Result:
        """``Histo2D(model, x, y, weight)``: a histogram of two columns against each other."""
        return self._histogram(args, model, weight, (2, False), "Histo2D")

    def Histo3D(self, *args: Any, model: Any = None, weight: str | None = None) -> Result:
        """``Histo3D(model, x, y, z, weight)``."""
        return self._histogram(args, model, weight, (3, False), "Histo3D")

    def Profile1D(self, *args: Any, model: Any = None, weight: str | None = None) -> Result:
        """``Profile1D(model, x, value, weight)``: the mean of one column in bins of another."""
        return self._histogram(args, model, weight, (1, True), "Profile1D")

    def Profile2D(self, *args: Any, model: Any = None, weight: str | None = None) -> Result:
        """``Profile2D(model, x, y, value, weight)``."""
        return self._histogram(args, model, weight, (2, True), "Profile2D")

    def HistoND(
        self, model: Any, columns: Sequence[str], weight: str | None = None
    ) -> Result:
        """``HistoND(model, columns, weight)``: a histogram of many axes, a column an axis.

        The model is a histogram of many axes already booked, whose bins and titles
        are used and whose contents are not. A weight is a column named apart - or, as
        ROOT still takes it, one more column in the list than the model has axes - and
        with one the histogram keeps its squared weights, as ROOT's does.
        """
        return self._many_axes(model, columns, weight, "HistoND")

    def HistoNSparseD(
        self, model: Any, columns: Sequence[str], weight: str | None = None
    ) -> Result:
        """``HistoNSparseD(model, columns, weight)``: :meth:`HistoND` of a sparse model,
        which keeps only the bins the entries fill."""
        return self._many_axes(model, columns, weight, "HistoNSparseD")

    def _many_axes(self, model: Any, columns: Any, weight: str | None, what: str) -> Result:
        booked = many_axes(model, what)
        names = _weighted_names(_as_names(columns), booked.dimensions, weight, what)
        inputs = self._columns_of(names, what)
        return self._book(actions.HistoND(self._node, inputs, booked, what))

    def Graph(self, x: str = "", y: str = "") -> Result:
        """A ``TGraph`` of one column against another, a point per entry (or element): of
        the frame's first two default columns, as ROOT has it, with either left out."""
        names = [x, y] if x and y else self._default_columns(2, "Graph")
        inputs = [found for name in names for found in self._single(name, "Graph")]
        return self._book(actions.GraphAction(self._node, inputs))

    def GraphAsymmErrors(
        self, x: str = "", y: str = "", exl: str = "", exh: str = "",
        eyl: str = "", eyh: str = "",
    ) -> Result:  # fmt: skip
        """A ``TGraphAsymmErrors`` of ``y`` against ``x``, a point per entry (or element),
        its bars from four more columns: the low and the high one along x, then along y.

        With any of the six left out the frame's first six default columns are the six, as
        ROOT has it. A graph with bars along one axis only is given a column of zeros for
        the other's.
        """
        what = "GraphAsymmErrors"
        names = [x, y, exl, exh, eyl, eyh]
        if not all(names):
            names = self._default_columns(6, what)
        inputs = [found for name in names for found in self._single(name, what)]
        return self._book(actions.GraphAsymmErrors(self._node, inputs))

    def Take(self, column: str | None = None) -> Result:
        """A column's values, as one array, ``Jagged`` or list, in the order of the entries."""
        return self._book(actions.Take(self._node, self._single(column, "Take")))

    def Fill(self, target: Any, columns: Sequence[str]) -> Result:
        """``Fill(object, columns)``: an object with a ``Fill`` filled with the columns.

        A histogram is filled as ``Histo1D`` fills its model - a column more
        than it has axes is the weight - and handed back; anything else has
        its ``Fill`` called with each entry's values, in order.
        """
        names = _as_names(columns)
        inputs = self._columns_of(names, "Fill")
        if isinstance(target, Histogram):
            weighted = len(names) > len(target.shape)
            return self._book(actions.Histo(self._node, inputs, target, weighted, "Fill"))
        return self._book(actions.FillObject(self._node, inputs, target))

    def _names(self, columns: Any, exclude: Any, what: str) -> list[str]:
        """The columns an action takes: every one readable, those a pattern finds, or a list."""
        order = self._in_order() if what == "Snapshot" else self.GetColumnNames()
        if columns is None:
            chosen = self._readable(order)
        elif isinstance(columns, str):
            pattern = re.compile(columns)
            matches = pattern.fullmatch if what == "Snapshot" and columns else pattern.search
            chosen = [name for name in order if matches(name)]
        else:
            chosen = list(columns)
        if what == "Snapshot" and (columns is None or isinstance(columns, str)):
            chosen = [n for n in chosen if not (n.startswith(("rdf", "tdf")) and n.endswith("_"))]
        left_out = set(_as_names(exclude or []))
        return [name for name in chosen if name not in left_out]

    def _readable(self, order: list[str]) -> list[str]:
        """The columns of ``order`` that can be read or computed: data that decode, or made."""
        readable = set(self._graph.source.readable())
        return [name for name in order if name in readable or self._made(name)]

    def _made(self, name: str) -> bool:
        return not isinstance(self._columns[name], SourceColumn)

    def AsNumpy(
        self, columns: Sequence[str] | str | None = None, exclude: Sequence[str] | None = None
    ) -> Result:
        """Columns as a dict of arrays - ``Jagged`` for collections - every one unless told.

        ``columns`` is a list of names, or a regular expression the names are
        matched against; ``exclude`` names columns to leave out.
        """
        names = self._names(columns, exclude, "AsNumpy")
        inputs = self._columns_of(names, "AsNumpy")
        return self._book(actions.AsNumpy(self._node, inputs, names))

    def Cache(
        self, columns: Sequence[str] | str | None = None, exclude: Sequence[str] | None = None
    ) -> RDataFrame:
        """``Cache``: the columns - every one, or those named - of the entries that pass, read
        once when the cache is first used, keeping aliases and collection boundaries."""
        from .tabular import Cached

        names = self._names(columns, exclude, "Cache")
        source = Cached(names, self.AsNumpy(names), self.Count(), self.GetColumnType)
        made = RDataFrame(source)
        made._graph.whole = False
        return made

    def _library(self, library: str, columns: Any) -> Any:
        return convert(self.AsNumpy(columns).GetValue(), library)

    def to_numpy(self, columns: Sequence[str] | str | None = None) -> Any:
        """``AsNumpy``, computed now: a dict of arrays."""
        return self._library("np", columns)

    def to_pandas(self, columns: Sequence[str] | str | None = None) -> Any:
        """The columns as a pandas DataFrame, computed now."""
        return self._library("pd", columns)

    def to_awkward(self, columns: Sequence[str] | str | None = None) -> Any:
        return self._library("ak", columns)

    def to_arrow(self, columns: Sequence[str] | str | None = None) -> Any:
        return self._library("pa", columns)

    def to_polars(self, columns: Sequence[str] | str | None = None) -> Any:
        return self._library("pl", columns)

    def Reduce(self, function: Callable[[Any, Any], Any], column: Any, init: Any = 0) -> Result:
        """Every value folded together by ``function``: ``np.add``, ``max``, any of two."""
        if isinstance(column, (list, tuple)) and len(column) == 1:
            column = column[0]
        return self._book(
            actions.Reduce(self._node, self._single(column, "Reduce"), function, init)
        )

    def Aggregate(
        self,
        aggregator: Callable[..., Any],
        merger: Callable[[Any, Any], Any],
        column: str,
        init: Any = None,
    ) -> Result:
        """``aggregator(acc, batch_values)`` per batch, from ``init``; ``merger(a, b)`` across."""
        inputs = self._single(column, "Aggregate")
        return self._book(actions.Aggregate(self._node, inputs, aggregator, merger, init))

    def Book(
        self, target: Any, columns: Sequence[str], shown: Callable[[Any], Any] | None = None
    ) -> Result:
        """Fill ``target`` with the entries of ``columns``, lazily.

        A RooFit helper is filled a batch at a time, in the order of the entries, as the
        loop reads them; a ``Detail::RDF::RActionImpl`` - one that has an ``Exec`` - is
        told each entry in turn, between its own ``Initialize`` and ``Finalize``. Either
        way the booked result is what the object holds once the loop is done, so several
        ``Book``s of one frame cost one loop.

        Such a helper's ``GetSampleCallback`` gives a function of a slot and a sample's
        information, called whenever the loop gets to a file; ``shown`` makes of that
        information what the function is to be given, where it is not the frame's own.
        """
        inputs = self._columns_of(_as_names(columns), "Book")
        # A program's own ``RActionImpl`` is told each entry (``Exec``); anything else is
        # filled a whole column at a time, as RooFit's helpers are (``fill_columns``). The
        # batch path is asked first, since a RooFit helper may inherit an ``Exec`` it never
        # uses.
        if hasattr(target, "Exec") and not hasattr(target, "fill_columns"):
            return self._book(actions.Custom(self._node, inputs, target, shown))
        return self._book(actions.Book(self._node, inputs, target))

    def _foreach(self, function: Callable[..., Any], columns: Any, slot: bool) -> None:
        what = "ForeachSlot" if slot else "Foreach"
        if columns is None:
            names = self._read_by(function, what, 1 if slot else 0)
        else:
            names = _as_names(columns)
        inputs = self._columns_of(names, what)
        self._book(actions.Foreach(self._node, inputs, function, slot)).GetValue()

    def Foreach(self, function: Callable[..., Any], columns: Sequence[str] | None = None) -> None:
        """Run ``function`` on the columns of every batch, now: ROOT's instant action."""
        self._foreach(function, columns, slot=False)

    def ForeachSlot(
        self, function: Callable[..., Any], columns: Sequence[str] | None = None
    ) -> None:
        """``Foreach``, with the slot number first."""
        self._foreach(function, columns, slot=True)

    def Display(
        self, columns: Sequence[str] | str | None = None, rows: int = 5, elements: int = 10
    ) -> Result:
        """A box of the first ``rows`` entries of the columns, as ROOT's ``Display`` draws."""
        names = self._names(columns, None, "Display")
        inputs = [self._column(name, "Display") for name in names]
        return self._book(actions.DisplayAction(self._node, inputs, rows, elements))

    def Report(self) -> Result:
        """The cut flow of the named filters above here, or of all of them at the head.

        The head is the frame as it was made: with a column defined on it, it is to ROOT a
        node of its own, which has no named filter above it and so reports none.
        """
        whole = isinstance(self._node, Root) and not self._defined
        every = (lambda: list(self._graph.filters)) if whole else None
        return self._book(actions.Report(self._node, every))

    def Snapshot(
        self,
        tree_name: str,
        filename: str,
        columns: Sequence[str] | str | None = None,
        *,
        rntuple: bool = False,
        compression: str | None = "zlib",
        mode: str = "RECREATE",
        lazy: bool = False,
        auto_flush: int = 0,
        include_variations: bool = False,
        vector_factory: Callable[[str], Any] | None = None,
        level: int | None = None,
        ntuple_options: dict[str, Any] | None = None,
        ntuple_fields: dict[str, tuple[Any, Callable[[Any], Any] | None]] | None = None,
        overwrite: bool | None = None,
    ) -> Any:
        """Write the entries reaching here, and the columns asked for, to a new file.

        The columns are every one this frame has unless told - a list, or a
        regular expression - and go into a ``TTree`` called ``tree_name``, or
        an RNTuple with ``rntuple=True``. As in ROOT this runs the event loop
        now, with every other result booked, and gives back a frame over what
        it wrote; ``lazy=True`` gives a :class:`Result` of that frame instead.
        ``auto_flush`` - ROOT's ``fAutoFlush`` - ends a cluster of the tree
        every so many entries. ``include_variations`` - ROOT's
        ``fIncludeVariations`` - writes a branch for every tag of every column
        ``Vary`` gave variations to. A ``vector_factory`` can select a different
        container for numeric tree columns by their array type code.
        For RNTuple output, each entry in ``ntuple_fields`` maps an input name
        to its field declaration and an optional batch converter. Converters
        run after selection and must preserve entry order and count.
        """
        if mode not in MODES:
            raise ValueError(f"Snapshot's mode is one of {', '.join(MODES)}, not {mode!r}")
        names = self._names(columns, None, "Snapshot")
        if rntuple and (columns is None or (isinstance(columns, str) and not columns)):
            # Writing a record already writes every one of its member fields.
            selected = set(names)
            names = [n for n in names if n.partition(".")[0] not in selected or "." not in n
                     or self._made(n)]
        if not names:
            raise ValueError("Snapshot has no columns to write: name at least one")
        writing, names = self._with_variations(names) if include_variations else (self, names)
        inputs = writing._columns_of(names, "Snapshot")
        action = Snapshot(
            writing._node, inputs, (tree_name, filename), rntuple, compression, mode, auto_flush,
            vector_factory, level, ntuple_options, overwrite,
        )
        if rntuple:
            for output, source in zip(action.output_names, inputs, strict=True):
                if ntuple_fields and source.name in ntuple_fields:
                    spec, converter = ntuple_fields[source.name]
                    action.declared[output] = spec
                    if converter is not None:
                        action.converters[output] = converter
                elif isinstance(source, SourceColumn):
                    spec = self._graph.source.ntuple_spec(source.name)
                    if spec is not None:
                        action.declared[output] = spec
        result = _Reopened(self._book(action), self._graph, action.output_names)
        return result if lazy else result.GetValue()

    def _with_variations(self, names: list[str]) -> tuple[RDataFrame, list[str]]:
        """This frame with every varied column's tags as columns, and every name to write."""
        writing, written = self, list(names)
        for column in names:
            variation = self._varied.get(column)
            if variation is None:
                continue
            for index, branch in enumerate(variation.branches(column)):
                writing = writing._varied_branch(branch, column, variation, index)
                written.append(branch)
        return writing, written

    # -- the snake_case spellings ----------------------------------------------------

    define = Define
    define_slot = DefineSlot
    define_slot_entry = DefineSlotEntry
    redefine = Redefine
    redefine_slot = RedefineSlot
    redefine_slot_entry = RedefineSlotEntry
    vary = Vary
    define_per_sample = DefinePerSample
    alias = Alias
    filter = Filter
    range = Range
    count = Count
    sum = Sum
    mean = Mean
    min = Min
    max = Max
    std_dev = StdDev
    stddev = StdDev
    stats = Stats
    histo1d = Histo1D
    histo2d = Histo2D
    histo3d = Histo3D
    histo_nd = HistoND
    histo_n_sparse_d = HistoNSparseD
    profile1d = Profile1D
    profile2d = Profile2D
    graph = Graph
    take = Take
    as_numpy = AsNumpy
    reduce = Reduce
    aggregate = Aggregate
    foreach = Foreach
    foreach_slot = ForeachSlot
    display = Display
    report = Report
    snapshot = Snapshot
    get_column_names = GetColumnNames
    get_defined_column_names = GetDefinedColumnNames
    get_column_type = GetColumnType
    get_filter_names = GetFilterNames
    has_column = HasColumn
    get_n_runs = GetNRuns
    get_n_slots = GetNSlots
    describe = Describe


#: ROOT's name for a frame derived from another: here they are the same class.
RNode = RDataFrame


class _Reopened:
    """``Snapshot``'s result: a frame over the file written, opened when first asked for, its
    default columns the ones written, as ROOT's is."""

    def __init__(self, written: Result, graph: _Graph, columns: list[str]) -> None:
        self._written = written
        self._graph = graph
        self._columns = columns
        self._frame: RDataFrame | None = None

    @property
    def _action(self) -> actions.Action:
        """The action that writes the file, which is what is booked for this result."""
        return self._written._action

    def IsReady(self) -> bool:
        return self._written.IsReady()

    def GetValue(self) -> RDataFrame:
        if self._frame is None:
            tree_name, filename = self._written.GetValue()
            self._frame = RDataFrame(
                tree_name,
                filename,
                self._columns,
                workers=self._graph.workers,
                step=self._graph.step,
            )
            self._frame._graph.whole, self._frame._graph.written = False, self._written
        return self._frame

    @property
    def value(self) -> RDataFrame:
        return self.GetValue()

    get_value = GetValue
    is_ready = IsReady
