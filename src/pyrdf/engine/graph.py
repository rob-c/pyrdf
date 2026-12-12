"""The computation graph: which entries reach a node, and how each column is made.

An ``RDataFrame`` is a graph built before anything is read. Its *selecting*
nodes decide which entries go on: the root lets every entry through, a
:class:`Filter` those its condition passes, a :class:`Range` those in its
span of what reached it. A ``Define`` does not select - it adds a column to
what the frame after it can see - so a frame is a selecting node and the
columns visible there, and ``Define`` makes a new frame over the same node.

A column is a :class:`Definition`: a column of the data, an entry or slot
number, or a :class:`Defined` one, made by an expression or a callable from
other columns. A defined column belongs to the node it was defined at, and
is computed for exactly the entries that reach that node - never for one a
filter above it rejected, as ROOT has it.

``Vary`` puts a :class:`Varied` in a column's place: the same values to the
loop, and the mark by which what is defined from the column *afterwards* is
known to follow its variations (see :mod:`.variations`).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from .expression import Expression

__all__ = [
    "Definition",
    "SourceColumn",
    "RawColumn",
    "Availability",
    "EntryColumn",
    "SlotColumn",
    "Defined",
    "PerSample",
    "Varied",
    "plain",
    "read_by",
    "Selector",
    "Root",
    "Filter",
    "Range",
    "chain_of",
]


class Definition:
    """How one column is made."""

    __slots__ = ("name",)

    def __init__(self, name: str) -> None:
        self.name = name

    @property
    def origin(self) -> str:
        """Where the column comes from, as ``Describe`` says it."""
        return "Dataset"


class SourceColumn(Definition):
    """A column the data has: a branch of a tree, a field of an RNTuple."""

    __slots__ = ()


class RawColumn(SourceColumn):
    """A column of the data as it is read, an entry that has no value of it read as zero:
    what ``DefaultValueFor`` puts its value in place of."""

    __slots__ = ()


class Availability(Definition):
    """Whether each entry has a value of the data's column ``name`` - one a file's tree has no
    branch for, or a friend no matching entry for, has none: what ``FilterAvailable``,
    ``FilterMissing`` and ``DefaultValueFor`` read."""

    __slots__ = ()


class EntryColumn(Definition):
    """``rdfentry_``: the number of each entry in the data, counting from zero."""

    __slots__ = ()


class SlotColumn(Definition):
    """``rdfslot_``: the number of the worker processing each entry, zero when there is one."""

    __slots__ = ()


class Defined(Definition):
    """A column made from others, at the node it was defined at.

    ``compute`` is an :class:`~.expression.Expression`, or a callable given
    the input columns a batch at a time; ``inputs`` are the definitions of
    the columns it reads, by the names it reads them by.
    """

    __slots__ = ("compute", "inputs", "selector", "group")

    def __init__(
        self,
        name: str,
        compute: Expression | Callable[..., Any],
        inputs: dict[str, Definition],
        selector: Selector,
    ) -> None:
        super().__init__(name)
        self.compute = compute
        self.inputs = inputs
        self.selector = selector
        #: The callables of no columns defined one after another at this node, this one
        #: among them: ROOT calls each once an entry, in their order, and so does the loop.
        self.group: list[Defined] = [self] if self.nullary else []

    @property
    def nullary(self) -> bool:
        """Whether this is a callable of no columns: one whose values come from what it holds."""
        return not isinstance(self.compute, Expression) and not self.inputs

    def joins(self, previous: Definition | None) -> None:
        """Take the place after ``previous`` among the callables of no columns at this node."""
        same = isinstance(previous, Defined) and previous.selector is self.selector
        if same and previous.nullary:  # type: ignore[union-attr]
            self.group = previous.group  # type: ignore[union-attr]
            self.group.append(self)

    @property
    def origin(self) -> str:
        return "Define"


class PerSample(Definition):
    """``DefinePerSample``: one value per file of the data, from what the file is."""

    #: Weakly referred to by the graph, which runs every such column's function while some
    #: frame still has the column.
    __slots__ = ("__weakref__", "compute")

    def __init__(self, name: str, compute: Callable[[Any], Any]) -> None:
        super().__init__(name)
        self.compute = compute

    @property
    def origin(self) -> str:
        return "DefinePerSample"


class Varied(Definition):
    """A column ``Vary`` gave other values to, as everything made from it afterwards reads it.

    To the loop it is the values the column had - ``nominal`` - so varying a column changes
    no result by itself. ``variation`` is the ``Vary`` that put it there and ``column`` the
    name that one varies it by: in a universe of that variation the column is one of its
    tags' values instead (see :mod:`.variations`). A column defined before the ``Vary``
    holds the nominal definition itself, not this, and so stays as it is in every universe
    - which is how ROOT has it.
    """

    __slots__ = ("nominal", "variation", "column")

    def __init__(self, nominal: Definition, variation: Any, column: str) -> None:
        super().__init__(nominal.name)
        self.nominal = nominal
        self.variation = variation
        self.column = column

    @property
    def origin(self) -> str:
        return self.nominal.origin


def plain(definition: Definition) -> Definition:
    """How a column's own values are made, whatever variations ``Vary`` laid over it."""
    while isinstance(definition, Varied):
        definition = definition.nominal
    return definition


def read_by(definition: Definition) -> Sequence[Definition]:
    """The definitions one's values are made from: a defined column's inputs, a varied
    one's nominal, and none of a column that is the data's."""
    if isinstance(definition, Defined):
        return list(definition.inputs.values())
    if isinstance(definition, Varied):
        return [definition.nominal]
    return []


class Selector:
    """A node that decides which entries go on to the nodes below it."""

    #: Weakly referred to by the graph, which lists the nodes some frame still has.
    __slots__ = ("__weakref__", "parent")

    def __init__(self, parent: Selector | None) -> None:
        self.parent = parent


class Root(Selector):
    """The head of the graph: every entry of the data."""

    __slots__ = ()

    def __init__(self) -> None:
        super().__init__(None)


class Filter(Selector):
    """The entries whose condition holds, of those that reached it.

    ``condition`` is an expression or a callable, ``inputs`` the columns it
    reads, and ``name`` what ``Report`` calls it; a filter given no name is
    not in the report, as in ROOT.
    """

    __slots__ = ("condition", "inputs", "name")

    def __init__(
        self,
        parent: Selector,
        condition: Expression | Callable[..., Any],
        inputs: dict[str, Definition],
        name: str,
    ) -> None:
        super().__init__(parent)
        self.condition = condition
        self.inputs = inputs
        self.name = name


class Range(Selector):
    """``Range(begin, end, stride)``: a span of the entries that reached it, counted as they do."""

    __slots__ = ("begin", "end", "stride")

    def __init__(self, parent: Selector, begin: int, end: int | None, stride: int) -> None:
        super().__init__(parent)
        self.begin = begin
        self.end = end
        self.stride = stride


def chain_of(node: Selector) -> list[Selector]:
    """Every selecting node from the root down to ``node``, in that order."""
    found: list[Selector] = []
    at: Selector | None = node
    while at is not None:
        found.append(at)
        at = at.parent
    return found[::-1]


def named_filters(nodes: Sequence[Selector]) -> list[Filter]:
    """The filters among ``nodes`` that ``Report`` counts: those with names."""
    return [node for node in nodes if isinstance(node, Filter) and node.name]
