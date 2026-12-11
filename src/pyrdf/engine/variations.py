"""Systematic variations: a column's other values, and every result that follows each of them.

``Vary`` gives a column other values beside the ones it has - the *nominal* - one for each
*tag* of a *variation*: ``Vary("pt", "ROOT::RVecD{pt * 0.9, pt * 1.1}", ["down", "up"])``.
:func:`variations_for` then books a result again for each tag it depends on, in the graph as
it is with that tag's values in the column's place - a *universe* - so that every ``Define``
made from the column and every ``Filter`` reading it follows, and one loop over the data
fills the nominal result and all the others.

What follows a variation is settled by position, as in ROOT: a column defined before the
``Vary`` goes on reading the nominal values, one defined after it reads the varied ones. So
``Vary`` puts a :class:`~.graph.Varied` in the column's place for the frames after it, and a
universe is the graph with the ``Varied`` of one variation replaced by one tag's values.
Nodes and definitions that do not read one are the very objects they were, so what the
universes have in common is worked out once for all of them.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from typing import Any

import numpy as np
from pyrootfile.jagged import Jagged

from .graph import Defined, Definition, Filter, Range, Selector, Varied, chain_of, read_by
from .loop import column_of

__all__ = [
    "NOMINAL", "Variation", "Universe", "ResultMap", "keys_of", "reaching", "variations_for",
]  # fmt: skip

#: The key of the result as it is with no column varied, as ROOT calls it.
NOMINAL = "nominal"


class Variation:
    """One ``Vary``: the columns it varies together, its tags, and what makes their values.

    ``definition`` makes a collection per entry: of one column, a value for each tag; of
    several, a collection for each column, of a value for each tag - ROOT's ``RVec<T>`` and
    ``RVec<RVec<T>>``. ``name`` is the name the variation was given, empty when it was given
    none: its results are then called by the column, as ROOT calls them.
    """

    __slots__ = ("name", "columns", "tags", "definition")

    def __init__(
        self, name: str, columns: Sequence[str], tags: Sequence[str], definition: Defined
    ) -> None:
        self.name = name
        self.columns = tuple(columns)
        self.tags = tuple(tags)
        self.definition = definition

    def __repr__(self) -> str:
        return f"<Variation {self.called} of {', '.join(self.columns)}: {', '.join(self.tags)}>"

    @property
    def called(self) -> str:
        """The name its results go under: its own, or the column's."""
        return self.name or self.columns[0]

    def keys(self) -> list[str]:
        """What each tag's results are called: ``<name>:<tag>``."""
        return [f"{self.called}:{tag}" for tag in self.tags]

    def branches(self, column: str) -> list[str]:
        """The branch name of each tag: ``<column>:<name>:<tag>``, or ``<column>:<tag>`` unnamed."""
        middle = f":{self.name}" if self.name else ""
        return [f"{column}{middle}:{tag}" for tag in self.tags]

    def picked(self, column: str, tag: int, called: str | None = None) -> Defined:
        """The column ``column`` is with tag number ``tag``'s values - called ``called``, when
        it is to be a column of another name."""
        pick = _Pick(self.called, len(self.tags), self._place(column), tag)
        home = self.definition.selector
        return Defined(called or column, pick, {"0": self.definition}, home)

    def _place(self, column: str) -> int | None:
        """Which of the collections an entry is given holds ``column``'s values: ``None`` when
        the variation is of one column, whose values are the entry's collection itself."""
        return self.columns.index(column) if len(self.columns) > 1 else None


class _Pick:
    """One tag's values of one column, out of what a variation's expression made of a batch.

    It checks, as ROOT does when it evaluates the expression, that each entry was given as
    many values as the variation has tags.
    """

    __slots__ = ("called", "count", "place", "tag")

    def __init__(self, called: str, count: int, place: int | None, tag: int) -> None:
        self.called = called
        self.count = count
        self.place = place
        self.tag = tag

    def __call__(self, made: Any) -> Any:
        if isinstance(made, Jagged) and self.place is None:
            return self._of_collections(made)
        rows = [self._of_entry(entry) for entry in made]
        return column_of(rows, len(rows))

    def _of_collections(self, made: Jagged) -> Any:
        """A batch of one collection per entry, which is the tags' values of the column."""
        sizes = np.diff(made.offsets)
        wrong = np.flatnonzero(sizes != self.count)
        if len(wrong):
            raise self._miscounted(int(sizes[wrong[0]]))
        return made.content[made.offsets[:-1] + self.tag]

    def _of_entry(self, entry: Any) -> Any:
        values = entry if self.place is None else entry[self.place]
        if len(values) != self.count:
            raise self._miscounted(len(values))
        return values[self.tag]

    def _miscounted(self, found: int) -> RuntimeError:
        return RuntimeError(
            f'The evaluation of the expression for variation "{self.called}" resulted in '
            f"{found} values, but {self.count} were expected."
        )


class Universe:
    """The graph as it is with one tag of one variation in its columns' place.

    A definition or a node that reads nothing of the variation is itself here, so its
    values are the ones the nominal graph worked out; one that does is made again, once,
    and kept, so every result booked in this universe shares it.
    """

    def __init__(self, variation: Variation, tag: int, counted: list[Filter]) -> None:
        self.variation = variation
        self.tag = tag
        #: Where a named filter made again here is put, for the loop to count as it counts
        #: the ones a program named.
        self.counted = counted
        # What has been made again, each beside what it was made from - kept, so that it
        # is not collected and its place in memory given to another.
        self._definitions: dict[int, tuple[Definition, Definition]] = {}
        self._nodes: dict[int, tuple[Selector, Selector]] = {}

    def definition(self, given: Definition) -> Definition:
        """``given`` as it is in this universe."""
        key = id(given)
        if key not in self._definitions:
            self._definitions[key] = (given, self._definition(given))
        return self._definitions[key][1]

    def _definition(self, given: Definition) -> Definition:
        if isinstance(given, Varied):
            return self._varied(given)
        if not isinstance(given, Defined):
            return given
        inputs = {name: self.definition(each) for name, each in given.inputs.items()}
        home = self.node(given.selector)
        if home is given.selector and _same(inputs.values(), given.inputs.values()):
            return given
        return Defined(given.name, given.compute, inputs, home)

    def _varied(self, given: Varied) -> Definition:
        """A varied column: this variation's tag of it, or - varied by another - what it is
        beneath that, which this variation may have reached before the other did."""
        ours = given.variation is self.variation
        if ours:
            return self.variation.picked(given.column, self.tag)
        beneath = self.definition(given.nominal)
        return given if beneath is given.nominal else beneath

    def node(self, given: Selector) -> Selector:
        """The selecting node ``given`` as it is in this universe."""
        key = id(given)
        if key not in self._nodes:
            self._nodes[key] = (given, self._node(given))
        return self._nodes[key][1]

    def _node(self, given: Selector) -> Selector:
        if given.parent is None:
            return given
        parent = self.node(given.parent)
        if isinstance(given, Filter):
            return self._filter(given, parent)
        assert isinstance(given, Range)
        if parent is given.parent:
            return given
        return Range(parent, given.begin, given.end, given.stride)

    def _filter(self, given: Filter, parent: Selector) -> Selector:
        inputs = {name: self.definition(each) for name, each in given.inputs.items()}
        if parent is given.parent and _same(inputs.values(), given.inputs.values()):
            return given
        made = Filter(parent, given.condition, inputs, given.name)
        if made.name:
            self.counted.append(made)
        return made


def _same(first: Iterable[Any], second: Iterable[Any]) -> bool:
    return all(one is other for one, other in zip(first, second, strict=True))


def reaching(definitions: Iterable[Definition]) -> dict[str, tuple[Variation, int]]:
    """Each tag of each variation that changes one of ``definitions``, by the key its
    results go under."""
    found: dict[str, tuple[Variation, int]] = {}
    pending, seen = list(definitions), set()
    while pending:
        definition = pending.pop()
        if id(definition) in seen:
            continue
        seen.add(id(definition))
        if isinstance(definition, Varied):
            variation = definition.variation
            found.update({key: (variation, at) for at, key in enumerate(variation.keys())})
        pending.extend(read_by(definition))
    return found


def keys_of(node: Selector, inputs: Sequence[Definition]) -> dict[str, tuple[Variation, int]]:
    """The universes a result booked at ``node`` of ``inputs`` differs in, in ROOT's order.

    ROOT gathers them filter by filter from the node back to the source and then from the
    columns, each lot sorted by name and added after those found before it.
    """
    found: dict[str, tuple[Variation, int]] = {}
    filters = [each for each in reversed(chain_of(node)) if isinstance(each, Filter)]
    lots = [each.inputs.values() for each in filters]
    for lot in [*lots, inputs]:
        reached = reaching(lot)
        for key in sorted(reached):
            found.setdefault(key, reached[key])
    return found


class ResultMap:
    """``RResultMap``: a result as it is nominally, and with each tag of each variation that
    changes it.

        >>> sums = variations_for(df.Sum("pt"))             # doctest: +SKIP
        >>> sums.keys()                                     # doctest: +SKIP
        ['nominal', 'pt:down', 'pt:up']
        >>> sums["pt:up"]                                   # doctest: +SKIP

    Asking for any of them runs the loop, once, for all of them.
    """

    def __init__(self, results: dict[str, Any]) -> None:
        #: The booked results, by key, the nominal first.
        self.results = results

    def __repr__(self) -> str:
        return f"<ResultMap of {', '.join(self.results)}>"

    def keys(self) -> list[str]:
        return list(self.results)

    GetKeys = keys

    def __getitem__(self, key: str) -> Any:
        if key not in self.results:
            raise KeyError(
                f"this result has no variation called {key!r}; it has "
                f"{', '.join(self.results)}"
            )
        return self.results[key].GetValue()

    def __iter__(self) -> Iterator[str]:
        return iter(self.results)

    def __len__(self) -> int:
        return len(self.results)

    def __contains__(self, key: object) -> bool:
        return key in self.results

    def items(self) -> list[tuple[str, Any]]:
        """Each key with its value, the loop run for all of them."""
        return [(key, result.GetValue()) for key, result in self.results.items()]


def variations_for(result: Any) -> ResultMap:
    """``VariationsFor``: ``result`` under ``nominal``, and booked again for each tag of each
    variation it depends on, under ``<variation>:<tag>``.

    Nothing is run: the varied results are booked on the result's own graph, so the next
    loop fills them - together with the nominal one, if it has not been filled yet.
    """
    graph, action = result._graph, result._action
    results = {NOMINAL: result}
    for key, (variation, tag) in keys_of(action.node, action.inputs).items():
        universe = graph.universe(variation, tag)
        inputs = [universe.definition(each) for each in action.inputs]
        results[key] = graph.book(action.anew(universe.node(action.node), inputs, key))
    return ResultMap(results)
