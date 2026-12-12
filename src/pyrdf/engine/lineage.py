"""What a frame was made from, as ROOT's ``SaveGraph`` draws it: a box for each step, numbered.

ROOT walks its graph from each thing to be drawn back to the data, and numbers a box the first
time it gets to it. A filter comes after what it was made from and before the columns defined
between the two, which are walked back through from the last defined; so the numbers are the
order of that walk, and are kept here because a drawing is read, and compared, by them.

Only the steps are found here. How each is spelled and coloured is for whoever draws them.
"""

from __future__ import annotations

from typing import Any

from .expression import Expression
from .frame import Defines, RDataFrame, Result, _Reopened
from .graph import Filter, Root, Selector
from .hooks import unsupported_error
from .snapshot import Snapshot

__all__ = ["Box", "lineage_of"]


class Box:
    """One step: its number, the box it comes after, and what it is - a node, a definition, a
    result, or the source of the data."""

    __slots__ = ("above", "number", "step")

    def __init__(self, number: int, step: Any) -> None:
        self.number = number
        self.step = step
        self.above: Box | None = None


class _Walk:
    """The boxes found so far, each step having one however many come after it."""

    def __init__(self, graph: Any) -> None:
        self.nodes = graph.nodes
        self.source = graph.source
        self.boxes: dict[int, Box] = {}

    def box(self, step: Any) -> Box:
        return self.boxes.setdefault(id(step), Box(len(self.boxes), step))

    def node(self, node: Selector) -> Box:
        """The box of a filter or a range, or of the data itself."""
        if node.parent is None:
            return self.box(self.source)
        if id(node) in self.boxes:
            return self.boxes[id(node)]
        above = self.node(node.parent)
        return self.after(self.box(node), above, self.nodes[node], node.parent)

    def result(self, result: Result) -> Box:
        """The box of a result. A snapshot's alone is numbered before what it comes after."""
        if result._defined is None:
            raise unsupported_error(
                "A graph that VariationsFor has booked varied results on is not drawn: draw it "
                "before asking for the variations"
            )
        node = result._action.node
        if isinstance(result._action, Snapshot):
            self.box(result)
        above = self.node(node)
        return self.after(self.box(result), above, result._defined, node)

    def after(self, box: Box, above: Box, defined: Defines, parent: Selector) -> Box:
        """``box`` put after the columns defined since ``parent``, and those after ``above``."""
        known = {name for name, _ in self.nodes.get(parent, ())}
        lowest = box
        for name, definition in reversed(defined):
            if name in known:
                break
            lowest.above = self.box(definition)
            lowest = lowest.above
        lowest.above = above
        return box


def lineage_of(given: RDataFrame | Result | _Reopened) -> list[Box]:
    """The boxes a drawing of ``given`` starts from, each leading back to the data.

    A result, or a frame that filters, is drawn with what it was made from. The frame
    everything was made from is drawn with all of it: its results, those the next loop fills
    before those already filled, and then its filters and its ranges.
    """
    if isinstance(given, _Reopened):
        given = given._written
    graph = given._graph
    walk = _Walk(graph)
    results = graph.settle()
    if isinstance(given, Result):
        return [walk.result(given)]
    if not graph.whole or not isinstance(given._node, Root) or given._defined:
        return [walk.node(given._node)]
    nodes = sorted(graph.nodes, key=_rank)
    results.sort(key=lambda result: result.IsReady())
    return [*(walk.result(each) for each in results), *(walk.node(each) for each in nodes)]


def _rank(node: Selector) -> int:
    """Filters before ranges, and of filters those that are functions before expressions."""
    if not isinstance(node, Filter):
        return 2
    return int(isinstance(node.condition, Expression))
