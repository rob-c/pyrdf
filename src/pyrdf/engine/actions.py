"""The results a frame can be asked for, each as a partial per batch and a way to add them up.

Every action turns one batch into a *partial* - a count, a sum, a histogram
of just those entries, a run of values - in :meth:`Action.partial`, which is
what a worker process computes, and adds partials up in task order in
:meth:`Action.merge`, which is what the process that booked it does. A
partial is always made the same way from the same batch and always merged in
the same order, so the result is the same to the last bit however many
processes made the partials.

A column that is a collection per entry is taken element by element, as
ROOT's actions take an ``RVec``: ``Sum`` of ``jet_pt`` adds every jet,
``Histo1D`` of it fills one entry per jet, and a weight that is one number
per entry goes with each of its entry's elements.
"""

from __future__ import annotations

import copy
import functools
import math
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from pycanvas.limits import find_good_limits
from pyfit.graph import Graph as TGraph
from pyhist.hist import Histogram
from pyrootfile.jagged import concatenate, take

from . import hooks as _hooks
from .graph import Definition, Selector, chain_of, named_filters
from .models import many_axes
from .report import CutFlowReport, CutInfo, Display
from .values import align, from_column, no_text

if TYPE_CHECKING:
    from .loop import Batch

__all__ = [
    "Action",
    "Unvariable",
    "Count",
    "Sum",
    "Mean",
    "Extreme",
    "StdDev",
    "Stats",
    "Histo",
    "AutoHisto",
    "HistoND",
    "GraphAction",
    "GraphAsymmErrors",
    "Take",
    "AsNumpy",
    "Reduce",
    "Aggregate",
    "Foreach",
    "FillObject",
    "DisplayAction",
    "Report",
]

Array = Any


def elements(name: str, values: Any, what: str) -> Array:
    """A column's values one element at a time: a collection per entry is flattened. A list
    of nothing, which a callable called for no entry leaves, says no type: it is no numbers."""
    if isinstance(values, list) and not values:
        return np.empty(0)
    value = from_column(name, values)
    if value.items is not None:
        raise ValueError(f"{what} takes one column, and {name!r} is several collections")
    data = np.asarray(value.data)
    no_text(data.dtype, what)
    return data


def joined(pieces: Sequence[Any]) -> Any:
    """Several batches of one column as one: what Combinations gives, member by member."""
    if isinstance(pieces[0], tuple):
        return tuple(concatenate(list(member)) for member in zip(*pieces, strict=False))
    return concatenate(pieces)


Unvariable = _hooks.Unvariable


class Action:
    """One booked result."""

    #: What ROOT calls it, for messages.
    kind = "action"
    #: Whether its partials may be computed in worker processes.
    parallel = True
    #: Whether there is a result to look at before the loop ends (:mod:`.partway`).
    watched = False

    def __init__(self, node: Selector, inputs: Sequence[Definition]) -> None:
        self.node = node
        self.inputs = list(inputs)
        #: The ``DefinePerSample`` columns of the frame this was booked on, kept for as long
        #: as the result is: ROOT's action keeps the columns of its node, so their functions
        #: run in its loop though no frame is left that has them.
        self.kept: list[Definition] = []

    def columns(self, batch: Batch) -> list[Any]:
        return [batch.column(each, self.node) for each in self.inputs]

    def anew(self, node: Selector, inputs: Sequence[Definition], key: str) -> Action:
        """This booking made again at ``node`` of ``inputs``, for a result of its own beside
        this one's - the one called ``key`` among a varied result's: ROOT's ``MakeNew`` of an
        action's helper. An action keeps nothing of a loop, so what is made again is the
        same action reading other columns; one that fills an object of the program's is
        given another object to fill, or says it cannot be (:class:`Unvariable`)."""
        made = copy.copy(self)
        made.node = node
        made.inputs = list(inputs)
        return made

    def start(self) -> Any:
        return None

    def partial(self, batch: Batch) -> Any:
        raise NotImplementedError

    def merge(self, acc: Any, part: Any) -> Any:
        return part if acc is None else self.add(acc, part)

    def add(self, acc: Any, part: Any) -> Any:
        raise NotImplementedError

    def done(self, acc: Any) -> bool:
        """Is the result complete already, so the loop need go no further for it?"""
        return False

    def finish(self, acc: Any, flow: dict[int, tuple[int, int]]) -> Any:
        return acc

    def so_far(self, acc: Any) -> Any:
        """The result of the entries ``acc`` holds, the loop going on from ``acc`` after."""
        return self.finish(acc, {})

    def abort(self, acc: Any) -> None:
        """The loop failed: let go of anything the result holds on to."""
        return None

    def told(self, slot: int, info: Any) -> None:
        """The loop has got to a file, or to a task's entries of one, and ``info`` says
        which: only an action a program wrote itself asks to hear of it."""
        return None


class Count(Action):
    """``Count``: how many entries reach the node."""

    kind = "Count"
    watched = True

    def partial(self, batch: Batch) -> Any:
        return batch.size(self.node)

    def add(self, acc: Any, part: Any) -> Any:
        return acc + part


class Custom(Action):
    """``Book``: an action the program writes itself, told each entry as it goes past.

    ROOT hands a helper's ``Exec`` the booked columns one entry at a time and calls its
    ``Initialize`` before the loop and ``Finalize`` after it; the result is what the
    helper's ``GetResultPtr`` points at once ``Finalize`` has put it there. A helper keeps
    state of its own, so this action is never split across workers.
    """

    kind = "Book"
    parallel = False

    def __init__(
        self,
        node: Selector,
        inputs: Sequence[Definition],
        helper: Any,
        shown: Callable[[Any], Any] | None = None,
    ) -> None:
        super().__init__(node, inputs)
        self.helper = helper
        #: How a sample's information is put to the helper's callback, where a layer above
        #: has a view of its own to give - C++'s ``RSampleInfo`` - and not the frame's.
        self.shown = shown
        #: The function to tell of each file a loop gets to, when the helper has one.
        self.heard = _sample_callback(helper)

    def anew(self, node: Selector, inputs: Sequence[Definition], key: str) -> Action:
        """Another helper for another result: the helper's own ``MakeNew`` of a copy of the
        result it points at, which is how ROOT asks a helper for one of a variation."""
        again = getattr(self.helper, "MakeNew", None)
        if again is None:
            named = getattr(self.helper, "GetActionName", None)
            raise _hooks.unvariable(str(named()) if named else type(self.helper).__name__)
        made = super().anew(node, inputs, key)
        made.helper = again(copy.copy(self.helper.GetResultPtr()), key)  # type: ignore[attr-defined]
        made.heard = _sample_callback(made.helper)  # type: ignore[attr-defined]
        return made

    def told(self, slot: int, info: Any) -> None:
        """ROOT's ``AddSampleCallback``: the helper's function is called whenever a loop
        gets to a file - or, with threads, to a task's entries - before any of its entries."""
        if self.heard:
            self.heard(slot, info if self.shown is None else self.shown(info))

    def start(self) -> Any:
        self.helper.Initialize()
        return None

    def partial(self, batch: Batch) -> Any:
        columns = self.columns(batch)
        slot = int(getattr(batch.slot, "value", batch.slot))
        for row in range(batch.size(self.node)):
            self.helper.Exec(slot, *[column[row] for column in columns])
        return None

    def finish(self, acc: Any, flow: dict[int, tuple[int, int]]) -> Any:
        self.helper.Finalize()
        # A helper's result is a ``shared_ptr<T>``, which a translated member holds as a
        # cell because ``Finalize`` writes through it: the value is what the cell carries.
        result = self.helper.GetResultPtr()
        return getattr(result, "value", result)  # a cell, or the value itself


def _sample_callback(helper: Any) -> Any:
    """What a helper's ``GetSampleCallback`` gives, asked once, as ROOT asks it when the
    action is booked: nothing, of a helper that has no such member."""
    asked = getattr(helper, "GetSampleCallback", None)
    return asked() if asked is not None else None


def _exact_sum(data: Array) -> list[int] | list[float]:
    """A batch's sum: exactly, of integers; in ``double`` of anything else, with what rounding
    it left out beside it.

    ROOT adds with Kahan's compensation, which carries that remainder from one entry to the
    next. Here each running total is compared with the one before - Knuth's two-sum, over
    the whole batch at once - and the remainders come out added up, so that a small number
    next to a large one is still there when the batches are put together.
    """
    if data.dtype.kind in "biu":
        kind = np.uint64 if data.dtype.kind == "u" else np.int64
        return [int(np.sum(data, dtype=kind))]
    values = np.ravel(data).astype(np.float64)
    with np.errstate(invalid="ignore", over="ignore"):
        totals = np.cumsum(values)
        if not len(totals) or not np.isfinite(totals[-1]):
            return [float(np.sum(values))]
        before = np.concatenate(([0.0], totals[:-1]))
        added = totals - before
        left = (before - (totals - added)) + (values - added)
        return [float(totals[-1]), float(np.sum(left))]


class Sum(Action):
    """``Sum``: every value - every element, of a collection - added up.

    Integers are added exactly, and anything else in ``double``: each
    batch's sum and what rounding left out of it, then those of all the
    batches added with :func:`math.fsum`, so the total does not depend on
    how the entries were cut into batches.
    """

    kind = "Sum"
    watched = True

    def __init__(self, node: Selector, inputs: Sequence[Definition], initial: Any = 0) -> None:
        super().__init__(node, inputs)
        #: What the sum starts at - ROOT's ``initValue`` - added once, to the whole.
        self.initial = initial

    def partial(self, batch: Batch) -> Any:
        (values,) = self.columns(batch)
        return _exact_sum(elements(self.inputs[0].name, values, self.kind))

    def add(self, acc: Any, part: Any) -> Any:
        return acc + part

    def finish(self, acc: Any, flow: dict[int, tuple[int, int]]) -> Any:
        parts = [*acc, self.initial]
        if all(isinstance(each, int) for each in parts):
            return sum(parts)
        return math.fsum(parts)


class Mean(Action):
    """``Mean``: the average of every value, in ``double``; zero when there is none."""

    kind = "Mean"
    watched = True

    def partial(self, batch: Batch) -> Any:
        (values,) = self.columns(batch)
        data = elements(self.inputs[0].name, values, self.kind).astype(np.float64)
        return [float(np.sum(data))], len(data)

    def add(self, acc: Any, part: Any) -> Any:
        return acc[0] + part[0], acc[1] + part[1]

    def finish(self, acc: Any, flow: dict[int, tuple[int, int]]) -> Any:
        sums, count = acc
        return math.fsum(sums) / count if count else 0.0


def _limit(dtype: Any, top: bool) -> Any:
    """What ROOT's ``Min`` (``Max``) starts from: the largest (lowest) of the type."""
    dtype = np.dtype(dtype)
    if dtype.kind == "f":
        info: Any = np.finfo(dtype)
    else:
        info = np.iinfo(np.int32 if dtype.kind == "b" else dtype)
    return np.asarray(info.max if top else info.min).item()


class Extreme(Action):
    """``Min`` and ``Max``: of every value, in the column's own type."""

    watched = True

    def __init__(self, node: Selector, inputs: Sequence[Definition], largest: bool) -> None:
        super().__init__(node, inputs)
        self.largest = largest
        self.kind = "Max" if largest else "Min"

    def partial(self, batch: Batch) -> Any:
        (values,) = self.columns(batch)
        data = elements(self.inputs[0].name, values, self.kind)
        found = None
        if len(data):
            found = (np.max(data) if self.largest else np.min(data)).item()
        return found, data.dtype

    def add(self, acc: Any, part: Any) -> Any:
        if acc[0] is None or part[0] is None:
            return acc if part[0] is None else part
        pick = max if self.largest else min
        return pick(acc[0], part[0]), acc[1]

    def finish(self, acc: Any, flow: dict[int, tuple[int, int]]) -> Any:
        value, dtype = acc
        return _limit(dtype, not self.largest) if value is None else value


def _moments(data: Array) -> tuple[int, float, float]:
    count = len(data)
    mean = float(np.mean(data)) if count else 0.0
    return count, mean, float(np.sum((data - mean) ** 2)) if count else 0.0


def _joined(first: tuple[int, float, float], second: tuple[int, float, float]) -> Any:
    """Chan's rule: the count, mean and summed squared deviation of two samples as one."""
    (na, ma, sa), (nb, mb, sb) = first, second
    total = na + nb
    if not total:
        return first
    delta = mb - ma
    return total, ma + delta * nb / total, sa + sb + delta * delta * na * nb / total


class StdDev(Action):
    """``StdDev``: the spread of every value about their mean, over ``n - 1``."""

    kind = "StdDev"

    def partial(self, batch: Batch) -> Any:
        (values,) = self.columns(batch)
        return _moments(elements(self.inputs[0].name, values, self.kind).astype(np.float64))

    def add(self, acc: Any, part: Any) -> Any:
        return _joined(acc, part)

    def finish(self, acc: Any, flow: dict[int, tuple[int, int]]) -> Any:
        count, _, squares = acc
        return math.sqrt(squares / (count - 1)) if count > 1 else 0.0


class Statistic:
    """What ``Stats`` gives: ROOT's ``TStatistic`` of a column, weighted or not."""

    def __init__(self, name: str, parts: Sequence[tuple[Array, Array]]) -> None:
        values = np.concatenate([part[0] for part in parts]).astype(np.float64)
        weights = np.concatenate([part[1] for part in parts]).astype(np.float64)
        self.name = name
        self.n = len(values)
        self.sum_w = float(np.sum(weights))
        self.sum_w2 = float(np.sum(weights * weights))
        self.mean = float(np.sum(weights * values) / self.sum_w) if self.sum_w else 0.0
        self.m2 = float(np.sum(weights * (values - self.mean) ** 2))
        self.min = float(np.min(values)) if self.n else math.inf
        self.max = float(np.max(values)) if self.n else -math.inf

    def __repr__(self) -> str:
        return f"<Statistic {self.name!r}: n={self.n} mean={self.mean} rms={self.GetRMS()}>"

    def GetN(self) -> int:
        return self.n

    def GetW(self) -> float:
        return self.sum_w

    def GetW2(self) -> float:
        return self.sum_w2

    def GetMean(self) -> float:
        return self.mean

    def GetVar(self) -> float:
        """The variance, over the effective number of entries less one, as ``TStatistic``."""
        if self.n < 2 or not self.sum_w:
            return 0.0
        return self.m2 / self.sum_w * self.n / (self.n - 1)

    def GetRMS(self) -> float:
        return math.sqrt(self.GetVar())

    def GetNeff(self) -> int:
        """The effective number of entries, ``W^2 / W2``, cut to a whole number as
        ``TStatistic::GetNeff`` gives it (ROOT: 2 for weights 1, 0.5 and 0.25)."""
        return int(self.sum_w * self.sum_w / self.sum_w2) if self.sum_w2 else 0

    def GetMeanErr(self) -> float:
        effective = self.GetNeff()
        return math.sqrt(self.GetVar() / effective) if effective else 0.0

    def GetMin(self) -> float:
        return self.min

    def GetMax(self) -> float:
        return self.max

    def GetName(self) -> str:
        """The statistic's name: ``Stats`` makes one with none, as ROOT's does."""
        return ""

    def Print(self, option: str = "") -> None:
        """``TStatistic::Print``: the mean and its error, the spread, the count and range."""
        print(
            f" OBJ: TStatistic\t {self.GetName()} \t Mean = {self.GetMean():.5g} +- "
            f"{self.GetMeanErr():.4g} \t RMS = {self.GetRMS():.5g} \t Count = {self.GetN()} "
            f"\t Min = {self.GetMin():.5g} \t Max = {self.GetMax():.5g}"
        )


class Stats(Action):
    """``Stats``: count, mean, spread and range of a column, weighted by another if given."""

    kind = "Stats"
    watched = True

    def partial(self, batch: Batch) -> Any:
        found = [
            from_column(each.name, values)
            for each, values in zip(self.inputs, self.columns(batch), strict=False)
        ]
        arrays, _ = align(found, self.kind)
        weights = arrays[1] if len(arrays) > 1 else np.ones(len(arrays[0]))
        return [(arrays[0], np.broadcast_to(weights, arrays[0].shape))]

    def add(self, acc: Any, part: Any) -> Any:
        return acc + part

    def finish(self, acc: Any, flow: dict[int, tuple[int, int]]) -> Any:
        return Statistic(self.inputs[0].name, acc)


def _aligned(action: Action, batch: Batch) -> list[Array]:
    """An action's columns lined up element by element, as a histogram is filled from them."""
    found = [
        from_column(each.name, values)
        for each, values in zip(action.inputs, action.columns(batch), strict=False)
    ]
    arrays, _ = align(found, action.kind)
    return arrays


class Histo(Action):
    """``Histo1D``/``2D``/``3D`` and ``Profile1D``/``2D``: a booked model, filled.

    Each batch fills a copy of the model, and the copies are merged in
    order as ``hadd`` merges them, so every sum is ROOT's.
    """

    watched = True

    def __init__(
        self,
        node: Selector,
        inputs: Sequence[Definition],
        model: Histogram,
        weighted: bool,
        kind: str,
    ) -> None:
        super().__init__(node, inputs)
        self.model = model
        self.weighted = weighted
        self.kind = kind

    def partial(self, batch: Batch) -> Any:
        arrays = _aligned(self, batch)
        made = self.model.copy()
        weight = arrays.pop() if self.weighted else None
        made.fill(*arrays, weight=weight)
        return made

    def add(self, acc: Any, part: Any) -> Any:
        return type(acc).merge([acc, part])

    def so_far(self, acc: Any) -> Any:
        """A copy, so that what is done to it is not done to the histogram being filled."""
        return acc.copy()


#: How many bins ``Histo1D`` books when it is given no model, as ROOT books 128.
AUTO_BINS = 128
#: ``TH1::fgBufferSize``: the values a histogram of no range holds before it finds its range
#: from them - and fills the rest into that range, under or over it as they fall.
BUFFER_SIZE = 1000


def _new_limits(low: float, high: float, point: float) -> tuple[float, float] | None:
    """``TH1::FindNewAxisLimits``: the range doubled, towards ``point``, until it holds it -
    ``None`` after 64 doublings, as for an infinity."""
    span, times = high - low, 0
    while point < low:
        times += 1
        if times > 64:
            return None
        low, span = low - span, span * 2
    while point >= high:
        times += 1
        if times > 64:
            return None
        high, span = high + span, span * 2
    return low, high


def _extended(low: float, high: float, values: Any) -> tuple[float, float]:
    """The range a histogram that can extend ends with, filled with ``values`` in order: each
    value outside it doubles it towards that value, as ``ExtendAxis`` does - the contents
    moved bin by bin, which leaves each where its value would fall in the range it ends with."""
    start = 0
    while True:
        outside = np.flatnonzero((values[start:] < low) | (values[start:] >= high))
        if not len(outside):
            return low, high
        at = start + int(outside[0])
        found = _new_limits(low, high, float(values[at]))
        if found is not None:
            low, high = found
        start = at + 1


class AutoHisto(Action):
    """``Histo1D`` of a column alone: 128 bins over the range ROOT gives a histogram when its
    buffer of the first thousand values is full - ``THLimitsFinder::FindGoodLimits`` of their
    least and greatest - extended as the values after them need it, its axes titled the
    column and ``count`` (``count * w``, weighted by ``w``).

    The values are kept until the end, when the range is known, and then
    filled in the order they came, as ROOT fills its buffer. A model of no range,
    ``("h", "title", n, 0, 0)``, is filled the same way - ROOT's ``TH1`` of no range
    is one with a buffer - into its own ``n`` bins, under its own name and title.
    """

    kind = "Histo1D"
    watched = True

    def __init__(
        self,
        node: Selector,
        inputs: Sequence[Definition],
        weighted: bool,
        booked: tuple[str, str, int] | None = None,
    ) -> None:
        super().__init__(node, inputs)
        self.weighted = weighted
        #: The name, title and bins of the model of no range given, if one was.
        self.booked = booked

    def named(self) -> tuple[str, str, int]:
        """The histogram's name, title and bins: the model's, or the column's and the weight's."""
        if self.booked is not None:
            return self.booked
        column = self.inputs[0].name
        if not self.weighted:
            return column, column, AUTO_BINS
        weight = self.inputs[1].name
        return f"{column}_weighted_{weight}", f"{column}, weights: {weight}", AUTO_BINS

    def partial(self, batch: Batch) -> Any:
        return [_aligned(self, batch)]

    def add(self, acc: Any, part: Any) -> Any:
        return acc + part

    def finish(self, acc: Any, flow: dict[int, tuple[int, int]]) -> Any:
        values = np.concatenate([part[0] for part in acc]).astype(np.float64)
        weights = np.concatenate([part[1] for part in acc]) if self.weighted else None
        head = values[:BUFFER_SIZE]
        finite = head[np.isfinite(head)]
        low, high = (float(finite.min()), float(finite.max())) if len(finite) else (0.0, 0.0)
        name, title, bins = self.named()
        limits = find_good_limits(bins, low, high)
        low, high = _extended(limits.low, limits.high, values[BUFFER_SIZE:])
        made = Histogram.book(name, (limits.nbins, low, high), title=title)
        if self.booked is not None:
            made.fill(values, weight=weights)
            return made
        core = made._core
        core["fXaxis"]["TNamed"]["fTitle"] = self.inputs[0].name
        weight = f" * {self.inputs[1].name}" if self.weighted else ""
        core["fYaxis"]["TNamed"]["fTitle"] = f"count{weight}"
        made.fill(values, weight=weights)
        return made


class HistoND(Action):
    """``HistoND`` and ``HistoNSparseD``: a booked histogram of many axes, filled.

    The entries are kept as they are read, and fill it one at a time in their order once
    the loop is done: its sums along each axis round in the order it is filled, and a sparse
    one numbers its bins in the order they are first filled, so the entries' own order is
    the one that gives ROOT's histogram.

    What is filled is a histogram booked afresh from the model each time, so the same
    booking run again - for another task's range, or with a column's other values - has a
    histogram of its own, as ROOT's helper makes a new one for each.
    """

    watched = True

    def __init__(
        self, node: Selector, inputs: Sequence[Definition], model: Any, kind: str
    ) -> None:
        super().__init__(node, inputs)
        self.model = model
        self.kind = kind

    def partial(self, batch: Batch) -> Any:
        return _aligned(self, batch)

    def merge(self, acc: Any, part: Any) -> Any:
        return [part] if acc is None else [*acc, part]

    def finish(self, acc: Any, flow: dict[int, tuple[int, int]]) -> Any:
        filled = many_axes(self.model, self.kind)
        axes = filled.dimensions
        if len(self.inputs) > axes:
            filled.enable_errors()  # ROOT's Sumw2 of a histogram filled with weights
        for part in acc:
            for row in zip(*part, strict=True):
                values = [float(each) for each in row]
                # One value more than there are axes is the entry's weight.
                filled.fill(values[:axes], *values[axes:])
        return filled


class GraphAction(Action):
    """``Graph``: a point per entry - per element, of collections - in the order they came."""

    kind = "Graph"
    watched = True

    def partial(self, batch: Batch) -> Any:
        return [_aligned(self, batch)]

    def add(self, acc: Any, part: Any) -> Any:
        return acc + part

    def finish(self, acc: Any, flow: dict[int, tuple[int, int]]) -> Any:
        xs = np.concatenate([part[0] for part in acc])
        ys = np.concatenate([part[1] for part in acc])
        across, up = (column.name for column in self.inputs)
        return TGraph.new(f"{up}_vs_{across}", xs, ys, title=f"{up} vs {across}")


class GraphAsymmErrors(GraphAction):
    """``GraphAsymmErrors``: a point per entry - per element, of collections - with a bar
    of its own on each side of it along each axis, in the order the entries came.

    The columns are the point's x and y, then the low and the high bar along x, then those
    along y. The graph is a ``TGraphAsymmErrors`` however even its bars turn out to be.
    """

    kind = "GraphAsymmErrors"

    def finish(self, acc: Any, flow: dict[int, tuple[int, int]]) -> Any:
        xs, ys, left, right, down, above = (
            np.concatenate([part[at] for part in acc]) for at in range(6)
        )
        across, up = (column.name for column in self.inputs[:2])
        return TGraph.new(
            f"{up}_vs_{across}", xs, ys, title=f"{up} vs {across}",
            xerr=(left, right), yerr=(down, above),
        )  # fmt: skip


class Take(Action):
    """``Take``: a column's values, entry by entry, as one array, ``Jagged`` or list."""

    kind = "Take"
    watched = True

    def partial(self, batch: Batch) -> Any:
        return self.columns(batch)[0]

    def merge(self, acc: Any, part: Any) -> Any:
        return [part] if acc is None else [*acc, part]

    def finish(self, acc: Any, flow: dict[int, tuple[int, int]]) -> Any:
        return joined(acc)


class AsNumpy(Action):
    """``AsNumpy``: several columns at once, as a dict of what ``Take`` would give each."""

    kind = "AsNumpy"

    def __init__(self, node: Selector, inputs: Sequence[Definition],
                 names: Sequence[str] | None = None) -> None:
        super().__init__(node, inputs)
        # Aliases can refer to the same definition while having different output names.
        self.names = [each.name for each in inputs] if names is None else list(names)

    def partial(self, batch: Batch) -> Any:
        return self.columns(batch)

    def merge(self, acc: Any, part: Any) -> Any:
        return [part] if acc is None else [*acc, part]

    def finish(self, acc: Any, flow: dict[int, tuple[int, int]]) -> Any:
        return {
            name: joined([part[at] for part in acc]) for at, name in enumerate(self.names)
        }


class Reduce(Action):
    """``Reduce``: every value folded together by a function of two, from ``init``.

    A NumPy ufunc - ``np.add``, ``np.maximum`` - reduces each batch in C;
    any other function is called value by value, as ROOT calls it. Each batch
    starts from ``init``, as each of ROOT's threads does, so it should be the
    function's identity.
    """

    kind = "Reduce"
    watched = True

    def __init__(
        self,
        node: Selector,
        inputs: Sequence[Definition],
        function: Callable[[Any, Any], Any],
        init: Any,
    ) -> None:
        super().__init__(node, inputs)
        self.function = function
        self.init = init

    def partial(self, batch: Batch) -> Any:
        (values,) = self.columns(batch)
        if isinstance(values, list) or (isinstance(values, np.ndarray) and values.dtype.hasobject):
            return functools.reduce(self.function, values, self.init)  # strings, or objects
        data = elements(self.inputs[0].name, values, self.kind)
        if isinstance(self.function, np.ufunc):
            return self.function.reduce(data, initial=self.init)
        return functools.reduce(self.function, data.tolist(), self.init)

    def add(self, acc: Any, part: Any) -> Any:
        return self.function(acc, part)


class Aggregate(Action):
    """``Aggregate``: each batch folded into ``init`` by ``aggregator``, batches by ``merger``.

    ``aggregator(accumulated, values)`` is called once per batch, with a
    fresh copy of ``init`` and the batch's values as an array - the whole
    batch, not an entry at a time - and gives back what it made;
    ``merger(first, second)`` adds two of those up.
    """

    kind = "Aggregate"
    watched = True

    def __init__(
        self,
        node: Selector,
        inputs: Sequence[Definition],
        aggregator: Callable[[Any, Any], Any],
        merger: Callable[[Any, Any], Any],
        init: Any,
    ) -> None:
        super().__init__(node, inputs)
        self.aggregator = aggregator
        self.merger = merger
        self.init = init

    def partial(self, batch: Batch) -> Any:
        return self.aggregator(copy.deepcopy(self.init), *self.columns(batch))

    def add(self, acc: Any, part: Any) -> Any:
        return self.merger(acc, part)


class Book(Action):
    """``Book``: an object filled a column batch at a time, whose data is the result.

    ROOT's ``Book`` hands a helper's ``Fill`` one entry's values at a time.
    An object that can take a batch at once - ``fill_columns`` - is given the
    batch instead, which is the same events in the same order for a fraction
    of the calls; ``result`` then gives what was filled.
    """

    kind = "Book"
    parallel = False

    def __init__(self, node: Selector, inputs: Sequence[Definition], target: Any) -> None:
        super().__init__(node, inputs)
        self.target = target

    def anew(self, node: Selector, inputs: Sequence[Definition], key: str) -> Action:
        raise _hooks.unvariable(type(self.target).__name__)

    def start(self) -> Any:
        return self.target

    def partial(self, batch: Batch) -> Any:
        names = {each.name: values for each, values in zip(self.inputs, self.columns(batch),
                                                          strict=True)}
        self.target.fill_columns(names)
        return self.target

    def merge(self, acc: Any, part: Any) -> Any:
        return part

    def finish(self, acc: Any, flow: dict[int, tuple[int, int]]) -> Any:
        return self.target.result()


class Foreach(Action):
    """``Foreach`` and ``ForeachSlot``: a callable run on every batch, for what it does."""

    kind = "Foreach"
    parallel = False

    def __init__(
        self, node: Selector, inputs: Sequence[Definition], function: Callable[..., Any], slot: bool
    ) -> None:
        super().__init__(node, inputs)
        self.function = function
        self.slot = slot

    def partial(self, batch: Batch) -> Any:
        columns = self.columns(batch)
        self.function(*([batch.slot] if self.slot else []), *columns)
        return None

    def merge(self, acc: Any, part: Any) -> Any:
        return None


class FillObject(Action):
    """``Fill(object, columns)`` of an object that is no histogram: its ``Fill`` called with
    each entry's values, in the order of the entries, once the loop has read them all."""

    kind = "Fill"

    def __init__(self, node: Selector, inputs: Sequence[Definition], target: Any) -> None:
        super().__init__(node, inputs)
        self.target = target

    def anew(self, node: Selector, inputs: Sequence[Definition], key: str) -> Action:
        """Another object to fill: a copy of this one's, emptied by its own ``Reset`` - which
        ROOT asks of it too, since the copy may be of an object already filled."""
        if not hasattr(self.target, "Reset"):
            raise _hooks.unvariable("Fill", "Reset")
        made = super().anew(node, inputs, key)
        made.target = copy.deepcopy(self.target)  # type: ignore[attr-defined]
        made.target.Reset()  # type: ignore[attr-defined]
        return made

    def partial(self, batch: Batch) -> Any:
        return self.columns(batch)

    def merge(self, acc: Any, part: Any) -> Any:
        return [part] if acc is None else [*acc, part]

    def finish(self, acc: Any, flow: dict[int, tuple[int, int]]) -> Any:
        columns = [joined([part[at] for part in acc]) for at in range(len(self.inputs))]
        for row in zip(*columns, strict=True):
            self.target.Fill(*row)
        return self.target


def _first(values: Any, wanted: Array) -> Any:
    if isinstance(values, tuple):
        return tuple(take(member, wanted) for member in values)
    return take(values, wanted)


class DisplayAction(Action):
    """``Display``: the first entries of some columns, kept until there are enough."""

    kind = "Display"

    def __init__(
        self, node: Selector, inputs: Sequence[Definition], rows: int, elements: int
    ) -> None:
        super().__init__(node, inputs)
        self.rows = rows
        self.elements = elements

    def anew(self, node: Selector, inputs: Sequence[Definition], key: str) -> Action:
        raise _hooks.unvariable("Display")

    def partial(self, batch: Batch) -> Any:
        wanted = np.arange(min(batch.size(self.node), self.rows + 1))
        numbers = batch.entries(self.node)[wanted]  # what ROOT's box numbers its rows by
        return [numbers, *(_first(values, wanted) for values in self.columns(batch))]

    def _length(self, acc: Any) -> int:
        return sum(len(part[0]) for part in acc) if acc and self.inputs else 0

    def merge(self, acc: Any, part: Any) -> Any:
        acc = [] if acc is None else acc
        return acc if self.done(acc) else [*acc, part]

    def done(self, acc: Any) -> bool:
        return acc is not None and self._length(acc) > self.rows

    def finish(self, acc: Any, flow: dict[int, tuple[int, int]]) -> Any:
        columns = {
            each.name: joined([part[at + 1] for part in acc]) for at, each in enumerate(self.inputs)
        }
        shown = min(self._length(acc), self.rows)
        numbers = np.concatenate([part[0] for part in acc]) if acc else np.zeros(0, np.int64)
        return Display(columns, shown, self.elements, [int(one) for one in numbers[:shown]])


class Report(Action):
    """``Report``: the named filters' counts, up to the node - or all of them, at the root."""

    kind = "Report"

    def __init__(self, node: Selector, every: Callable[[], list[Any]] | None) -> None:
        super().__init__(node, [])
        #: At the root, how to find every named filter of the graph when the loop is done.
        self.every = every

    def partial(self, batch: Batch) -> Any:
        batch.rows(self.node)
        return None

    def merge(self, acc: Any, part: Any) -> Any:
        return None

    def finish(self, acc: Any, flow: dict[int, tuple[int, int]]) -> Any:
        filters = self.every() if self.every is not None else named_filters(chain_of(self.node))
        cuts = []
        for node in filters:
            seen, passed = flow.get(id(node), (0, 0))
            cuts.append(CutInfo(node.name, passed, seen))
        return CutFlowReport(cuts)

    def __getstate__(self) -> dict[str, Any]:
        return {"node": self.node, "inputs": [], "every": None}
