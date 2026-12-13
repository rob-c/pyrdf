"""Results looked at while the event loop fills them, as ROOT's ``OnPartialResult`` gives them.

The cases are those of ROOT 6.40's own ``dataframe_callbacks.cxx``, and what its
``RLoopManager`` does between them: entries are counted as they are read, whether or not they
reach the result, and the callbacks due at one entry are called in the order registered.
"""

from __future__ import annotations

import operator
from typing import Any

import pytest

from pyrdf.engine import RDataFrame, RunGraphs, distributed


def _frame(entries: int = 8, **given: Any) -> Any:
    return RDataFrame(entries, **given).Define("x", "double(rdfentry_)")


def _entries(histogram: Any) -> int:
    return int(histogram.entries)


@pytest.mark.parametrize("step", [3, 100])
def test_a_result_is_seen_after_every_so_many_entries_whatever_the_batches_are(step: int) -> None:
    seen: list[Any] = []
    result = _frame(step=step).Count().OnPartialResult(2, seen.append)
    assert seen == [] and result.GetValue() == 8
    assert seen == [2, 4, 6, 8]


@pytest.mark.parametrize(("book", "shown", "wanted"), [
    (lambda frame: frame.Sum("x"), float, [6, 28]),
    (lambda frame: frame.Mean("x"), float, [1.5, 3.5]),
    (lambda frame: frame.Min("x"), float, [0, 0]),
    (lambda frame: frame.Max("x"), float, [3, 7]),
    (lambda frame: frame.Reduce(operator.add, "x"), float, [6, 28]),
    (lambda frame: frame.Take("x"), list, [[0, 1, 2, 3], [0, 1, 2, 3, 4, 5, 6, 7]]),
    (lambda frame: frame.Histo1D(("h", "", 8, 0, 8), "x"), _entries, [4, 8]),
    (lambda frame: frame.Histo1D("x"), _entries, [4, 8]),
    (lambda frame: frame.Graph("x", "x"), lambda made: len(made.x), [4, 8]),
    (lambda frame: frame.Stats("x"), lambda made: made.GetMean(), [1.5, 3.5]),
])  # fmt: skip
def test_each_kind_of_result_is_what_its_entries_make_it(
    book: Any, shown: Any, wanted: list[Any]
) -> None:
    seen: list[Any] = []
    result = book(_frame())
    result.OnPartialResult(4, seen.append)
    result.GetValue()
    assert [shown(value) for value in seen] == wanted


def test_what_is_done_to_a_partial_histogram_is_not_done_to_the_one_being_filled() -> None:
    result = _frame().Histo1D(("h", "", 8, 0, 8), "x")
    result.OnPartialResult(1, lambda made: made.fill([3.0]))
    assert result.GetValue().entries == 8


def test_entries_are_counted_as_they_are_read_and_not_as_they_reach_the_result() -> None:
    seen: list[Any] = []
    _frame().Filter("x > 4").Count().OnPartialResult(2, seen.append).GetValue()
    assert seen == [0, 0, 1, 3]


def test_callbacks_are_called_in_their_order_and_the_slot_is_given_where_it_is_asked() -> None:
    said: list[Any] = []
    result = _frame(4).Count()
    result.OnPartialResult(2, lambda found: said.append(("first", found)))
    result.OnPartialResultSlot(1, lambda slot, found: said.append((slot, found)))
    result.GetValue()
    assert said == [(0, 1), ("first", 2), (0, 2), (0, 3), ("first", 4), (0, 4)]


def test_zero_is_once_before_the_loop_with_nothing_filled() -> None:
    said: list[Any] = []
    frame = _frame().Define("y", lambda: said.append("entry") or 1.0)
    count, total, taken = frame.Count(), frame.Sum("y"), frame.Take("y")
    count.OnPartialResult(0, said.append)
    total.OnPartialResult(0, said.append)
    taken.OnPartialResult(0, lambda values: said.append(list(values)))
    count.GetValue()
    assert said == [0, 0, [], *["entry"] * 8]


def test_the_callbacks_are_of_one_loop_only() -> None:
    seen: list[Any] = []
    frame = _frame()
    first = frame.Count().OnPartialResult(8, seen.append)
    first.GetValue()
    frame.Count().GetValue()
    assert seen == [8]
    with pytest.raises(RuntimeError, match="has run already"):
        first.OnPartialResult(1, seen.append)


def test_a_loop_that_ends_at_a_range_calls_for_the_entries_it_read() -> None:
    seen: list[Any] = []
    assert _frame().Range(3).Count().OnPartialResult(1, seen.append).GetValue() == 3
    assert seen[:3] == [1, 2, 3]


def test_implicit_multithreading_calls_for_every_task_and_runs_each_sample_once() -> None:
    plain, watched = [], []
    for kept, every in ((plain, 0), (watched, 1)):
        frame = RDataFrame(8, workers=4)
        frame._graph.implicit = True

        def told(info: Any, kept: list[Any] = kept) -> int:
            kept.append(info.EntryRange())
            return 1

        seen: list[Any] = []
        frame = frame.DefinePerSample("s", told)
        assert frame.Sum("s").OnPartialResult(every, seen.append).GetValue() == 8
        assert seen == ([0] if every == 0 else list(range(1, 9)))
    assert watched == plain and len(plain) > 1


def test_frames_that_share_a_loop_share_their_callbacks() -> None:
    seen: list[Any] = []
    frame = _frame()
    RunGraphs([frame.Count().OnPartialResult(4, seen.append), frame.Sum("x")])
    assert seen == [4, 8]


def test_a_distributed_tasks_loop_calls_them_too() -> None:
    seen: list[Any] = []
    frame = _frame()
    frame.Count().OnPartialResult(4, seen.append)
    distributed.trigger(frame)
    assert seen == [4, 8]


def test_what_cannot_be_seen_partway_is_refused() -> None:
    with pytest.raises(ValueError, match="every so many entries"):
        _frame().Count().OnPartialResult(-1, print)
    with pytest.raises(Exception, match="StdDev does not support callbacks"):
        _frame().StdDev("x").OnPartialResult(1, print)
    result = _frame(1000, step=10, workers=2).Count().OnPartialResult(1, print)
    with pytest.raises(Exception, match="workers=1"):
        result.GetValue()


def test_a_callables_column_of_no_entries_is_no_numbers() -> None:
    frame = RDataFrame(0).Define("y", lambda: 1.0)
    assert (frame.Sum("y").GetValue(), frame.Mean("y").GetValue()) == (0, 0)
    assert frame.Max("y").GetValue() < -1e300
