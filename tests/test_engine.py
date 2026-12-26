"""Standalone tests for ``pyrdf.engine`` without ``xrdroot``."""

from __future__ import annotations

import math
import sys

import numpy as np
import pytest
from pyrootfile.jagged import Jagged

from pyrdf import engine
from pyrdf.engine import RDataFrame, kernels
from pyrdf.engine.graph import ByEntry
from pyrdf.engine.loop import column_of


def test_standalone_engine_filter_define_histo_report_asnumpy(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "xrdroot", None)
    df = engine.RDataFrame(200)
    df = (
        df.Define("x", "rdfentry_ * 0.1")
        .Define("y", "x * x")
        .Filter("x >= 5.0", "x_ge_5")
    )
    count = df.Count()
    mean = df.Mean("x")
    h = df.Histo1D(("hx", "x;x;events", 20, 0.0, 20.0), "x")
    rep = df.Report()
    arrs = df.AsNumpy(["x", "y"])

    assert count.GetValue() == 150
    assert abs(mean.GetValue() - np.mean(np.arange(50, 200) * 0.1)) < 1e-10
    assert abs(h.GetValue().values().sum() - 150.0) < 1e-10
    assert len(arrs["x"]) == 150
    assert "x_ge_5" in str(rep.GetValue())


@pytest.mark.parametrize("step", [1, 3, 7, 100])
def test_a_small_number_beside_a_large_one_is_not_lost_from_a_sum(step) -> None:
    values = np.where(np.arange(20) % 2 == 0, 1e-8, 1e8)
    frame = RDataFrame(20, step=step).Define("x", lambda rdfentry_: values[rdfentry_])
    assert frame.Sum("x").GetValue() == math.fsum(values) == 1000000000.0000001


def test_a_sum_that_overflows_or_meets_no_number_says_so_as_c_does() -> None:
    values = np.array([1.0, np.inf, 2.0])
    frame = RDataFrame(3).Define("x", lambda rdfentry_: values[rdfentry_])
    assert frame.Sum("x").GetValue() == math.inf
    assert frame.Filter("x > 5 && x < 6").Sum("x").GetValue() == 0.0


def test_implicit_multithreading_cuts_the_loop_but_starts_no_process(monkeypatch) -> None:
    from pyrdf.engine import loop

    def started(*_: object) -> None:
        raise AssertionError("a process runs the user's script again")

    monkeypatch.setattr(loop, "_parallel", started)
    engine.EnableImplicitMT(4)
    try:
        assert RDataFrame(1000, step=10).Define("x", "rdfentry_").Sum("x").GetValue() == 499500
    finally:
        engine.DisableImplicitMT()


class _Sequence:
    """A generator whose every draw is one more than the last."""

    def __init__(self) -> None:
        self.drawn = 0

    def next(self) -> int:
        self.drawn += 1
        return self.drawn


def _by_entry(function):
    """``function`` of one entry's values, as a frame is given one: for whole batches."""

    def rows(column):
        return [np.asarray(row) for row in column] if isinstance(column, Jagged) else list(column)

    def batch(*columns):
        return np.asarray([function(*values) for values in zip(*map(rows, columns), strict=True)])

    batch._rdf_by_entry = ByEntry(function, rows, column_of_any)
    return batch


def column_of_any(answers):
    return column_of(answers, len(answers))


@pytest.mark.parametrize("step", [2, 100])
def test_callables_that_share_a_generator_are_called_in_turn_for_each_entry(step) -> None:
    """Those that read columns too, one another's or the batch's, as ROOT calls them."""
    draws = _Sequence()
    df = (
        RDataFrame(3, step=step)
        .Define("twice", "rdfentry_ * 2")
        .Define("n", lambda: draws.next())
        .Define("square", "n * n")  # made by the batch, which the next has no need of
        .Define("m", _by_entry(lambda n, two: 100 * n + 10 * draws.next() + two), ["n", "twice"])
        .Define("run", _by_entry(lambda m: np.full(2, draws.next())), ["m"])
        .Define("last", _by_entry(lambda run: int(run.sum())), ["run"])
    )
    found = df.AsNumpy(["n", "m", "last", "square"])
    assert found["n"].tolist() == [1, 4, 7]
    assert found["m"].tolist() == [120, 452, 784]
    assert found["last"].tolist() == [6, 12, 18]
    assert found["square"].tolist() == [1, 16, 49]


def test_a_callable_that_reads_what_a_batch_made_of_its_neighbours_waits_for_it() -> None:
    draws = _Sequence()
    df = (
        RDataFrame(3)
        .Define("n", lambda: draws.next())
        .Define("square", "n * n")
        .Define("m", _by_entry(lambda square: square + draws.next()), ["square"])
    )
    assert df.AsNumpy(["n", "m"])["m"].tolist() == [1 + 4, 4 + 5, 9 + 6]


def test_a_callable_below_a_filter_is_not_called_for_what_the_filter_stops() -> None:
    draws = _Sequence()
    df = RDataFrame(4).Define("n", lambda: draws.next()).Filter("n % 2 == 0")
    df = df.Define("m", _by_entry(lambda n: 10 * n + draws.next()), ["n"])
    assert df.AsNumpy(["m"])["m"].tolist() == [25, 46]


def test_a_callable_called_an_entry_at_a_time_gives_one_answer_for_each() -> None:
    def short(values):
        return values

    short._rdf_by_entry = ByEntry(lambda v: v, list, lambda answers: np.asarray(answers[:1]))
    df = RDataFrame(3).Define("n", short, ["rdfentry_"])
    with pytest.raises(ValueError, match="the callable defining 'n' is given a batch of 3"):
        df.Sum("n").GetValue()


@pytest.mark.parametrize("given", [list, lambda words: np.array(words, dtype=object)])
def test_strings_are_reduced_an_entry_at_a_time(given) -> None:
    words = given(["pear", "fig", "plum"])
    frame = RDataFrame(3).Define("word", lambda entry: given([words[at] for at in entry]),
                                 ["rdfentry_"])  # fmt: skip
    assert frame.Reduce(min, "word", "z").GetValue() == "fig"
    assert frame.Reduce(lambda a, b: a + b[0], ["word"], "").GetValue() == "pfp"


def test_a_delta_phi_fold_takes_its_turn_from_the_arguments_common_type() -> None:
    turn = np.float32(math.pi)
    boundary = np.float32(np.float32(2.0 * turn) - np.float32(1.0))
    assert kernels.delta_phi(np.float32(0.0), boundary) == np.float32(-1.0)
    assert kernels.delta_phi(np.float32(0.0), boundary).dtype == np.dtype("float32")
    degrees = np.float32(180.0)
    boundary = np.float32(np.float32(2.0 * degrees) - np.float32(1.0))
    assert kernels.delta_phi(np.float32(0.0), boundary, degrees) == np.float32(-1.0)
