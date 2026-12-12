"""Standalone tests for ``pyrdf.engine`` without ``xrdroot``."""

from __future__ import annotations

import math
import sys

import numpy as np
import pytest

from pyrdf import engine
from pyrdf.engine import RDataFrame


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
