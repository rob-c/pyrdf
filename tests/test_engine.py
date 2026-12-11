"""Standalone tests for ``pyrdf.engine`` without ``xrdroot``."""

from __future__ import annotations

import sys

import numpy as np

from pyrdf import engine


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
