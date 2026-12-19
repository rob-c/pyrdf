"""The event loop must respect chunk boundaries even when the batch size is larger."""

import pytest

from pyrdf.engine import RDataFrame, csvsource


def test_a_partial_chunk_uses_its_own_slots_and_reports_once_per_run(monkeypatch):
    monkeypatch.setattr(csvsource, "fetch", lambda _: b"x\n1\n2\n3\n4\n5")
    source = csvsource.from_csv("data", csvsource.CsvOptions(fLinesChunkSize=3))
    assert source.spans(0, 5, 100, 2) == [(0, 1), (1, 3), (3, 4), (4, 5)]
    assert source.spans(1, 5, 100, 1) == [(1, 3), (3, 5)]
    assert RDataFrame(source).Sum("x").GetValue() == 15
    reports = []
    source.report = lambda *args: reports.append(args)
    frame = RDataFrame(source)
    total, count = frame.Sum("x"), frame.Count()
    assert reports == []
    assert total.GetValue() == 15 and count.GetValue() == 5
    assert reports == [(3, 5, None)]


def test_headerless_csv_errors_identify_available_columns(monkeypatch):
    monkeypatch.setattr(csvsource, "fetch", lambda _: b"1,2\n3,4")
    options = csvsource.CsvOptions(fHeaders=False, fColumnTypes={"bad": "L"})
    with pytest.raises(ValueError, match=r'valid column names are .*"Col1"'):
        csvsource.from_csv("data", options)
    options.fColumnTypes = {"Col0": "X"}
    with pytest.raises(ValueError, match=r"supported.\nSupported type aliases"):
        csvsource.from_csv("data", options)
    options.fColumnTypes = {}
    assert csvsource.from_csv("data", options).spans(0, 2, 10, 1) == [(0, 2)]
