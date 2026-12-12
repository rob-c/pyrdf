"""What a frame was made from, numbered as ROOT 6.40.04's ``SaveGraph`` numbers it."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pyrdf.engine import RDataFrame, hooks, variations_for
from pyrdf.engine.csvsource import CsvOptions, from_csv
from pyrdf.engine.graph import Definition, Filter, Range
from pyrdf.engine.lineage import Box, lineage_of
from pyrdf.engine.sources import Source
from pyrdf.engine.tabular import Columns


def said(box: Box) -> str:
    """One box in a word: what ROOT's label of it starts from."""
    step: Any = box.step
    if isinstance(step, (Filter, Definition)):
        return step.name or "filter"
    if isinstance(step, Range):
        return "range"
    return "data" if isinstance(step, Source) else step._action.kind


def drawn(given: Any) -> list[str]:
    """Each line of the drawing: the boxes from a leaf back to the first one already met."""
    seen: set[int] = set()
    lines = []
    for leaf in lineage_of(given):
        box: Box | None = leaf
        met = []
        while box is not None and box.number not in seen:
            seen.add(box.number)
            met.append(f"{box.number} {said(box)}")
            box = box.above
        if met:
            lines.append(" < ".join([*met, *([] if box is None else [str(box.number)])]))
    return lines


def branches() -> tuple[RDataFrame, list[Any]]:
    """The graph of ROOT's own tutorial of this, ``df034_SaveGraph``, but for one branch."""
    head = RDataFrame(2)
    shared = head.Define("d1", "1").Filter("d1 < 2", "main").Define("d2", "1")
    first, second = shared.Define("b1", "1"), shared.Define("b2", "1")
    mean = first.Filter("b1 < 2", "f1").Define("b11", "1").Filter("b11 == 1", "f11").Mean("b11")
    count = first.Define("b12", "1").Filter("b12 < 2", "f12").Count()
    return head, [mean, count, second.Count()]


def test_the_whole_graph_is_numbered_in_the_order_root_walks_it() -> None:
    head, (mean, count, other) = branches()
    assert drawn(head) == [
        "7 Count < 3 f12 < 4 b12 < 5 b1 < 6 d2 < 1 main < 2 d1 < 0 data",
        "8 Count < 9 b2 < 6",
        "13 Mean < 11 f11 < 12 b11 < 10 f1 < 5",
    ]
    assert drawn(other) == ["3 Count < 4 b2 < 5 d2 < 1 main < 2 d1 < 0 data"]
    assert not mean.IsReady() and not count.IsReady()  # drawing runs nothing


def test_a_result_already_filled_is_drawn_after_those_still_to_be() -> None:
    head = RDataFrame(3)
    first = head.Count()
    first.GetValue()
    second = head.Sum("rdfentry_")
    assert [said(box) for box in lineage_of(head)] == ["Sum", "Count"]
    assert [box.step for box in lineage_of(head)] == [second, first]


def test_a_result_whose_booking_said_its_types_goes_before_those_whose_did_not() -> None:
    head = RDataFrame(3)
    mean, total, take = head.Mean("rdfentry_"), head.Sum("rdfentry_"), head.Take("rdfentry_")
    total.typed = True
    assert [box.step for box in lineage_of(head)] == [total, take, mean]
    typed = head.Count()  # booked after the others' code was written, and so after them
    assert [box.step for box in lineage_of(head)] == [total, take, mean, typed]


def test_filters_that_are_functions_go_first_then_expressions_then_ranges() -> None:
    head = RDataFrame(4)
    kept = [head.Range(2), head.Filter("rdfentry_ > 0", "text")]
    kept.append(head.Filter(lambda entry: entry > 0, ["rdfentry_"], "function"))
    assert [said(box) for box in lineage_of(head)] == ["function", "text", "range"]


def test_what_nothing_has_any_more_is_not_drawn() -> None:
    head = RDataFrame(4)
    head.Filter("rdfentry_ > 0")
    result = head.Count()
    result.GetValue()
    assert drawn(head) == ["1 Count < 0 data"]
    del result
    gc.collect()
    assert drawn(head) == []


def test_a_column_defined_again_keeps_its_place_and_is_drawn_once() -> None:
    head = RDataFrame(4).Define("a", "1.").Define("b", "2.").Define("c", "3.")
    again = head.Redefine("a", "4.").Filter("a > 0", "f1").Redefine("b", "5.").Define("e", "6.")
    last = again.Filter("e > 0", "f2")
    assert drawn(last) == ["5 f2 < 6 e < 1 f1 < 2 c < 3 b < 4 a < 0 data"]


def test_an_alias_is_no_step_and_a_frame_that_only_defines_is_its_data() -> None:
    frame = RDataFrame(4).Define("a", "1.").Alias("z", "a").Define("k", "z + 1")
    assert drawn(frame.Filter("k > 0", "fk")) == ["1 fk < 2 k < 3 a < 0 data"]
    assert drawn(frame) == ["0 data"]


def test_a_graph_with_varied_results_is_refused_in_a_sentence() -> None:
    head = RDataFrame(3)
    frame = head.Define("x", "1.")
    varied = frame.Vary("x", lambda x: [x - 1, x + 1], ["down", "up"], columns=["x"])
    kept = variations_for(varied.Histo1D(("h", "", 4, 0, 4), "x"))
    assert drawn(frame.Filter("x > 0")) == ["1 filter < 2 x < 0 data"]
    with pytest.raises(NotImplementedError, match="before asking for the variations"):
        lineage_of(head)
    assert kept


def test_a_result_is_drawn_with_what_led_to_it_and_drawing_it_runs_nothing() -> None:
    head = RDataFrame(3)
    result = head.Filter("rdfentry_ > 0", "f").Count()
    assert drawn(result) == ["2 Count < 1 f < 0 data"]
    assert not result.IsReady()


def test_a_cache_is_drawn_as_its_data_whatever_is_made_from_it() -> None:
    cached = RDataFrame(2).Define("x", "1.").Cache(["x"])
    counted = cached.Count()
    assert drawn(cached) == ["0 data"]
    assert drawn(counted) == ["1 Count < 0 data"]


def test_every_source_says_the_data_source_root_reads_it_through(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(hooks, "remote_fetch", lambda name, *_: Path(name).read_bytes())
    (tmp_path / "a.csv").write_text("a,b\n1,2\n")
    csv = RDataFrame(from_csv(str(tmp_path / "a.csv"), CsvOptions()))
    assert str(csv.Describe()).startswith("Dataframe from datasource RCsv")
    cached = RDataFrame(2).Define("x", "1.").Cache(["x"])
    assert str(cached.Describe()).startswith("Dataframe from datasource LazyDS")
    named = Columns({"a": np.arange(2)}, {"a": "Long64_t"}, "TrivialDS")
    assert named.root_description() == "Dataframe from datasource TrivialDS"


def test_trees_are_described_by_what_they_are_and_not_by_their_data_source() -> None:
    class Trees(Source):
        def describe(self) -> str:
            return "TChain of two"

    assert Trees().data_source == "TTreeDS"
    assert Trees().root_description() == "Dataframe from TChain of two"


def test_a_histogram_of_no_bins_weighted_is_named_by_its_column_and_its_weight() -> None:
    frame = RDataFrame(5).Define("x", "rdfentry_ * 1.").Define("y", "2.")
    made = frame.Histo1D("x", weight="y").GetValue()
    assert (made.name, made.title) == ("x_weighted_y", "x, weights: y")
    plain = frame.Histo1D("x").GetValue()
    assert (plain.name, plain.title) == ("x", "x")
    given = frame.Histo1D(("h", "a title", 4, 0, 0), "x").GetValue()
    assert (given.name, given.title) == ("h", "a title")
