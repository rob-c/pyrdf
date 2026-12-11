"""``pyrdf`` on its own: a lazy frame over columns, acting once, exporting anywhere.

The sources are NumPy arrays, a pandas DataFrame, batches in hand and an
RNTuple read by ``pyntuple``; the actions count, reduce and histogram over one
pass; the whole frame and every result hand themselves to NumPy, pandas or
PyTorch. Nothing here imports xrdroot.
"""

from __future__ import annotations

import sys
from typing import Any

import numpy as np
import pandas
import pytest
from pyrootfile import rntuple as pyntuple

import pyrdf
from pyrdf import RDataFrame


def torch_is_installed() -> bool:
    """Whether this environment can hand columns to PyTorch, as the tmva extra installs it."""
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    return True

STAFF_FILE = __file__.rsplit("/", 1)[0] + "/data/rntuple/ntpl001_staff_rntuple_v1-0-0-0.root"

DATA = STAFF_FILE


def columns() -> dict[str, Any]:
    """A hundred rows of ages and costs, and the nation each row belongs to."""
    rng = np.random.default_rng(4)
    return {
        "Age": np.arange(20.0, 120.0, 1.0),
        "Cost": rng.uniform(0.0, 1000.0, 100),
        "Nation": ["ch" if i % 2 else "fr" for i in range(100)],
    }


# -- the frame, defined and filtered -------------------------------------------


def test_a_frame_counts_and_reduces_over_one_pass() -> None:
    frame = RDataFrame.from_numpy(columns())
    assert frame.Count() == 100
    assert frame.Sum("Age") == pytest.approx(sum(range(20, 120)))
    assert frame.Mean("Age") == pytest.approx(np.mean(np.arange(20.0, 120.0)))
    assert frame.Std("Age") == pytest.approx(np.std(np.arange(20.0, 120.0)))
    assert frame.Min("Age") == 20.0 and frame.Max("Age") == 119.0


def test_definitions_and_filters_leave_the_frame_they_came_from_alone() -> None:
    frame = RDataFrame.from_numpy(columns())
    kept = frame.Define("Age2", lambda d: d["Age"] ** 2).Filter(lambda d: d["Age2"] > 2500)
    assert kept.Count() == 69  # 51 to 119 squared is past 2500
    assert frame.Count() == 100  # the frame it came from was not touched
    assert "Age2" in kept.ColumnNames() and "Age2" not in frame.ColumnNames()


def test_a_filter_takes_an_array_mask_or_a_plain_list_of_yes_and_no() -> None:
    source = columns()
    as_array = RDataFrame.from_numpy(source).Filter(lambda d: d["Age"] > 50)
    as_list = RDataFrame.from_numpy(source).Filter(lambda d: list(d["Age"] > 50))
    assert as_array.Count() == as_list.Count() == 69


def test_an_empty_frame_is_said_to_be_empty_rather_than_guessed_at() -> None:
    empty = RDataFrame.from_numpy({"Age": np.zeros(0)}).Filter(lambda d: d["Age"] > 10)
    assert empty.Count() == 0
    with pytest.raises(ValueError, match="no rows to take the mean of"):
        empty.Mean("Age")
    with pytest.raises(ValueError, match="no rows to take the least of"):
        empty.Min("Age")
    with pytest.raises(ValueError, match="no rows to take the spread of"):
        empty.Std("Age")


def test_formula_strings_are_refused_in_full_sentences() -> None:
    frame = RDataFrame.from_numpy(columns())
    with pytest.raises(pyrdf.UnsupportedFeatureError, match="the definition of 'Age2'"):
        frame.Define("Age2", "Age*Age")
    with pytest.raises(pyrdf.UnsupportedFeatureError, match="a filter's formula string"):
        frame.Filter("Age > 50")


# -- the actions' results -------------------------------------------------------


def test_a_histogram_takes_a_given_range_or_makes_one_from_the_rows() -> None:
    frame = RDataFrame.from_numpy(columns())
    given = frame.Histogram1D("Age", bins=10, range=(20.0, 120.0))
    assert given.counts.sum() == 100 and len(given.edges[0]) == 11
    assert given.counts.tolist() == [10] * 10
    made = frame.Histogram1D("Age", bins=10)
    assert made.counts.sum() == 100


def test_a_two_dimensional_histogram_grids_two_columns() -> None:
    frame = RDataFrame.from_numpy(columns())
    grid = frame.Histogram2D("Age", "Cost", bins=(10, 5), range=((20.0, 120.0), (0.0, 1000.0)))
    assert grid.counts.shape == (5, 10)
    assert grid.counts.sum() == 100


def test_take_picks_columns_and_names_a_missing_one() -> None:
    frame = RDataFrame.from_numpy(columns())
    taken = frame.Take(["Age", "Nation"])
    assert len(taken.to_numpy()["Age"]) == 100 and len(taken.to_numpy()["Nation"]) == 100
    with pytest.raises(ValueError, match="no column Height"):
        frame.Take(["Age", "Height"])


# -- the exports ----------------------------------------------------------------


def test_the_whole_frame_hands_itself_to_each_framework() -> None:
    kept = RDataFrame.from_numpy(columns()).Filter(lambda d: d["Age"] > 50)
    as_numpy = kept.to_numpy(["Age", "Cost", "Nation"])
    assert len(as_numpy["Age"]) == 69 and isinstance(as_numpy["Nation"], list)
    as_pandas = kept.to_pandas(["Age", "Cost"])
    assert as_pandas.shape == (69, 2)
    if torch_is_installed():
        as_torch = kept.to_torch(["Age", "Cost"])
        assert tuple(as_torch["Age"].shape) == (69,) and tuple(as_torch["Cost"].shape) == (69,)


def test_a_result_hands_itself_to_each_framework_too() -> None:
    frame = RDataFrame.from_numpy(columns())
    histogram = frame.Histogram1D("Age", bins=10, range=(20.0, 120.0))
    as_numpy = histogram.to_numpy()
    assert as_numpy["counts"].sum() == 100 and len(as_numpy["edges"]) == 1
    as_pandas = histogram.to_pandas()
    assert as_pandas.shape == (10, 3) and as_pandas["count"].sum() == 100
    grid = frame.Histogram2D("Age", "Cost", bins=(10, 5), range=((20., 120.), (0., 1000.)))
    assert grid.to_pandas().shape == (50, 5)
    if torch_is_installed():
        as_torch = histogram.to_torch()
        assert tuple(as_torch["counts"].shape) == (10,)


# -- the sources ----------------------------------------------------------------


def test_a_pandas_frame_is_a_source_as_it_stands() -> None:
    frame = RDataFrame.from_pandas(pandas.DataFrame(columns()))
    assert frame.Count() == 100
    assert frame.Mean("Age") == pytest.approx(np.mean(np.arange(20.0, 120.0)))


def test_batches_in_hand_are_a_source_too() -> None:
    given = columns()
    frame = RDataFrame.from_batches([{name: given[name][:50] for name in given},
                                     {name: given[name][50:] for name in given}])  # fmt: skip
    assert frame.Count() == 100
    assert frame.Mean("Age") == pytest.approx(np.mean(np.arange(20.0, 120.0)))


def test_an_rntuple_is_a_source_that_reads_only_what_is_asked_of_it() -> None:
    frame = RDataFrame.from_pyntuple(pyntuple.open(DATA))
    assert frame.Count() == 3354
    assert frame.Mean("Age") == pytest.approx(47.15, abs=0.01)


def test_a_wrong_shape_of_source_is_refused_honestly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="at least one column"):
        RDataFrame.from_numpy({})
    with pytest.raises(ValueError, match="all one length"):
        RDataFrame.from_numpy({"a": np.zeros(3), "b": np.zeros(4)})
    with pytest.raises(ValueError, match="at least one batch"):
        RDataFrame.from_batches([])
    with pytest.raises(pyrdf.UnsupportedFeatureError, match=r"pyntuple\.open"):
        RDataFrame.from_pyntuple(4)
    monkeypatch.setitem(sys.modules, "pandas", None)
    with pytest.raises(pyrdf.UnsupportedFeatureError, match="pip install pandas"):
        RDataFrame.from_pandas(pandas.DataFrame())


def test_a_source_can_walk_in_small_batches() -> None:
    frame = RDataFrame.from_numpy(columns())
    seen = list(frame._batches(frame.ColumnNames(), step=30))
    assert [len(batch["Age"]) for batch in seen] == [30, 30, 30, 10]
    assert frame.to_numpy(["Nation"])["Nation"] == columns()["Nation"]


def test_a_filter_that_empties_a_batch_stops_its_own_batch_only() -> None:
    first, second = {"Age": np.array([1.0, 2.0]), "Nation": ["fr", "ch"]}, {
        "Age": np.array([3.0, 4.0]), "Nation": ["fr", "ch"]
    }  # fmt: skip
    frame = RDataFrame.from_batches([first, second])
    kept = frame.Filter(lambda d: d["Age"] > 2).Filter(lambda d: d["Age"] < 4)
    assert kept.Count() == 1  # the second batch's 3, alone in both its filters
    assert kept.Take(["Nation"]).to_numpy()["Nation"] == ["fr"]


def test_a_take_over_batches_joins_lists_and_arrays_the_same() -> None:
    given = columns()
    frame = RDataFrame.from_batches([{name: given[name][:50] for name in given},
                                     {name: given[name][50:] for name in given}])  # fmt: skip
    taken = frame.Take(["Age", "Nation"])
    assert len(taken.to_numpy()["Age"]) == 100
    assert taken.to_numpy()["Nation"] == given["Nation"]


def test_the_module_s_own_constructors_and_exports_are_the_doors_they_say() -> None:
    given = columns()
    assert RDataFrame(pyrdf.from_numpy(given)).Count() == 100
    assert RDataFrame(pyrdf.from_pandas(pandas.DataFrame(given))).Count() == 100
    assert RDataFrame(pyrdf.from_batches([given])).Count() == 100
    assert RDataFrame(pyrdf.from_pyntuple(pyntuple.open(STAFF_FILE))).Count() == 3354
    assert pyrdf.to_pandas({"Age": given["Age"]}).shape == (100, 1)
    if torch_is_installed():
        assert tuple(pyrdf.to_torch({"Age": given["Age"]})["Age"].shape) == (100,)


def test_a_missing_torch_is_refused_by_name_for_a_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pyrdf import results

    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(pyrdf.UnsupportedFeatureError, match="pip install torch"):
        results._torch()


def test_a_histogram_says_what_it_holds() -> None:
    histogram = RDataFrame.from_numpy(columns()).Histogram1D(
        "Age", bins=10, range=(20.0, 120.0)
    )  # fmt: skip
    assert repr(histogram).startswith("<Histogram of 10 bins")
