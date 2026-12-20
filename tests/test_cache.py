"""The cache owns its lazy bookings even when the original frame goes out of scope."""

from pyrdf.engine import RDataFrame


def test_cached_results_run_once_across_aliases_and_nested_caches():
    calls = []

    def next_value():
        calls.append(len(calls))
        return calls[-1]

    source = RDataFrame(5, step=2).Define("x", next_value).Alias("alias", "x")
    cached = source.Cache(["x", "alias"])
    nested = cached.Cache(["alias"])
    assert calls == [] and source.GetNRuns() == 0
    assert nested.Sum("alias").GetValue() == 10
    assert cached.Count().GetValue() == 5
    assert cached.Sum("x").GetValue() == 10
    assert calls == list(range(5)) and source.GetNRuns() == 1
    both = source.AsNumpy(["alias", "x"]).GetValue()
    assert both["alias"].tolist() == both["x"].tolist() == list(range(5, 10))


def test_a_filtered_cache_renumbers_its_rows_and_keeps_the_requested_source_entries():
    source = RDataFrame(8).Alias("original", "rdfentry_").Filter("original % 2 == 0")
    cached = source.Cache(["original"])
    assert cached.GetColumnNames() == ["original"]
    assert cached.GetColumnType("original") == source.GetColumnType("original")
    assert cached.Take("original").GetValue().tolist() == [0, 2, 4, 6]
    assert cached.Take("rdfentry_").GetValue().tolist() == [0, 1, 2, 3]
    assert source.Cache([]).Count().GetValue() == 4
    assert RDataFrame(0).Cache().Count().GetValue() == 0


def test_internal_columns_are_omitted_only_from_implicit_snapshots():
    frame = RDataFrame(2).Define("tdfInternal_", "2").Define("x", "1")
    assert frame._names(None, None, "Snapshot") == ["x"]
    assert frame._names(".*", None, "Snapshot") == ["x"]
    assert frame._names(["tdfInternal_"], None, "Snapshot") == ["tdfInternal_"]
