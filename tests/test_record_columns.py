"""The fixture holds two tracks with nested momentum records, in separate columns."""

from pathlib import Path

from pyrootfile import rntuple

import pyrdf
from pyrdf.engine import RDataFrame
from pyrdf.engine.sources import Table


def test_record_paths_are_readable_independently_of_the_object_column():
    table = rntuple.open(Path(__file__).parent / "data/rntuple/nested.root")
    source = Table(table)
    names = ["track", "track.id", "track.momentum", "track.momentum.pt"]
    assert source.names() == source.readable() == names
    assert source.cxx_type("track.id") == "std::int32_t"
    assert source.cxx_type("track.momentum.pt") == "double"
    assert source.cxx_type("missing") is None
    assert source.read("track.id", 1, 2).tolist() == [5]
    assert RDataFrame(table).Sum("track.momentum.pt").GetValue() == 16
    assert pyrdf.from_pyntuple(table).names() == names
    assert pyrdf.RDataFrame.from_pyntuple(table).Sum("track.id") == 8


def test_a_streamed_class_can_supply_its_own_object_handler(monkeypatch):
    from types import SimpleNamespace

    from pyrdf.engine import values

    class Point:
        __rdf_object__ = True
        __cpp_name__ = "model::Point"

    handler = object()
    monkeypatch.setattr(values, "objects_of", {"model::Point": handler}.get)
    point = Point()
    assert values.objects_from([point]).kind is handler
    assert values.objects_from([point, 1]) is None
    record = SimpleNamespace(streamed=True, classname="model::Point")
    assert values.objects_column({"p": SimpleNamespace(record=record)}, "p") is handler


def test_each_snapshot_selects_its_vector_branch_independently(monkeypatch):
    import numpy as np

    from pyrdf.engine import snapshot

    monkeypatch.setattr(snapshot, "column_of", lambda name, values: (np.dtype("int32"), None))

    def chosen(code):
        return "custom", code

    action = snapshot.Snapshot(None, [], ("t", "file"), False, None, "RECREATE",
                               vector_factory=chosen)
    assert snapshot._tree_spec("v", [], action.vector_factory) == ("custom", "i")
    default = snapshot.Snapshot(None, [], ("u", "file"), False, None, "UPDATE")
    assert default.vector_factory is snapshot.Vector
