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


def test_snapshot_passes_frozen_page_and_compression_options_to_each_writer(monkeypatch):
    from types import SimpleNamespace

    import numpy as np
    import pytest

    from pyrdf.engine import snapshot

    opened, declared, deleted = [], [], []

    def make(path, **options):
        opened.append((path, options))
        return SimpleNamespace(
            classname_of=lambda name: "ROOT::RNTuple",
            delete=deleted.append,
            rntuple=lambda name, fields, **kw: declared.append((name, list(fields), kw)),
        )

    monkeypatch.setattr(snapshot, "update", make)
    pages = {"page_size": 1024, "page_checksums": False}
    action = snapshot.Snapshot(None, [SimpleNamespace(name="p.x")], ("n", "file"), True,
                               "zlib", "UPDATE", level=4, ntuple_options=pages, overwrite=False)
    pages.clear()
    assert action.output_names == ["p_x"]
    writing = action._open()
    part = {"p_x": np.array([42])}
    with pytest.raises(ValueError, match="already present"):
        action._declare(writing, part)
    assert not deleted
    action.overwrite = True
    action._declare(writing, part)
    assert opened == [("file", {"compression": "zlib", "level": 4})]
    assert declared == [("n", ["p_x"], {"page_size": 1024, "page_checksums": False})]
    assert deleted == ["n"]
    with pytest.raises(ValueError, match="distinct"):
        snapshot.Snapshot(None, [SimpleNamespace(name=k) for k in ("p.x", "p_x")],
                          ("n", "file"), True, None, "RECREATE")


def test_html_display_escapes_data_and_print_alone_limits_collection_rows(monkeypatch):
    from pyrdf.engine import report

    printed = []
    monkeypatch.setattr(report, "printf", printed.append)
    d = report.Display({"<x>": [[1, 2, 3]], "label": ["a&b"]}, 1, 1)
    html = d.AsString(report.Display.RPrintOptions(report.Display.EPrintFormat.kHtml))
    assert '&lt;x&gt;</th>' in html and '"a&amp;b"</td>' in html
    assert html.count("border-top: 1px dotted") == 1 and html.count("<tr ") == 5
    assert "..." not in d.AsString()
    d.Print([d.EPrintFormat.kHtml])
    assert "...<" in printed[0] and "3</td>" not in printed[0]
    assert printed[0].endswith("</table>")


def test_projected_members_reuse_the_collection_offsets_and_preserve_their_schema():
    import numpy as np
    import pytest
    from pyrootfile.rntuple.writer import CollectionSpec, RecordSpec, WritableRNTuple

    class Memory:
        name = "events.root"
        _algorithm = None
        _codes = 0
        closed = False

        def __init__(self):
            self._file = self
            self.data = bytearray()

        def _put(self, classname, name, title, payload, cycle, **options):
            offset = len(self.data)
            self.data.extend(payload)
            if classname == "ROOT::RNTuple":
                self.anchor = payload
            return offset, len(payload)

        def read(self, offset, size):
            return bytes(self.data[offset:offset + size])

    file = Memory()
    track = RecordSpec("Track", [("pt", np.float32)], (2, 123))
    tracks = CollectionSpec("std::vector<Track>", track)
    jets = CollectionSpec("std::vector<Jet>", RecordSpec("Jet", [("tracks", tracks)]))
    writer = WritableRNTuple(file, "events", {"jets": jets}, 1, cluster_size=1)
    writer.project("njets", "ROOT::RNTupleCardinality<std::uint32_t>", "jets")
    writer.fill(jets=[])
    writer.fill(jets=[{"tracks": [{"pt": 1.5}, {"pt": 3.5}]}, {"tracks": []}])
    writer._finish()
    table = rntuple.RNTuple._anchored("events", file.anchor, file)
    source = Table(table)
    key = "jets.tracks.pt"
    assert source.names() == ["jets", "jets.tracks", key, "njets"]
    assert source.cxx_type("njets") == "ROOT::RNTupleCardinality<std::uint32_t>"
    assert source.ntuple_spec("njets") == np.dtype("uint32")
    assert source.cxx_type(key) == "std::vector<std::vector<float>>"
    assert source.size_columns() == ["R_rdf_sizeof_" + p for p in ("jets", "jets.tracks", key)]
    assert source.read("R_rdf_sizeof_jets", 0, 2).tolist() == [0, 2]
    assert source.cxx_type("R_rdf_sizeof_jets") == "std::uint64_t"
    assert source.ntuple_spec("R_rdf_sizeof_jets") == np.dtype("uint64")
    frame = RDataFrame(table)
    assert frame.GetColumnNames() == source.names()
    assert frame.Max("#jets").GetValue() == 2
    assert frame.GetColumnType("#jets") == "std::uint64_t"
    assert frame.Define("n", "#jets + 1").Sum("n").GetValue() == 4
    assert source.cxx_type("jets.unknown") is None
    with pytest.raises(KeyError):
        source.read("jets.unknown", 0, 1)
    assert source.ntuple_spec("jets.tracks").item.item.stamp == (2, 123)
    assert source.ntuple_spec(key).item.item == np.dtype("float32")
    counts = source.read("R_rdf_sizeof_jets.tracks.pt", 0, 2)
    assert counts.content.tolist() == [2, 0] and counts.offsets.tolist() == [0, 0, 2]
    assert [[list(row) for row in entry] for entry in source.read(key, 1, 2)] == [[[1.5, 3.5], []]]
    batches = list(pyrdf.from_pyntuple(table).iterate([key], 1))
    assert batches[0] == {key: [[]]}
    assert [list(row) for row in batches[1][key][0]] == [[1.5, 3.5], []]
    assert table["jets"].cxx_type == "std::vector<Jet>"
    assert table["jets"].array()[1][0]["tracks"][0] == {"pt": 1.5}


def test_snapshot_converts_selected_batches_under_the_written_field_name(monkeypatch):
    import pytest

    table = rntuple.open(Path(__file__).parent / "data/rntuple/nested.root")
    frame = RDataFrame(table)
    fields = {"track.id": ("double", lambda rows: [float(x) for x in rows]),
              "track.momentum.pt": ("float", None)}
    result = frame.Snapshot("n", "out.root", list(fields), rntuple=True, lazy=True,
                            ntuple_fields=fields)
    action = result._action
    assert action.declared == {"track_id": "double", "track_momentum_pt": "float"}
    monkeypatch.setattr(action, "columns", lambda batch: [[3, 5], [1.5, 2.5]])
    part = action.partial(None)
    assert part == {"track_id": [3., 5.], "track_momentum_pt": [1.5, 2.5]}
    assert isinstance(part["track_id"][0], float)
    action.converters["track_id"] = lambda rows: []
    with pytest.raises(ValueError, match="changed the entry count"):
        action.partial(None)


def test_computed_objects_can_describe_and_convert_each_selected_batch():
    from types import SimpleNamespace

    import pytest

    from pyrdf.engine.values import Objects

    action = RDataFrame(2).Snapshot("n", "out.root", ["rdfentry_"], rntuple=True, lazy=True)._action
    kind = SimpleNamespace(ntuple_field=lambda rows: ("int", [r.x for r in rows]))
    for x in (1, 3):
        part = {"v": Objects(kind, [SimpleNamespace(x=x)])}
        action._object_fields(part)
        assert part == {"v": [x]}
        assert action._inferred == {"v": "int"}
    kind.ntuple_field = lambda rows: ("int", [])
    with pytest.raises(ValueError, match="changed the entry count"):
        action._object_fields({"v": Objects(kind, [None])})
    action.declared["v"] = "double"
    kept = {"v": Objects(kind, [None]), "w": Objects(None, []), "x": [1]}
    action._object_fields(kept)
    assert isinstance(kept["v"], Objects) and isinstance(kept["w"], Objects)
