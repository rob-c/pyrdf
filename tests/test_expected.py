"""What a loop tells its source it is about to read, file by file, before it reads any of it."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np

from pyrdf.engine import RDataFrame
from pyrdf.engine.sources import Source, Table


class Files(Source):
    """Two files of four entries each, whose every request is kept."""

    def __init__(self) -> None:
        self.log: list[Any] = []

    def __len__(self) -> int:
        return 8

    def names(self) -> list[str]:
        return ["a", "b", "c", "unread"]

    def boundaries(self) -> list[int]:
        return [0, 4, 8]

    def cxx_type(self, name: str) -> str | None:
        return None

    def read(self, name: str, start: int, stop: int) -> Any:
        if stop > start:
            self.log.append((name, start))
        return np.arange(start, stop, dtype=np.float64)

    def expect(self, names: Any, entry: int) -> None:
        self.log.append((sorted(names), entry))


def test_a_loop_says_once_a_file_which_of_the_data_s_columns_its_graph_reads() -> None:
    source = Files()
    frame = RDataFrame(source).Filter(lambda a: a > 1, ["a"])
    twice = frame.Define("d", lambda b: 2 * b, ["b"]).Define("e", lambda d, b: d + b, ["d", "b"])
    assert twice.Filter(lambda c: c > 2, ["c"]).Sum("e").GetValue() == 3 * sum(range(3, 8))
    told = [each for each in source.log if isinstance(each[0], list)]
    assert told == [(["a", "b", "c"], 0), (["a", "b", "c"], 4)]
    assert source.log.index(told[0]) == 0  # before anything of the file is read
    assert source.log.index(told[1]) < source.log.index(("a", 4))


def test_a_table_that_can_be_told_is_and_one_that_cannot_is_read_as_it_was() -> None:
    told: list[Any] = []
    table = SimpleNamespace(expect=lambda names, entry: told.append((names, entry)))
    Table(table).expect(["x"], 3)
    Table(SimpleNamespace()).expect(["x"], 3)
    assert told == [(["x"], 3)]
