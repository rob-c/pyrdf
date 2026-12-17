"""Expose a record's independently readable columns without materialising its rows."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Any

from pyrootfile.rntuple import RNTuple
from pyrootfile.rntuple.fields import Record


def _paths(name: str, node: Any) -> Iterator[str]:
    yield name
    if isinstance(node, Record) and node.multiplicity == 1:
        for child in node.members:
            yield from _paths(f"{name}.{child.field.name}", child)


def columns(table: Any, names: Iterable[str]) -> list[str]:
    """Only records preserve entry numbers. A collection's elements use another index."""
    if not isinstance(table, RNTuple):
        return list(names)
    return [path for name in names for path in _paths(name, table[name].node)]
