"""Expose a record's independently readable columns without materialising its rows."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from copy import copy
from typing import Any

import numpy as np
from pyrootfile.rntuple import RField, RNTuple
from pyrootfile.rntuple.fields import Array, Bitset, Cardinality, Collection, Leaf, Record, String
from pyrootfile.rntuple.schema import TYPE_CHECKSUM
from pyrootfile.rntuple.writer import ArraySpec, CollectionSpec, RecordSpec


def _paths(name: str, node: Any) -> Iterator[str]:
    yield name
    while type(node) is Collection:
        node = node.item
    if isinstance(node, Record) and node.multiplicity <= 1:
        for child in node.members:
            yield from _paths(f"{name}.{child.field.name}", child)


def columns(table: Any, names: Iterable[str]) -> list[str]:
    """Each projected member keeps all its enclosing collection offsets."""
    if not isinstance(table, RNTuple):
        return list(names)
    return [path for name in names for path in _paths(name, table[name].node)]


def _project(node: Any, path: list[str]) -> Any:
    """Read a member through each enclosing vector, sharing only immutable schema data."""
    if not path:
        return node
    if type(node) is Collection:
        projected = copy(node)
        projected.item = _project(node.item, path)
        projected.field = copy(node.field)
        projected.field.type = f"std::vector<{projected.item.field.type}>"
        return projected
    if isinstance(node, Record):
        for member in node.members:
            if member.field.name == path[0]:
                return _project(member, path[1:])
    raise KeyError(".".join(path))


#: ROOT's hidden size columns have both a named and a shorthand spelling.
SIZE_PREFIX = "R_rdf_sizeof_"


def sizes(table: RNTuple) -> list[str]:
    return [SIZE_PREFIX + name for name in columns(table, table.readable())
            if type(column(table, name).node) in (Array, Collection)
            and SIZE_PREFIX + name not in table]


class _Size(Leaf):
    """The innermost collection's length, read without loading the items themselves."""

    def __init__(self, source: Any) -> None:
        field = copy(source.field)
        field.type = "std::uint64_t"
        super().__init__(field, source.multiplicity, np.dtype("uint64"))
        self.fixed = source.size if isinstance(source, Array) else None

    def read(self, store: Any, cluster: Any, lo: int, hi: int) -> Any:
        if self.fixed is not None:
            return np.full(hi - lo, self.fixed, dtype=self.dtype)
        _, offsets = self.bounds(store, cluster, lo, hi)
        return np.diff(offsets).astype(self.dtype)


def _size(node: Any) -> Any:
    if type(node.item) not in (Array, Collection):
        return _Size(node)
    outer = copy(node)
    outer.field = copy(node.field)
    outer.item = _size(node.item)
    if isinstance(node, Array):
        outer.field.type = f"std::array<{outer.item.field.type},{node.size}>"
    else:
        outer.field.type = f"std::vector<{outer.item.field.type}>"
    return outer


def column(table: RNTuple, name: str) -> RField:
    if name in table:
        return table[name]
    if name.startswith(SIZE_PREFIX):
        source = column(table, name[len(SIZE_PREFIX):])
        if type(source.node) in (Array, Collection):
            return RField(name, _size(source.node), table)
    top, *path = name.split(".")
    return RField(name, _project(table[top].node, path), table)


def declaration(node: Any) -> Any:
    """Keep physical types even when the first selected row contains no elements."""
    field = node.field
    if isinstance(node, (Leaf, Cardinality)):
        return node.dtype
    if isinstance(node, String):
        return str
    if isinstance(node, Bitset):
        return field.type
    if isinstance(node, (Array, Collection)):
        item = declaration(node.item)
        if item is None:
            return None
        if isinstance(node, Array):
            return ArraySpec(field.type, item, node.size)
        return CollectionSpec(field.type, item)
    if isinstance(node, Record):
        members = [(m.field.name, declaration(m)) for m in node.members]
        if any(spec is None for _, spec in members):
            return None
        stamp = None
        if field.flags & TYPE_CHECKSUM:
            stamp = field.type_version, field.checksum
        return RecordSpec(field.type, members, stamp)
    return None
