"""What ``Report`` and ``Display`` give back: a cut flow, and a table of the first entries.

A cut flow is ROOT's ``RCutFlowReport``: for every named filter, how many
entries reached it, how many it passed, and the fraction of all entries that
got that far, printed exactly as ROOT prints one. A display is ROOT's
``RDisplay``: a box of the first few entries, a collection's elements one to
a line down its cell.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from enum import IntEnum
from html import escape
from itertools import zip_longest
from typing import Any

import numpy as np

from .hooks import printf

__all__ = ["CutInfo", "CutFlowReport", "Display"]


class CutInfo:
    """One named filter's line of a cut flow."""

    __slots__ = ("name", "passed", "all")

    def __init__(self, name: str, passed: int, all: int) -> None:
        self.name = name
        self.passed = passed
        self.all = all

    def __repr__(self) -> str:
        return f"<CutInfo {self.name!r}: {self.passed} of {self.all}>"

    @property
    def efficiency(self) -> float:
        """The percentage of the entries that reached the filter that it passed."""
        return 100.0 * self.passed / self.all if self.all else float("nan")

    def GetName(self) -> str:
        return self.name

    def GetPass(self) -> int:
        return self.passed

    def GetAll(self) -> int:
        return self.all

    def GetEff(self) -> float:
        return self.efficiency


def _percent(value: float) -> str:
    """``%3.2f`` as C's printf writes it, ``nan`` included."""
    return "nan" if value != value else f"{value:3.2f}"


class CutFlowReport:
    """``RCutFlowReport``: every named filter's counts, in the order the entries meet them.

    >>> print(df.Report().GetValue())                  # doctest: +SKIP
    pt_cut              : pass=39         all=100        -- eff=39.00 % cumulative eff=39.00 %
    """

    def __init__(self, cuts: Sequence[CutInfo]) -> None:
        self.cuts = list(cuts)

    def __iter__(self) -> Iterator[CutInfo]:
        return iter(self.cuts)

    def __len__(self) -> int:
        return len(self.cuts)

    def __getitem__(self, key: int | str) -> CutInfo:
        if isinstance(key, str):
            return self.At(key)
        return self.cuts[key]

    def At(self, name: str) -> CutInfo:
        """The line of the filter called ``name``."""
        for cut in self.cuts:
            if cut.name == name:
                return cut
        raise KeyError(
            f"no filter called {name!r} is in this report; there is "
            + (", ".join(repr(cut.name) for cut in self.cuts) or "none")
        )

    def _lines(self) -> list[str]:
        """A line for each filter, as ROOT 6.40 writes one: the name in twenty columns -
        ten, before ``AsString`` was what ``Print`` prints."""
        first = self.cuts[0].all if self.cuts else 0
        lines = []
        for cut in self.cuts:
            cumulative = 100.0 * cut.passed / first if first else float("nan")
            lines.append(
                f"{cut.name:<20}: pass={cut.passed:<10} all={cut.all:<10} -- "
                f"eff={_percent(cut.efficiency)} % cumulative eff={_percent(cumulative)} %"
            )
        return lines

    def __str__(self) -> str:
        return "\n".join(self._lines())

    def AsString(self) -> str:
        """``AsString``: every line, each ended."""
        return "".join(line + "\n" for line in self._lines())

    def Print(self) -> None:
        """``std::cout << AsString()``, which reaches the terminal as C's ``printf`` does:
        unflushed, after a script's own lines."""
        printf(self.AsString())

    at = At
    as_string = AsString
    print = Print


def _at(values: Any, row: int) -> Any:
    """One entry of a column; of what Combinations gives, each member's row, as a list."""
    if isinstance(values, tuple):
        return tuple(member[row].tolist() for member in values)
    return values[row]


def _text(value: Any) -> str:
    """One value as ROOT's display prints it.

    ROOT prints a column's values the way ``std::to_string`` would: floating
    point always with six decimals (``4.000000``, never ``4.0``), booleans as
    ``true`` and ``false``, strings in double quotes, and every integer -
    ``char`` included - as its number.
    """
    if isinstance(value, (bool, np.bool_)):
        return "true" if value else "false"
    if isinstance(value, (float, np.floating)):
        return f"{float(value):f}"
    if isinstance(value, (bytes, np.bytes_)):
        value = value.decode(errors="replace")
    if isinstance(value, str) or hasattr(value, "c_str"):
        return f'"{value}"'
    return str(value)


def _collection(value: Any) -> bool:
    """Is this a collection of values - an array, a list, a ``std::vector`` - not one value?"""
    sized = hasattr(value, "__len__") and hasattr(value, "__iter__")
    return sized and not isinstance(value, (str, bytes, np.generic)) and not hasattr(value, "c_str")


def _inner(value: Any) -> str:
    """A collection inside a collection, as cling prints one: ``{ 1.1000000, 2.1000000 }``,
    a floating-point number to eight significant digits, its trailing zeros kept."""
    if _collection(value):
        return "{ " + ", ".join(_inner(item) for item in value) + " }"
    if isinstance(value, (float, np.floating)):
        return f"{float(value):#.8g}"
    return _text(value)


def _cell(value: Any, limit: int | None, kind: str = "") -> list[str]:
    """A value as the lines of its cell: one for a number, one per element of a collection."""
    if kind.startswith(("std::unique_ptr<", "std::shared_ptr<")) and value is None:
        return [kind.partition("<")[0] + " -> nullptr"]
    if kind == "char*":
        return [str(value)]
    if _collection(value):
        text = str if isinstance(value, tuple) else _element
        items = [text(item) for item in list(value)[:limit]]
        if limit is not None and len(value) > limit:
            items.append("...")
        return items or [""]
    return [_text(value)]


def _element(value: Any) -> str:
    """An element of a collection's cell: a value, or a collection of its own on one line."""
    return _inner(value) if _collection(value) else _text(value)


def _html_row(values: Sequence[str], colour: str, border: bool, tag: str = "td") -> str:
    rule = "border-top: 1px dotted; " if border else ""
    style = "padding: 1px 4px; border-right: 1px solid"
    cells = "".join(
        f'    <{tag} style="{style}">{escape(value, quote=False)}</{tag}>\n' for value in values
    )
    return f'  <tr style="{rule}background: #{colour}">\n{cells}  </tr>\n'


def _html(header: list[str], table: list[list[list[str]]]) -> str:
    """Shade whole entries together, even when a collection spans several lines."""
    lines = ['<table style="border: 1px solid black; border-collapse: collapse;">\n']
    colour = "fff"
    lines.append(_html_row(header, colour, False, "th"))
    for cells in table:
        colour = "eee" if colour == "fff" else "fff"
        for index, row in enumerate(zip_longest(*cells, fillvalue="")):
            lines.append(_html_row(row, colour, index == 0))
    lines.append(_html_row([""] * len(header), colour, False))
    return "".join(lines) + "</table>"


class EPrintFormat(IntEnum):
    kMarkdown = 0
    kHtml = 1


@dataclass
class RPrintOptions:
    fFormat: EPrintFormat = EPrintFormat.kMarkdown


class Display:
    """``RDisplay``: the first entries of some columns, as a box of text.

    >>> print(df.Display(["x", "pt"], 3).GetValue())    # doctest: +SKIP
    """

    def __init__(
        self, columns: dict[str, Any], rows: int, elements: int, entries: Any = None
    ) -> None:
        self.columns = columns
        self.rows = rows
        self.elements = elements
        self.types: dict[str, str] = {}
        #: Each row's entry number, which ROOT's box shows as its ``Row`` - the rows' own
        #: numbers, from zero, for a box made of columns alone.
        self.entries = list(range(rows)) if entries is None else list(entries)

    EPrintFormat = EPrintFormat
    RPrintOptions = RPrintOptions

    def _cells(self, limit: int | None) -> list[list[list[str]]]:
        return [
            [[str(self.entries[row])]]
            + [_cell(_at(values, row), limit, self.types.get(name, ""))
               for name, values in self.columns.items()]
            for row in range(self.rows)
        ]

    def AsString(self, options: Any = None) -> str:
        """The box, as ROOT's ``RDisplay::AsString`` draws it, every line ended.

        Nothing marks entries left out: ROOT's box ends at the last rule
        whether or not the data had more entries than were asked for.
        """
        return self._render(options, False)

    def _render(self, options: Any, printing: bool, narrow: bool = False) -> str:
        header = ["Row", *self.columns]
        table = self._cells(self.elements if printing else None)
        if isinstance(options, (list, tuple)):
            options = RPrintOptions(*options)
        if getattr(options, "fFormat", options) == EPrintFormat.kHtml:
            return _html(header, table)
        widths = _widths(header, table)
        if narrow:
            for index in range(2, len(widths)):
                if sum(widths[:index + 1]) > 100:
                    header[index:] = ["..."]
                    widths[index:] = [3]
                    for row in table:
                        row[index:] = [["..."] * max(map(len, row[:index]))]
                    break
        rule = "+" + "+".join("-" * (width + 2) for width in widths) + "+"
        lines = [rule, _line(header, widths), rule]
        for cells in table:
            lines += _block(cells, widths)
            lines.append(rule)
        return "".join(line + "\n" for line in lines)

    def __str__(self) -> str:
        return self._render(None, True)

    def Print(self, options: Any = None) -> None:
        """The box on ``std::cout``, unflushed as ROOT leaves it: after a script's own prints."""
        printf(self._render(options, True, narrow=True))

    as_string = AsString
    print = Print


def _widths(header: list[str], table: list[list[list[str]]]) -> list[int]:
    """How wide each column of the box is: its widest line, heading included."""
    widths = [len(text) for text in header]
    for cells in table:
        widths = [max(width, *map(len, cell)) for width, cell in zip(widths, cells, strict=False)]
    return widths


def _block(cells: list[list[str]], widths: list[int]) -> list[str]:
    """One entry's lines: as many as its longest collection has elements shown."""
    depth = max(len(cell) for cell in cells)
    padded = [cell + [""] * (depth - len(cell)) for cell in cells]
    return [_line([cell[at] for cell in padded], widths) for at in range(depth)]


def _line(texts: Sequence[str], widths: Sequence[int]) -> str:
    """One line of the box; ROOT ends every line of text, not of rules, with a blank."""
    return (
        "|"
        + "|".join(f" {text:<{width}} " for text, width in zip(texts, widths, strict=False))
        + "| "
    )
