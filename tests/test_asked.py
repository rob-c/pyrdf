"""The order the columns are made in, against what ROOT 6.40.04 on a Mac answered.

The hashes and the lists are ``std::hash<std::string>`` and ``std::unordered_set`` asked
themselves; the orders of calls are from frames whose columns note that they were made.
"""

from __future__ import annotations

import pytest

from pyrdf.engine import RDataFrame
from pyrdf.engine.asked import asked, city_hash, hash_order


@pytest.mark.parametrize(
    ("text", "hashed"),
    [
        ("", 0x9AE16A3B2F90404F),
        ("c", 10783339242466472992),
        ("fnpC", 6674463073269014161),
        ("mOCrlwBVLuO", 13379764662792099275),
        ("kGSJdSdeiB8i4g8WHuGvQriLLh", 11509155104782755789),
        ("dI55DY5Kt62GYCNNCzjqXMxQviBfMjRZNls47xmKY", 6864455800153925274),
        ("e3SU7lBpgjBk4B0cfQMD3EihepJA1HCLiKqvAPvJbNlcho1lCyJ19xq52cKdDiHAEZuD",
         4598002209383967217),
        ("EmIXX2h2o1RmfnzRT3iQzBSRnCtHA15Hb1xEeh14DByiKKwCNaStiiYzYu7qcDtdbfycwuImuj0o4BHAKHpP7zb9G"
         "hHRGm6_MahgmLZb3yjXYD6zDqvsfJCDAfTELQ27ETAgFVXu7DEQuI5lbQij65jXqEUwMK7W0oQOavayAe_Ucv3JmI"
         "C", 188029566096421145),
    ],
)  # fmt: skip
def test_a_name_is_hashed_as_the_standard_library_of_root_on_a_mac_hashes_it(
    text: str, hashed: int
) -> None:
    assert city_hash(text) == hashed


@pytest.mark.parametrize(
    ("given", "listed"),
    [
        ("a b", "b a"),
        ("a b a a", "b a"),
        ("k3 mr M3 M nC O", "O nC M k3 M3 mr"),
        ("wFq dG Wm zg d bTY O5 Z gD5", "gD5 O5 d Z Wm zg bTY dG wFq"),
        ("T u2 vI aka Ph I FME H H Aw o", "o Aw I Ph vI FME aka H u2 T"),
    ],
)
def test_names_put_in_a_hash_set_are_listed_as_it_lists_them(given: str, listed: str) -> None:
    assert hash_order(given.split()) == listed.split()


def test_a_set_of_many_names_grows_to_a_prime_number_of_buckets() -> None:
    assert hash_order(f"c{at}" for at in range(60)) == (
        "c58 c56 c59 c53 c52 c51 c50 c49 c48 c46 c54 c43 c6 c35 c57 c37 c16 c34 c47 c23 c36 "
        "c42 c38 c32 c21 c45 c31 c12 c26 c25 c24 c27 c33 c7 c22 c1 c20 c13 c41 c19 c44 c29 "
        "c18 c15 c11 c40 c4 c30 c17 c3 c10 c9 c5 c8 c0 c28 c2 c55 c14 c39"
    ).split()


def test_an_expression_asks_for_the_longer_names_first() -> None:
    names = "b aa e ccc dd f g".split()
    assert asked(names)[:3] == ["ccc", "dd", "aa"]
    assert asked([]) == []


def _noting(defined: str) -> tuple[RDataFrame, list[str]]:
    """Two entries, a column for each letter of ``defined``, and a note of each as it is made."""
    made: list[str] = []

    def noting(name: str):
        def note() -> float:
            made.append(name)
            return 1.0

        note._rdf_nullary = True
        return note

    frame = RDataFrame(2)
    for name in defined:
        frame = frame.Define(name, noting(name), [])
    return frame, made


@pytest.mark.parametrize(
    ("defined", "book", "order"),
    [
        ("ab", lambda f: [f.Define("z", "a + b").Sum("z")], "ba"),
        ("ba", lambda f: [f.Define("z", "b + a").Sum("z")], "ab"),
        ("cadb", lambda f: [f.Define("z", "d + b + a + c").Sum("z")], "cabd"),
        ("cadb", lambda f: [f.Filter("d + b + a + c > 0").Count()], "cabd"),
        ("ab", lambda f: [f.Histo2D(("h", "", 2, 0, 2, 2, 0, 2), "b", "a")], "ba"),
        ("abcd", lambda f: [f.Sum("c"), f.Sum("a"), f.Filter("d > 0").Sum("b")], "cadb"),
        ("abcd", lambda f: [f.Filter("c > 0").Filter("b > 0").Sum("a"), f.Sum("d")], "cbad"),
        ("abcd", lambda f: [f.Sum("c")], "c"),
    ],
)
def test_columns_are_made_in_the_order_an_entry_asks_for_them(defined, book, order) -> None:
    """And not in the order they were defined, nor at all if nothing asks."""
    frame, made = _noting(defined)
    kept = book(frame)
    kept[0].GetValue()
    assert "".join(made) == order * 2


def test_a_named_filter_no_result_is_under_asks_last() -> None:
    frame, made = _noting("abc")
    kept = [frame.Filter("c > 0", "named"), frame.Sum("b")]
    kept[1].GetValue()
    assert "".join(made) == "bc" * 2
