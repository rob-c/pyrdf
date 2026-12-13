"""The order an expression asks for the columns it names, which is that of a hash table.

ROOT reads the names out of the text into a ``std::unordered_set``, lists them as the set
does, puts the longer ones first, and has the compiled expression ask for each in that order.
It shows whenever making a column does something besides - draws a random number, counts a
call: ``"x + y"`` asks for ``y`` first, so ``y`` takes the generator's first number, and of
three names the order is nothing one could guess.

The set is libc++'s, whose hash of a string is CityHash64 and whose elements are a single
linked list threaded through the buckets. What another C++ library's set would say is another
order; this is the one of ROOT on a Mac, where its reference output is from.
"""

from __future__ import annotations

from collections.abc import Iterable

__all__ = ["asked", "city_hash", "hash_order"]

WORD = (1 << 64) - 1
K0 = 0xC3A5C85C97CB3127
K1 = 0xB492B66FBE98F273
K2 = 0x9AE16A3B2F90404F
K3 = 0xC949D7C7509E6557
MUL = 0x9DDFEA08EB382D69


def _load(s: bytes, at: int, size: int = 8) -> int:
    """The little-endian word at ``at``, or that many bytes before the end if it is negative."""
    at += len(s) if at < 0 else 0
    return int.from_bytes(s[at : at + size], "little")


def _turn(value: int, by: int) -> int:
    value &= WORD
    return (value >> by | value << (64 - by)) & WORD


def _shift_mix(value: int) -> int:
    value &= WORD
    return value ^ (value >> 47)


def _hash_16(u: int, v: int) -> int:
    a = _shift_mix((u ^ v) * MUL)
    return _shift_mix((v ^ a) * MUL) * MUL & WORD


def _to_16(s: bytes) -> int:
    size = len(s)
    if size > 8:
        a, b = _load(s, 0), _load(s, -8)
        return _hash_16(a, _turn(b + size, size)) ^ b
    if size >= 4:  # in 32 bits, as libc++ has it and CityHash does not
        return _hash_16(size + (_load(s, 0, 4) << 3) & 0xFFFFFFFF, _load(s, -4, 4))
    if not size:
        return K2
    y = s[0] + (s[size >> 1] << 8)
    z = size + (s[-1] << 2)
    return _shift_mix(y * K2 ^ z * K3) * K2 & WORD


def _to_32(s: bytes) -> int:
    a, b = _load(s, 0) * K1, _load(s, 8)
    c, d = _load(s, -8) * K2, _load(s, -16) * K0
    return _hash_16(
        _turn(a - b, 43) + _turn(c, 30) + d & WORD, a + _turn(b ^ K3, 20) - c + len(s) & WORD
    )


def _half(z: int, a: int, then: int, last: int) -> tuple[int, int]:
    """One end of a string of up to 64 bytes: ``a`` so far, and the words it goes on with."""
    b, c = _turn(a + z, 52), _turn(a, 37)
    a += then
    c += _turn(a, 7)
    a += last
    return a + z & WORD, b + _turn(a, 31) + c & WORD


def _to_64(s: bytes) -> int:
    z = _load(s, 24)
    start = _load(s, 0) + (len(s) + _load(s, -16)) * K0
    vf, vs = _half(z, start, _load(s, 8), _load(s, 16))
    z += _load(s, -8)
    wf, ws = _half(z, _load(s, 16) + _load(s, -32), _load(s, -24), _load(s, -16))
    r = _shift_mix((vf + ws) * K2 + (wf + vs) * K0)
    return _shift_mix(r * K0 + vs) * K2 & WORD


def _weak_32(s: bytes, at: int, a: int, b: int) -> tuple[int, int]:
    """32 bytes from ``at`` and two seeds made into two words."""
    at += len(s) if at < 0 else 0
    w, x, y, z = (_load(s, at + step) for step in (0, 8, 16, 24))
    a += w
    b = _turn(b + a + z, 21)
    c = a
    a += x + y
    return a + z & WORD, b + _turn(a, 44) + c & WORD


#: What is carried from one 64 bytes to the next: ``x``, ``y``, ``z``, and two words twice.
State = tuple[int, int, int, tuple[int, int], tuple[int, int]]


def _last_first(s: bytes) -> State:
    """The state a string of more than 64 bytes starts with, made of its end."""
    x, y = _load(s, -40), _load(s, -16) + _load(s, -56)
    z = _hash_16(_load(s, -48) + len(s) & WORD, _load(s, -24))
    v, w = _weak_32(s, -64, len(s), z), _weak_32(s, -32, y + K1, x)
    return x * K1 + _load(s, 0), y, z, v, w


def _onward(s: bytes, at: int, state: State) -> State:
    """The state after the 64 bytes from ``at``."""
    x, y, z, v, w = state
    x = _turn(x + y + v[0] + _load(s, at + 8), 37) * K1 & WORD
    y = _turn(y + v[1] + _load(s, at + 48), 42) * K1
    x ^= w[1]
    y += v[0] + _load(s, at + 40)
    z = _turn(z + w[0], 33) * K1 & WORD
    v = _weak_32(s, at, v[1] * K1, x + w[0])
    w = _weak_32(s, at + 32, z + w[1], y + _load(s, at + 16))
    return z, y, x, v, w


def _beyond_64(s: bytes) -> int:
    state = _last_first(s)
    for at in range(0, (len(s) - 1) & ~63, 64):
        state = _onward(s, at, state)
    x, y, z, v, w = state
    return _hash_16(_hash_16(v[0], w[0]) + _shift_mix(y) * K1 + z & WORD,
                    _hash_16(v[1], w[1]) + x & WORD)  # fmt: skip


def city_hash(text: str) -> int:
    """``std::hash<std::string>`` of libc++: CityHash64 of the bytes."""
    s = text.encode()
    for most, hashed in ((16, _to_16), (32, _to_32), (64, _to_64)):
        if len(s) <= most:
            return hashed(s)
    return _beyond_64(s)


def _next_buckets(buckets: int) -> int:
    """How many buckets a full table grows to: the first prime from twice as many and one.

    libc++ keeps a power of two above two, which a table grown from nothing never has.
    """
    wanted = max(2, 2 * buckets + 1 if buckets else 2)
    while any(wanted % by == 0 for by in range(2, int(wanted**0.5) + 1)):
        wanted += 1
    return wanted


def _put(listed: list[str], name: str, hashes: dict[str, int], buckets: int) -> None:
    """``name`` in front of the others of its bucket, or of all if it has none yet."""
    home = hashes[name] % buckets
    at = next((i for i, each in enumerate(listed) if hashes[each] % buckets == home), 0)
    listed.insert(at, name)


def _rehashed(listed: list[str], hashes: dict[str, int], buckets: int) -> list[str]:
    """The list gone through once, each brought to the front of its bucket if that is not the
    one gone through last."""
    made: list[str] = []
    last = None
    for name in listed:
        home = hashes[name] % buckets
        if home == last or all(hashes[each] % buckets != home for each in made):
            made.append(name)
            last = home
        else:
            _put(made, name, hashes, buckets)
    return made


def hash_order(names: Iterable[str]) -> list[str]:
    """The order a ``std::unordered_set<std::string>`` given ``names`` one by one lists them."""
    hashes: dict[str, int] = {}
    listed: list[str] = []
    buckets = 0
    for name in names:
        if name in hashes:
            continue
        hashes[name] = city_hash(name)
        if len(listed) + 1 > buckets:
            buckets = _next_buckets(buckets)
            listed = _rehashed(listed, hashes, buckets)
        _put(listed, name, hashes, buckets)
    return listed


def asked(names: Iterable[str]) -> list[str]:
    """The order an expression that names these columns, in this order, asks for them."""
    return sorted(hash_order(names), key=len, reverse=True)
