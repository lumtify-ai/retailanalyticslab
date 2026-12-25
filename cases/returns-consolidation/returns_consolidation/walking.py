"""Walking the cartons to the shelves: the engine's distance, the S order and the tour of a cart.

The aisles run along y, with a cross aisle at both ends (y = 0 and y = aisle length). Within an aisle the walk is |Δy|; to another aisle it goes through the
front or the back cross aisle, whichever is shorter. The desk (`P-RETURNS`) is in front of the front cross aisle.

A tour is the way the cartons on a cart make together. A cart that goes straight from the desk to the shelf leaves the desk and returns to it. A tour with
reserve has two walks: the cart drops the cartons at their reserve slots and returns to the desk; later the same cartons are collected, starting at the first
reserve slot in S order, emptied, and the walk ends back at that slot. With a single carton on the cart this is the engine's `putaway_m` +
`redistribution_m` (`measure.measure` checks it on every carton of R0).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from itertools import groupby
from typing import NamedTuple

import pandas as pd

from .constants import RETURNS_POINT
from .engine import AISLE_LENGTH_M, RETURNS_XY

EQUAL_M = 1e-9  # a difference smaller than this is equality (metres)


class Slot(NamedTuple):
    """A place walked to. `no` = `location_no`; it orders the slots of the same bay. It is −1 for the desk."""
    location_id: str
    x: float
    y: float
    no: int


class Tour(NamedTuple):
    """`m` metres walked; `stops` slots where goods are put away (reserve slots do not count; when cartons are emptied one by one, the same slot is a separate stop
    for each carton); `path` the places visited in order, the desk included. In a tour with reserve `path` holds the two walks one after the other; the second
    starts after the second desk and the jump between them is not in `m`."""
    m: float
    stops: int
    path: list[Slot]


DESK = Slot(RETURNS_POINT, *RETURNS_XY, -1)
_POINTS = {RETURNS_POINT: DESK}


def _m(a: Slot, b: Slot) -> float:
    """The engine's walking distance, for a single pair."""
    id_a, xa, ya, na = a
    id_b, xb, yb, nb = b
    if id_a == id_b:
        return 0.0
    dx = abs(xa - xb)
    if na < 0 or nb < 0:
        length = AISLE_LENGTH_M
        return dx + min(abs(ya) + abs(yb), abs(ya - length) + abs(yb - length))
    if dx < EQUAL_M:
        return abs(ya - yb)
    return dx + min(ya + yb, 2 * AISLE_LENGTH_M - ya - yb)


class Distance:
    """The places of the warehouse and the walk between them. `tour` and `s_order` work with the places `slot` gives."""

    def __init__(self, location: pd.DataFrame):
        columns = (location[c].tolist() for c in ("location_id", "x", "y", "location_no"))
        self._slot = _POINTS | {k: Slot(k, x, y, no) for k, x, y, no in zip(*columns)}

    def slot(self, location_id: str) -> Slot:
        return self._slot[location_id]

    def m(self, a: str, b: str) -> float:
        """The walk between two `location_id`s (metres)."""
        return _m(self._slot[a], self._slot[b])


def s_order(slots: Iterable[Slot]) -> list[Slot]:
    """The distinct slots in the engine's S order: aisles ascending, the first aisle from front to back, turning round in every aisle visited."""
    ordered = sorted(set(slots), key=lambda z: (z.x, z.y, z.no))
    result = []
    for j, (_, aisle) in enumerate(groupby(ordered, key=lambda z: z.x)):
        aisle = list(aisle)
        result += aisle[::-1] if j % 2 else aisle
    return result


def _length(path: Sequence[Slot]) -> float:
    return sum(map(_m, path, path[1:]))


def tour(cartons: Sequence[tuple[Slot, Iterable[Slot]]], *, reserve: bool, open: bool) -> Tour:
    """The tour of a cart; `cartons` are `(reserve slot, slots of its products)` in the order of emptying. The reserve slot is used in a tour with `reserve` only.

    Unless `open`, the cartons are emptied one by one: the slots of a carton in S order or in reverse, from whichever end is nearer to where the worker stands (S
    if equal). If `open`, the slots of all the cartons are walked in a single S order and every slot is visited once."""
    inner = [s_order(slots) for _, slots in cartons]
    if not inner or not all(inner):
        raise ValueError("an empty tour or an empty carton")
    if open:
        inner = [s_order(z for i in inner for z in i)]
    if reserve:
        shelves = s_order(h for h, _ in cartons)
        first, path = [DESK, *shelves, DESK], list(shelves)
    else:
        first, path = [], [DESK]
    start = path[0]
    for i in inner:
        if not open and _m(path[-1], i[-1]) < _m(path[-1], i[0]) - EQUAL_M:
            i = i[::-1]
        path += i
    path.append(start)
    return Tour(_length(first) + _length(path), sum(map(len, inner)), first + path)
