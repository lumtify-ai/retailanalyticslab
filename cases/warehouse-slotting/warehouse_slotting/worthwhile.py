"""Move what is worth moving: improves a slotting with the moves whose gain exceeds the cost of moving.

A move takes a product to an empty slot, or swaps two products:

    gain (sec) = Σ expected lines × the fall in the slot's cost − the time of the move

**For a single move** the time is that of the measurement (`moving.night`, `hours`): `move_sec` for every product moved and the walk between
the two slots; a swap of two products is a closed loop and needs one more `move_sec`. The total over the moves of a night is an upper bound of
what is measured: the measurement sees only the net change of the night, counts a product that moved twice once, and swaps that join as one
loop. The move of a product **without goods** is free and its slot is physically empty: a swap with a stocked product is one move, of the latter.

At each step the move with the largest gain is made and the gains are computed again; it stops when no move gains anything. Gains are rounded to
`cost.DIGITS` digits; on ties the smaller product number, then the smaller slot number is taken. A swap counts as the move of its product with
the smaller number.

**Speed.** If an empty slot is written as holding a product with no lines and no goods, both kinds of move have one formula. The product × slot matrix
of gains and the best move of each product are kept. A move changes only the owners of two slots and the places of those products: two rows and
two columns of the matrix are renewed. When a product's best move gets worse, its old gain stays as an upper bound, and its row is looked at
again only when its turn comes. The result is the same as looking at all moves at every step.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import NamedTuple

import numpy as np
import pandas as pd

from .constants import MOVE_MIN
from .cost import DIGITS
from .distance import between_m
from .engine import WALK_SPEED

MOVE_SEC = 60 * MOVE_MIN


class Move(NamedTuple):
    product: int
    slot: int  # if it is taken, the product there goes to the old slot of `product`
    gain: float  # sec
    duration: float  # the moving time deducted from the gain, sec


def distances(location: pd.DataFrame) -> np.ndarray:
    """Slot × slot one-way walk (m), in the row order of `location`; symmetric."""
    x, y = location.x.to_numpy(float), location.y.to_numpy(float)
    u = np.empty((len(x), len(x)))
    for i in range(len(x)):  # row by row, so that the intermediate arrays are not as large as the matrix
        u[i] = between_m(x[i], y[i], x, y)
    return u


def _duration(stocked, slot_stocked, distance, move_sec) -> np.ndarray:
    """Time of the move: a move and the walk per stocked product, one move more when two stocked ones swap."""
    moved = stocked + slot_stocked
    return (moved + stocked * slot_stocked) * move_sec + moved * distance / WALK_SPEED


def _gain(lines, cost, stocked, slot_lines, slot_cost, slot_stocked, distance, move_sec) -> np.ndarray:
    """A product (the first three) going to a slot (the next three: the lines and goods of its owner, the cost of the slot). Bit for bit the same from both directions."""
    return np.round((lines - slot_lines) * (cost - slot_cost) - _duration(stocked, slot_stocked, distance, move_sec), DIGITS)


def _validate(place: np.ndarray, slots: int) -> None:
    if ((place < 0) | (place >= slots)).any():
        raise ValueError("no such slot")
    if len(np.unique(place)) != len(place):
        raise ValueError("two products in one slot")


def _run(place: np.ndarray, lines, cost, stocked, distance, move_sec) -> Iterator[Move]:
    """Makes the moves, writing them into `place`."""
    lines, cost = np.asarray(lines, float), np.asarray(cost, float)
    n, m = len(place), len(cost)
    _validate(place, m)
    if not n:
        return
    stocked = np.asarray(stocked, bool).astype(float)
    owner = np.full(m, -1)
    slot_lines, slot_stocked = np.zeros(m), np.zeros(m)  # an empty slot: a product with no lines and no goods
    owner[place], slot_lines[place], slot_stocked[place] = np.arange(n), lines, stocked

    gain = np.empty((n, m))
    # the product's best move; if `stale`, `best` is only an upper bound
    best, best_slot, stale = np.zeros(n), np.zeros(n, np.int64), np.zeros(n, bool)

    def look(i: int) -> None:
        best_slot[i] = gain[i].argmax()
        best[i], stale[i] = gain[i, best_slot[i]], False

    def renew(i: int) -> None:
        gain[i] = _gain(lines[i], cost[place[i]], stocked[i], slot_lines, cost, slot_stocked, distance[place[i]], move_sec)
        look(i)

    for i in range(n):
        renew(i)
    while best[i := int(best.argmax())] > 0:  # on ties argmax gives the first, the smaller number
        if stale[i]:
            look(i)
            continue
        a, g = int(place[i]), int(best_slot[i])
        j = int(owner[g])
        yield Move(i, g, float(best[i]), float(_duration(stocked[i], slot_stocked[g], distance[a, g], move_sec)))
        place[i], owner[g], owner[a] = g, i, j
        if j >= 0:
            place[j] = a
        for array in (slot_lines, slot_stocked):
            array[a], array[g] = array[g], array[a]
        product_cost = cost[place]
        for s in (a, g):
            k = _gain(lines, product_cost, stocked, slot_lines[s], cost[s], slot_stocked[s], distance[s][place], move_sec)
            gain[:, s] = k
            better = (k > best) | ((k == best) & (s < best_slot) & ~stale)
            stale |= (best_slot == s) & (k < best)
            stale[k > best] = False  # a gain above the upper bound is certain
            best[better], best_slot[better] = k[better], s
        renew(i)
        if j >= 0:
            renew(j)


def moves(place: np.ndarray, lines: np.ndarray, cost: np.ndarray, stocked: np.ndarray, distance: np.ndarray,
          move_sec: float = MOVE_SEC) -> Iterator[Move]:
    """The moves of `improve`, in the order they are made."""
    return _run(np.array(place, np.int64), lines, cost, stocked, distance, move_sec)


def improve(place: np.ndarray, lines: np.ndarray, cost: np.ndarray, stocked: np.ndarray, distance: np.ndarray,
            move_sec: float = MOVE_SEC, record: list | None = None) -> np.ndarray:
    """Product -> slot number once the moves are done; `place` is not changed. If `record` is given, the moves are added to it in order.

    Per product `place`, the expected `lines` and `stocked`; per slot `cost` (sec per line); slot × slot `distance` (m, symmetric)."""
    result = np.array(place, np.int64)
    for h in _run(result, lines, cost, stocked, distance, move_sec):
        if record is not None:
            record.append(h)
    return result
