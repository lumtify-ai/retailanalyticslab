"""Counting moves: products moved, closed loops, walking and hours from the difference between two consecutive slottings.

Moving a product from one slot to another is a fixed time (`MOVE_MIN`, an assumption) plus the walk between the two slots. A **moved
product** is in both the old and the new slotting, its slot has changed, and its goods are in the warehouse (`stocked`). The first
placing of a product new in the period is not a move, nor is a change in the slot reserved for a product whose goods have not arrived.

A **closed loop** (two products swapping, three going round) needs one extra move: the first product is put in an empty slot first.
The extra is the fixed time only, without walking; the product waits in an empty slot on the way. The slot of a product that has no
goods, or that leaves the period, is physically empty and does not close a loop.

Moves are made at night and finished before the day starts: the night of day G is the one that builds the slotting of G from that of
the day before. The minutes are applied later (`hours`); the sensitivity prices the same nights again with other minutes.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd

from .constants import MOVE_MIN, STOCK_LEAD_DAYS
from .distance import between_m
from .engine import WALK_SPEED
from .slotting import ONE_DAY, product_order


class Night(NamedTuple):
    products: int  # products moved
    loops: int     # closed loops (each one an extra move)
    walk_m: float


def stocked(day, first_line_day: pd.Series, launch: pd.Series) -> np.ndarray:
    """The products whose goods are in the warehouse on the night of `day`: a line seen before `day`, or a launch ≤ `day` + 3 days.

    `first_line_day` (product -> workday of its first line) is computed from the start of the data, not of the window. The lines of
    `day` and later do not change the result."""
    day = pd.Timestamp(day)
    return first_line_day.index[first_line_day < day].union(launch.index[launch <= day + STOCK_LEAD_DAYS * ONE_DAY]).to_numpy(object)


def _closed_loops(old: np.ndarray, new: np.ndarray) -> int:
    """Number of closed loops in the moves `old[i]` -> `new[i]`. At most one product leaves a slot and at most one enters it; a path
    either returns to the slot it started from or ends in an empty one."""
    next_, n = dict(zip(old.tolist(), new.tolist())), 0
    while next_:
        start, slot = next_.popitem()
        while slot in next_:
            slot = next_.pop(slot)
        n += slot == start
    return n


def night(old: pd.Series, new: pd.Series, stocked: set | np.ndarray, location: pd.DataFrame) -> Night:
    """The moves of one night; `old` and `new`: `product_id -> location_id`, validated (`slotting.validate`)."""
    both = old.index.intersection(new.index)
    both = both[both.isin(list(stocked))]
    a, b = (y.astype(object).reindex(both).to_numpy(object) for y in (old, new))
    moved = a != b
    slots = pd.Index(location.location_id)
    a, b = slots.get_indexer(a[moved]), slots.get_indexer(b[moved])
    if (a < 0).any() or (b < 0).any():
        raise ValueError("slot not in the location table")
    x, y = location.x.to_numpy(), location.y.to_numpy()
    return Night(len(a), _closed_loops(a, b), float(between_m(x[a], y[a], x[b], y[b]).sum()))


def _of_day(d: pd.DataFrame, day: pd.Timestamp) -> pd.Series:
    """The slotting of one day, product -> slot, in product order."""
    g = d[(d.valid_from <= day) & (d.valid_to >= day)]
    products = g.product_id.to_numpy(object)
    o = product_order(products)
    return pd.Series(g.location_id.to_numpy(object)[o], index=products[o])


def nights(d: pd.DataFrame, window, first_line_day: pd.Series, launch: pd.Series, location: pd.DataFrame) -> pd.DataFrame:
    """Every night of change in the window: `date, products, loops, walk_m, transition`.

    `date` is the first day on which the new slotting is valid. The slotting before it is read from the table itself; for the first
    night of the window that is Lumoda's slotting of the day before, which the table covers (otherwise a `ValueError`). `transition` is
    the first day of the window, even if that day is a season boundary. A day on which no product changes slot gives no row."""
    start, end = map(pd.Timestamp, window)
    if _of_day(d, start - ONE_DAY).empty:
        raise ValueError(f"the slotting does not cover the day before the window: {(start - ONE_DAY).date()}")
    rows = []
    for day in sorted(d.valid_from[(d.valid_from >= start) & (d.valid_from <= end)].unique()):
        day = pd.Timestamp(day)
        old, new = _of_day(d, day - ONE_DAY), _of_day(d, day)
        if not old.equals(new):
            rows.append((day, *night(old, new, stocked(day, first_line_day, launch), location), day == start))
    return pd.DataFrame(rows, columns=["date", *Night._fields, "transition"]).astype(
        {"date": "datetime64[ns]", "products": "int64", "loops": "int64", "walk_m": "float64", "transition": bool})


def hours(nights: pd.DataFrame | Night, minutes: float = MOVE_MIN) -> float:
    """Hours of moving: `minutes` for every product and every closed loop, plus the walk."""
    return float(np.sum((nights.products + nights.loops) * minutes / 60 + nights.walk_m / WALK_SPEED / 3600))
