"""The zones of sorting at the desk: by the product's slot, groups of neighbouring aisles.

`by_aisle` divides the occupied aisles into equal numbers; `by_density` draws the borders by the volume of the returns.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from .constants import DENSITY_DAYS
from .engine import AISLE_LENGTH_M


def by_aisle(day_returns: pd.DataFrame, occupied_aisles: np.ndarray, K: int) -> np.ndarray:
    """The zone per row (from 0, without gaps). `day_returns` are the returns of one day, `occupied_aisles` the pick aisles with a product in the slotting of that
    day (`Inputs.occupied_aisles`).

    The occupied aisles are divided into K groups of neighbours, as evenly as possible. If K is larger, the aisles are cut in half and the halves (the front of an
    aisle, its back, the front of the next …) are grouped. An aisle is never cut into more than two, so at most twice as many zones open as there are occupied
    aisles."""
    occupied = np.unique(occupied_aisles)
    aisle = day_returns.aisle.to_numpy()
    i = np.searchsorted(occupied, aisle)
    if (i == len(occupied)).any() or (occupied[i] != aisle).any():
        raise ValueError("the slot of a return is not in the occupied aisles")
    n = len(occupied)
    if K > n:
        i, n = 2 * i + (day_returns.y.to_numpy() > AISLE_LENGTH_M / 2), 2 * n
    return i * min(K, n) // n


def by_density(returns: pd.DataFrame, occupied_aisles: Callable[[pd.Timestamp], np.ndarray], K: int) -> np.ndarray:
    """The zone per row; `returns` holds several days and `occupied_aisles` gives the occupied aisles of a day (`Inputs.occupied_aisles`). The K−1 borders of a day
    divide the return volume of the `DENSITY_DAYS` days before it into equal parts along the walking order of the slots: the first occupied aisle of the day from
    front to back, turning round in every occupied aisle. A slot is not split: its zone is the one of the K parts the middle of its volume falls into.

    Only the returns before that day are looked at, so `returns` must also hold the days before the first measured day; a day with no returns before it is a single
    zone. A past return counts in the slot of the day it came: when a slotting has just been laid out again, the borders carry the density of the old one for a
    while."""
    day = returns.date.to_numpy("datetime64[D]").astype(np.int64)
    if (np.diff(day) < 0).any():
        raise ValueError("returns must be in date order")
    aisle, y = returns.aisle.to_numpy(np.int64), returns.y.to_numpy(float)
    volume = returns.units.to_numpy() * returns.volume.to_numpy(float)
    result = np.zeros(len(returns), np.int64)
    for d in np.unique(day).tolist():
        old, start, end = np.searchsorted(day, [d - DENSITY_DAYS, d, d + 1])
        if old == start:
            continue
        back = np.searchsorted(np.unique(occupied_aisles(pd.Timestamp(d, unit="D"))), aisle[old:end]) % 2 == 1
        place = aisle[old:end] * 2 * AISLE_LENGTH_M + np.where(back, AISLE_LENGTH_M - y[old:end], y[old:end])
        slot, no = np.unique(place[:start - old], return_inverse=True)
        cumulative = np.append(0.0, np.cumsum(np.bincount(no, weights=volume[old:start])))
        # a slot without past returns has volume 0: the two ranks are equal and its middle is the cumulative volume itself
        middle = sum(cumulative[np.searchsorted(slot, place[start - old:], side)] for side in ("left", "right")) / 2
        result[start:end] = np.minimum(middle * K / cumulative[-1], K - 1).astype(np.int64)
    return result
