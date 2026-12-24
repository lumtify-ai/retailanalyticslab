"""The cost of a slot per line, and the slots from cheap to expensive.

    cost(slot) = alpha × (time from the dispatch area to the slot and back) + search(level)

`alpha` sums up how many slots a tour is divided over: a single-line tour pays the whole round trip (1), a line on a full
cart a small part of it. The times are estimated from the warehouse's own records (`search.Estimate`).

Slots of equal cost are in a fixed shuffled order. The eight slots of a bay are equally far from the dispatch area; if ties were
broken by slot number the lowest would come first, and an arm that looks at distance only would gain from height as well.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .distance import round_trip_m
from .search import LEVELS, Estimate

SHUFFLE_SEED = 20261224
DIGITS = 6  # sec; a smaller difference is floating-point noise, and the costs are equal


def slot_cost(location: pd.DataFrame, estimate: Estimate, alpha: float, search: bool = True) -> np.ndarray:
    """Sec per line of each slot, in the row order of `location`. `search=False`: distance only."""
    cost = alpha * round_trip_m(location) * estimate.walk_sec_m
    if search:
        cost = cost + np.asarray(estimate.level_sec)[location.level.to_numpy() - LEVELS[0]]
    return cost


def shuffled_rank(location: pd.DataFrame) -> np.ndarray:
    """Place of each slot in the shuffled order (0 … n − 1). Drawn from `location_no` only: it does not look at the level or the row order."""
    rank = np.empty(len(location), np.int64)
    rank[np.argsort(location.location_no.to_numpy())] = np.random.default_rng(SHUFFLE_SEED).permutation(len(location))
    return rank


def cheapest_first(location: pd.DataFrame, cost: np.ndarray) -> np.ndarray:
    """Slot ids, lowest cost first; ties in the shuffled order."""
    return location.location_id.to_numpy(object)[np.lexsort((shuffled_rank(location), np.round(cost, DIGITS)))]
