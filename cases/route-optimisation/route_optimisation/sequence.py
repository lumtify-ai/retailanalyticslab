"""K1 Sequence: Lumoda's trips stay the same (members, `route_no`, vehicle type, `share`); within every trip
the stop order minimises the round-trip km (`distance.road_km`, `DC` → stops → `DC`).

- If the stop count does not exceed `settings.full_enumeration_limit`, every order is enumerated; at equal km
  (within `EPS`) the order whose `delivery_id` sequence is lexicographically smallest is chosen.
- A larger trip gets first-improvement 2-opt starting from Lumoda's order: the (i, j) pairs are scanned in
  lexicographic order, the first reversal that lowers the km by more than `EPS` is applied and the scan starts
  again; it stops when no improvement is left.

The departure is Lumoda's rule for the new first stop (`timing.lumoda_departure`). Part-load rows stay as they
are.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from itertools import permutations

import numpy as np
import pandas as pd

from . import timing
from .constants import EPS, PART_LOAD
from .inputs import ArmInput
from .settings import Settings


def _nodes(stops: Sequence[str], b: timing.Context) -> list[int]:
    try:
        return [b.delivery[t].node for t in stops]
    except KeyError as e:
        raise ValueError(f"delivery_id not in the input: {e.args[0]}") from None


def _km(nodes: Sequence[int], b: timing.Context) -> float:
    way = [b.dc, *nodes, b.dc]
    return float(sum(b.km[a][c] for a, c in zip(way, way[1:])))


def tour_km(stops: Sequence[str], g: ArmInput) -> float:
    """The km of `DC` → `stops` (delivery_id, in order) → `DC`."""
    b = timing.context(g)
    return _km(_nodes(stops, b), b)


@lru_cache(maxsize=None)
def _permutations(n: int) -> np.ndarray:
    """Every permutation of 0..n-1, in lexicographic order (one order per row)."""
    return np.array(list(permutations(range(n))), dtype=np.int16).reshape(-1, n)


def enumerate_all(stops: Sequence[str], g: ArmInput) -> list[str]:
    """The order with the smallest km among all orders; at a tie the first in lexicographic order."""
    b = timing.context(g)
    ids = sorted(stops)
    n = len(ids)
    place = [b.dc, *_nodes(ids, b)]  # 0: the DC, 1..n: the stops (sorted ids)
    m = np.array([[b.km[a][c] for c in place] for a in place])
    p = _permutations(n) + 1
    km = m[0, p[:, 0]] + m[p[:, -1], 0]
    for k in range(n - 1):
        km = km + m[p[:, k], p[:, k + 1]]
    i = int(np.flatnonzero(km <= km.min() + EPS)[0])
    return [ids[j - 1] for j in p[i]]


def two_opt(stops: Sequence[str], g: ArmInput) -> list[str]:
    """First-improvement 2-opt from the given order, until no reversal lowers the km by more than `EPS`."""
    b = timing.context(g)
    r = list(stops)
    d = _nodes(r, b)
    n = len(r)
    now = _km(d, b)
    improved = True
    while improved:
        improved = False
        for i in range(n - 1):
            for j in range(i + 1, n):
                candidate = d[:i] + d[i:j + 1][::-1] + d[j + 1:]
                km = _km(candidate, b)
                if km < now - EPS:
                    r = r[:i] + r[i:j + 1][::-1] + r[j + 1:]
                    d, now, improved = candidate, km, True
                    break
            if improved:
                break
    return r


def order_stops(stops: Sequence[str], g: ArmInput, full_enumeration_limit: int) -> list[str]:
    """The trip's K1 order: full enumeration up to the limit, 2-opt above it."""
    if len(stops) <= full_enumeration_limit:
        return enumerate_all(stops, g)
    return two_opt(stops, g)


def trips(plan: pd.DataFrame):
    """The plan's routed trips, in (date, route_no) order:
    `(date, route_no, source, vehicle_type, stops, shares)`; stops by `sequence`."""
    r = plan[plan.vehicle_type != PART_LOAD].sort_values(["date", "route_no", "sequence", "delivery_id"],
                                                         kind="stable")
    for (date, route_no), d in r.groupby(["date", "route_no"], sort=True):
        yield (date, int(route_no), d.source.iloc[0], d.vehicle_type.iloc[0],
               list(d.delivery_id), [float(x) for x in d.share])


# The plan's column types (the same as K0's); empty parts do not enter the concatenation, the types stay fixed.
_DTYPES = {"date": "datetime64[ns]", "route_no": "int64", "source": "object", "vehicle_type": "object",
           "departure_min": "float64", "sequence": "int64", "delivery_id": "object", "share": "float64"}


def build_plan(routes, part_load: pd.DataFrame) -> pd.DataFrame:
    """A plan from `(date, route_no, source, vehicle_type, departure_min, stops, shares)` trips and part-load
    rows. The departure on the first stop's row, `sequence` from 1; rows in (date, route_no, sequence,
    delivery_id) order."""
    from .arms import PLAN_COLUMNS, PLAN_ORDER  # arms imports this module for its registry

    rows = [(date, route_no, source, vt, dep if j == 0 else np.nan, j + 1, t, share)
            for date, route_no, source, vt, dep, stops, shares in routes
            for j, (t, share) in enumerate(zip(stops, shares))]
    parts = [x.loc[:, list(PLAN_COLUMNS)].astype(_DTYPES)
             for x in (part_load, pd.DataFrame(rows, columns=list(PLAN_COLUMNS))) if len(x)]
    if not parts:  # neither a routed trip nor part load: an empty but typed plan
        return pd.DataFrame(columns=list(PLAN_COLUMNS)).astype(_DTYPES)
    p = pd.concat(parts, ignore_index=True) if len(parts) > 1 else parts[0]
    return p.sort_values(PLAN_ORDER, kind="stable").reset_index(drop=True)


def lumoda(g: ArmInput) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Lumoda's plan (K0) and its part-load rows."""
    from .arms import k0_lumoda  # arms imports this module for its registry

    k0 = k0_lumoda(g)
    return k0, k0[k0.vehicle_type == PART_LOAD]


def k1_sequence(g: ArmInput, settings: Settings) -> pd.DataFrame:
    """K1: Lumoda's trips, within each trip the order that minimises the km, departure by Lumoda's rule."""
    k0, part_load = lumoda(g)
    routes = []
    for date, route_no, source, vt, stops, shares in trips(k0):
        share = dict(zip(stops, shares))
        new = order_stops(stops, g, settings.full_enumeration_limit)
        routes.append((date, route_no, source, vt, timing.lumoda_departure(new[0], vt, g),
                       new, [share[t] for t in new]))
    return build_plan(routes, part_load)
