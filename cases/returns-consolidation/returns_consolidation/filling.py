"""Filling cartons with returns: Lumoda's rule, for every open carton separately.

A group has a single open carton at a time. If the next return of the group does not fit (by volume or by weight) the carton is closed and a new one opened;
a return that does not fit in one carton is split: the open carton is closed, the return is divided into parts of the most units a carton holds, and the
carton of the last part stays open. The rule and the limits are the engine's. The carton of a return depends only on those that came before it in its group.

The group is `group_code(batch, zone)`. A group with a batch in its code ends with that batch: the open carton is closed at the end of the batch. A code
without a batch (the zone alone; 0 with a single open carton) lasts all day: the open carton is closed at the last batch of the day. No group goes beyond the
day.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .constants import EPS, PLAN_COLUMNS
from .engine import USABLE_SHARE
from .inputs import Inputs

BATCH_FACTOR = 1000  # the zone number is smaller than this


def group_code(batch, zone) -> np.ndarray:
    """The code of a group that is closed at the end of its batch; it sorts by batch first, then by zone."""
    return np.asarray(batch) * BATCH_FACTOR + np.asarray(zone)


def _reserve(location: pd.DataFrame) -> np.ndarray:
    return location[location.zone == "reserve"].sort_values("location_no").location_id.to_numpy(object)


def fill(returns: pd.DataFrame, sequence: np.ndarray, group: np.ndarray, carton_type: str, g: Inputs) -> pd.DataFrame:
    """The carton plan: the engine's `PLAN_COLUMNS`, `batch` and `sort_zone`. A row is a return (or a part of one) put into a carton.

    `returns`: `g.returns` or some of its rows. `sequence`: row numbers of `returns`, in the order of filling. `group`: the group code per row of `returns`.
    `carton_no` goes by group within the day, then by the order of opening. `batch` is the one in which the carton is **closed**: that of the return that did not
    fit and closed it, otherwise the one the group ends in.

    `target_location_id` is Lumoda's round of the reserve slots; the cursor starts on the first day of the plan and runs on through the days, so the plan of an
    arm that goes to reserve must be built on the whole data window and then cut. For the arms that go straight from the desk to the shelf it only fills the
    place the engine asks for."""
    n = len(returns)
    sequence, group = np.asarray(sequence), np.asarray(group)
    if len(sequence) != n or not np.array_equal(np.sort(sequence), np.arange(n)):
        raise ValueError("sequence must be an ordering of the rows of returns")
    kind = g.carton_type.set_index("carton_type").loc[carton_type]
    room, kg = float(kind.volume_dm3) * USABLE_SHARE + EPS, float(kind.max_weight_kg) + EPS

    date = returns.date.to_numpy("datetime64[ns]")
    day = date.astype("datetime64[D]").astype(np.int64)
    batch = returns.batch.to_numpy(np.int64)
    day_end = returns.batch.groupby(day).transform("max").to_numpy(np.int64)
    batched = group >= BATCH_FACTOR
    if (group[batched] // BATCH_FACTOR != batch[batched]).any():
        raise ValueError("the batch in the group code is not the batch of the return")
    if np.isin(group[~batched], batch).any():  # a bare arrival minute would pass for a zone code and leave the carton open all day
        raise ValueError("the group cannot be the batch itself: `group_code(batch, zone)`")
    group_end = np.where(batched, group // BATCH_FACTOR, day_end)
    place = np.empty(n, np.int64)
    place[sequence] = np.arange(n)
    o = np.lexsort((place, group, day))  # the open cartons of the groups are independent: the groups are filled one after another

    row, units, carton = [], [], []  # per plan row
    carton_day, carton_group, closing = [], [], []  # per carton
    is_open, filled, heavy, before = False, 0.0, 0.0, None
    columns = (day, group, batch, group_end, returns.units.to_numpy(np.int64), returns.volume.to_numpy(float), returns.kg.to_numpy(float))
    for i, d, gr, p, end, a, v, w in zip(o.tolist(), *(x[o].tolist() for x in columns)):
        if (d, gr) != before:
            is_open, before = False, (d, gr)
        h, m = a * v, a * w
        fits = h <= room and m <= kg
        if is_open and not (fits and filled + h <= room and heavy + m <= kg):
            is_open, closing[-1] = False, p
        # the units of the cartons to be opened, if a new one is needed; a return that fits in one carton opens one
        most = a if fits else int(min(room / v, kg / w))
        if most < 1:
            raise ValueError(f"a single unit does not fit in a {carton_type} carton: return {returns.return_id.iloc[i]}")
        if is_open:
            filled, heavy = filled + h, heavy + m
            row.append(i), units.append(a), carton.append(len(closing) - 1)
            continue
        while a > 0:
            k = min(a, most)
            a -= k
            row.append(i), units.append(k), carton.append(len(closing))
            carton_day.append(d), carton_group.append(gr), closing.append(p if a else end)
            filled, heavy = k * v, k * w
        is_open = True

    row, carton, carton_day = (np.asarray(x, np.int64) for x in (row, carton, carton_day))
    reserve = _reserve(g.location)
    plan = pd.DataFrame({
        "date": date[row],
        "carton_no": carton - np.searchsorted(carton_day, carton_day)[carton],
        "carton_type": carton_type,
        "return_id": returns.return_id.to_numpy(object)[row],
        "units": np.asarray(units, np.int64),
        "target_location_id": reserve[carton % len(reserve)],
        "batch": np.asarray(closing, np.int64)[carton],
        "sort_zone": np.asarray(carton_group, np.int64)[carton] % BATCH_FACTOR,
    })
    return plan[[*PLAN_COLUMNS, "batch", "sort_zone"]]
