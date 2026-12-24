"""K4 Cutoff: K3's batching with waves built around the carrier cutoff, and a prioritised queue.

The cutoff is the order's own `effective_cutoff_min`, not a fixed hour. An order whose cutoff falls on its workday
must make that cutoff; an order released after the cutoff has its cutoff on the next day.

**Before the cutoff** (`before_cutoff`). The first wave closes at the start of the shift (the overnight orders), then
one every `wave_min`, the last one `last_min` before the cutoff. An order released at or after the moment of the last
close does not wait: it is released at once, on its own. So no order nearing its cutoff is in a wave that closes at or
after the cutoff. This holds for `last_min` 0 too: 0 counts as 1; minutes are integers and the last wave closes 1 min
before the cutoff. Nothing closes before the shift starts.

**After the cutoff** (`after_cutoff`). The first wave closes `evening_wave_min` after the cutoff, then one every
`evening_wave_min`, the last one 1 min before the last shift ends. With `defer_evening` these orders are not picked in
the evening: they count as overnight orders of the next workday and join its first wave. If the next day is not in the
input (the last day of the window) or has no shifts, they are not deferred.

An order that does not fit a cart does not wait for a wave, as in K3.

**Priority** (min, from 00:00 of the day it is picked; smaller first) is the latest moment the chain can start: its
earliest cutoff − its planned duration. The duration is the shortest walk of all its tours / `PLAN_SPEED_M_SEC` + lines ×
`PLAN_LINE_SEC` + on a tour with several orders, lines × `sorting_sec`. A store order's cutoff is late by the clock, but
it runs many tours back to back; the plain cutoff would always leave it to the end.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .setting import Setting
from .inputs import DAY, ArmInput
from .batching import order_volume, plan_batches
from .plan import CART_LIMIT, lumoda_tours
from .constants import PLAN_SPEED_M_SEC, PLAN_LINE_SEC
from .proximity import Batcher, wave_batches, wave_closes, day_ends
from .walking import shortest_m

DAY_MIN = 1440


def before_cutoff(shift_start: int, shift_end: int, cutoff_min: int, wave_min: int, last_min: int) -> np.ndarray:
    """Closes before the cutoff. An order released before the last one waits; one released at or after it does not."""
    last = max(shift_start, min(cutoff_min - max(last_min, 1), shift_end - 1))
    return wave_closes(shift_start, last + 1, wave_min)


def after_cutoff(shift_end: int, cutoff_min: int, evening_wave_min: int) -> np.ndarray:
    """Closes after the cutoff. Nothing closes at the cutoff itself: only an order released in that minute would be waiting."""
    return wave_closes(min(cutoff_min + evening_wave_min, shift_end - 1), shift_end, evening_wave_min)


@dataclass(frozen=True, eq=False)
class Waves:
    """The schedule decision per order (in `order_no` order); minutes count from 00:00 of `day`."""
    day: np.ndarray      # planned workday
    release_at: np.ndarray  # the wave's close, or the release moment
    single: np.ndarray      # an online order that joins no wave
    cutoff: np.ndarray


def cutoff_waves(g: ArmInput, setting: Setting) -> Waves:
    """The schedule of the module docstring. A store order is released on its own day, when it drops."""
    e = g.order
    online, ends = e.online.to_numpy(), day_ends(g.shift)
    day = e.workday.to_numpy(copy=True)
    effective, cutoff = (e[c].to_numpy(np.int64, copy=True) for c in ("effective_min", "effective_cutoff_min"))
    if setting.defer_evening:
        next_day = pd.DatetimeIndex(day + DAY)
        i = online & (cutoff >= DAY_MIN) & next_day.isin(g.days) & next_day.dayofweek.isin(list(ends))
        day[i] += DAY
        effective[i] -= DAY_MIN
        cutoff[i] -= DAY_MIN

    release_at, waits = effective.copy(), np.zeros(len(e), bool)
    key = pd.DataFrame({"weekday_no": pd.DatetimeIndex(day).dayofweek, "cutoff": cutoff})
    key = key[online & (order_volume(g) <= CART_LIMIT)]
    for (weekday_no, k), i in key.groupby(["weekday_no", "cutoff"]).groups.items():
        if weekday_no not in ends:
            continue  # a day without shifts: no close to wait for
        start, end = ends[weekday_no]
        if k < DAY_MIN:
            close = before_cutoff(start, end, k, setting.wave_min, setting.last_min)
            i = i[effective[i] < close[-1]]
        else:
            close = after_cutoff(end, k - DAY_MIN, setting.evening_wave_min)
            i = i[effective[i] <= close[-1]]
        release_at[i], waits[i] = close[np.searchsorted(close, effective[i])], True
    return Waves(day, release_at, online & ~waits, cutoff)


def chain_sec(g: ArmInput, batch: np.ndarray, setting: Setting) -> np.ndarray:
    """Planned duration per batch (sec), over all its tours. `batch` is a batch number per order (an empty number
    has duration 0); the tours are the ones `plan_batches` builds."""

    st = g.lines
    line_batch = batch[st.order_no.to_numpy()]
    arrangement, new_tour = lumoda_tours(g, line_batch)
    metres = shortest_m(np.cumsum(new_tour) - 1, st.x.to_numpy()[arrangement], st.y.to_numpy()[arrangement], int(new_tour.sum()))
    walking = np.bincount(line_batch[arrangement][new_tour], weights=metres) / PLAN_SPEED_M_SEC
    return walking + np.bincount(line_batch) * (PLAN_LINE_SEC + setting.sorting_sec * (np.bincount(batch) > 1))


def prioritised(g: ArmInput, batches: pd.DataFrame, d: Waves, setting: Setting) -> pd.DataFrame:
    """Adds the store orders (batches of one, released when they drop) and each batch's priority to the list of
    online batches."""

    m = np.flatnonzero(~g.order.online.to_numpy())
    store = pd.DataFrame({"pick_order_id": g.order.pick_order_id.to_numpy()[m],
                          "batch": len(batches) + np.arange(len(m)),  # number of online batches ≤ len(batches)
                          "workday": d.day[m], "not_before_min": d.release_at[m].astype(np.int32)})
    listing = pd.concat([batches, store], ignore_index=True)
    no = pd.Index(g.order.pick_order_id).get_indexer(listing.pick_order_id)
    batch = np.empty(len(g.order), np.int64)
    batch[no] = listing.batch
    cutoff = np.full(batch.max() + 1, np.inf)
    np.minimum.at(cutoff, batch, d.cutoff)
    return listing.assign(priority=(cutoff - chain_sec(g, batch, setting) / 60)[listing.batch])


def k4_cutoff(g: ArmInput, setting: Setting, batcher: Batcher | None = None) -> pd.DataFrame:
    """K4: with `wave_min`, `last_min`, `evening_wave_min`, `defer_evening` and `sorting_sec` of `setting`. The
    waves are split by `batcher`; without it, by K3's `batch_all`."""

    d = cutoff_waves(g, setting)
    return plan_batches(g, prioritised(g, wave_batches(g, d.release_at, d.single, setting, d.day, batcher), d, setting))
