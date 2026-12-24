"""The natural picking day and the input the arms see.

The natural day is the earliest workday on which an order can be picked: the order's date, or the next day for
an online order released at or after that day's last shift end. A window is cut by natural day: the previous
day's overnight orders belong to the window's first morning, and the last day's overnight orders are not in it.

`ArmInput` is everything an arm may read. The order and line tables are large (headline ≈ 2.4 M orders, 6.6 M
lines), so text columns are categorical and numbers use narrow types. Invariants:

- `order` is in arrival order: (`workday`, `effective_min`, `pick_order_id`). The row number is `order_no`;
- `lines` is in `order_no` order; the lines of an order are contiguous and keep their source order;
- the category code of `lines.pick_order_id` is `order_no`, that of `lines.location_id` is the row number in
  `location`. The code of `product_id` depends on the source and is never used for sorting.

Minutes relative to the workday: `effective_min` and `effective_cutoff_min` count from 00:00 of the order's
`workday` (`release_min` and `cutoff_min` count from the order's own date, as in the table). An order carried
over from the night before has a negative `effective_min`.

`data` is duck-typed (anything with a `data.tables` dictionary); the measurement engine is not imported.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd

ONLINE = "online"
DAY = np.timedelta64(1, "D")


def day_index(start, end) -> pd.DatetimeIndex:
    """Every day in the window, both ends included. A reversed window is a `ValueError`."""
    g = pd.date_range(pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize(), name="date")
    if not len(g):
        raise ValueError(f"empty window: {start} … {end}")
    return g


def last_shift_end(shift: pd.DataFrame) -> np.ndarray:
    """End (min) of the last staffed shift per weekday (Mon=0); −inf for a day without shifts."""
    last = np.full(7, -np.inf)
    b = shift[shift.headcount > 0].groupby("weekday").end_min.max()
    last[b.index.to_numpy()] = b.to_numpy()
    return last


def workday(order: pd.DataFrame, shift: pd.DataFrame) -> pd.Series:
    """Natural picking day per order (with the index of `order`)."""
    date = order.date.to_numpy("datetime64[ns]")
    last = last_shift_end(shift)[order.date.dt.dayofweek.to_numpy()]
    next_day = (order.type == ONLINE).to_numpy() & (order.release_min.to_numpy() >= last)
    return pd.Series(date + next_day.astype(np.int64) * DAY, index=order.index, name="workday")


def cut_window(data, days: pd.DatetimeIndex) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """The orders whose natural day lies between the two ends of `days` (with a `workday` column, in
    source order), their lines, and per line the position of its order."""

    e, st = data.tables["pick_order"], data.tables["pick_line"]
    workdays = workday(e, data.tables["shift"])
    inside = ((workdays >= days[0]) & (workdays <= days[-1])).to_numpy()
    if not inside.any():
        raise ValueError(f"no orders in the window: {days[0].date()} … {days[-1].date()}")
    e = e[inside].assign(workday=workdays[inside]).reset_index(drop=True)
    no = pd.Index(e.pick_order_id).get_indexer(st.pick_order_id)
    return e, st[no >= 0].reset_index(drop=True), no[no >= 0]


@dataclass(frozen=True, eq=False)
class ArmInput:
    """A window's orders, lines and warehouse tables, with the invariants of the module docstring.

    `order`: pick_order_id, type, destination, date, release_min, cutoff_min, workday, effective_min,
    effective_cutoff_min, online.
    `lines`: order_no, pick_order_id, product_id, units, location_id, x, y, level, location_no, volume_dm3
    (total volume of the line: units × product volume), online, release_min, cutoff_min, workday, effective_min."""

    days: pd.DatetimeIndex
    order: pd.DataFrame
    lines: pd.DataFrame
    location: pd.DataFrame
    shift: pd.DataFrame
    picker: pd.DataFrame


def _code(key: pd.Series, value: pd.Series, name: str) -> np.ndarray:
    """Row numbers of `value` in `key`; anything not found is a `ValueError`."""
    i = pd.Index(key).get_indexer(value)
    if (i < 0).any():
        raise ValueError(f"unknown {name}: {sorted(set(value[i < 0].astype(str)))[:5]}")
    return i


def id_rank(order: pd.DataFrame) -> np.ndarray:
    """Rank of the orders by id, stores before online orders. That is the text order of the ids in the Turkish data
    (`M-…` before `O-…`); the English prefixes sort the other way round (`O-…` before `S-…`). Within a type the text order is
    the same in both, so orders released at the same moment are queued exactly as the engine queues them."""
    online, ids = (order.type == ONLINE).to_numpy(), order.pick_order_id
    rank = np.arange(len(order))
    if (np.diff(online.astype(np.int8)) < 0).any() or not (ids[online].is_monotonic_increasing and ids[~online].is_monotonic_increasing):
        rank[np.lexsort((pd.factorize(ids, sort=True)[0], online))] = np.arange(len(order))
    return rank


def arm_input(data, start, end) -> ArmInput:
    """Arm input of the orders whose natural day is within `[start, end]`."""
    tb = data.tables
    days = day_index(start, end)
    e, st, no = cut_window(data, days)

    # order: arrival order
    shift_min = 1440 * ((e.workday.to_numpy() - e.date.to_numpy("datetime64[ns]")) // DAY).astype(np.int64)
    release, cutoff = e.release_min.to_numpy(), e.cutoff_min.to_numpy()
    e = e.assign(type=e.type.astype("category"), destination=e.destination.astype("category"),
                 release_min=release.astype(np.int32), cutoff_min=cutoff.astype(np.int32),
                 effective_min=(release - shift_min).astype(np.int32), effective_cutoff_min=(cutoff - shift_min).astype(np.int32),
                 online=(e.type == ONLINE).to_numpy())
    o = np.lexsort((id_rank(e), e.effective_min.to_numpy(), e.workday.to_numpy().view(np.int64)))
    new_no = np.empty(len(e), np.int32)
    new_no[o] = np.arange(len(e), dtype=np.int32)
    e = e.iloc[o].reset_index(drop=True)

    # lines: order sequence, with the joined columns
    no = new_no[no]
    o = np.argsort(no, kind="stable")
    no, st = no[o], st.iloc[o]
    loc = tb["dc_location"].reset_index(drop=True)
    li = _code(loc.location_id, st.location_id, "location_id")
    dimensions = tb["product_dimensions"]
    unit = dimensions.volume_dm3.to_numpy(float)[_code(dimensions.product_id, st.product_id, "product_id")]
    units = st.units.to_numpy()
    lines = pd.DataFrame({
        "order_no": no,
        "pick_order_id": pd.Categorical.from_codes(no, categories=pd.Index(e.pick_order_id)),
        "product_id": st.product_id.astype("category").array,
        "units": units.astype(np.int32),
        "location_id": pd.Categorical.from_codes(li, categories=pd.Index(loc.location_id)),
        "x": loc.x.to_numpy(float)[li], "y": loc.y.to_numpy(float)[li],
        "level": loc.level.to_numpy(np.int8)[li],
        "location_no": loc.location_no.to_numpy(np.int32)[li],
        "volume_dm3": units * unit,
        **{c: e[c].to_numpy()[no] for c in ("online", "release_min", "cutoff_min", "workday", "effective_min")},
    }, copy=False)
    return ArmInput(days=days, order=e, lines=lines, location=loc.copy(),
                    shift=tb["shift"].copy(), picker=tb["picker"].copy())


def cut_to_days(g: ArmInput, days: Iterable) -> ArmInput:
    """Input of only the orders whose natural day is in `days`; numbers are assigned again. The days need
    not be contiguous. An empty list or a day outside the window is a `ValueError`."""

    k = pd.DatetimeIndex(sorted(set(pd.DatetimeIndex(list(days)).normalize())), name="date")
    if not len(k) or len(k.difference(g.days)):
        raise ValueError(f"empty, or a day outside the window: {[str(d.date()) for d in k.difference(g.days)[:5]]}")
    return select_orders(g, g.order.workday.isin(k).to_numpy(), k)


def select_orders(g: ArmInput, inside: np.ndarray, days: pd.DatetimeIndex) -> ArmInput:
    """Input of only the orders in `inside` (per order), with a window of `days`; numbers are assigned
    again."""
    e = g.order[inside].reset_index(drop=True)
    st = g.lines[inside[g.lines.order_no.to_numpy()]].reset_index(drop=True)
    no = (np.cumsum(inside, dtype=np.int32) - 1)[st.order_no.to_numpy()]
    st["order_no"] = no
    st["pick_order_id"] = pd.Categorical.from_codes(no, categories=pd.Index(e.pick_order_id))
    return ArmInput(days=days, order=e, lines=st, location=g.location, shift=g.shift,
                    picker=g.picker)
