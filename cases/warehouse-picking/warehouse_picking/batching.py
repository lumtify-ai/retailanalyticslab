"""Plans that batch online orders: the shared step that turns batches into a plan, and K2.

`plan_batches` is the shared last step of K2–K5: the arm decides only which orders are picked together and when
the batch is released, and lists every online order; store orders are added with Lumoda's tours, and every tour is
arranged on its shortest walk (K1).

K2 batches in arrival order. Online orders join the open batch at their actual release moments (ties by
`pick_order_id`). The batch closes the moment its `n`-th order is released. If the cart has no room left, it closes
when the next order is released, and that order opens the new batch. An order that does not fit a cart on its own is
a single-order batch, released at once, and does not close the open batch. An open batch does not close overnight;
it goes on filling with the next day's orders, which is why K2 plans the window in one go. A batch still open at the
end of the window closes 1 min before the last shift of the last day ends. K2 knows neither the sorting time nor the
carrier cutoff.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .setting import Setting
from .inputs import DAY, ArmInput, last_shift_end
from .plan import CART_LIMIT, lumoda_tours, build_plan
from .constants import MAX_ORDERS
from .sequence import shortest_arrangement


def order_volume(g: ArmInput) -> np.ndarray:
    """Total volume per order (dm³), in `order_no` order."""
    return np.bincount(g.lines.order_no, weights=g.lines.volume_dm3, minlength=len(g.order))


def _validate(g: ArmInput, no: np.ndarray, batch: np.ndarray, first: np.ndarray, batches: pd.DataFrame) -> None:
    """The contract of `plan_batches`. `no` is the row's order, `batch` the batch code, `first` the batch's first row."""
    if (no < 0).any():
        raise ValueError(f"unknown pick_order_id: {batches.pick_order_id[no < 0].astype(str).tolist()[:5]}")
    if len(np.unique(no)) != len(no):
        raise ValueError("an order is batched twice")
    for c in ("workday", "not_before_min", "priority"):
        if c in batches and (batches[c].to_numpy() != batches[c].to_numpy()[first[batch]]).any():
            raise ValueError(f"a batch must have a single {c}")
    size = np.bincount(batch)
    if (size > MAX_ORDERS).any():
        raise ValueError(f"a batch has at most {MAX_ORDERS} orders: {size.max()}")
    if (~g.order.online.to_numpy()[no] & (size[batch] > 1)).any():
        raise ValueError("store orders are not batched")
    volume = np.bincount(batch, weights=order_volume(g)[no])
    if ((size > 1) & (volume > CART_LIMIT)).any():
        raise ValueError(f"a batch does not fit the cart: {volume[size > 1].max():.1f} dm³")
    if not batches.workday.isin(g.days).all():
        raise ValueError("the batch's workday is not in the window")
    e = g.order.iloc[no]
    day_gap = (batches.workday.to_numpy() - e.workday.to_numpy()) // DAY
    if ((day_gap < 0) | (1440 * day_gap + batches.not_before_min.to_numpy() < e.effective_min.to_numpy())).any():
        raise ValueError("a batch is released before one of its orders")


def plan_batches(g: ArmInput, batches: pd.DataFrame) -> pd.DataFrame:
    """The plan of the whole window from batches (with a `not_before_min` column).

    `batches`: `pick_order_id, batch, workday, not_before_min` and optionally `priority`; one row is one order,
    everything but `pick_order_id` is constant within a batch, and `not_before_min` counts from 00:00 of `workday`. Every
    online order must be listed, an unbatched one as a batch of one; an order the arm forgot is not quietly picked on its
    own but raises an error. A batch of several orders holds online orders only, fits a cart and is a single tour; its
    chain is named after the order released first. A batch of one order is on its own tours by Lumoda's rule (an order
    that does not fit a cart is split cart by cart, in one chain). So is a store order that is not listed, released
    when it drops. The queue within a day is ordered by (release moment, stores first, first order).

    With `priority`, store orders are listed too, as batches of one (the engine does not accept an empty priority).
    A list that breaks the contract is a `ValueError`."""

    e = g.order
    no = pd.Index(e.pick_order_id).get_indexer(batches.pick_order_id)
    code, _ = pd.factorize(batches.batch)
    _, first = np.unique(code, return_index=True)
    if len(no):
        _validate(g, no, code, first, batches)
    listed = np.zeros(len(e), bool)
    listed[no] = True
    forgotten = e.pick_order_id[e.online.to_numpy() & ~listed]
    if len(forgotten):
        raise ValueError(f"online orders missing from the batches ({len(forgotten)}): {forgotten.tolist()[:5]}")
    # per order: its unit (the smallest order number of its batch), workday, release moment
    unit, day = np.arange(len(e), dtype=np.int32), e.workday.to_numpy(copy=True)
    release_at = e.effective_min.to_numpy(copy=True)
    batch_first = np.full(len(first), len(e))
    np.minimum.at(batch_first, code, no)
    unit[no], day[no] = batch_first[code], batches.workday.to_numpy()
    release_at = release_at.astype(np.result_type(release_at, batches.not_before_min.to_numpy())) if len(no) else release_at
    release_at[no] = batches.not_before_min.to_numpy()
    extras = {"not_before_min": release_at}
    if "priority" in batches:
        if not listed.all():
            raise ValueError(f"every order needs a priority: {(~listed).sum()} store orders are not listed")
        priority = np.empty(len(e))
        priority[no] = batches.priority.to_numpy()
        extras["priority"] = priority

    arrangement, new_tour = lumoda_tours(g, unit[g.lines.order_no.to_numpy()])
    # tours into queue order: the keys are constant within a tour, so a stable sort does not split tours
    s = g.lines.order_no.to_numpy()[arrangement]
    k = np.lexsort((e.online.to_numpy()[s], release_at[s], day[s].view(np.int64)))
    arrangement, new_tour = arrangement[k], new_tour[k]
    return build_plan(g, shortest_arrangement(g, arrangement, new_tour), new_tour, day, unit, **extras)


def _arrival_batches(g: ArmInput, setting: Setting) -> tuple[np.ndarray, np.ndarray, list[int], np.ndarray]:
    """Online orders that fit the cart (`order_no`), their batches, the order that brings each batch's close, and
    the orders that do not fit. If the last batch is still open, its number is the length of the closers' list."""

    if not 1 <= setting.n <= MAX_ORDERS:
        raise ValueError(f"n must be 1..{MAX_ORDERS}: {setting.n}")
    n, volume = min(setting.n, setting.max_orders), order_volume(g)
    # order_no is arrival order: the workday and the minute relative to it rise with the release moment
    online, fits = g.order.online.to_numpy(), volume <= CART_LIMIT
    no, big = np.flatnonzero(online & fits), np.flatnonzero(online & ~fits)
    batch = np.empty(len(no), np.int64)
    closers = []  # batch -> the order that brings its close
    count_, full = 0, 0.0
    for i, (order, v) in enumerate(zip(no.tolist(), volume[no].tolist())):
        if count_ and full + v > CART_LIMIT:
            closers.append(order)
            count_, full = 0, 0.0
        batch[i] = len(closers)
        count_, full = count_ + 1, full + v
        if count_ == n:
            closers.append(order)
            count_, full = 0, 0.0
    return no, batch, closers, big


def k2_open(g: ArmInput, setting: Setting) -> np.ndarray:
    """The orders of the batch still open at the end of the input (`order_no`, in arrival order). If they are added
    to the input of the following days, K2 carries on where it left off."""

    no, batch, closers, _ = _arrival_batches(g, setting)
    return no[batch == len(closers)]


def k2_batching(g: ArmInput, setting: Setting) -> pd.DataFrame:
    """K2: online orders in arrival order, in batches of `setting.n` (module docstring)."""
    no, batch, closers, big = _arrival_batches(g, setting)
    workday, effective = g.order.workday.to_numpy(), g.order.effective_min.to_numpy()
    day, minutes = workday[closers], effective[closers]
    if len(batch) and batch[-1] == len(closers):  # the open batch
        last = g.days[-1]
        day = np.append(day, last.to_datetime64())
        minutes = np.append(minutes, np.int32(last_shift_end(g.shift)[last.dayofweek] - 1))
    # the ones that do not fit, as batches of one, released when they drop
    return plan_batches(g, pd.DataFrame({
        "pick_order_id": g.order.pick_order_id.to_numpy()[np.append(no, big)],
        "batch": np.append(batch, len(day) + np.arange(len(big))),
        "workday": np.append(day[batch], workday[big]),
        "not_before_min": np.append(minutes[batch], effective[big])}))
