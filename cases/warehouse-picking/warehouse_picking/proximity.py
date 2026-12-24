"""K3 Proximity: the online orders waiting in a wave are batched by the merges that save the most time.

**Wave.** The day is divided into closes `wave_min` apart (`wave_closes`). An order waits until the first close at or
after its release; the orders waiting for the same close form a pool, and their batches are released at the close.
Orders that gathered overnight are in the first close, at the start of the shift. The closes come from the day's shift
rows: first start, last end. Two kinds of order do not wait and are released at once on their own: one released after
the last close (all of them on a day without shifts) and one that does not fit a cart.

**Batching** (`batch_pool`; the savings method, Clarke and Wright 1964). Every order starts as a batch of its own.
At each step the two batches whose merge saves the most time are merged:

    saving = walk(a) + walk(b) − walk(a ∪ b) − extra sorting

Walk is the shortest tour (`walking`), turned into time with `PLAN_SPEED_M_SEC`. Sorting is `sorting_sec` per line and
only in a batch of several orders: when a single-order batch merges, its own lines have to be sorted too. Search and
picking time do not change with batching and are left out. It stops when no saving is positive. A batch has at most
`max_orders` orders (`setting.max_orders` if not given) and fits the cart. On equal savings (rounded to 1e-6 sec) the
pair with the smaller `pick_order_id` goes first; a batch is identified by its smallest `pick_order_id`.

**Pruning** does not change the result. Every pair first gets an upper bound: its closed-form lower bound
(`lower_bound_dm`) in place of walk(a ∪ b). The shortest tour is computed only for pairs whose bound reaches the best
saving so far; when the largest value belongs to a pair computed exactly, that pair is merged.

The pools are independent and advance together: in each round the walks every pool asks for are computed in a single
call. A pool above `POOL_MAX` is split into equal parts in aisle order (the order's leftmost aisle, then its rightmost,
then `pick_order_id`); no merges are sought between the parts.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .setting import Setting
from .inputs import ArmInput
from .batching import order_volume, plan_batches
from .plan import CART_LIMIT
from .constants import MAX_ORDERS, POOL_MAX, PLAN_SPEED_M_SEC
from .walking import LENGTH_DM, SPUR_DM, AISLE_DM, BAY_DM, DISPATCH_DM, shortest_m

BATCH_PAIRS = 16_000_000  # total pair table of the pools advancing together (memory: 12 bytes per pair)
AHEAD = 8  # pairs computed at once per row (fewer calls, same result)
NONE = -np.inf  # a pair that cannot merge or saves nothing


# ---------------------------------------------------------------------------
# Wave schedule
# ---------------------------------------------------------------------------


def wave_closes(shift_start: int, shift_end: int, wave_min: int) -> np.ndarray:
    """The day's closing minutes: the shift start, then every `wave_min`, the last one 1 min before the end."""
    if wave_min < 1 or shift_end - 1 < shift_start:
        raise ValueError(f"cannot build waves: {shift_start}–{shift_end}, every {wave_min} min")
    return np.append(np.arange(shift_start, shift_end - 1, wave_min), shift_end - 1)


def day_ends(shift: pd.DataFrame) -> dict[int, tuple[int, int]]:
    """Weekday (Mon=0) -> start of the first staffed shift, end of the last one. Days without shifts are absent."""
    v = shift[shift.headcount > 0].groupby("weekday").agg(start=("start_min", "min"), end=("end_min", "max"))
    return {int(day): (int(start), int(end)) for day, start, end in v.itertuples()}


def calendar_(shift: pd.DataFrame, wave_min: int) -> dict[int, np.ndarray]:
    """Weekday -> closes. Days without shifts are absent."""
    return {day: wave_closes(start, end, wave_min) for day, (start, end) in day_ends(shift).items()}


def wave_moment(g: ArmInput, closes: dict[int, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Per order (in `order_no` order) the release moment, as a minute of the workday, and `single`: an online
    order that joins no wave and is released at once on its own. A store order's moment is its release."""

    online, effective = g.order.online.to_numpy(), g.order.effective_min.to_numpy(np.int64)
    release_at, waits = effective.copy(), np.zeros(len(effective), bool)
    weekday_no = g.order.workday.dt.dayofweek.to_numpy()
    for day, close in closes.items():
        i = np.flatnonzero(online & (weekday_no == day) & (effective <= close[-1]))
        release_at[i], waits[i] = close[np.searchsorted(close, effective[i])], True
    waits &= order_volume(g) <= CART_LIMIT
    return np.where(waits, release_at, effective), online & ~waits


# ---------------------------------------------------------------------------
# Pool
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Pool:
    """Orders that may be batched together, in `pick_order_id` order. Batches are named by position in the pool."""
    order_no: np.ndarray     # order -> row of `ArmInput.order`
    volume: np.ndarray       # order -> dm³
    line_order: np.ndarray  # line -> position of its order in the pool, ascending
    x: np.ndarray           # line -> coordinates of the slot (m)
    y: np.ndarray

    def __len__(self) -> int:
        return len(self.order_no)

    def select(self, place: np.ndarray) -> Pool:
        """The pool of only the orders at `place` (ascending)."""
        new = np.full(len(self), -1)
        new[place] = np.arange(len(place))
        s = new[self.line_order] >= 0
        return Pool(self.order_no[place], self.volume[place], new[self.line_order[s]], self.x[s], self.y[s])


Batcher = Callable[[Sequence[Pool], Setting], list[np.ndarray]]  # per pool, order -> batch no


def split_pools(g: ArmInput, pool_no: np.ndarray) -> list[Pool]:
    """Pools from a pool number per order (0 upwards without gaps; −1 joins no pool)."""
    inside = np.flatnonzero(pool_no >= 0)
    if not len(inside):
        return []
    inside = inside[np.lexsort((pd.factorize(g.order.pick_order_id.to_numpy(object)[inside], sort=True)[0], pool_no[inside]))]
    place = np.full(len(g.order), -1)
    place[inside] = np.arange(len(inside))
    volume = order_volume(g)[inside]
    line_position = place[g.lines.order_no.to_numpy()]
    s = np.argsort(line_position, kind="stable")
    s = s[np.searchsorted(line_position[s], 0):]
    line_position, x, y = line_position[s], g.lines.x.to_numpy()[s], g.lines.y.to_numpy()[s]
    cuts = np.append(0, np.cumsum(np.bincount(pool_no[inside])))
    line_cuts = np.searchsorted(line_position, cuts)
    return [Pool(inside[a:b], volume[a:b], line_position[p:q] - a, x[p:q], y[p:q])
            for a, b, p, q in zip(cuts, cuts[1:], line_cuts, line_cuts[1:])]


def wave_pools(g: ArmInput, release_at: np.ndarray, single: np.ndarray, day: np.ndarray | None = None) -> list[Pool]:
    """Pools of the online orders released at the same moment of the same workday and not `single`. `day` is the
    planned workday per order; without it, the natural day."""

    day = g.order.workday.to_numpy() if day is None else day
    no = np.full(len(g.order), -1)
    i = np.flatnonzero(g.order.online.to_numpy() & ~single)
    if len(i):
        no[i] = pd.DataFrame({"day": day[i], "moment": release_at[i]}).groupby(["day", "moment"]).ngroup()
    return split_pools(g, no)


def plan_sec(pool: Pool, batch: np.ndarray, setting: Setting) -> float:
    """The objective of a batching: planned walking + sorting time (sec). `batch` runs from 0 without gaps."""
    n = int(batch.max()) + 1
    tour = batch[pool.line_order]
    many = np.bincount(batch, minlength=n) > 1
    metres = shortest_m(tour, pool.x, pool.y, n).sum()
    return float(metres / PLAN_SPEED_M_SEC + setting.sorting_sec * many[tour].sum())


# ---------------------------------------------------------------------------
# Savings method
# ---------------------------------------------------------------------------


def filled_bays(h: Pool) -> np.ndarray:
    """Order × aisle × bay: does the order have a slot there."""
    full = np.zeros((len(h), len(AISLE_DM), len(BAY_DM)), bool)
    full[h.line_order, np.searchsorted(AISLE_DM, np.rint(h.x * 10)), np.searchsorted(BAY_DM, np.rint(h.y * 10))] = True
    return full


def aisle_summary(full: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Batch × aisle `front`, `skip`, and per batch `left`, `right` (dm). `front` is the length of entering from the
    front and returning, `skip` of entering from both ends and skipping the largest gap without a slot; 0 in an aisle
    without slots. The gaps include the two ends of the aisle (entering from the front only or the back only). `left` and
    `right` are the extremes of the dispatch point and the aisles with slots. Adding lines never shortens `front` or
    `skip`: the union of two batches is at least the larger of the two."""

    has = full.any(axis=2)
    # along the aisle: between the last slot so far (else the front end) and the next slot (else the back end)
    last = np.maximum.accumulate(np.where(full, BAY_DM, 0), axis=2)
    gap = np.maximum(LENGTH_DM - last[:, :, -1], BAY_DM[0] * full[:, :, 0])
    gap = np.maximum(gap, np.where(full[:, :, 1:], BAY_DM[1:] - last[:, :, :-1], 0).max(axis=2))
    x = np.where(has, AISLE_DM, DISPATCH_DM)
    return ((2 * last[:, :, -1]).astype(np.int16), np.where(has, 2 * (LENGTH_DM - gap), 0).astype(np.int16),
            np.minimum(x.min(axis=1), DISPATCH_DM), np.maximum(x.max(axis=1), DISPATCH_DM))


def lower_bound_dm(front: np.ndarray, skip: np.ndarray, left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Tours with at least this aisle summary and at least one slot are at least this long (dm).

    The cross aisles need a return trip as far as the outermost aisle. In the aisles, either every one is entered from
    the front and left the same way, or the walk goes through to the back cross aisle. If it does, no aisle can be
    shorter than its cheapest option, and there are at least two end-to-end crossings (one out, one back)."""

    cheapest = np.minimum(skip, LENGTH_DM)
    two = np.partition(cheapest, -2, axis=1)[:, -2:].sum(axis=1)
    return 2 * (SPUR_DM + right - left) + np.minimum(front.sum(axis=1), cheapest.sum(axis=1) + 2 * LENGTH_DM - two)


class _PoolState:
    """The merging state of a pool. A batch is named by the position of its smallest order.

    `saving[i, j]` (i < j) is the pair's saving or its upper bound; `union[i, j]` is the length of the merged tour (dm)
    if computed exactly, otherwise −1. `best`, `best_j` are the row's largest value and its position."""

    def __init__(self, h: Pool, dm: np.ndarray, sorting_sec: float, line_offset: int,
                 max_orders: int = MAX_ORDERS):
        n = len(h)
        self.dm, self.max_orders = dm, max_orders
        self.batch, self.alive = np.arange(n), np.ones(n, bool)
        self.count_, self.volume = np.ones(n, np.int64), h.volume.copy()
        counts = np.bincount(h.line_order, minlength=n)
        self.to_sort = sorting_sec * counts  # lines that start being sorted after a merge (sec); 0 for a batch of several orders
        cuts = np.append(0, np.cumsum(counts)) + line_offset
        self.lines = [np.arange(a, b) for a, b in zip(cuts, cuts[1:])]
        self.front, self.skip, self.left, self.right = aisle_summary(filled_bays(h))
        self.saving = np.full((n, n), NONE)
        self.union = np.full((n, n), -1, np.int32)
        for i in range(n - 1):
            self.saving[i, i + 1:] = self._upper_bound(i, i + 1)
        self.best_j = self.saving.argmax(axis=1)
        self.best = self.saving[np.arange(n), self.best_j]

    def _lower_bound(self, i: int, j) -> np.ndarray:
        """The merged tour of i with each j is at least this long (dm)."""
        return lower_bound_dm(np.maximum(self.front[i], self.front[j]), np.maximum(self.skip[i], self.skip[j]),
                              np.minimum(self.left[i], self.left[j]), np.maximum(self.right[i], self.right[j]))

    def _sec(self, i, j, union) -> np.ndarray:
        """Saving (sec) of the pairs whose merged tour is `union` dm; `NONE` if not positive."""
        walking = (self.dm[i] + self.dm[j] - union) / (10 * PLAN_SPEED_M_SEC)
        k = np.round(walking - (self.to_sort[i] + self.to_sort[j]), 6)
        return np.where(k > 0, k, NONE)

    def _upper_bound(self, i: int, start: int = 0) -> np.ndarray:
        """Upper bound on i's saving with the batches from position `start` on; `NONE` with those it cannot merge with."""
        j = start + np.flatnonzero(self.alive[start:] & (self.count_[i] + self.count_[start:] <= self.max_orders)
                                   & (self.volume[i] + self.volume[start:] <= CART_LIMIT))
        upper = np.full(len(self.alive) - start, NONE)
        if len(j):
            upper[j - start] = self._sec(i, j, self._lower_bound(i, j))
        return upper

    def _row_best(self, r: np.ndarray) -> None:
        if len(r):
            self.best_j[r] = self.saving[r].argmax(axis=1)
            self.best[r] = self.saving[r, self.best_j[r]]

    def _merge(self, i: int, j: int) -> None:
        self.batch[self.batch == j] = i
        self.alive[j] = False
        self.count_[i] += self.count_[j]
        self.volume[i] += self.volume[j]
        self.dm[i] = self.union[i, j]
        self.to_sort[i] = 0
        self.lines[i] = np.concatenate([self.lines[i], self.lines[j]])
        for a in (self.front, self.skip):
            np.maximum(a[i], a[j], out=a[i])
        self.left[i], self.right[i] = min(self.left[i], self.left[j]), max(self.right[i], self.right[j])
        self.saving[j], self.saving[:j, j] = NONE, NONE
        upper = self._upper_bound(i)
        self.saving[i, i + 1:], self.saving[:i, i] = upper[i + 1:], upper[:i]
        self.union[i], self.union[:i, i] = -1, -1
        # rows whose largest value may change; an empty row may qualify again once i holds several orders
        old = (self.best > NONE) & ((self.best_j == j) | (self.best_j == i))
        old[:i] |= (upper[:i] > NONE) & (upper[:i] >= self.best[:i])
        old[[i, j]] = True
        self._row_best(np.flatnonzero(old))

    def advance(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Merges for as long as the largest saving is known exactly. Returns the pairs whose merged tour is
        needed, or `None` when finished."""

        while True:
            i = int(self.best.argmax())
            if self.best[i] == NONE:
                return None
            j = int(self.best_j[i])
            if self.union[i, j] < 0:
                break
            self._merge(i, j)
        r = np.flatnonzero(self.best > NONE)
        exact = self.union[r, self.best_j[r]] >= 0
        threshold = self.best[r[exact]].max(initial=NONE)
        r = r[~exact & (self.best[r] >= threshold)]
        if len(r) > AHEAD:
            return r, self.best_j[r]
        # with few rows left, the next pairs of each are requested too: the fixed cost of a small call dominates
        candidate = np.where(self.union[r] < 0, self.saving[r], NONE)
        j = np.argpartition(-candidate, min(AHEAD, candidate.shape[1]) - 1, axis=1)[:, :AHEAD]
        valid = np.take_along_axis(candidate, j, axis=1) >= max(threshold, 0)
        return np.repeat(r, valid.sum(axis=1)), j[valid]

    def record(self, i: np.ndarray, j: np.ndarray, dm: np.ndarray) -> None:
        """The merged tour lengths that `advance` asked for."""
        self.union[i, j] = dm
        self.saving[i, j] = self._sec(i, j, dm)
        self._row_best(np.unique(i))


def tour_dm(pool_lines: np.ndarray, x: np.ndarray, y: np.ndarray, n: int) -> np.ndarray:
    """`shortest_m` as integer decimetres: warehouse dimensions are whole decimetres, so differences are not rounded."""
    return np.rint(shortest_m(pool_lines, x, y, n) * 10).astype(np.int64)


def _batch_together(pools: list[Pool], sorting_sec: float, max_orders: int) -> list[np.ndarray]:
    """Per pool the batch of each order, by the position of the batch's smallest order."""
    x, y = (np.concatenate([getattr(h, a) for h in pools]) for a in ("x", "y"))
    cuts = np.append(0, np.cumsum([len(h) for h in pools]))
    dm = tour_dm(np.concatenate([h.line_order + a for h, a in zip(pools, cuts)]), x, y, int(cuts[-1]))
    ofset = np.append(0, np.cumsum([len(h.x) for h in pools]))
    state = [_PoolState(h, dm[a:b].copy(), sorting_sec, int(o), max_orders) for h, a, b, o in zip(pools, cuts, cuts[1:], ofset)]
    running = state
    while True:
        requests = [(d, *c) for d in running if (c := d.advance()) is not None]
        if not requests:
            return [d.batch for d in state]
        lines = [d.lines[k] for d, i, j in requests for pairs in zip(i.tolist(), j.tolist()) for k in pairs]
        size = np.fromiter(map(len, lines), np.int64, len(lines))
        s = np.concatenate(lines)
        length = tour_dm(np.repeat(np.arange(len(lines)) // 2, size), x[s], y[s], len(lines) // 2)
        a = 0
        for d, i, j in requests:
            d.record(i, j, length[a:a + len(i)])
            a += len(i)
        running = [d for d, _, _ in requests]


def _split(h: Pool) -> list[np.ndarray]:
    """The parts (positions in the pool) of a pool above `POOL_MAX`, in aisle order."""
    if len(h) <= POOL_MAX:
        return [np.arange(len(h))]
    left, right = np.full(len(h), np.inf), np.full(len(h), -np.inf)
    np.minimum.at(left, h.line_order, h.x)
    np.maximum.at(right, h.line_order, h.x)
    return [np.sort(p) for p in np.array_split(np.lexsort((right, left)), -(-len(h) // POOL_MAX))]


def batch_all(pools: Sequence[Pool], setting: Setting, max_orders: int | None = None) -> list[np.ndarray]:
    """`batch_pool` of every pool. Faster than calling it one by one, because the pools advance together."""
    max_orders = setting.max_orders if max_orders is None else max_orders
    chunk = [(k, place) for k, h in enumerate(pools) for place in _split(h)]
    squares = np.cumsum([len(place) ** 2 for _, place in chunk])
    result = [np.empty(len(h), np.int64) for h in pools]
    a = 0
    while a < len(chunk):
        b = max(a + 1, int(np.searchsorted(squares, (squares[a - 1] if a else 0) + BATCH_PAIRS, side="right")))
        for (k, place), batch in zip(chunk[a:b], _batch_together(
                [pools[k].select(place) for k, place in chunk[a:b]], setting.sorting_sec, max_orders)):
            result[k][place] = place[batch]
        a = b
    return [np.unique(batch, return_inverse=True)[1] for batch in result]


def batch_pool(pool: Pool, setting: Setting, max_orders: int | None = None) -> np.ndarray:
    """Order -> batch no (module docstring). Batches are numbered from 0 in the order of their smallest orders."""
    return batch_all([pool], setting, max_orders)[0]


# ---------------------------------------------------------------------------
# Arm
# ---------------------------------------------------------------------------


def wave_batches(g: ArmInput, release_at: np.ndarray, single: np.ndarray, setting: Setting,
                 day: np.ndarray | None = None, batcher: Batcher | None = None) -> pd.DataFrame:
    """The list `plan_batches` wants: the batches of the wave pools, and the `single` orders. Every online order
    appears once. `day` is the planned workday per order; without it, the natural day. The pools are split by
    `batcher`; without it, by `batch_all`."""

    day = g.order.workday.to_numpy() if day is None else day
    pools = wave_pools(g, release_at, single, day)
    no, batch, count_ = [np.flatnonzero(single)], [np.arange(single.sum())], int(single.sum())
    for h, k in zip(pools, (batcher or batch_all)(pools, setting)):
        no.append(h.order_no)
        batch.append(count_ + k)
        count_ += int(k.max()) + 1
    no = np.concatenate(no)
    return pd.DataFrame({"pick_order_id": g.order.pick_order_id.to_numpy()[no], "batch": np.concatenate(batch),
                         "workday": day[no], "not_before_min": release_at[no].astype(np.int32)})


def k3_proximity(g: ArmInput, setting: Setting, batcher: Batcher | None = None) -> pd.DataFrame:
    """K3: waves `setting.wave_min` apart, and in each wave a `batch_pool` that knows `setting.sorting_sec`. The
    waves are split by `batcher`; without it, by `batch_all`."""

    moments = wave_moment(g, calendar_(g.shift, setting.wave_min))
    return plan_batches(g, wave_batches(g, *moments, setting, batcher=batcher))
