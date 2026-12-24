"""K5 Combined: K4's waves and queue, with each wave's batches improved by local search.

K3's merging never goes back: two orders merged early may turn out to be in the wrong batch once later ones arrive.
Local search moves orders between batches. The objective is K3's: planned walking + sorting time
(`proximity.plan_sec`). The schedule, the release moment, the priority rule and the orders that join no wave are K4's.

**A move** is between two batches: one order is moved, or two orders swap places. One of the batches may be empty (a new
single-order batch is born); a single-order batch that joins the other becomes empty and disappears. Batches stay
within `max_orders` orders and the cart.

**The search.** In a round every pair of batches in the pool is taken once, in a fixed order; the pair's best
shortening move, if there is one, is made on the spot (ties by smaller `pick_order_id`). So it does not look for the
pool's best move; it moves at the first pair that improves. It makes at most `local_rounds` rounds and stops after a round
without a move. A move must save more than `MIN_SAVING_SEC`: rounding cannot cause a loop. Two batches unchanged since the
start of the previous round are not taken again; there is known to be no move between them. The order is a league
fixture: the pairs of one step share no batch, so all pairs of a step are computed together and the result is the same
as taking them one by one. The pools are independent and advance together.

**Pruning** does not change the result and does not restrict the neighbourhood: every move between two batches is a
candidate. A saving has two upper bounds. The first: adding an order to a batch never shortens its tour, so the saving is
at most the walk freed by the orders that leave. The second is the closed-form lower bound of the new tours
(`proximity.lower_bound_dm`). The shortest tour is computed only for moves that pass both bounds.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from .setting import Setting
from .inputs import ArmInput
from .cutoff import k4_cutoff
from .plan import CART_LIMIT
from .constants import PLAN_SPEED_M_SEC
from .proximity import Batcher, Pool, lower_bound_dm, filled_bays, batch_all, aisle_summary, tour_dm

MIN_SAVING_SEC = 1e-3  # a move that saves less than this is not made
BATCH_ORDERS = 60_000  # orders in the pools advancing together (memory: ~0.6 KB per order)
BATCH_PAIRS = 2_000  # batch pairs computed at once (memory: (max_orders + 1)² moves per pair)


def _fixture(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """All pairs (i < j) of n teams and their steps: in a step every team plays at most once."""
    i, j = np.triu_indices(n, 1)
    m = n - 1 + n % 2  # odd; if n is even, the last team plays the team that would have been paired with itself
    return i, j, np.where(j < m, i + j, 2 * i) % m


class _Search:
    """The state of the pools advancing together. Orders and batches are numbered across the pools.

    The order numbered `NONE` means "no order" (its lines and volume are 0). `members[g]` are the batch's orders,
    ascending and padded with `NONE`; the last column is always `NONE`. So an (a, b) pair of orders is a single form of
    move: a leaves and b arrives, and if one of them is `NONE` it is a transfer.

    The `rest_*` arrays describe a batch with something removed: `rest[o]` is the order's batch without it,
    `rest[NONE + 1 + g]` the batch itself."""

    def __init__(self, pools: Sequence[Pool], batches: Sequence[np.ndarray], sorting_sec: float, max_orders: int):
        ofset = np.append(0, np.cumsum([len(h) for h in pools]))
        self.ofset, self.sorting, self.max_orders, self.NONE = ofset, sorting_sec, max_orders, int(ofset[-1])
        self.x, self.y = (np.concatenate([getattr(h, a) for h in pools]) for a in ("x", "y"))
        self.lines = np.append(np.concatenate([np.bincount(h.line_order, minlength=len(h)) for h in pools]), 0)
        self.line_start = np.append(0, np.cumsum(self.lines[:-1]))
        self.volume = np.append(np.concatenate([h.volume for h in pools]), 0.0)
        full = [filled_bays(h) for h in pools]
        self.full = np.concatenate([*full, np.zeros((1, *full[0].shape[1:]), bool)])
        self.summary = aisle_summary(self.full)

        count_ = [int(k.max()) + 1 for k in batches]
        self.pool = np.repeat(np.arange(len(pools)), count_)  # batch -> pool
        batch = np.concatenate([k + a for k, a in zip(batches, np.append(0, np.cumsum(count_)))])
        self.members = np.full((len(self.pool), max_orders + 1), self.NONE)
        o = np.argsort(batch, kind="stable")
        start = np.append(0, np.cumsum(np.bincount(batch)))
        self.members[batch[o], np.arange(len(o)) - start[batch[o]]] = o

        n = self.NONE + 1 + len(self.members)
        self.rest = [np.zeros((n, *a.shape[1:]), a.dtype) for a in self.summary]
        self.rest_dm, self.freed_dm = np.zeros(n, np.int64), np.zeros(self.NONE + 1, np.int64)
        self.size, self.batch_lines = (np.zeros(len(self.members), np.int64) for _ in range(2))
        self.batch_volume = np.zeros(len(self.members))
        self._refresh(np.arange(len(self.members)))
        self.changed = np.ones(len(self.members), bool)  # since the start of the previous round
        self.steps: list[np.ndarray] = []

    def _tour_dm(self, members: np.ndarray) -> np.ndarray:
        """The shortest tour of one batch per row (orders, padded with `NONE`)."""
        t, c = np.nonzero(members < self.NONE)
        s = members[t, c]
        size = self.lines[s]
        lines = np.repeat(self.line_start[s] - np.cumsum(size) + size, size) + np.arange(size.sum())
        return tour_dm(np.repeat(t, size), self.x[lines], self.y[lines], len(members))

    def _refresh(self, g: np.ndarray) -> None:
        """The summaries of batches whose members changed, and of their members."""
        members = self.members[g]
        self.size[g] = (members < self.NONE).sum(axis=1)
        self.batch_lines[g], self.batch_volume[g] = self.lines[members].sum(axis=1), self.volume[members].sum(axis=1)
        slot = self.full[members].sum(axis=1, dtype=np.uint8)  # number of members with a slot at the bay
        t, c = np.nonzero(members < self.NONE)
        s = members[t, c]
        place = np.concatenate([s, self.NONE + 1 + g])
        for destination, value in zip(self.rest, aisle_summary(np.concatenate([slot[t] - self.full[s], slot]) > 0)):
            destination[place] = value
        without = np.concatenate([members[t], members])
        without[np.arange(len(s)), c] = self.NONE
        self.rest_dm[place] = self._tour_dm(without)
        self.freed_dm[s] = self.rest_dm[self.NONE + 1 + g[t]] - self.rest_dm[s]

    def _add_empty_batch(self) -> None:
        """Adds one to every pool left without an empty batch and refreshes the fixture."""
        full = np.setdiff1d(self.pool, self.pool[self.size == 0])
        if not len(full) and self.steps:
            return
        n = len(full)
        self.pool = np.append(self.pool, full)
        self.members = np.concatenate([self.members, np.full((n, self.max_orders + 1), self.NONE)])
        self.rest = [np.concatenate([a, np.zeros((n, *a.shape[1:]), a.dtype)]) for a in self.rest]
        self.rest_dm = np.append(self.rest_dm, np.zeros(n, np.int64))
        self.size, self.batch_lines = (np.append(a, np.zeros(n, np.int64)) for a in (self.size, self.batch_lines))
        self.batch_volume, self.changed = np.append(self.batch_volume, np.zeros(n)), np.append(self.changed, np.ones(n, bool))
        new = self.NONE + 1 + np.arange(len(self.members) - n, len(self.members))
        for a, empty in zip(self.rest, self.summary):
            a[new] = empty[self.NONE]
        pairs, step = [], []
        for g in np.split(np.argsort(self.pool, kind="stable"), np.cumsum(np.bincount(self.pool))[:-1]):
            i, j, a = _fixture(len(g))
            pairs.append(np.stack([g[i], g[j]], axis=1))
            step.append(a)
        pairs, step = np.concatenate(pairs), np.concatenate(step)
        self.steps = np.split(pairs[np.argsort(step, kind="stable")], np.cumsum(np.bincount(step))[:-1])

    def _lower_bound(self, rest: np.ndarray, incoming: np.ndarray, size: np.ndarray) -> np.ndarray:
        """With `incoming` added to `rest` the tour is at least this long (dm); 0 for a batch left empty."""
        (front, skip, left, right), (front2, skip2, left2, right2) = ([a[i] for a in d] for d, i in
                                                                      ((self.rest, rest), (self.summary, incoming)))
        limit = lower_bound_dm(np.maximum(front, front2), np.maximum(skip, skip2), np.minimum(left, left2), np.maximum(right, right2))
        return np.where(size > 0, np.maximum(limit, self.rest_dm[rest]), 0)

    def _candidates(self, ga: np.ndarray, gb: np.ndarray) -> tuple[np.ndarray, ...]:
        """The moves of batch pairs that respect the limits and pass the first upper bound: pair, `members` columns,
        time saved on sorting (sec) and order counts after the move."""

        a, b = self.members[ga][:, :, None], self.members[gb][:, None, :]
        has_a, has_b = a < self.NONE, b < self.NONE
        count_ = has_b.astype(np.int64) - has_a
        lines, volume = self.lines[b] - self.lines[a], self.volume[b] - self.volume[a]

        def new(array, gap):
            return array[ga][:, None, None] + gap, array[gb][:, None, None] - gap

        (na, nb), (la, lb), (ha, hb) = new(self.size, count_), new(self.batch_lines, lines), new(self.batch_volume, volume)
        sorted_lines = self.batch_lines * (self.size > 1)
        sorting = self.sorting * ((sorted_lines[ga] + sorted_lines[gb])[:, None, None] - la * (na > 1) - lb * (nb > 1))
        valid = ((na <= self.max_orders) & (nb <= self.max_orders) & (ha <= CART_LIMIT) & (hb <= CART_LIMIT)
                 & ((self.freed_dm[a] + self.freed_dm[b]) / (10 * PLAN_SPEED_M_SEC) + sorting > MIN_SAVING_SEC))
        # `NONE` counts only in its last column; there is no move with `NONE` on both sides
        last = np.arange(self.max_orders + 1) == self.max_orders
        valid &= (has_a | last[:, None]) & (has_b | last) & (has_a | has_b)
        p, i, j = np.nonzero(valid)
        return p, i, j, sorting[p, i, j], na[p, i, j], nb[p, i, j]

    def _moves(self, ga: np.ndarray, gb: np.ndarray) -> np.ndarray:
        """Makes each pair's best shortening move, for pairs that share no batch; returns the changed batches."""
        def sec(dm, sorting):
            return np.round(dm / (10 * PLAN_SPEED_M_SEC) + sorting, 6)

        def new_members(g, column, incoming):
            members = self.members[g]
            members[np.arange(len(g)), column] = incoming
            return members

        p, i, j, sorting, na, nb = self._candidates(ga, gb)
        a, b, oa, ob = ga[p], gb[p], self.members[ga[p], i], self.members[gb[p], j]
        rest_a, rest_b = np.where(oa < self.NONE, oa, self.NONE + 1 + a), np.where(ob < self.NONE, ob, self.NONE + 1 + b)
        old = self.rest_dm[self.NONE + 1 + a] + self.rest_dm[self.NONE + 1 + b]
        # each step knows one of the new tours better; moves with no hope left are dropped
        dm_a, dm_b = self._lower_bound(rest_a, ob, na), self.rest_dm[rest_b]
        for step in range(4):
            if step == 1:
                dm_b = self._lower_bound(rest_b, oa, nb)
            elif step == 2:
                dm_a = self._tour_dm(new_members(a, i, ob))
            elif step == 3:
                dm_b = self._tour_dm(new_members(b, j, oa))
            saving = sec(old - dm_a - dm_b, sorting)
            k = saving > MIN_SAVING_SEC
            p, i, j, sorting, nb, a, b, oa, ob, rest_b, old, dm_a, dm_b, saving = (
                z[k] for z in (p, i, j, sorting, nb, a, b, oa, ob, rest_b, old, dm_a, dm_b, saving))
            if not len(p):
                return p
        o = np.lexsort((j, i, -saving, p))
        o = o[np.unique(p[o], return_index=True)[1]]
        g = np.concatenate([a[o], b[o]])
        self.members[g] = np.sort(new_members(g, np.concatenate([i[o], j[o]]), np.concatenate([ob[o], oa[o]])), axis=1)
        self._refresh(g)
        return g

    def round_(self) -> bool:
        """Takes every pair of batches once. Was a move made?"""
        self._add_empty_batch()
        previous, self.changed = self.changed, np.zeros(len(self.members), bool)
        for step in self.steps:
            look = previous | self.changed
            step = step[look[step].any(axis=1) & (self.size[step] > 0).any(axis=1)]
            for k in range(0, len(step), BATCH_PAIRS):
                self.changed[self._moves(*step[k:k + BATCH_PAIRS].T)] = True
        return bool(self.changed.any())

    def batches(self) -> list[np.ndarray]:
        """Per pool, order -> batch no; batches are numbered from 0 in the order of their smallest orders."""
        first = np.empty(self.NONE, np.int64)
        g, c = np.nonzero(self.members < self.NONE)
        first[self.members[g, c]] = self.members[g, 0]
        return [np.unique(first[a:b], return_inverse=True)[1] for a, b in zip(self.ofset, self.ofset[1:])]


def _validate(h: Pool, batch: np.ndarray, max_orders: int) -> None:
    if len(batch) != len(h):
        raise ValueError(f"{len(batch)} batch numbers for a pool of {len(h)} orders")
    size, volume = np.bincount(batch), np.bincount(batch, weights=h.volume)
    if size.max() > max_orders or (size == 0).any() or ((size > 1) & (volume > CART_LIMIT)).any():
        raise ValueError(f"batch numbers must have no gaps, and batches at most {max_orders} orders and {CART_LIMIT:.0f} dm³")


def improve_all(pools: Sequence[Pool], batches: Sequence[np.ndarray], setting: Setting,
                max_orders: int | None = None) -> list[np.ndarray]:
    """`improve` of every pool. Faster than calling it one by one, because the pools advance together."""
    max_orders = setting.max_orders if max_orders is None else max_orders
    for h, batch in zip(pools, batches, strict=True):
        _validate(h, batch, max_orders)
    if setting.local_rounds < 1 or not len(pools):
        return list(batches)
    batch_no = np.cumsum([len(h) for h in pools]) // BATCH_ORDERS
    result = []
    for k in np.split(np.arange(len(pools)), np.flatnonzero(np.diff(batch_no)) + 1):
        search = _Search([pools[i] for i in k], [batches[i] for i in k], setting.sorting_sec, max_orders)
        for _ in range(setting.local_rounds):
            if not search.round_():
                break
        result += search.batches()
    return result


def improve(pool: Pool, batch: np.ndarray, setting: Setting, max_orders: int | None = None) -> np.ndarray:
    """Order -> batch no: `batch` (from 0 without gaps) improved by at most `setting.local_rounds` rounds of search
    (module docstring). With 0 rounds `batch` is returned as is."""

    return improve_all([pool], [batch], setting, max_orders)[0]


def batch_and_improve(pools: Sequence[Pool], setting: Setting, max_orders: int | None = None) -> list[np.ndarray]:
    """K5's batching: K3's batches, with local search."""
    return improve_all(pools, batch_all(pools, setting, max_orders), setting, max_orders)


def k5_combined(g: ArmInput, setting: Setting, batcher: Batcher | None = None) -> pd.DataFrame:
    """K5: K4, with its batches improved by `setting.local_rounds` rounds of local search (or those of `batcher`)."""
    return k4_cutoff(g, setting, batcher or batch_and_improve)
