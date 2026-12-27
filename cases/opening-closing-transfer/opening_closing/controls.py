"""The control arms: where does the programme's gain come from?

`Opt` and `Rule` differ in three places: the programme looks to the end of the season (the rule looks 56 days ahead), it values
every unit on its own (the rule rounds the mean need), and it leaves the choice to the solver. The arms add these one at a time:

    SeasonRule          Rule + looking to the end of the season
    ValuedOpening       Opt's unit values, ranking in place of the solver (`spread`)
    ValuedDistribute    DistributeOpt's unit values, ranking in place of the solver

The module is not in `simulation.CODE`; its own digest goes into the arms' parameters and from there into the run key.
"""

import hashlib
import heapq
from pathlib import Path
from unittest import mock

import numpy as np

from opening_closing import constants as c
from opening_closing import forecast, optimiser
from opening_closing.closure import DistributeOpt
from opening_closing.opening import Opt, Rule, combine, greedy, lifetime_demand, seasonal_cell

DIGEST = hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:16]


def _rank(gain, loss, unit, allowed) -> tuple[np.ndarray, np.ndarray]:
    """SKU by SKU: one unit from the cheapest donor to the receiver that gains most, as long as the gain exceeds the cost.
    → (units, route value)."""
    R, S, n = gain.shape
    V = loss.shape[0]
    units, worth = np.zeros((V, R, S), dtype=np.int64), np.zeros((V, R))
    for s in range(S):
        given, taken = np.zeros(V, dtype=np.int64), np.zeros(R, dtype=np.int64)
        queue = [(-(gain[r, s, 0] - loss[v, s, 0] - unit[s]), int(v), int(r), 0, 0)
                 for v, r in zip(*np.nonzero(allowed)) if gain[r, s, 0] - loss[v, s, 0] - unit[s] > 0]
        heapq.heapify(queue)
        while queue:
            minus, v, r, i, j = heapq.heappop(queue)
            if (i, j) != (given[v], taken[r]):            # stale: one of the two sides has moved on, value it again
                i, j = int(given[v]), int(taken[r])
            else:
                units[v, r, s] += 1
                worth[v, r] -= minus
                given[v] += 1
                taken[r] += 1
                i, j = i + 1, j + 1
            if i < n and j < n:
                k = gain[r, s, j] - loss[v, s, i] - unit[s]
                if k > 0:
                    heapq.heappush(queue, (-k, v, r, i, j))
    return units, worth


def spread(gain: np.ndarray, loss: np.ndarray, route_try: np.ndarray, unit_try: np.ndarray) -> np.ndarray:
    """The signature of `optimiser.solve`, without a solver: rank, drop the routes that do not earn their carriage, rank once more
    with the rest."""
    unit = np.asarray(unit_try, dtype=float)
    allowed = np.ones((loss.shape[0], gain.shape[0]), dtype=bool)
    _, worth = _rank(gain, loss, unit, allowed)
    units, worth = _rank(gain, loss, unit, (worth > route_try) | (route_try == 0))
    units[worth <= route_try] = 0
    return units


class SeasonRule(Rule):
    """The DC's share as in `Rule`. What is asked of the stores, and what the stores keep for themselves, is the expected sales
    up to the end of the season."""

    def parameters(self) -> dict:
        return {"controls": DIGEST}

    def __call__(self, view, m: int):
        w, d = view.world, view.day
        cells, _, from_dc = self._dc(view, m, self.horizon)
        sku = w.cell_sku[cells]
        parts = [(-1, m, sku, from_dc)]
        e = np.flatnonzero(seasonal_cell(w, cells))
        ce, se = cells[e], sku[e]
        a = forecast.opening_day(w, m)
        wanted = np.rint(sum(lifetime_demand(view, ce, a, lambda i, k: forecast.need(view, m, ce, i, k)))).astype(np.int64)
        shortfall = np.maximum(wanted - view.store_stock[ce] - view.in_transit[ce] - from_dc[e], 0)
        candidate = forecast.candidate_stores(view)
        candidate[m] = False
        vs = np.flatnonzero(candidate)
        surplus = np.zeros((vs.size, se.size), dtype=np.int64)
        for i, v in enumerate(vs):
            h = np.flatnonzero((w.cell_store == v) & ~w.cell_outlet_transfer)
            place = np.full(len(w.products), -1, dtype=np.int64)
            place[w.cell_sku[h]] = np.arange(h.size)
            j = place[se]
            has = j >= 0
            own = np.ceil(sum(lifetime_demand(view, h, d, lambda x, y: forecast.ahead(view, h, x, y))) - 1e-9)
            surplus[i, has] = np.maximum(view.store_stock[h] - own.astype(np.int64), 0)[j[has]]
        units = greedy(surplus, shortfall, c.ROUTE_THRESHOLD)
        parts += [(int(v), m, se, units[i]) for i, v in enumerate(vs)]
        return combine(parts)


class ValuedOpening(Opt):
    def parameters(self) -> dict:
        return {"controls": DIGEST}

    def __call__(self, view, m: int):
        with mock.patch.object(optimiser, "solve", spread):
            return super().__call__(view, m)


class ValuedDistribute(DistributeOpt):
    def parameters(self) -> dict:
        return {"controls": DIGEST}

    def __call__(self, view, m: int):
        with mock.patch.object(optimiser, "solve", spread):
            return super().__call__(view, m)
