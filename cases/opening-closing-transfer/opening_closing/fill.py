"""An opening capped by fill: `ValuedOpening`, but the new store cannot open fuller than the chain's median store.

Fill = all the goods on the shelf and on the road ÷ the capacity on the store card. The engine does not enforce capacity (most stores
run above 1); the cap is the median seen on the decision morning. The DC's share goes in first, and the most valuable units from the
stores fill the room that is left. With `dc_horizon` 28 the DC sends four weeks as Lumoda does (the rest comes with the weekly
replenishment) and room is left for the goods from the stores. The module's digest goes into the arm's parameters (as in `controls`).
"""

import hashlib
import heapq
from pathlib import Path
from unittest import mock

import numpy as np

from opening_closing import controls, forecast, optimiser
from opening_closing.opening import Opt

DIGEST = hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:16]


def fill(view) -> tuple[np.ndarray, float]:
    """([store] stock ÷ capacity, the median of the open malls and high-street stores)."""
    w = view.world
    stock = np.bincount(w.cell_store, weights=view.store_stock + view.in_transit, minlength=len(w.stores))
    d = stock / np.maximum(w.stores["capacity"].to_numpy(dtype=float), 1.0)
    return d, float(np.median(d[forecast.candidate_stores(view)]))


def _rank(gain, loss, unit, allowed, room: int) -> tuple[np.ndarray, np.ndarray]:
    """One receiver, every SKU in one queue: start with the most valuable unit, stop when `room` runs out."""
    S, n = gain.shape
    V = loss.shape[0]
    units, worth = np.zeros((V, S), dtype=np.int64), np.zeros(V)
    taken = np.zeros(S, dtype=np.int64)
    first = gain[None, :, 0] - loss[:, :, 0] - unit[None, :]
    queue = [(-first[v, s], int(v), int(s), 0, 0) for v, s in zip(*np.nonzero((first > 0) & allowed[:, None]))]
    heapq.heapify(queue)
    while queue and room > 0:
        minus, v, s, i, j = heapq.heappop(queue)
        if (i, j) != (units[v, s], taken[s]):
            i, j = int(units[v, s]), int(taken[s])
        else:
            units[v, s] += 1
            taken[s] += 1
            worth[v] -= minus
            room -= 1
            i, j = i + 1, j + 1
        if i < n and j < n:
            k = gain[s, j] - loss[v, s, i] - unit[s]
            if k > 0:
                heapq.heappush(queue, (-k, v, s, i, j))
    return units, worth


def capped(room: int):
    """`controls.spread` with the signature of `optimiser.solve`, for one receiver and at most `room` units."""
    def solve(gain, loss, route_try, unit_try):
        route, unit = route_try[:, 0], np.asarray(unit_try, dtype=float)
        _, worth = _rank(gain[0], loss, unit, np.ones(loss.shape[0], dtype=bool), room)
        units, worth = _rank(gain[0], loss, unit, worth > route, room)
        units[worth <= route] = 0
        return units[:, None, :]
    return solve


class FillCapped(Opt):
    def __init__(self, dc_horizon: int):
        self.horizon = int(dc_horizon)          # Opt uses the horizon for the DC's share only; unit values run to the end of the season

    def parameters(self) -> dict:
        return {"controls": controls.DIGEST, "fill": DIGEST, "dc_horizon": self.horizon}

    def __call__(self, view, m: int):
        w = view.world
        _, median = fill(view)
        _, _, from_dc = self._dc(view, m, self.horizon)
        cells = w.cell_store == m
        room = median * float(w.stores["capacity"].iloc[m]) - (view.store_stock[cells] + view.in_transit[cells]).sum() - from_dc.sum()
        with mock.patch.object(optimiser, "solve", capped(max(int(room), 0))):
            return super().__call__(view, m)
