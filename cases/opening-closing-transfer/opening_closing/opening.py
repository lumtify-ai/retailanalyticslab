"""The opening decisions (the engine's `opening` and `replenishment` hooks).

    SimilarDC    the need comes from the similar store, the goods from the DC only
    Reserve      from the opening decision on, the new store's seasonal share at the DC is closed to replenishment
    Rule         the DC first, the rest of the seasonal need from stores with depth
    Opt          the DC's share as in Rule, the donors from the integer programme
"""

import numpy as np

from opening_closing import constants as c
from opening_closing import engine, forecast, optimiser
from opening_closing.engine import Transfers


def combine(parts) -> Transfers:
    """(source, destination, sku [n], units [n]) parts → `Transfers` (zero units drop out)."""
    k, h, s, a = [], [], [], []
    for source, destination, sku, units in parts:
        units = np.asarray(units, dtype=np.int64)
        v = units > 0
        n = int(v.sum())
        k.append(np.broadcast_to(np.asarray(source, dtype=np.int64), len(units))[v])
        h.append(np.broadcast_to(np.asarray(destination, dtype=np.int64), len(units))[v])
        s.append(np.asarray(sku, dtype=np.int64)[v])
        a.append(units[v])
        assert len(k[-1]) == n
    if not k:
        return Transfers(*(np.zeros(0, dtype=np.int64) for _ in range(4)))
    return Transfers(*(np.concatenate(x).astype(np.int64) for x in (k, h, s, a)))


def cell_table(w, m: int, mainline: bool = True) -> np.ndarray:
    """[SKU] the store's SKU → cell index (−1: none); with `mainline` False the outlet-transfer cells."""
    cells = np.flatnonzero((w.cell_store == m) & (w.cell_outlet_transfer != mainline))
    t = np.full(len(w.products), -1, dtype=np.int64)
    t[w.cell_sku[cells]] = cells
    return t


def seasonal_cell(w, cells) -> np.ndarray:
    return w.options["seasonal"].to_numpy(dtype=bool)[w.cell_option[cells]]


class _Opening:
    horizon = c.HORIZON

    def parameters(self) -> dict:
        return {"horizon": self.horizon}

    def _dc(self, view, m: int, seasonal_horizon: int):
        """(cells, request, given by the DC): the need by the similar store, as far as the DC can meet it."""
        w = view.world
        cells = forecast.opening_cells(w, m)
        a = forecast.opening_day(w, m)
        request = np.where(seasonal_cell(w, cells), forecast.need(view, m, cells, a, a + seasonal_horizon),
                           forecast.need(view, m, cells, a, a + c.CONTINUITY_HORIZON))
        request = np.maximum(np.rint(request).astype(np.int64) - view.store_stock[cells] - view.in_transit[cells], 0)
        return cells, request, np.minimum(request, view.dc_stock[w.cell_sku[cells]])


class SimilarDC(_Opening):
    horizon = c.CONTINUITY_HORIZON

    def __call__(self, view, m: int) -> Transfers:
        cells, _, from_dc = self._dc(view, m, self.horizon)
        return combine([(-1, m, view.world.cell_sku[cells], from_dc)])


class Reserve(_Opening):
    """The same object goes into two hooks: `.replenishment` and `__call__` (the opening)."""

    def __init__(self, m: int, decision_day: int, horizon: int = c.HORIZON):
        self.m, self.decision_day, self.horizon = int(m), int(decision_day), int(horizon)

    def parameters(self) -> dict:
        return {"horizon": self.horizon, "m": self.m, "decision_day": self.decision_day}

    def share(self, view) -> np.ndarray:
        """[SKU] the seasonal units set aside at the DC: the options launched up to today."""
        w = view.world
        a = forecast.opening_day(w, self.m)
        cells = forecast.opening_cells(w, self.m, view.day)
        cells = cells[seasonal_cell(w, cells)]
        set_aside = np.zeros(len(w.products), dtype=np.int64)
        if cells.size:
            set_aside[w.cell_sku[cells]] = np.rint(forecast.need(view, self.m, cells, a, a + self.horizon)).astype(np.int64)
        return np.minimum(set_aside, view.dc_stock)

    def replenishment(self, view) -> np.ndarray:
        request = engine.lumoda("replenishment")(view)
        if not self.decision_day <= view.day < forecast.opening_day(view.world, self.m):
            return request
        return engine.cut_in_proportion(request, view.world.cell_sku, view.dc_stock - self.share(view))

    def __call__(self, view, m: int) -> Transfers:
        """The share set aside + Lumoda's own opening transfer for the continuity products (so that setting aside is the only
        difference)."""
        w = view.world
        lum = engine.lumoda("opening")(view, m)
        continuity = ~w.options["seasonal"].to_numpy(dtype=bool)[w.sku_option[lum.sku]]
        share = self.share(view)
        s = np.flatnonzero(share)
        return combine([(-1, m, lum.sku[continuity], lum.units[continuity]), (-1, m, s, share[s])])


def donor_surplus(view, m: int, sku: np.ndarray, horizon: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(donors [V], stock [V, n], surplus [V, n]): surplus = stock − ⌈its own expected sales over `horizon` days⌉."""
    w, d = view.world, view.day
    candidate = forecast.candidate_stores(view)
    candidate[m] = False
    vs = np.flatnonzero(candidate)
    stock = np.zeros((vs.size, sku.size), dtype=np.int64)
    surplus = np.zeros_like(stock)
    for i, v in enumerate(vs):
        cells = np.flatnonzero((w.cell_store == v) & ~w.cell_outlet_transfer)
        place = np.full(len(w.products), -1, dtype=np.int64)
        place[w.cell_sku[cells]] = np.arange(cells.size)
        j = place[sku]
        has = j >= 0
        stock[i, has] = view.store_stock[cells][j[has]]
        own = np.ceil(forecast.ahead(view, cells, d, d + horizon) - 1e-9).astype(np.int64)
        surplus[i, has] = np.maximum(stock[i, has] - own[j[has]], 0)
    return vs, stock, surplus


def greedy(can_give: np.ndarray, need: np.ndarray, threshold: int) -> np.ndarray:
    """[V, n] start with the store that can give the most; below `threshold` no vehicle leaves (ties: the lower index)."""
    left = need.astype(np.int64).copy()
    units = np.zeros_like(can_give)
    free = np.ones(len(can_give), dtype=bool)
    while free.any():
        offer = np.minimum(can_give, left)
        total = np.where(free, offer.sum(axis=1), -1)
        i = int(np.argmax(total))
        if total[i] < threshold:
            break
        units[i] = offer[i]
        left -= offer[i]
        free[i] = False
    return units


class Rule(_Opening):
    def __init__(self, horizon: int = c.HORIZON, route_threshold: int = c.ROUTE_THRESHOLD):
        self.horizon, self.route_threshold = int(horizon), int(route_threshold)

    def parameters(self) -> dict:
        return {"horizon": self.horizon, "route_threshold": self.route_threshold}

    def __call__(self, view, m: int) -> Transfers:
        w = view.world
        cells, request, from_dc = self._dc(view, m, self.horizon)
        sku = w.cell_sku[cells]
        parts = [(-1, m, sku, from_dc)]
        shortfall = np.where(seasonal_cell(w, cells), request - from_dc, 0)
        e = np.flatnonzero(shortfall > 0)
        if e.size:
            vs, _, surplus = donor_surplus(view, m, sku[e], self.horizon)
            units = greedy(surplus, shortfall[e], self.route_threshold)
            parts += [(int(v), m, sku[e], units[i]) for i, v in enumerate(vs)]
        return combine(parts)


def life(w, sku, d: int) -> tuple[np.ndarray, np.ndarray]:
    """The SKUs' (markdown day, exit day); neither can be before `d`."""
    o = w.sku_option[sku]
    markdown = np.maximum(w.options["markdown_day"].to_numpy()[o], d)
    return markdown, np.maximum(w.options["exit_day"].to_numpy()[o], d)


def lifetime_demand(view, cells, start: int, forecaster) -> tuple[np.ndarray, np.ndarray]:
    """The cells' expected demand (up to the markdown, from the markdown to the exit). `forecaster(start, end) → [len(cells)]`;
    options with the same markdown and exit day are worked out together (one pair per season)."""
    w = view.world
    markdown, exit_ = life(w, w.cell_sku[cells], start)
    d1, d2 = np.zeros(cells.size), np.zeros(cells.size)
    for i, k in {(int(a), int(b)) for a, b in zip(markdown, exit_)}:
        v = (markdown == i) & (exit_ == k)
        d1[v], d2[v] = forecaster(start, i)[v], forecaster(i, k)[v]
    return d1, d2


class Opt(_Opening):
    """The DC's share as in `Rule`; the donors are chosen by the integer programme (`optimiser.solve`)."""

    def __call__(self, view, m: int) -> Transfers:
        w, d = view.world, view.day
        package = c.PACKAGES["medium"]
        cells, request, from_dc = self._dc(view, m, self.horizon)
        sku = w.cell_sku[cells]
        parts = [(-1, m, sku, from_dc)]
        e = np.flatnonzero(seasonal_cell(w, cells))
        if e.size:
            ce, se = cells[e], sku[e]
            list_price = w.products["list_price"].to_numpy(dtype=float)[se]
            cost_price = w.products["cost_price"].to_numpy(dtype=float)[se]
            a = forecast.opening_day(w, m)
            d1, d2 = lifetime_demand(view, ce, a, lambda i, k: forecast.need(view, m, ce, i, k))
            vs, stock, _ = donor_surplus(view, m, se, self.horizon)
            n = max(int(stock.max(initial=0)), 1)
            gain = optimiser.value(list_price, d1, d2, view.store_stock[ce] + view.in_transit[ce] + from_dc[e], n)[None]
            loss = np.full((vs.size, se.size, n), np.inf)
            for i, v in enumerate(vs):
                t = cell_table(w, int(v))[se]
                has = np.flatnonzero(t >= 0)
                cv = t[has]
                every = np.flatnonzero((w.cell_store == v) & ~w.cell_outlet_transfer)
                place = np.searchsorted(every, cv)
                e1, e2 = lifetime_demand(view, every, d, lambda x, y: forecast.ahead(view, every, x, y))
                last = optimiser.value(list_price[has], e1[place], e2[place], np.zeros(has.size), n)   # the value of the j-th unit
                for k in range(n):          # the (k+1)-th unit given is the k-th from the back of the shelf
                    j = stock[i, has] - 1 - k
                    ok = j >= 0
                    loss[i, has[ok], k] = last[ok, j[ok]]
            unit = package.picking_unit_try + package.wear_rate * cost_price
            units = optimiser.solve(gain, loss, np.full((vs.size, 1), package.carriage_route_try), unit)
            parts += [(int(v), m, se, units[i, 0]) for i, v in enumerate(vs)]
        return combine(parts)
