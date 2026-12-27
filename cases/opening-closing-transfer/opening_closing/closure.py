"""The closure decisions (the engine's `closure` and `replenishment` hooks).

    Replenishment("cut")      after the decision no goods go to the closing store
    Replenishment("reduce")   only what it will sell before it closes goes
    Distribute                seasonal goods to the stores that need them, the remnant to an outlet, the rest to the DC
    DistributeOpt             the same decision by the integer programme
"""

import numpy as np

from opening_closing import constants as c
from opening_closing import engine, forecast, optimiser
from opening_closing.engine import Transfers
from opening_closing.opening import cell_table, combine, greedy, lifetime_demand


class Replenishment:
    MODES = ("cut", "reduce")

    def __init__(self, mode: str, m: int):
        if mode not in self.MODES:
            raise ValueError(f"the mode must be one of {self.MODES}: {mode!r}")
        self.mode, self.m = mode, int(m)

    def parameters(self) -> dict:
        return {"mode": self.mode, "m": self.m}

    def __call__(self, view) -> np.ndarray:
        request = np.array(engine.lumoda("replenishment")(view), dtype=np.int64)
        w, m = view.world, self.m
        if not (view.closing_decided[m] and view.store_open[m]):
            return request
        cells = np.flatnonzero(w.cell_store == m)
        if self.mode == "cut":
            request[cells] = 0
            return request
        n = np.flatnonzero((w.cell_store == m) & ~w.cell_outlet_transfer)
        will_sell = np.ceil(forecast.ahead(view, n, view.day, forecast.closing_day(w, m)) - 1e-9).astype(np.int64)
        request[n] = np.minimum(request[n], np.maximum(will_sell - view.store_stock[n] - view.in_transit[n], 0))
        return request


def _stock(view, m: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(sku, units, whether seasonal) the closing store's shelf."""
    w = view.world
    cells = np.flatnonzero((w.cell_store == m) & (view.store_stock > 0))
    return w.cell_sku[cells], view.store_stock[cells].astype(np.int64), \
        w.options["seasonal"].to_numpy(dtype=bool)[w.cell_option[cells]]


def receiver_need(view, m: int, sku: np.ndarray, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    """(receivers [R], need [R, n]): the expected sales over `horizon` days (limited by the exit; the plan ends at the exit) −
    stock − in transit."""
    w, d = view.world, view.day
    candidate = forecast.candidate_stores(view)
    candidate[m] = False
    rs = np.flatnonzero(candidate)
    need = np.zeros((rs.size, sku.size), dtype=np.int64)
    for i, r in enumerate(rs):
        cells = np.flatnonzero((w.cell_store == r) & ~w.cell_outlet_transfer)
        place = np.full(len(w.products), -1, dtype=np.int64)
        place[w.cell_sku[cells]] = np.arange(cells.size)
        j = place[sku]
        has = j >= 0
        gap = np.floor(forecast.ahead(view, cells, d, d + horizon) + 1e-9).astype(np.int64) - view.store_stock[cells] - view.in_transit[cells]
        need[i, has] = np.maximum(gap[j[has]], 0)
    return rs, need


def nearest_outlet(view, m: int) -> int | None:
    w = view.world
    candidate = (w.stores["type"].to_numpy() == "Outlet") & np.asarray(view.store_open) & ~np.asarray(view.closing_decided)
    return int(np.argmin(np.where(candidate, w.distance_km[m], np.inf))) if candidate.any() else None


def remnant_destination(view, m: int, sku: np.ndarray) -> np.ndarray:
    """[n] where the remnant goes: the outlet if 56 days or fewer are left to the exit and the nearest outlet takes that option,
    else the DC (−1)."""
    w = view.world
    destination = np.full(sku.size, -1, dtype=np.int64)
    o = nearest_outlet(view, m)
    if o is None:
        return destination
    left = w.options["exit_day"].to_numpy()[w.sku_option[sku]] - view.day
    takes = (cell_table(w, o, mainline=False)[sku] >= 0) | (cell_table(w, o)[sku] >= 0)
    destination[(left <= c.REMNANT_OUTLET_DAYS) & takes] = o
    return destination


class Distribute:
    def __init__(self, horizon: int = c.HORIZON, route_threshold: int = c.ROUTE_THRESHOLD):
        self.horizon, self.route_threshold = int(horizon), int(route_threshold)

    def parameters(self) -> dict:
        return {"horizon": self.horizon, "route_threshold": self.route_threshold}

    def _share(self, view, m: int, sku: np.ndarray, units: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(receivers [R], [R, n] units)."""
        rs, need = receiver_need(view, m, sku, self.horizon)
        return rs, greedy(need, units, self.route_threshold)

    def _remnant(self, view, m: int, sku: np.ndarray) -> np.ndarray:
        return remnant_destination(view, m, sku)

    def __call__(self, view, m: int) -> Transfers:
        sku, units, seasonal = _stock(view, m)
        parts = [(m, -1, sku[~seasonal], units[~seasonal])]
        s, a = sku[seasonal], units[seasonal]
        if s.size:
            rs, share = self._share(view, m, s, a)
            left = a - share.sum(axis=0)
            parts += [(m, int(r), s, share[i]) for i, r in enumerate(rs)]
            parts.append((m, self._remnant(view, m, s), s, left))
        return combine(parts)


class DistributeOpt(Distribute):
    """Receivers, outlet and DC chosen by the integer programme. The DC's value is the online channel's remaining demand; goods
    that go to the DC travel back on the weekly lorry and pay no route fee."""

    def parameters(self) -> dict:
        return {"programme": True}

    def __call__(self, view, m: int) -> Transfers:
        w = view.world
        package = c.PACKAGES["medium"]
        sku, units, seasonal = _stock(view, m)
        parts = [(m, -1, sku[~seasonal], units[~seasonal])]
        s, a = sku[seasonal], units[seasonal]
        if s.size:
            n = int(a.max())
            list_price = w.products["list_price"].to_numpy(dtype=float)[s]
            candidate = forecast.candidate_stores(view)
            candidate[m] = False
            destinations = [int(r) for r in np.flatnonzero(candidate)]
            gain = []
            for r in destinations:
                gain.append(self._store_value(view, r, s, list_price, n, view.store_stock + view.in_transit))
            online = int(np.flatnonzero((w.stores["type"] == "Online").to_numpy())[0])
            dc = np.zeros(len(w.cell_option))
            dc[w.cell_online] = view.dc_stock[w.cell_sku[w.cell_online]]
            gain.append(self._store_value(view, online, s, list_price, n, dc))
            destinations.append(-1)
            o = nearest_outlet(view, m)
            if o is not None:
                gain.append(self._outlet_value(view, o, s, list_price, n))
                destinations.append(o)
            gain = np.stack(gain)
            loss = np.where(np.arange(n)[None, None, :] < a[None, :, None], 0.0, np.inf)
            route = np.array([[0.0 if h < 0 else package.carriage_route_try for h in destinations]])
            # picking and wear are the same for every destination and do not enter the decision
            share = optimiser.solve(gain, loss, route, np.zeros(s.size))[0]
            parts += [(m, h, s, share[i]) for i, h in enumerate(destinations)]
            parts.append((m, -1, s, a - share.sum(axis=0)))
        return combine(parts)

    @staticmethod
    def _store_value(view, r: int, sku, list_price, n: int, on_hand) -> np.ndarray:
        w = view.world
        cells = np.flatnonzero((w.cell_store == r) & ~w.cell_outlet_transfer)
        t = cell_table(w, r)[sku]
        has = np.flatnonzero(t >= 0)
        d1, d2 = lifetime_demand(view, cells, view.day, lambda i, k: forecast.ahead(view, cells, i, k))
        place = np.searchsorted(cells, t[has])
        v = np.zeros((sku.size, n))
        v[has] = optimiser.value(list_price[has], d1[place], d2[place], on_hand[t[has]], n)
        return v

    @staticmethod
    def _outlet_value(view, o: int, sku, list_price, n: int) -> np.ndarray:
        """The outlet's plan demand over the 84 days after the exit, at half price."""
        w = view.world
        t = cell_table(w, o, mainline=False)[sku]
        v = np.zeros((sku.size, n))
        exit_ = w.options["exit_day"].to_numpy()[w.sku_option[sku]]
        for k in np.unique(exit_[t >= 0]):
            has = np.flatnonzero((t >= 0) & (exit_ == k))
            demand = forecast.plan_range(w, int(k), int(k) + c.OUTLET_DAYS)[t[has]]
            v[has] = optimiser.value(list_price[has] * (1 - c.OUTLET_RATE), demand, np.zeros(has.size),
                                     view.store_stock[t[has]] + view.in_transit[t[has]], n)
        return v
