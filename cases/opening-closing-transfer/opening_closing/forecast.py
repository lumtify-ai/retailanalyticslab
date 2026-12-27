"""The demand forecast on the decision morning. Only the open fields of the view are read: sales, days on the shelf, the plan.

    rate      an option's daily sales in one store, counted over the days it was on the shelf only
    ahead     rate × the growth the plan foresees for that option
    similar   the open store that looks most like the new store
    need      the new store's need: the similar store's rate, scaled by the plan ratio of the two stores
"""

from functools import lru_cache

import numpy as np
import pandas as pd

from opening_closing import constants as c


@lru_cache(maxsize=32)
def plan_range(w, start: int, end: int) -> np.ndarray:
    """[cell] the plan's demand over [start, end) (0 for an empty range; read-only). One decision asks for the same range for
    every store."""
    p = w.forward_plan(start, end - start) if end > start else np.zeros(len(w.cell_option))
    p.setflags(write=False)
    return p


def _sum_by_option(w, cells, values) -> np.ndarray:
    return np.bincount(w.cell_option[cells], weights=values, minlength=len(w.options))


def exposure(view, cells) -> np.ndarray:
    """[option] the days an option spent on the shelf in the last 28 days, in `cells` (one store); sizes weighted by the chain's
    size share (if only S was on the shelf, S's share)."""
    w, d = view.world, view.day
    in_stock = view.in_stock_history[max(d - c.RATE_WINDOW, 0):d, cells].sum(axis=0)
    return _sum_by_option(w, cells, in_stock * w.sku_size_share[w.cell_sku[cells]])


def rate(view, cells) -> tuple[np.ndarray, np.ndarray]:
    """`cells` (one store's) → ([option] daily rate, [option] whether it is known). Not known: fewer than 7 days on the shelf, or an
    option younger than 14 days."""
    w = view.world
    m = exposure(view, cells)
    sales = _sum_by_option(w, cells, view.sales_28[cells])
    age = view.day - w.options["launch_day"].to_numpy()
    known = (m >= c.MIN_EXPOSURE_DAYS) & (age >= c.MIN_AGE_DAYS)
    return np.divide(sales, m, out=np.zeros(len(m)), where=known), known


def ahead(view, cells, start: int, end: int) -> np.ndarray:
    """[len(cells)] the expected sales of one store's cells over [start, end): rate × 28 × (the plan of the range ÷ the plan of the
    last 28 days). For an option whose rate is not known, or with no past plan, the plan itself."""
    w, d = view.world, view.day
    option, share = w.cell_option[cells], w.sku_size_share[w.cell_sku[cells]]
    v, known = rate(view, cells)
    future = plan_range(w, start, end)[cells]
    future_o = _sum_by_option(w, cells, future)
    past_o = _sum_by_option(w, cells, plan_range(w, d - c.RATE_WINDOW, d)[cells])
    usable = known & (past_o > 0)
    units_o = np.divide(v * c.RATE_WINDOW * future_o, past_o, out=np.zeros(len(v)), where=usable)
    return np.where(usable[option], units_o[option] * share, future)


def candidate_stores(view) -> np.ndarray:
    """[store] mainline stores (mall or high street), open today, with no closure decided."""
    kind = view.world.stores["type"].to_numpy()
    return np.isin(kind, ["Mall", "High Street"]) & np.asarray(view.store_open) & ~np.asarray(view.closing_decided)


def similar(view, m: int) -> int:
    """The nearest store of the same type, open for at least 180 days, whose floor area is within ±25%; if there is none, the store
    of the same type whose floor area is closest."""
    w = view.world
    stores = w.stores
    kind, area = stores["type"].to_numpy(), stores["area_sqm"].to_numpy(dtype=float)
    open_days = (pd.Timestamp(view.date) - stores["opening_date"]).dt.days.to_numpy()
    candidate = candidate_stores(view) & (kind == kind[m]) & (open_days >= c.SIMILAR_MIN_OPEN_DAYS)
    candidate[m] = False
    if not candidate.any():
        raise ValueError(f"{stores['store_id'].iloc[m]}: no candidate for a similar store")
    gap = np.abs(area / area[m] - 1.0)
    close = candidate & (gap <= c.SIMILAR_AREA)
    if close.any():
        return int(np.argmin(np.where(close, w.distance_km[m], np.inf)))
    return int(np.argmin(np.where(candidate, gap, np.inf)))


def opening_day(w, m: int) -> int:
    return int((pd.Timestamp(w.stores["opening_date"].iloc[m]) - pd.Timestamp(w.calendar["date"].iloc[0])).days)


def closing_day(w, m: int) -> int:
    return int((pd.Timestamp(w.stores["closing_date"].iloc[m]) - pd.Timestamp(w.calendar["date"].iloc[0])).days)


def opening_cells(w, m: int, day: int | None = None) -> np.ndarray:
    """The cells of the new store that the opening transfer fills (the same as Lumoda's): options whose window is open on the
    opening day, that are not an outlet transfer, and whose launch was before the opening (and before `day`)."""
    a = opening_day(w, m)
    launch = w.options["launch_day"].to_numpy()[w.cell_option]
    return np.flatnonzero((w.cell_store == m) & ~w.cell_online & ~w.cell_outlet_transfer
                          & (w.cell_open <= a) & (a < w.cell_close) & (launch < a)
                          & (launch < (a if day is None else day)))


def need(view, m: int, cells, start: int, end: int) -> np.ndarray:
    """[len(cells)] the new store's need over [start, end): the similar store's option rate × 28 × (the new store's plan over the
    range ÷ the similar store's plan over the last 28 days), spread over sizes by the chain's size share. For an option the similar
    store does not carry, or whose rate is not known, the plan itself."""
    w, d = view.world, view.day
    b = np.flatnonzero((w.cell_store == similar(view, m)) & ~w.cell_outlet_transfer)
    v, known = rate(view, b)
    future = plan_range(w, start, end)[cells]
    future_o = _sum_by_option(w, cells, future)
    past_o = _sum_by_option(w, b, plan_range(w, d - c.RATE_WINDOW, d)[b])
    usable = known & (past_o > 0)
    units_o = np.divide(v * c.RATE_WINDOW * future_o, past_o, out=np.zeros(len(v)), where=usable)
    option = w.cell_option[cells]
    return np.where(usable[option], units_o[option] * w.sku_size_share[w.cell_sku[cells]], future)
