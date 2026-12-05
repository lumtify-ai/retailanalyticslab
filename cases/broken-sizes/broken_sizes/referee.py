"""Referee: the oracle input (spec §0, the `oracle` row of R8, R22). A measurement module: the only module that
touches the hidden truth.

    oracle_input(w, lumoda_run, g, cells, returns_store) -> DataFrame
        [store_id, product_id, mu_full, mu_markdown, price_full, price_markdown]     (`forecast.COLUMNS`)

The output's schema and meaning are those of `forecast.horizon_demand(g, lt)`, so the optimisation (`model`)
can take either; the difference is where the input comes from: the forecast is built from open information,
the oracle knows the world's **true demand and the realised price path** (R22). The gap between `opt` and
`oracle` is "the value of knowing demand and the price path". The decision modules do not import this module
(`tests/test_leak.py`).

**Cells.** `cells` [store_id, product_id] is the cell set `forecast.horizon_demand(g, lt)` produces for the
same `g`; the caller gives it, it is not derived again here: both inputs cover the same cells and the row
order is `cells`'. The cells must be physical (Mall / High Street) and outside the outlet flow, because only
the mainline price lane is read; a cell with no counterpart in the world or not physical is a `ValueError`.

**Horizon.** Phase 1 `[decision + ARRIVAL_DAYS, markdown)`, phase 2 `[markdown, exit)` (as in the forecast).
The day index is `constants.day_index` (the generator's `gun_indisi`).

**Demand.** The expectation of the engine's demand draw (engine/dongu.py steps 12-13): per cell-day

    λ_day = lam.gun(d)[cell] · (1 − rate)^(−ε_cell),        rate = max(markdown, promotion)

the engine's definition of `oran_talep`; `markdown` the recorded mainline state, `promotion` the world's
promotion calendar (`kampanya_takvimi(d)[store, option]`; the forecast builds the same calendar from the open
`promotion` table, R33). `mu_full`, `mu_markdown` are the phases' Σ λ_day: a Poisson mean, independent of
stock (the same contract as the forecast).

**Price path.** The markdown hook returns the whole `[O, 3]` state on every call and the engine keeps it until
the next call (`z.fiyat_orani`); the call days are every Monday and the markdown days of the seasonal options.
So a day's state is the `Schedule.markdown_on` record of the last call day up to and including that day (a
call day without a record = the zero state, the decision the replay applies). Lane 0 (mainline) is read.

**Prices.** The phase's daily unit price `list · (1 − rate)`; the phase price is its average weighted by the
day's expected demand (demand rises when the price falls, discounted days weigh more); if the phase's total
demand is zero the unweighted day mean, if the phase is empty the list price. Then the net price with the same
returns share as the forecast: `× (1 − returns_store)` (the caller gives `Learnt.returns["store"]`). **No
transaction discount**: the engine's random transaction discount (up to 30% on a full-price day) is not
modelled in the oracle, the `(1 − transaction)` factor of the forecast's `price_full` is not here; so the
oracle's `price_full` is a little higher than the forecast's.

`lumoda_run` is the path's Lumoda run (`engine.Run` / `RunRecord`; `engine.schedule(run, w)` builds a
`Schedule` from the recorded markdown decisions); an `engine.Schedule` can be given directly.

The hidden fields are the generator's own, behind the engine's `World.native` door (`_rate`,
`_cell_elasticity`, `_promotion_calendar`).
"""

import numpy as np
import pandas as pd
from initial_allocation import engine

from broken_sizes import constants, forecast
from broken_sizes.source import DecisionInput

MAINLINE = 0          # the physical cells' price lane (engine/satis.py `hat_indisi`)


def _rate(w):
    """The generator's daily demand rate (`World.native.lam`: `gun(day)` → [C], `gun_sayisi` days)."""
    return w.native.lam


def _cell_elasticity(w) -> np.ndarray:
    """The generator's cell elasticity (`World.native.esneklik_hucre`, [C])."""
    return np.asarray(w.native.esneklik_hucre, dtype=float)


def _promotion_calendar(w, d: int) -> np.ndarray:
    """The world's promotion rate on day `d` ([store, option]; `World.native.kampanya_takvimi`)."""
    return w.native.kampanya_takvimi(d)


def _find_cell(w, store_id: pd.Series, product_id: pd.Series) -> np.ndarray:
    """(store_id, product_id) → the world's cell index (−1 if none)."""
    S = len(w.products)
    m = pd.Index(w.stores["store_id"].astype(str)).get_indexer(store_id.astype(str))
    s = pd.Index(w.products["product_id"].astype(str)).get_indexer(product_id.astype(str))
    key = np.asarray(w.cell_store, dtype=np.int64) * S + np.asarray(w.cell_sku, dtype=np.int64)
    order = np.argsort(key, kind="stable")
    ordered = key[order]
    k = np.where((m >= 0) & (s >= 0), m.astype(np.int64) * S + s, -1)
    i = np.minimum(np.searchsorted(ordered, k), len(ordered) - 1)
    return np.where((k >= 0) & (ordered[i] == k), order[i], -1)


def _call_day(w) -> np.ndarray:
    """For every world day the markdown hook's last call day up to and including it (call days: Mondays and
    the markdown days of the seasonal options; engine/dongu.py step 9 and `indirim_gunleri`). −1 before the
    first call."""
    weekday = pd.DatetimeIndex(w.calendar["date"]).dayofweek.to_numpy()
    days = np.arange(len(weekday))
    monday = days - weekday
    opt = w.options
    markdown = np.unique(opt["markdown_day"].to_numpy(dtype=np.int64)[opt["seasonal"].to_numpy(dtype=bool)])
    k = np.searchsorted(markdown, days, side="right") - 1
    last_markdown = np.where(k >= 0, markdown[np.maximum(k, 0)], -1)
    return np.maximum(monday, last_markdown)


def _empty() -> pd.DataFrame:
    return pd.DataFrame({"store_id": pd.Series(dtype=object), "product_id": pd.Series(dtype=object),
                         "mu_full": pd.Series(dtype=float), "mu_markdown": pd.Series(dtype=float),
                         "price_full": pd.Series(dtype=float), "price_markdown": pd.Series(dtype=float)})[forecast.COLUMNS]


def oracle_input(w, lumoda_run, g: DecisionInput, cells: pd.DataFrame, returns_store: float) -> pd.DataFrame:
    """The oracle's horizon demand and net prices (module note). `cells`: the cells of
    `forecast.horizon_demand(g, lt)` [store_id, product_id]; the output in this order."""
    if cells.empty:
        return _empty()
    cell = _find_cell(w, cells["store_id"], cells["product_id"])
    if (cell < 0).any():
        raise ValueError(f"oracle_input: {int((cell < 0).sum())} cells without a cell in the world")
    type_ = w.stores["type"].astype(str).to_numpy()[np.asarray(w.cell_store)[cell]]
    if (~np.isin(type_, constants.PHYSICAL_TYPES) | np.asarray(w.cell_outlet_transfer, dtype=bool)[cell]).any():
        raise ValueError("oracle_input: the cells must be physical (Mall / High Street) and outside the outlet flow")

    sc = lumoda_run if isinstance(lumoda_run, engine.Schedule) else engine.schedule(lumoda_run, w)
    lam = _rate(w)
    phase1 = np.arange(constants.day_index(g.decision) + constants.ARRIVAL_DAYS, constants.day_index(g.markdown))
    phase2 = np.arange(constants.day_index(g.markdown), constants.day_index(g.exit))
    days = np.concatenate([phase1, phase2])
    if len(days) and (days.min() < 0 or days.max() >= min(lam.gun_sayisi, len(w.calendar))):
        raise ValueError(f"oracle_input: the horizon is outside the world's days: [{days.min()}, {days.max()}]")

    co = np.asarray(w.cell_option, dtype=np.int64)[cell]
    cs = np.asarray(w.cell_store, dtype=np.int64)[cell]
    eps = _cell_elasticity(w)[cell]
    list_price = w.products["list_price"].to_numpy(dtype=float)[np.asarray(w.cell_sku, dtype=np.int64)[cell]]
    call = _call_day(w)
    states: dict[int, np.ndarray] = {}

    def rate(d: int) -> np.ndarray:
        c = int(call[d])
        if c not in states:
            states[c] = sc.markdown_on(c) if c >= 0 else np.zeros((sc.option_count, 3))
        return np.maximum(states[c][co, MAINLINE], _promotion_calendar(w, d)[cs, co])

    def phase(day_list: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(Σ demand, the demand-weighted mean unit price) per cell; before the returns share."""
        n = len(cell)
        if len(day_list) == 0:
            return np.zeros(n), list_price.copy()
        demand, value, price_total = np.zeros(n), np.zeros(n), np.zeros(n)
        for d in day_list:
            r = rate(int(d))
            price = list_price * (1.0 - r)
            t = lam.gun(int(d))[cell] * np.power(1.0 - r, -eps)
            demand += t
            value += t * price
            price_total += price
        mean = np.where(demand > 0, value / np.where(demand > 0, demand, 1.0), price_total / len(day_list))
        return demand, mean

    mu_full, price_full = phase(phase1)
    mu_markdown, price_markdown = phase(phase2)
    net = 1.0 - float(returns_store)
    return pd.DataFrame({"store_id": cells["store_id"].to_numpy(), "product_id": cells["product_id"].to_numpy(),
                         "mu_full": mu_full, "mu_markdown": mu_markdown,
                         "price_full": price_full * net, "price_markdown": price_markdown * net})[forecast.COLUMNS]
