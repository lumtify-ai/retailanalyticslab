"""The referee: the oracle's true inputs and the true elasticity (measurement only; spec §0/12,
§4.1–4.2).

This module is on the measurement side (`tests/test_leak.py` `MEASURE_MODULES`): in the case only this
module and `simulation` touch the world's hidden fields (AST lock: the other measurement modules do not
read them either). The hidden fields are the generator's own, behind the engine's `World.native` door:
`lam` (the daily demand rate, `lam.gun(day)` and `lam.gun_sayisi` in the generator's names) and
`esneklik_hucre` (the cell elasticity); the names are the generator's (Turkish) API, read here only
(`_rate`, `_cell_elasticity`). The decision modules do not import this; the oracle's inputs are given to
the policy as a constructor argument, as arrays (`policy.OracleInput`).

**Oracle input** (`oracle_input(w, test_idx, horizon)`). Cells: the test options' cells, outlet transfer
excluded (the set of `Forecaster.cells`; ONL included), in increasing world cell index. Days: `horizon`
(by default from the test options' earliest free decision window to the day before the latest exit,
`[min window, max exit)`). `base[u, j] = λ(day_u)[cell_j]`: the λ of the engine's demand draw, at list
price, before the price multiplier (engine/dongu.py step 13: demand = Poisson(λ · (1 − max(md,
promotion))^(−ε))); rounded to float32. `eps` = the engine's cell ε. The input does not change with the
path (the paths only change the customer flow; spec §4.4).

**True elasticity** (`true_eps(w, sales, season)`). The cell ε of the test options' (if no season, both
test seasons') Collection options, weighted by the units of the positive sales rows in the markdown
period (`markdown_day ≤ day < exit_day`): `Σ units · ε_cell ÷ Σ units`, per category and `"*"` (all). A
sales row is mapped to its (store, product) cell; a row with no cell in the world is an error. A
category without sales is not in the dict.
"""

import numpy as np
import pandas as pd

from markdown_calendar import constants, ordering, source
from markdown_calendar.policy import OracleInput

_DAY_ZERO = pd.Timestamp(constants.DAY_ZERO)


def _rate(w):
    """The generator's daily demand rate (`World.native.lam`: `gun(day)` → [C], `gun_sayisi` days)."""
    return w.native.lam


def _cell_elasticity(w) -> np.ndarray:
    """The generator's cell elasticity (`World.native.esneklik_hucre`, [C])."""
    return np.asarray(w.native.esneklik_hucre, dtype=float)


def oracle_cells(w, test_idx) -> np.ndarray:
    """The test options' cells outside the outlet transfer (increasing world cell index)."""
    co = np.asarray(w.cell_option, dtype=np.int64)
    outlet = np.asarray(w.cell_outlet_transfer, dtype=bool)
    return np.flatnonzero(np.isin(co, np.asarray(test_idx, dtype=np.int64)) & ~outlet)


def default_horizon(w, test_idx) -> np.ndarray:
    """The day indexes `[min free decision window, max exit)`."""
    idx = np.asarray(test_idx, dtype=np.int64)
    window = source.decision_window(w.options, idx, "free")
    exit_ = w.options["exit_day"].to_numpy(dtype=np.int64)[idx]
    return np.arange(int(window.min()), int(exit_.max()), dtype=np.int64)


def oracle_input(w, test_idx, horizon=None) -> OracleInput:
    """The oracle's true input (module note): cell-day λ (float32) and the cell ε."""
    idx = np.unique(np.asarray(test_idx, dtype=np.int64))
    cell = oracle_cells(w, idx)
    days = default_horizon(w, idx) if horizon is None else np.asarray(horizon, dtype=np.int64)
    lam = _rate(w)
    if len(days) and (days.min() < 0 or days.max() >= lam.gun_sayisi):
        raise ValueError(f"the horizon is outside the world's day range: [{days.min()}, {days.max()}]")
    base = np.empty((len(days), len(cell)), dtype=np.float32)
    for u, d in enumerate(days):
        base[u] = lam.gun(int(d))[cell]
    eps = _cell_elasticity(w)[cell]
    return OracleInput(cell=cell, days=days, base=base, eps=eps)


def _find_cell(w, store_id: pd.Series, product_id: pd.Series) -> np.ndarray:
    """(store_id, product_id) → world cell index (−1 if none)."""
    S = len(w.products)
    m = pd.Index(w.stores["store_id"].astype(str)).get_indexer(store_id.astype(str))
    s = pd.Index(w.products["product_id"].astype(str)).get_indexer(product_id.astype(str))
    key = np.asarray(w.cell_store, dtype=np.int64) * S + np.asarray(w.cell_sku, dtype=np.int64)
    order = np.argsort(key, kind="stable")
    ordered = key[order]
    k = np.where((m >= 0) & (s >= 0), m.astype(np.int64) * S + s, -1)
    i = np.minimum(np.searchsorted(ordered, k), len(ordered) - 1)
    return np.where((k >= 0) & (ordered[i] == k), order[i], -1)


def true_eps(w, sales: pd.DataFrame, season: str | None = None) -> dict[str, float]:
    """The sales-weighted true cell ε, per category and `"*"` (module note). `sales`: at least `date,
    store_id, product_id, units`."""
    seasons = constants.TEST_SEASONS if season is None else (season,)
    opt = w.options
    test = source.season_options(opt, seasons)
    chosen = np.zeros(len(opt), dtype=bool)
    chosen[test] = True
    sku_o = np.asarray(w.sku_option, dtype=np.int64)
    s = pd.Index(w.products["product_id"].astype(str)).get_indexer(sales["product_id"].astype(str))
    o = np.where(s >= 0, sku_o[np.maximum(s, 0)], -1)
    day = ((pd.to_datetime(sales["date"]) - _DAY_ZERO).dt.days).to_numpy(dtype=np.int64)
    units = sales["units"].to_numpy(dtype=np.int64)
    oo = np.maximum(o, 0)
    markdown = opt["markdown_day"].to_numpy(dtype=np.int64)[oo]
    exit_ = opt["exit_day"].to_numpy(dtype=np.int64)[oo]
    m = (o >= 0) & chosen[oo] & (units > 0) & (day >= markdown) & (day < exit_)
    if not m.any():
        return {}
    pick = sales[m]
    cell = _find_cell(w, pick["store_id"], pick["product_id"])
    if (cell < 0).any():
        raise ValueError(f"true_eps: {int((cell < 0).sum())} sales rows with no cell in the world")
    a = units[m].astype(float)
    eps = _cell_elasticity(w)[cell]
    category = opt["category"].astype(str).to_numpy()[o[m]]
    t = pd.DataFrame({"category": category, "ae": a * eps, "a": a}).groupby("category", sort=True)[["ae", "a"]].sum()
    r = {str(k): float(v.ae / v.a) for k, v in t.iterrows()}
    result = {k: r[k] for k in ordering.sort_values(r, "category")}       # the Turkish category order
    result["*"] = float((a * eps).sum() / a.sum())
    return result
