"""Early demand (corrected for censoring) and the learning table: the first 6 weeks of past
seasons.

Rule: this module does not touch the hidden truth (`perakende_veri`), the engine
(`initial_allocation.engine`) or the referee; it reads the published tables (`source`) and the
world's public fields (`options`, `products`, `stores`, `seasons`, `calendar`, `initial_buy`, the
cell arrays).

**Early window** (spec §0/11). For each (physical store, option) it starts at the option's
first initial-allocation arrival at that store (`first_arrivals`), runs for `EARLY_DAYS` (42)
days and is cut at the season's early cutoff (`source.early_cutoff`, inclusive): the window is
`[arrival, min(arrival + 42, cutoff + 1))`. A cell that arrives after the cutoff has an empty
window. In v4 the initial allocation arrives on launch day or later (at most 17 days later in
the published data), and there is one arrival day.

**Censoring correction** (Ruling R3: the in-stock-day rate of sale, not the shared Simple).
Per SKU cell, with `L` window days, gross sales `s` in the window and `f` in-stock days (the
definition of `source.daily_matrices`: shelf before sales > 0; a sold-out day counts as in
stock):

    f >= 3       demand = s / f × L
    f = 1, 2     demand = s           (a rate from too few days: taken as it is)
    f = 0        the cell is left out (no information; its sales show in `sales`)

An option's demand is the sum over the SKUs not left out. A result row's `in_stock_days` is
the number of window days with at least one size in stock; if 0 the row stays, `demand` is
NaN. The cost: the demand of a size never in stock is missing from the option total (rare,
since the initial allocation sends every size in packs), and a sold-out day counts as fully
in stock (no conditional correction as in Simple).

**Learning table** (`learning_table`). The options of the `LINE` seasons closed on the
decision day (`closed_seasons`); the matrices are built with `end = decision_day` and the
tables are first narrowed to these options' SKUs (`narrow`; the stock build is per cell, so
the result in those cells is the same, tested). Only arrivals before the decision day count.

Ported from the Turkish `allocation/ogrenme.py`. Every axis here is an integer index (store,
option, cell, day); the only labels are season codes, which are the same in both editions.
"""

from collections.abc import Mapping

import numpy as np
import pandas as pd

from initial_allocation import constants, source

EARLY_COLUMNS = ("option", "store", "sales", "in_stock_days", "demand")
ATTRIBUTES = ("category", "subcategory", "price_segment", "fit", "fabric", "colour", "pattern",
              "gender", "wave", "list_price", "season_code")
MIN_IN_STOCK_DAYS = 3       # with fewer in-stock days the sales are taken as they are
# The movement tables that carry `product_id`: learning narrows them to the option set
MOVEMENT_TABLES = ("sales", "stock", "shipment", "dc_stock", "purchase_order")
INITIAL_ALLOCATION = "initial_allocation"    # the shipment type (glossary values.tsv, shipment_type)


def _day0(w) -> pd.Timestamp:
    return pd.Timestamp(w.calendar["date"].iloc[0]).normalize()


# ---------------------------------------------------------------------------
# First arrivals
# ---------------------------------------------------------------------------


def first_arrivals(tables: Mapping[str, pd.DataFrame], w) -> dict[tuple[int, int], int]:
    """(store index, option index) -> first arrival day (world day index, 0 = the first day of
    `calendar`), from the `initial_allocation` rows of `shipment`. A row without an arrival and a
    store / product outside the world's universe drop; the earliest arrival among the option's
    SKUs is taken."""
    s = tables["shipment"]
    s = s[(s["type"] == INITIAL_ALLOCATION).fillna(False).to_numpy(dtype=bool)
          & s["arrival_date"].notna().to_numpy()]
    m = pd.Index(w.stores["store_id"].astype(str)).get_indexer(s["destination"].astype(str))
    sku = pd.Index(w.products["product_id"].astype(str)).get_indexer(s["product_id"].astype(str))
    found = (m >= 0) & (sku >= 0)
    day = (pd.to_datetime(s["arrival_date"]).dt.normalize() - _day0(w)).dt.days.to_numpy()
    df = pd.DataFrame({"m": m[found], "o": np.asarray(w.sku_option)[sku[found]], "g": day[found]})
    first = df.groupby(["m", "o"])["g"].min()
    return {(int(mi), int(oi)): int(g) for (mi, oi), g in first.items()}


# ---------------------------------------------------------------------------
# Early demand
# ---------------------------------------------------------------------------


def _empty_early() -> pd.DataFrame:
    return pd.DataFrame({"option": np.array([], np.int64), "store": np.array([], np.int64),
                         "sales": np.array([], np.int64), "in_stock_days": np.array([], np.int64),
                         "demand": np.array([], np.float64)})


def early_demand(sales: np.ndarray, in_stock: np.ndarray, cmap: source.CellMap, w,
                 options: np.ndarray, first_arrival: Mapping[tuple[int, int], int]) -> pd.DataFrame:
    """The early window of every (physical store, option) pair of `options` (module note).

    sales, in_stock  the `[day, C]` matrices of `source.daily_matrices` (day 0 = the start of
                     `calendar`); they must cover every non-empty window, else `ValueError`
    first_arrival    (m, o) -> arrival day (`first_arrivals`); a store without the pair is not
                     a candidate

    Returns `EARLY_COLUMNS`; `option`, `store` are indexes; in `option`, `store` order."""
    options = np.asarray(options, dtype=np.int64)
    O = len(cmap.option_line)
    chosen = np.zeros(O, dtype=bool)
    chosen[options] = True
    pairs = sorted((int(m), int(o)) for (m, o) in first_arrival
                   if chosen[o] and cmap.store_physical[m])
    if not pairs:
        return _empty_early()
    cm = np.array([m for m, _ in pairs], dtype=np.int64)
    co = np.array([o for _, o in pairs], dtype=np.int64)
    start = np.array([first_arrival[c] for c in pairs], dtype=np.int64)
    if (start < 0).any():
        raise ValueError("a first arrival before the world calendar")
    day0 = _day0(w)
    cutoff = {sz: (source.early_cutoff(w, sz) - day0).days for sz in np.unique(cmap.option_season[co])}
    last = np.minimum(start + constants.EARLY_DAYS, np.array([cutoff[sz] for sz in cmap.option_season[co]]) + 1)
    last = np.maximum(last, start)
    window = last - start
    n = sales.shape[0]
    if ((window > 0) & (last > n)).any():
        raise ValueError(f"the matrices ({n} days) do not cover the early windows (latest {int(last.max())})")

    # cells -> pair (sorted key: m × O + o)
    key = cm * O + co
    cell = np.flatnonzero(chosen[cmap.cell_option] & cmap.store_physical[cmap.cell_store])
    ck = cmap.cell_store[cell] * O + cmap.cell_option[cell]
    j = np.searchsorted(key, ck)
    found = j < len(key)
    found[found] = key[j[found]] == ck[found]
    cell, j = cell[found], j[found]

    # window days [k, EARLY_DAYS]
    days = start[j][:, None] + np.arange(constants.EARLY_DAYS)
    inside = days < last[j][:, None]
    days = np.where(inside, days, 0)
    if n == 0:
        inside[:] = False
        s = np.zeros(inside.shape, dtype=np.int64)
        f = inside.copy()
    else:
        s = np.where(inside, sales[days, cell[:, None]], 0).astype(np.int64)
        f = inside & in_stock[days, cell[:, None]]

    sku_sales = s.sum(axis=1)
    sku_in_stock = f.sum(axis=1)
    L = window[j]
    rate = np.divide(sku_sales * L, sku_in_stock, out=np.zeros(len(j)), where=sku_in_stock > 0)
    sku_demand = np.where(sku_in_stock >= MIN_IN_STOCK_DAYS, rate, sku_sales.astype(np.float64))
    entered = sku_in_stock > 0

    P = len(pairs)
    total_sales = np.bincount(j, weights=sku_sales, minlength=P).astype(np.int64)
    total_demand = np.bincount(j[entered], weights=sku_demand[entered], minlength=P)
    day_in_stock = np.zeros((P, constants.EARLY_DAYS), dtype=np.int64)
    np.add.at(day_in_stock, j, f)
    in_stock_days = (day_in_stock > 0).sum(axis=1).astype(np.int64)
    demand = np.where(in_stock_days > 0, total_demand, np.nan)

    df = pd.DataFrame({"option": co, "store": cm, "sales": total_sales, "in_stock_days": in_stock_days,
                       "demand": demand})
    return df.sort_values(["option", "store"], ignore_index=True)


# ---------------------------------------------------------------------------
# Learning table
# ---------------------------------------------------------------------------


def closed_seasons(w, tables: Mapping[str, pd.DataFrame], decision_day: pd.Timestamp) -> list[str]:
    """The seasons closed on the decision day and fully inside the published data (in launch
    order).

    The definition of the shared `prepare.closed_seasons`, from the world's `seasons` field: the
    latest exit of the waves `< decision_day` (an exit exactly on the decision day counts, to be
    safe, as not closed) and the earliest launch `>=` the first day of the stock snapshots (a
    season cut in half at the start of the window, AW22 in v4, does not enter)."""
    first = tables["stock"]["date"].min()
    if pd.isna(first):
        return []
    s = w.seasons.assign(season_code=w.seasons["season_code"].astype(str)).groupby("season_code").agg(
        launch=("launch_date", "min"), exit=("exit_date", "max")).sort_values("launch")
    decision = pd.Timestamp(decision_day).normalize()
    keep = (s["exit"] < decision) & (s["launch"] >= pd.Timestamp(first).normalize())
    return s.index[keep.to_numpy()].tolist()


def narrow(tables: Mapping[str, pd.DataFrame], w, options: np.ndarray) -> dict[str, pd.DataFrame]:
    """Narrows the movement tables (`MOVEMENT_TABLES`) to the SKUs of `options`; the other tables
    as they are. The stock build is per cell, so `daily_matrices` is the same in the cells of
    the narrowed options; the other cells stay empty."""
    sku = np.isin(np.asarray(w.sku_option), np.asarray(options, dtype=np.int64))
    products = pd.Index(w.products["product_id"].astype(str).to_numpy()[sku])
    narrowed = dict(tables)
    for name in MOVEMENT_TABLES:
        if name in narrowed:
            t = narrowed[name]
            # on a categorical column (a DuckDB ENUM) `isin` looks at the categories; casting to
            # text is slow on millions of rows
            narrowed[name] = t[t["product_id"].isin(products).to_numpy(dtype=bool)].reset_index(drop=True)
    return narrowed


def option_attributes(w, options: np.ndarray) -> pd.DataFrame:
    """The public attributes (`ATTRIBUTES`) of `options` + `initial_buy`; the row order is that
    of `options`, the index 0..n-1. Text columns `str`, `wave` int (continuity goods 0)."""
    options = np.asarray(options, dtype=np.int64)
    o = w.options.iloc[options].reset_index(drop=True)
    df = pd.DataFrame(index=pd.RangeIndex(len(options)))
    for c in ATTRIBUTES:
        if c == "wave":
            df[c] = o[c].fillna(0).to_numpy().astype(np.int64)
        elif c == "list_price":
            df[c] = o[c].to_numpy(dtype=np.float64)
        else:
            df[c] = o[c].astype(str).to_numpy()
    df["initial_buy"] = np.asarray(w.initial_buy)[options]
    return df


def learning_table(tables: Mapping[str, pd.DataFrame], w, decision_day: pd.Timestamp) -> pd.DataFrame:
    """The early demand of the `LINE` seasons closed on the decision day + option attributes.

    Columns: `EARLY_COLUMNS`, `ATTRIBUTES`, `initial_buy`; in `option`, `store` order. Only
    information from before the decision day: the matrices with `end = decision_day`, the
    arrivals `< decision_day`. `tables` must be the full tables (`daily_matrices` wants the
    Monday snapshot after the decision day; the windows of closed seasons end long before
    anyway). A FULL call is a single `daily_matrices` call: call it once per learning job."""
    decision = pd.Timestamp(decision_day).normalize()
    seasons = closed_seasons(w, tables, decision)
    o = w.options
    chosen = np.flatnonzero((o["line"].astype(str) == constants.LINE).to_numpy()
                            & o["season_code"].astype(str).isin(seasons).to_numpy()).astype(np.int64)
    if chosen.size == 0:
        et = _empty_early()
    else:
        narrowed = narrow(tables, w, chosen)
        sales, in_stock = source.daily_matrices(narrowed, w, decision)
        sh = narrowed["shipment"]
        arrival = first_arrivals(
            {"shipment": sh[(sh["arrival_date"] < decision).fillna(False).to_numpy(dtype=bool)]}, w)
        et = early_demand(sales, in_stock, source.build_map(w), w, chosen, arrival)
        del sales, in_stock
    attrs = option_attributes(w, et["option"].to_numpy())
    return pd.concat([et, attrs], axis=1)
