"""Evaluation: the only module that compares the estimate with the hidden truth (referee) (spec §4.8).

The comparison with the hidden truth is here alone, but the module does NOT import
`referee`: its functions take the referee table as a parameter
(`referee.read()["unmet_demand"]`, which the case's report reads); so the module
imports without `perakende_veri` installed (`tests/test_leak.py` locks that no module
of the package imports `referee`). Nothing flows back from here to the estimators
(R15): a metric is a reading, not a tuning knob.

Comparison rule: the estimate is the `lost_sales` (or `lost_sales_plain`) column of
the lost-sales table; the truth is the referee's `unmet_demand`. A cell-day not in
the referee had no unmet demand in truth and counts as 0 (`match`).

    wape  = Σ|t − g| / Σ g
    bias  = Σ(t − g) / Σ g          (> 0: overestimate)

t and g are first summed to `level` (e.g. store × option × week), then the difference
is taken. At the total level (`level = []`) WAPE = |bias|; at a finer level the spread
over rows is penalised too.

Breakdowns (`breakdowns`), each at store × option × week level:

    day_state  out_of_stock / sold_out (the row's own state)
    line       the product's line
    duration   for (store, SKU), consecutive calendar days in `matched` form a run;
               run length <= 3 -> "short", otherwise "long"; every row takes its run's
               label
    hit        an observable criterion: seasonal options only (season_code <>
               'CONTINUITY'); STR = Σ net sales (clean_sales, all channels, the whole
               window) ÷ Σ delivered supplier order units; within each season_code an
               option whose STR is in the top tenth is "hit", the rest (continuity and
               undelivered included) "other"
    channel    "online" (store_id = ONL) / "store"
"""

import duckdb
import numpy as np
import pandas as pd

from retail_analytics import source

SHORT_RUN = 3            # <= this many consecutive days: a short stock-out
HIT_QUANTILE = 0.9       # STR at or above this quantile: hit
BREAKDOWNS = ("day_state", "line", "duration", "hit", "channel")
_REFEREE_COLUMNS = ["unmet_demand", "substituted", "permanent_loss"]
_KEY = ["date", "store_id", "product_id"]


# ------------------------------------------------------------- helpers

def _categorical(series: pd.Series) -> pd.Series:
    return series if isinstance(series.dtype, pd.CategoricalDtype) else series.astype("category")


def _universe(*series: pd.Series) -> pd.Index:
    """The union of the series' values (as text); category universes may differ."""
    universe = None
    for s in series:
        k = _categorical(s).cat.categories.astype(str)
        universe = k if universe is None else universe.union(k)
    return universe


def _codes(series: pd.Series, universe: pd.Index) -> np.ndarray:
    """The position in `universe` of every row of the series (int64)."""
    cat = _categorical(series)
    lookup = universe.get_indexer(cat.cat.categories.astype(str))
    code = cat.cat.codes.to_numpy()
    if (code < 0).any():
        raise ValueError(f"{series.name}: empty key")
    return lookup[code].astype(np.int64)


def _day_numbers(dates: pd.Series) -> np.ndarray:
    return dates.to_numpy().astype("datetime64[D]").astype(np.int64)


def _key_array(df: pd.DataFrame, sev: pd.Index, pev: pd.Index) -> np.ndarray:
    """(date, store_id, product_id) -> one int64 key; independent of category universes."""
    return ((_day_numbers(df["date"]) * len(sev) + _codes(df["store_id"], sev)) * len(pev)
            + _codes(df["product_id"], pev))


def _keys(*frames: pd.DataFrame) -> list[np.ndarray]:
    sev = _universe(*(c["store_id"] for c in frames))
    pev = _universe(*(c["product_id"] for c in frames))
    return [_key_array(c, sev, pev) for c in frames]


def _week(dates: pd.Series) -> pd.Series:
    """The Monday of the week."""
    return (dates - pd.to_timedelta(dates.dt.dayofweek, unit="D")).dt.normalize()


def _label(coded: pd.Series, small: pd.Series) -> pd.Categorical:
    """Spreads the `small` label of every category of `coded` (category) over its rows.

    `small`: a series indexed by category name (text); a category not in it is NaN.
    No Python per row: labels are computed once per category and spread by code."""
    cat = _categorical(coded)
    value = small.reindex(cat.cat.categories.astype(str)).to_numpy(dtype=object)
    label = pd.Categorical(value)
    code = label.codes[cat.cat.codes.to_numpy()]
    return pd.Categorical.from_codes(code, categories=label.categories)


def _product_column(con: duckdb.DuckDBPyConnection, coded: pd.Series, column: str
                    ) -> pd.Categorical:
    """From the `product` table, the `column` label for the `coded` (product_id) rows."""
    product = con.execute(f"select product_id::varchar as product_id, {column}::varchar as value "
                          "from product").fetchdf().set_index("product_id")["value"]
    return _label(coded, product)


def _column(matched: pd.DataFrame, name: str, con=None) -> pd.Series | pd.Categorical:
    """The column if `matched` has it; else derived (`week`; `option_id`, `line` -> the
    product table)."""
    if name in matched.columns:
        return matched[name]
    if name == "week":
        return _week(matched["date"])
    if name in ("option_id", "line") and con is not None:
        return _product_column(con, matched["product_id"], name)
    raise ValueError(f"no level column and it cannot be derived: {name}")


# ----------------------------------------------------------------- match

def match(lost_df: pd.DataFrame, referee_df: pd.DataFrame) -> pd.DataFrame:
    """Adds the referee's `unmet_demand`, `substituted`, `permanent_loss` to the
    lost-sales table.

    A left join on (date, store_id, product_id); a cell-day not in the referee is 0
    (int32). Every column, the order and the index of the lost-sales table are kept.
    The id category universes of the two frames may differ (matched as text). A
    repeated key in the referee raises ValueError."""
    ka, ha = _keys(lost_df, referee_df)
    order_ = np.argsort(ha, kind="stable")
    ha = ha[order_]
    if len(ha) > 1 and (ha[1:] == ha[:-1]).any():
        raise ValueError("the referee key (date, store_id, product_id) is not unique")
    if len(ha):
        pos = np.minimum(np.searchsorted(ha, ka), len(ha) - 1)
        found = ha[pos] == ka
    else:
        pos = np.zeros(len(ka), dtype=np.int64)
        found = np.zeros(len(ka), dtype=bool)
    out = lost_df.copy(deep=False)
    for s in _REFEREE_COLUMNS:
        value = referee_df[s].to_numpy()[order_]
        out[s] = (np.where(found, value[pos], 0) if len(ha) else np.zeros(len(ka))
                  ).astype("int32")
    return out


# ----------------------------------------------------------------- metrics

def _totals(matched: pd.DataFrame, level: list[str], estimate: str, con=None) -> pd.DataFrame:
    """Σt and Σg in the `level` groups (columns `t`, `g`); one row if `level` is empty."""
    t = matched[estimate].to_numpy(dtype=np.float64)
    g = matched["unmet_demand"].to_numpy(dtype=np.float64)
    if not level:
        return pd.DataFrame({"t": [t.sum()], "g": [g.sum()]}) if len(t) else \
            pd.DataFrame({"t": [], "g": []})
    cols = {c: _column(matched, c, con) for c in level}
    cols["t"], cols["g"] = t, g
    df = pd.DataFrame(cols, index=matched.index)
    return df.groupby(level, observed=True, sort=False)[["t", "g"]].sum()


def _metric(top: pd.DataFrame) -> dict:
    t = top["t"].to_numpy()
    g = top["g"].to_numpy()
    gt = g.sum()
    has_denom = gt > 0
    return {
        "wape": float(np.abs(t - g).sum() / gt) if has_denom else float("nan"),
        "bias": float((t - g).sum() / gt) if has_denom else float("nan"),
        "estimate": float(t.sum()),
        "unmet_demand": float(gt),
        "groups": int(len(top)),
    }


def metrics(matched: pd.DataFrame, level: list[str], estimate: str = "lost_sales",
            con: duckdb.DuckDBPyConnection | None = None) -> dict:
    """Sums to `level` first, then computes WAPE and bias (g = `unmet_demand`).

    `estimate`: the estimate column to compare (`lost_sales` or `lost_sales_plain`).
    The `level` columns may be in `matched` or are derived (`week`: the Monday of the
    week; `option_id`, `line`: from the `product` table if `con` is given). An empty
    `level` is the total (one group). Returns `wape`, `bias`, `estimate` (Σt),
    `unmet_demand` (Σg), `groups` (number of groups); the ratios are NaN if Σg = 0."""
    return _metric(_totals(matched, list(level), estimate, con))


# --------------------------------------------------------------- breakdowns

def _duration_label(matched: pd.DataFrame) -> pd.Categorical:
    """For every row, the `short` / `long` label of its own (store, SKU) run of
    consecutive days."""
    sev, pev = _universe(matched["store_id"]), _universe(matched["product_id"])
    cell = _codes(matched["store_id"], sev) * len(pev) + _codes(matched["product_id"], pev)
    day = _day_numbers(matched["date"])
    order_ = np.lexsort((day, cell))
    h, d = cell[order_], day[order_]
    cut = np.ones(len(order_), dtype=bool)
    if len(order_) > 1:
        cut[1:] = (h[1:] != h[:-1]) | (d[1:] - d[:-1] != 1)
    run = np.cumsum(cut) - 1
    length = np.bincount(run) if len(run) else np.zeros(0, dtype=np.int64)
    long_ = np.empty(len(order_), dtype=np.int8)
    long_[order_] = (length[run] > SHORT_RUN).astype(np.int8)
    return pd.Categorical.from_codes(long_, categories=["short", "long"])


def hit_labels(con: duckdb.DuckDBPyConnection) -> pd.Series:
    """option_id (text) -> "hit" / "other" (an observable criterion: the top tenth of STR
    within the season).

    STR = Σ net sales (clean_sales, all channels) ÷ Σ delivered purchase-order units
    (`actual_delivery` filled). Only options with `season_code <> 'CONTINUITY'` and a
    delivery are ranked; within each `season_code`, STR >= the 90% quantile is a hit.
    The unranked (continuity, undelivered) are listed as "other"."""
    sales = source.clean_sales(con)
    table = con.execute(f"""
        with
        opt as (select option_id::varchar as o, max(season_code::varchar) as season from product
                group by 1),
        net as (select u.option_id::varchar as o, sum(s.units)::double as sales
                from {sales} s join product u on u.product_id = s.product_id group by 1),
        delivered as (select option_id::varchar as o, sum(units)::double as delivered
                      from purchase_order where actual_delivery is not null group by 1)
        select opt.o as option_id, opt.season, coalesce(net.sales, 0) as sales,
               delivered.delivered
        from opt left join net on net.o = opt.o left join delivered on delivered.o = opt.o
    """).fetchdf()
    ranked = table["season"].ne("CONTINUITY") & (table["delivered"] > 0)
    table["str"] = np.where(ranked, table["sales"]
                            / table["delivered"].where(table["delivered"] > 0), np.nan)
    threshold = table.groupby("season")["str"].transform(lambda s: s.quantile(HIT_QUANTILE))
    hit = ranked & (table["str"] >= threshold)
    return pd.Series(np.where(hit, "hit", "other"), index=table["option_id"].to_numpy())


def breakdowns(matched: pd.DataFrame, con: duckdb.DuckDBPyConnection,
               estimate: str = "lost_sales") -> pd.DataFrame:
    """WAPE and bias at store × option × week level for every (breakdown, value).

    Columns: `breakdown`, `value`, `wape`, `bias`, `estimate`, `unmet_demand`,
    `groups`. Breakdowns and their definitions in the module docstring. If `matched`
    has no `option_id` / `line` they are derived from the `product` table."""
    store = _categorical(matched["store_id"])
    opt = _column(matched, "option_id", con)
    base = pd.DataFrame({
        "store_id": store, "option_id": opt, "week": _week(matched["date"]),
        "t": matched[estimate].to_numpy(dtype=np.float64),
        "g": matched["unmet_demand"].to_numpy(dtype=np.float64),
    }, index=matched.index)
    key = ["value", "store_id", "option_id", "week"]

    label = {
        "day_state": lambda: _categorical(matched["day_state"]),
        "line": lambda: _column(matched, "line", con),
        "duration": lambda: _duration_label(matched),
        "hit": lambda: _label(_categorical(pd.Series(opt, index=matched.index)), hit_labels(con)),
        "channel": lambda: _label(store, pd.Series(
            ["online" if m == "ONL" else "store" for m in store.cat.categories.astype(str)],
            index=store.cat.categories.astype(str))),
    }
    parts = []
    for k in BREAKDOWNS:
        base["value"] = label[k]()
        top = base.groupby(key, observed=True, sort=False)[["t", "g"]].sum().reset_index()
        for value, group in top.groupby("value", observed=True, sort=True):
            row = _metric(group)
            row.update(breakdown=k, value=str(value))
            parts.append(row)
    out = pd.DataFrame(parts)
    return out[["breakdown", "value", "wape", "bias", "estimate", "unmet_demand", "groups"]]


# ----------------------------------------------------------------- decomposition

def decomposition(matched: pd.DataFrame) -> dict:
    """Σ estimate (`lost_sales`), Σ unmet demand, Σ substituted, Σ permanent loss (+ Σ
    `lost_sales_plain`, if present)."""
    out = {"estimate": float(matched["lost_sales"].to_numpy(dtype=np.float64).sum())}
    if "lost_sales_plain" in matched.columns:
        out["lost_sales_plain"] = float(matched["lost_sales_plain"].to_numpy(dtype=np.float64)
                                        .sum())
    for s in _REFEREE_COLUMNS:
        out[s] = int(matched[s].to_numpy().sum(dtype=np.int64))
    return out


# ---------------------------------------------------------------- outside assortment

def outside_assortment(referee_df: pd.DataFrame, eligible: pd.DataFrame,
                       lost_keys: pd.DataFrame | None = None) -> dict:
    """Where the referee's unmet demand fell outside the estimate's coverage.

    `eligible`: the keys of the eligible cell-days (`date`, `store_id`, `product_id`;
    can be ~70 M rows). The keys are encoded as one int64; the comparisons are DuckDB
    semi / anti joins (no pandas join). Returns:

        total_units, total_rows       the whole referee
        outside_units, outside_rows   on ineligible cell-days
        outside_share                 outside_units / total_units (row share:
                                      outside_row_share)

    If `lost_keys` (the lost-sales table or its keys) is given, the unmet demand on
    eligible days but not in the lost-sales table (days classed in stock) is computed
    too: `in_stock_units`, `in_stock_rows`, `in_stock_share` (share of the total);
    should be ~0."""
    frames = [referee_df[_KEY], eligible[_KEY]]
    if lost_keys is not None:
        frames.append(lost_keys[_KEY])
    keys = _keys(*frames)
    h = pd.DataFrame({"k": keys[0], "a": referee_df["unmet_demand"].to_numpy(dtype=np.int64)})
    con = duckdb.connect()
    try:
        con.register("h", h)
        con.register("e", pd.DataFrame({"k": keys[1]}))
        if lost_keys is not None:
            con.register("lk", pd.DataFrame({"k": keys[2]}))
        total_rows, total_units = con.execute(
            "select count(*), coalesce(sum(a), 0) from h").fetchone()
        outside_rows, outside_units = con.execute(
            "select count(*), coalesce(sum(a), 0) from h anti join e on h.k = e.k").fetchone()
        out = {
            "total_units": int(total_units), "total_rows": int(total_rows),
            "outside_units": int(outside_units), "outside_rows": int(outside_rows),
            "outside_share": (float(outside_units) / float(total_units) if total_units
                              else float("nan")),
            "outside_row_share": (float(outside_rows) / float(total_rows) if total_rows
                                  else float("nan")),
        }
        if lost_keys is not None:
            rows, units = con.execute(
                "select count(*), coalesce(sum(a), 0) from h semi join e on h.k = e.k "
                "anti join lk on h.k = lk.k").fetchone()
            out.update(in_stock_units=int(units), in_stock_rows=int(rows),
                       in_stock_share=(float(units) / float(total_units) if total_units
                                       else float("nan")))
    finally:
        con.close()
    return out
