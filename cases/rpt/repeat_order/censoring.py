"""Censored demand: "how much more would it have sold?" — at the decision date.

On the Monday morning h weeks after launch (decision date `t`), only the sales and
stock states of the days before `t` are at hand. We estimate the season demand
(launch → markdown start; FRR's "season") in four layers:

    a  raw          x: the sales so far. The number the report shows; what "we sold
                    this much this season" stands for.
    b  in-stock day D / h · W: the demand so far adjusted with the decision-time
                    Simple (D), turned into a weekly rate and stretched over the
                    planned selling weeks (W). It sees the censoring, not the life
                    cycle.
    c  curve (FRR)  x / k_raw: raw sales scaled with the past seasons' RAW sales
                    curve (the retailer's rule in Fisher–Rajaram–Raman 2001). It sees
                    the curve, not the censoring — twice: in this season's sales and
                    in the past sales that gave the curve.
    d  b + c        D / k_adj: adjusted demand with the adjusted curve.

Two more rows take the layers apart: `a_rate` (raw rate × W) and `c_adj_curve`
(raw sales ÷ adjusted curve).

DECISION-DATE ESTIMATE (`decision_demand`, a pure function; Ruling R5). The input is
the shared library's daily table (`stock.daily_store` + `daily_online`: per cell-day
the stock before sales, gross sales, day state in_stock / sold_out / out_of_stock) and
Simple's feature columns. The estimator is the shared `demand.Simple(decision_date=t)`:
its pool is only the in-stock days before `t`, its neighbourhood is cut at `t − 1`.
The loss of out-of-stock (`out_of_stock`) and sold-out (`sold_out`) days is the
shared `lost_sales.write_losses` (out_of_stock: λ̂; sold_out: E[D | D ≥ s] − s).
Cell-day demand = gross sales + lost sales.

DECISION POOL (`pool`: option_id, start, optional end). The estimate sees only the
`[start, min(end, t))` days of the pool's options: in the decision-time layers the
decision season's Collection options, from launch to `t`; in the curve's learning the
past seasons' options, from launch to exit (`curve`). Simple's size share, relative
rate, chain and last-resort fallbacks are built from this pool; the same function is
called with the same pool inside the engine (`policy.Recommend`,
`snapshot.daily_from_view`), and the result depends on no row outside the pool.

ASSORTMENT AT THE DECISION DATE. A cell never stocked by `t` (every day
`out_of_stock`, no sales) drops from the pool: the decision-time counterpart of the
shared daily table's rule "a never-stocked cell is an assortment decision"
(`stock.daily_store` e). The shared rule looks at the whole window (future
information); this rule covers it, and the result does not depend on the cells the
shared rule leaves out.

SCOPE. Store and online (`ONL`, sells from the DC) cells: RPT goods go to both. The
estimate (a, b, c, d) and the true demand (`true_demand`) have the same scope.

LEAK. The estimate reads only `OBSERVED` + Simple's feature columns; true demand, lost
sales or referee columns are not read even if they sit in the input (tested). Rows on
and after `t` do not change the result (tested). The true demand enters only
`error_table` and `true_demand`, as an argument.
"""

import numpy as np
import pandas as pd
from retail_analytics import lost_sales as shared_lost_sales
from retail_analytics import prepare as shared_prepare
from retail_analytics.demand import Simple
from retail_analytics.multipliers import Multipliers, codes

from . import ordering
from .curve import Curve

LAYERS = ("a", "b", "c", "d")
EXTRA_LAYERS = ("a_rate", "c_adj_curve")
# Left over from v3 and not used (the report's layer names are `report.LAYER_NAME`)
LAYER_NAME = {
    "a": "a  raw sales (report)",
    "b": "b  in-stock day rate × weeks",
    "c": "c  curve scale, raw (FRR)",
    "d": "d  in-stock day + curve",
    "a_rate": "   raw rate × weeks",
    "c_adj_curve": "   raw sales ÷ adjusted curve",
    "plan": "   buyer plan",
}
DECISION_WEEKS = (2, 3, 4, 5, 6)
HIT_THRESHOLD = 1.5   # true / plan ≥ 1.5: a "hit" product
OBSERVED = ("date", "store_id", "product_id", "option_id", "stock_before_sales", "gross_sales",
            "day_state")
FEATURES = tuple(shared_prepare.ESTIMATOR_FEATURES["simple"])
DEMAND_COLUMNS = (*OBSERVED, "estimated_demand", "lost_sales", "demand")
_ID_KINDS = {"option_id": "option_id", "product_id": "product_id", "store_id": "store_id"}


# ---------------------------------------------------------------- pool


def _bounds(series: pd.Series, pool: pd.DataFrame, t: pd.Timestamp):
    """The pool window [start, end) per row (datetime64[ns]); a row of an option not in
    the pool gets NaT. Mapped once per category (no text per row)."""
    cat = series if isinstance(series.dtype, pd.CategoricalDtype) else series.astype("category")
    p = pool.drop_duplicates("option_id")
    ids = pd.Index(p["option_id"].astype(str))
    start = pd.to_datetime(p["start"]).to_numpy("datetime64[ns]")
    end = (pd.to_datetime(p["end"]).to_numpy("datetime64[ns]") if "end" in p.columns
           else np.full(len(p), np.datetime64("NaT", "ns")))
    end = np.where(np.isnat(end) | (end > t.to_datetime64()), t.to_datetime64(), end)
    i = ids.get_indexer(cat.cat.categories.astype(str))
    nat = np.datetime64("NaT", "ns")
    start_k = np.append(np.where(i >= 0, start[np.maximum(i, 0)], nat), nat)
    end_k = np.append(np.where(i >= 0, end[np.maximum(i, 0)], nat), nat)
    code = cat.cat.codes.to_numpy()
    code = np.where(code >= 0, code, len(i))
    return start_k[code], end_k[code]


def pool_rows(daily: pd.DataFrame, t, pool: pd.DataFrame) -> pd.DataFrame:
    """The observed rows of the decision pool: option in the pool,
    `start <= date < min(end, t)`; only `OBSERVED` + Simple's feature columns; cells
    never stocked by `t` drop (see the module note)."""
    t = pd.Timestamp(t).normalize()
    missing = [s for s in (*OBSERVED, *FEATURES) if s not in daily.columns]
    if missing:
        raise ValueError(f"decision_demand: columns missing from the daily table: {missing}")
    start, end = _bounds(daily["option_id"], pool, t)
    date = daily["date"].to_numpy("datetime64[ns]")
    keep = ~np.isnat(start) & (date >= start) & (date < end)
    g = daily.loc[keep, list(OBSERVED) + list(FEATURES)].reset_index(drop=True)
    # assortment at the decision date: a cell with at least one in-stock / sold-out day
    # or a sale before t
    m, _ = codes(g["store_id"])
    u, products = codes(g["product_id"])
    key = m.astype(np.int64) * (len(products) + 1) + u
    inverse = pd.factorize(key)[0]
    open_ = ((g["day_state"] != "out_of_stock").to_numpy() | (g["gross_sales"].to_numpy() > 0)).astype(float)
    stocked = np.bincount(inverse, open_, inverse.max() + 1 if len(inverse) else 0) > 0
    return g[stocked[inverse]].reset_index(drop=True)


# ------------------------------------------------------------ estimate


def decision_demand(daily: pd.DataFrame, t, multipliers: Multipliers, pool: pd.DataFrame,
                    neighbour_days: int = 14) -> pd.DataFrame:
    """The pool's cell-day demand estimate at decision date `t` (pure; Ruling R5).

    daily        the shared daily table (`OBSERVED`) + Simple's features (`FEATURES`);
                 other columns are not read
    t            decision date (Monday morning); `t` and later affect nothing
    multipliers  the multipliers known at the decision date
                 (`prepare.multipliers_closed(…, t)`)
    pool         option_id, start[, end]: the options and days the estimate sees

    Returns (`DEMAND_COLUMNS`): every cell-day of the pool; `estimated_demand` is
    Simple's λ̂ (out_of_stock / sold_out only; in_stock NaN), `lost_sales` (in_stock 0),
    `demand = gross_sales + lost_sales`. Totals: `summary`."""
    t = pd.Timestamp(t).normalize()
    g = pool_rows(daily, t, pool)
    if not (g["day_state"] == "in_stock").any():
        raise ValueError(f"decision_demand: no in-stock day in the pool before {t.date()}")
    k = Simple(neighbour_days, multipliers=multipliers, decision_date=t)
    k.fit(g)
    target = np.flatnonzero((g["day_state"] != "in_stock").to_numpy())
    lam = np.full(len(g), np.nan)
    lost = np.zeros(len(g))
    if len(target):
        h = g.iloc[target]
        kd = shared_lost_sales.write_losses(h[list(OBSERVED)], k.predict(h))
        lam[target] = kd["estimated_demand"].to_numpy()
        lost[target] = kd["lost_sales"].to_numpy()
    result = g[list(OBSERVED)].copy()
    result["estimated_demand"] = lam
    result["lost_sales"] = lost
    result["demand"] = result["gross_sales"].to_numpy(np.float64) + lost
    return result


def summary(demand: pd.DataFrame, level=("option_id",)) -> pd.DataFrame:
    """Totals of a `decision_demand` output: x (gross sales), D (adjusted demand),
    in_stock_share (in-stock or sold-out cell-days ÷ cell-days), cell_days.
    `level=("option_id", "product_id")` option × size, `+ ("store_id",)` cell."""
    level = list(level)
    d = demand[level].copy()
    for s in level:
        d[s] = d[s].astype(str)
    d["x"] = demand["gross_sales"].to_numpy(np.float64)
    d["D"] = demand["demand"].to_numpy(np.float64)
    d["st"] = (demand["day_state"] != "out_of_stock").to_numpy(np.float64)
    d["n"] = 1.0
    o = d.groupby(level, sort=True)[["x", "D", "st", "n"]].sum()
    o = ordering.sort_index(o, {s: _ID_KINDS.get(s) for s in level})
    o["in_stock_share"] = o["st"] / o["n"]
    o = o.rename(columns={"n": "cell_days"})
    return o[["x", "D", "in_stock_share", "cell_days"]].reset_index()


# ------------------------------------------------------------ layers


def compute_layers(summ: pd.DataFrame, opt: pd.DataFrame, h: int, curve_raw: Curve,
                   curve_adj: Curve) -> pd.DataFrame:
    """The layers per option from x, D (`summary`); `opt`: option_id, wave, category,
    selling_weeks[, season_plan]. An option missing from the summary has x = D = 0."""
    cols = ["option_id", "wave", "category", "selling_weeks"]
    cols += [c for c in ("season_plan",) if c in opt.columns]
    k = opt[cols].drop_duplicates("option_id").copy()
    k["option_id"] = k["option_id"].astype(str)
    k = k.merge(summ, on="option_id", how="left")
    for c in ("x", "D", "in_stock_share", "cell_days"):
        k[c] = k[c].fillna(0.0)

    def _k(e: Curve):
        return np.array([e.k(tuple(r[g] for g in e.group), h) for r in k.to_dict("records")])

    k["k_raw"], k["k_adj"] = _k(curve_raw), _k(curve_adj)
    W = k["selling_weeks"]
    k["a"] = k["x"].astype(float)
    k["b"] = k["D"] / h * W
    k["c"] = k["x"] / k["k_raw"]
    k["d"] = k["D"] / k["k_adj"]
    k["a_rate"] = k["x"] / h * W
    k["c_adj_curve"] = k["x"] / k["k_adj"]
    if "season_plan" in k.columns:
        k["plan"] = k["season_plan"]
    k["h"] = h
    return k


def decision_pool(opt: pd.DataFrame, season: str, t, line: str = "Collection") -> pd.DataFrame:
    """The decision pool (R5): the decision season's `line` options launched before
    `t`; window from launch to `t` (no `end`)."""
    t = pd.Timestamp(t)
    o = opt[(opt["season_code"] == season) & (opt["line"] == line) & (opt["launch_date"] < t)]
    return pd.DataFrame({"option_id": o["option_id"].astype(str).to_numpy(),
                         "start": pd.to_datetime(o["launch_date"]).to_numpy()})


def layers(decision_date, h: int, daily: pd.DataFrame, opt: pd.DataFrame, multipliers: Multipliers,
           curve_raw: Curve, curve_adj: Curve, pool: pd.DataFrame | None = None,
           line: str = "Collection") -> pd.DataFrame:
    """Decision date `decision_date` (Monday) and week `h`: the layers of the `line`
    options launched on `decision_date − 7h` (`compute_layers` columns +
    decision_date).

    Without `pool`, `decision_pool` (the decision season's options, launch to decision
    date). The multipliers are those known at the decision date; the caller gives
    them."""
    t = pd.Timestamp(decision_date).normalize()
    launch = t - pd.Timedelta(days=7 * h)
    target = opt[(opt["launch_date"] == launch) & (opt["line"] == line)]
    if target.empty:
        raise ValueError(f"layers: no {line} option launched on {launch.date()} (t={t.date()}, h={h})")
    seasons = target["season_code"].unique()
    if len(seasons) != 1:
        raise ValueError(f"layers: several seasons {list(seasons)}")
    if pool is None:
        pool = decision_pool(opt, seasons[0], t, line)
    summ = summary(decision_demand(daily, t, multipliers, pool))
    k = compute_layers(summ, target, h, curve_raw, curve_adj)
    k["decision_date"] = t
    return k


def decision_summaries(daily: pd.DataFrame, opt: pd.DataFrame, seasons, weeks, find_multipliers,
                       line: str = "Collection") -> pd.DataFrame:
    """For every wave of the seasons and every `h`, at decision date
    `t = launch + 7h`, x and D of that wave's `line` options (`summary`): option_id,
    season_code, wave, h, decision_date, x, D, in_stock_share. Decision pool
    `decision_pool(opt, season, t)`, multipliers `find_multipliers(t)` (those known at
    the decision date). Order: season, launch, h, option_id (canonical). The shared
    input of the candidate rows (`candidate.decision_records`) and the calibration
    (`quantity.calibration`)."""
    parts = []
    for season in seasons:
        o = opt[(opt["season_code"] == season) & (opt["line"] == line)]
        memo: dict = {}     # decision date → summary (several waves on the same t)
        for launch in sorted(o["launch_date"].unique()):
            for h in weeks:
                t = pd.Timestamp(launch) + pd.Timedelta(days=7 * int(h))
                if t not in memo:
                    memo[t] = summary(decision_demand(daily, t, find_multipliers(t),
                                                      decision_pool(opt, season, t, line)))
                parts.append(_wave_rows(o, launch, int(h), t, memo[t]))
    if not parts:
        return pd.DataFrame(columns=list(DECISION_SUMMARY_COLUMNS))
    return pd.concat(parts, ignore_index=True)


DECISION_SUMMARY_COLUMNS = ("option_id", "season_code", "wave", "h", "decision_date", "x", "D",
                            "in_stock_share")


def _wave_rows(o: pd.DataFrame, launch, h: int, t: pd.Timestamp, summ: pd.DataFrame) -> pd.DataFrame:
    """The options of the `launch` wave × (h, t): x, D, in_stock_share from `summ`
    (`summary`)."""
    target = o[o["launch_date"] == launch][["option_id", "season_code", "wave"]].copy()
    target["option_id"] = target["option_id"].astype(str)
    target = ordering.sort_frame(target.drop_duplicates("option_id"), [("option_id", "option_id")])
    k = target.merge(summ[["option_id", "x", "D", "in_stock_share"]], on="option_id", how="left")
    k[["x", "D", "in_stock_share"]] = k[["x", "D", "in_stock_share"]].fillna(0.0)
    k.insert(3, "h", int(h))
    k.insert(4, "decision_date", t)
    return k


def decision_rows(daily: pd.DataFrame, opt: pd.DataFrame, season: str, t, weeks, multipliers,
                  line: str = "Collection") -> pd.DataFrame:
    """A single decision date `t` (Monday): the `decision_summaries` rows of the
    season's `line` options launched on `t − 7h` (h ∈ `weeks`) (the same columns, the
    same definition). The in-engine arm calls this every Monday with its own world's
    daily table (`snapshot.daily_from_view`); the table path gives the same rows
    through `decision_summaries` (Ruling R5). An empty table if no wave is in a
    decision week that Monday."""
    t = pd.Timestamp(t).normalize()
    o = opt[(opt["season_code"] == season) & (opt["line"] == line)]
    launches = set(pd.to_datetime(o["launch_date"]).unique())
    waves = [(t - pd.Timedelta(days=7 * int(h)), int(h)) for h in weeks]
    waves = sorted((lan, h) for lan, h in waves if lan in launches)
    if not waves:
        return pd.DataFrame(columns=list(DECISION_SUMMARY_COLUMNS))
    summ = summary(decision_demand(daily, t, multipliers, decision_pool(opt, season, t, line)))
    return pd.concat([_wave_rows(o, lan, h, t, summ) for lan, h in waves], ignore_index=True)


def season_layers(season: str, h: int, daily: pd.DataFrame, opt: pd.DataFrame, find_multipliers,
                  curve_raw: Curve, curve_adj: Curve, line: str = "Collection") -> pd.DataFrame:
    """`layers(launch + 7h, h, …)` for every wave of the season; `find_multipliers(t)`
    gives the decision-time multipliers (e.g. `prepare.multipliers`)."""
    o = opt[(opt["season_code"] == season) & (opt["line"] == line)]
    parts = []
    for launch in sorted(o["launch_date"].unique()):
        t = pd.Timestamp(launch) + pd.Timedelta(days=7 * h)
        parts.append(layers(t, h, daily, opt, find_multipliers(t), curve_raw, curve_adj, line=line))
    return pd.concat(parts, ignore_index=True)


# ------------------------------------------------------------ accuracy


def true_demand(true_daily: pd.DataFrame, opt: pd.DataFrame) -> pd.DataFrame:
    """The accuracy measure (from the argument only): the true demand per option.

    true_daily  cell-day true demand: date, option_id, demand (the caller builds it;
                e.g. `metrics.true_daily`, from the referee)
    Returns: option_id, true_to_markdown (launch → markdown start; the estimates'
    target), true_to_exit (launch → exit)."""
    o = opt[["option_id", "launch_date", "markdown_start", "exit_date"]].copy()
    o["option_id"] = o["option_id"].astype(str)
    g = true_daily[["date", "option_id", "demand"]].copy()
    g["option_id"] = g["option_id"].astype(str)
    g = g.merge(o, on="option_id")
    g = g[g["date"] >= g["launch_date"]]
    fp = g[g["date"] < g["markdown_start"]].groupby("option_id")["demand"].sum()
    cx = g[g["date"] < g["exit_date"]].groupby("option_id")["demand"].sum()
    r = pd.DataFrame({"option_id": o["option_id"]})
    r["true_to_markdown"] = r["option_id"].map(fp).fillna(0.0).astype(float)
    r["true_to_exit"] = r["option_id"].map(cx).fillna(0.0).astype(float)
    return r


def error_metrics(estimate: pd.Series, truth: pd.Series) -> dict:
    """MAPE (option mean), weighted APE (Σ|e| / Σtruth), median APE, bias
    (Σe / Σtruth). Returns ratios, not percentages."""
    e = estimate - truth
    ape = (e.abs() / truth).replace([np.inf, -np.inf], np.nan)
    return {
        "n": int(len(truth)),
        "mape": float(ape.mean()),
        "wape": float(e.abs().sum() / truth.sum()),
        "median_ape": float(ape.median()),
        "bias": float(e.sum() / truth.sum()),
    }


SLICES = ("all", "hit", "miss")


def error_table(layer: pd.DataFrame, truth: pd.DataFrame, hit_threshold: float = HIT_THRESHOLD,
                layers_=LAYERS + EXTRA_LAYERS + ("plan",)) -> pd.DataFrame:
    """A long table: h × layer × slice (all / hit / miss) × metric.

    `truth`: option_id, true_to_markdown (an argument; e.g. `true_demand`). The
    hit / miss slice when `season_plan` is there (true / plan ≥ `hit_threshold`)."""
    g = truth[["option_id", "true_to_markdown"]].copy()
    g["option_id"] = g["option_id"].astype(str)
    k = layer.assign(option_id=layer["option_id"].astype(str)).merge(g, on="option_id")
    k = k[k["true_to_markdown"] > 0]
    slices = [("all", None)]
    if "season_plan" in k.columns:
        k["hit"] = k["true_to_markdown"] / k["season_plan"] >= hit_threshold
        slices += [("hit", True), ("miss", False)]
    rows = []
    for h, kh in k.groupby("h"):
        for slice_, value in slices:
            kk = kh if value is None else kh[kh["hit"] == value]
            if kk.empty:
                continue
            for lay in layers_:
                if lay not in kk.columns:
                    continue
                rows.append({"h": h, "layer": lay, "slice": slice_,
                             **error_metrics(kk[lay], kk["true_to_markdown"])})
    return pd.DataFrame(rows)
