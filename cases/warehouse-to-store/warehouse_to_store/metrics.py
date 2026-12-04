"""Run metrics (spec §4.5; the definitions of v2's `metrics.compute` applied to v4 runs).

Every metric is computed from a run's (`engine.Run` or the lazy `RunRecord`) hidden truth,
tables and the arm's log, in a window (`[start, end]`, both ends included), **in the
physical stores** (online `ONL` excluded). This module does not import the engine; the
caller passes the run object (`table(name, columns)`, `logs`) and the world (only its
public fields: `cell_*`, `options`, `products`, `stores`, `calendar`, `sku_*`). Rates are
percentages; 0 if the denominator is 0.

    compute(run_, w, start, end, cap_ref=...)   dict[str, float] (the metrics below)
    line_breakdown(run_, w, start, end)         demand, sales, loss, availability, stock per line
    check(run_)                                 conservation checks (AssertionError if broken)

**Customer** (`truth`: cell-day hidden truth, the referee's definition):

    availability        |demand > 0 ∧ own_sales > 0| / |demand > 0| (Ruling R22; equivalent
                        to v2's "demand days in stock before sales / demand days").
                        A small bias (R27): if a substitute customer arriving at the cell
                        takes the last unit, that cell's own demand counts as "out of
                        stock" that day.
    demand_units, sales_units   Σ demand, Σ own_sales (substitute sales excluded)
    lost_sales_rate     Σ unmet_demand / Σ demand
    substitution_share  Σ substituted / Σ unmet_demand (the part of the unmet demand that
                        went to another cell; the rest is permanent loss)
    permanent_loss_rate Σ permanent_loss / Σ demand

**DC and picking** (from the arm's week table, `policy.week_table`; the arm's window
Mondays. If the log is not an arm's log, e.g. the equivalence run's Lumoda, from the
window's `replenishment` rows of `shipment`: all loose units, no cartons):

    shipped_units, loose_units, carton_count, carton_units
    picking_cost_try    loose × `LOOSE_TRY_PER_UNIT` + cartons × `CARTON_TRY` (a narrative
                        assumption)
    loose_fill_mean, loose_fill_peak
                        weekly loose units / cap (mean, highest week). The cap is the arm's
                        finite cap; if infinite, `cap_ref` (in the game the calibration's
                        reference cap: how much picking the unconstrained arm would want)
    cut_share_pct       Σ unmet request / Σ request inside the mask (from the arm's own
                        target; the cap, the pack rule and the DC stock together). A net
                        rate: the sizes a carton brought beyond the request are deducted, so
                        it can be negative for a carton arm. In the unconstrained arm (no
                        cartons, no cap) it is the DC stock alone: read there as a scarcity
                        indicator. In Lumoda's log the request is raw (before the mask), the
                        shipment from `shipment`
    cap_bound_weeks_pct weeks whose loose units reach the cap / weeks (finite cap)
    dc_empty_loss_share_pct  Σ unmet demand while the SKU's DC stock was 0 that day /
                        Σ unmet demand. A scarcity indicator: when the DC is empty no
                        priority rule can recover the loss; the larger it is, the more
                        scarcity binds

**Store stock** (`stock`: the Monday-morning snapshot, the previous day's closing):

    store_stock_end     physical stock of the last snapshot before the end of the window
    in_stock_pairs, empty_pairs, broken_pairs, broken_pair_share_pct
                        on the same snapshot, in the universe of accountable pairs (physical
                        store–option; the option is alive: launch ≤ day < exit; the store
                        is open; the cell is not in the outlet transfer; the pair has at
                        least two sizes). In stock: the sizes' total > 0. **Broken** (the
                        recommended rule): any of the in-stock pair's core sizes
                        (`CORE_SIZES`, size order 2–4: the middle three of five-size sets,
                        22% + 32% + 24% = 78% of the chain curve; v2's indexes [1, 2, 3])
                        that is in the pair's assortment is 0. A one-size (`One Size`) pair
                        is not in the universe. Share = broken / in stock.
    size_deviation      mean, over in-stock pairs, of the total variation distance (TVD)
                        between the stock's size distribution and the arm's size share
                        (`need.store_size_shares`, from the run's own sales up to the start
                        of the window; the same the arm uses) × 100

**Flow** (FIFO, `time_to_sale`):

    days_to_sale        mean days from store arrival to sale (unit-weighted) of the arm's
                        `replenishment` shipments in the window (departure and arrival in
                        the window). FIFO per cell: the window's opening snapshot (the oldest
                        batch), then every inflow by arrival day (shipments of every type,
                        returns); outflows by day: sales and shipments leaving the store.
                        The batch of a sold unit follows FIFO order; a unit leaving the
                        store by shipment does not count as sold
    shipped_sold, shipped_unsold
                        units of the arm's shipments sold in the window / still standing at
                        the end of the window
    fifo_negative_units units that FIFO takes out before the batch's arrival (in the arm's
                        cells, every batch and outflow kind): 0 if the flows agree with the
                        snapshot. In the mean these units' durations are clipped to 0; the
                        count shows the size of the inconsistency
    str                 physical sales in the window (returns excluded, substitutes
                        included) / (store stock at the start of the window + store inflows
                        in the window)

`compute` returns every value as a `float` (it goes to JSON).
"""

from datetime import date

import numpy as np
import pandas as pd

from . import ordering
from .constants import CARTON_TRY, GAME_END, GAME_START, LOOSE_TRY_PER_UNIT
from .need import store_size_shares
from .policy import week_table
from .source import ONLINE, _CellIndex, build_cell_map, cell_key

CORE_SIZES = (2, 3, 4)       # size order (the recommended rule; module note)
REPL = "replenishment"
DC = "DC"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _rate(part: float, whole: float) -> float:
    return 100.0 * float(part) / float(whole) if whole > 0 else 0.0


def _ts(d) -> pd.Timestamp:
    return pd.Timestamp(d).normalize()


def _in_window(df: pd.DataFrame, start: date, end: date, column: str = "date") -> np.ndarray:
    t = pd.to_datetime(df[column]).dt.normalize()
    return ((t >= _ts(start)) & (t <= _ts(end))).to_numpy()


def _physical(df: pd.DataFrame, column: str = "store_id") -> np.ndarray:
    return (df[column].astype(str) != ONLINE).to_numpy()


def _table(run_, name: str, columns, start=None, end=None, column: str = "date") -> pd.DataFrame:
    """The run's table, only `columns`; with `start`/`end`, `column` in that range. On a
    lazy run record (one with a folder) the range is read with a Parquet filter (the whole
    table never comes to memory); on other runs the table is read and filtered."""
    columns = list(dict.fromkeys(list(columns) + ([column] if start is not None or end is not None else [])))
    path = getattr(run_, "_path", None)
    if callable(path) and getattr(run_, "folder", None) is not None:
        filters = []
        if start is not None:
            filters.append((column, ">=", _ts(start)))
        if end is not None:
            filters.append((column, "<", _ts(end) + pd.Timedelta(days=1)))
        return pd.read_parquet(path(name), columns=columns, filters=filters or None).reset_index(drop=True)
    df = run_.table(name, columns)
    if start is not None or end is not None:
        t = pd.to_datetime(df[column])
        m = np.ones(len(df), dtype=bool)
        if start is not None:
            m &= (t >= _ts(start)).to_numpy()
        if end is not None:
            m &= (t < _ts(end) + pd.Timedelta(days=1)).to_numpy()
        df = df[m]
    return df.reset_index(drop=True)


def _is_arm_log(run_) -> bool:
    k = getattr(run_, "logs", {}).get("replenishment")
    return k is not None and "item" in k.columns


def _cell(idx: _CellIndex, store: pd.Series, product: pd.Series) -> np.ndarray:
    """The world's cell index from table columns (categorical or string); −1 outside the
    universe."""
    if isinstance(store.dtype, pd.CategoricalDtype) and isinstance(product.dtype, pd.CategoricalDtype):
        return idx.categorical(store.array, product.array)
    return idx.cell(store.astype(str).to_numpy(), product.astype(str).to_numpy())


# ---------------------------------------------------------------------------
# The minimum metrics (Ruling R22; the calibration uses them too)
# ---------------------------------------------------------------------------


def availability(truth: pd.DataFrame, start: date, end: date) -> float:
    """Percent (module note); 0 if the window has no physical cell-day with demand."""
    s = _in_window(truth, start, end) & _physical(truth) & (truth["demand"].to_numpy() > 0)
    whole = int(s.sum())
    if whole == 0:
        return 0.0
    return 100.0 * int((s & (truth["own_sales"].to_numpy() > 0)).sum()) / whole


def picking_cost(week: pd.DataFrame) -> float:
    """TRY; `week` = `policy.week_table(run_)` (0 if empty)."""
    loose = float(week["loose_units"].sum()) if "loose_units" in week else 0.0
    cartons = float(week["carton_count"].sum()) if "carton_count" in week else 0.0
    return loose * LOOSE_TRY_PER_UNIT + cartons * CARTON_TRY


def _last_snapshot(stock: pd.DataFrame, end: date) -> pd.Timestamp:
    t = pd.to_datetime(stock["date"]).dt.normalize()
    before = (t <= _ts(end)).to_numpy()
    if not before.any():
        raise ValueError(f"no stock snapshot on or before {end}")
    return t[before].max()


def store_stock_end(stock: pd.DataFrame, end: date) -> float:
    """Units: the physical stock of the last snapshot on or before `end` (date ≤ end).
    The snapshot is taken that morning, before the movements (the previous day's closing
    stock); there is no snapshot after the end of the game window, so the last snapshot
    is used for the measure to have the same definition in both windows. No snapshot:
    `ValueError`."""
    last = _last_snapshot(stock, end)
    t = pd.to_datetime(stock["date"]).dt.normalize()
    s = (t == last).to_numpy() & _physical(stock)
    return float(stock["units"].to_numpy()[s].sum(dtype=np.int64))


def basic_metrics(run_, start: date, end: date) -> dict[str, float]:
    """The calibration's metrics: `availability`, `picking_cost_try`, `store_stock_end` and
    the weekly totals (`loose_units`, `carton_count`, `carton_units`, `shipped_units`;
    the arm's window Mondays)."""
    week = week_table(run_)
    total = {a: float(week[a].sum()) if a in week else 0.0
             for a in ("loose_units", "carton_count", "carton_units", "shipped_units")}
    return {
        "availability": availability(run_.table("truth", ["date", "store_id", "demand", "own_sales"]),
                                     start, end),
        "picking_cost_try": picking_cost(week),
        "store_stock_end": store_stock_end(run_.table("stock", ["date", "store_id", "units"]), end),
        **total,
    }


# ---------------------------------------------------------------------------
# Customer
# ---------------------------------------------------------------------------

_TRUTH = ["date", "store_id", "product_id", "demand", "own_sales", "unmet_demand", "substituted",
          "permanent_loss"]


def customer_metrics(truth: pd.DataFrame) -> dict[str, float]:
    """`truth` in the window and physical (the caller filters): availability, loss rates."""
    demand = truth["demand"].to_numpy(dtype=np.int64)
    own = truth["own_sales"].to_numpy(dtype=np.int64)
    unmet = truth["unmet_demand"].to_numpy(dtype=np.int64)
    with_demand = demand > 0
    T, K = float(demand.sum()), float(unmet.sum())
    return {
        "availability": _rate(int((with_demand & (own > 0)).sum()), int(with_demand.sum())),
        "demand_units": T,
        "sales_units": float(own.sum()),
        "lost_sales_rate": _rate(K, T),
        "substitution_share": _rate(float(truth["substituted"].to_numpy(dtype=np.int64).sum()), K),
        "permanent_loss_rate": _rate(float(truth["permanent_loss"].to_numpy(dtype=np.int64).sum()), T),
    }


# ---------------------------------------------------------------------------
# Week table: picking, fill, cut request
# ---------------------------------------------------------------------------


def _lumoda_week(run_, w, start: date, end: date) -> pd.DataFrame:
    """A run without an arm log (the equivalence run's Lumoda): `replenishment` shipments
    per departure Monday in the window (all loose units, no cartons) and the log's raw
    request if there is one (`Recorder`: `day, index, value`; the day an engine day)."""
    sv = _table(run_, "shipment", ["destination", "units", "type"], start, end)
    sv = sv[(sv["type"].astype(str) == REPL).to_numpy() & _physical(sv, "destination")]
    t = pd.to_datetime(sv["date"]).dt.normalize()
    g = sv["units"].groupby(t.to_numpy()).sum()
    week = pd.DataFrame({"date": pd.to_datetime(g.index), "shipped_units": g.to_numpy(dtype=float)})
    week["loose_units"] = week["shipped_units"]
    week["carton_count"] = 0.0
    week["carton_units"] = 0.0
    k = getattr(run_, "logs", {}).get("replenishment")
    if k is not None and {"day", "index", "value"} <= set(k.columns):
        calendar = pd.to_datetime(w.calendar["date"]).dt.normalize().to_numpy()
        request = k.groupby("day")["value"].sum()
        dates = pd.to_datetime(calendar[request.index.to_numpy(dtype=np.int64)])
        request = pd.Series(request.to_numpy(dtype=float), index=dates)
        request = request[(request.index >= _ts(start)) & (request.index <= _ts(end))]
        week = week.merge(pd.DataFrame({"date": request.index, "request_units": request.to_numpy()}),
                          on="date", how="outer").fillna(0.0).sort_values("date", ignore_index=True)
    return week


def week_metrics(week: pd.DataFrame, cap: float, cap_ref: float | None) -> dict[str, float]:
    """Picking, fill and cut request (module note). `cap` is the arm's cap (may be ∞)."""
    def total(a):
        return float(week[a].sum()) if a in week else 0.0

    loose = week["loose_units"].to_numpy(dtype=float) if "loose_units" in week else np.zeros(0)
    cap_whole = cap if np.isfinite(cap) else (cap_ref if cap_ref else np.nan)
    if len(loose) and np.isfinite(cap_whole) and cap_whole > 0:
        fill = loose / float(np.floor(cap_whole))
        fill_mean, fill_peak = 100.0 * float(fill.mean()), 100.0 * float(fill.max())
    else:
        fill_mean = fill_peak = 0.0
    if np.isfinite(cap) and len(loose):
        bound = _rate(int((loose >= np.floor(cap)).sum()), len(loose))
    else:
        bound = 0.0
    if "unmet_request_units" in week:
        in_mask = total("request_units") - total("off_mask_units")
        cut = _rate(total("unmet_request_units"), in_mask)
    elif "request_units" in week:
        cut = _rate(max(total("request_units") - total("shipped_units"), 0.0), total("request_units"))
    else:
        cut = 0.0
    return {
        "shipped_units": total("shipped_units"),
        "loose_units": total("loose_units"),
        "carton_count": total("carton_count"),
        "carton_units": total("carton_units"),
        "picking_cost_try": picking_cost(week),
        "loose_fill_mean": fill_mean,
        "loose_fill_peak": fill_peak,
        "cut_share_pct": cut,
        "cap_bound_weeks_pct": bound,
        "week_count": float(len(week)),
    }


def dc_empty_loss_share(truth: pd.DataFrame, dc: pd.DataFrame) -> float:
    """The share of `truth`'s (window, physical) unmet demand that fell while the SKU's DC
    stock was 0 that day (or had no row), percent."""
    kg = truth[truth["unmet_demand"].to_numpy() > 0]
    K = float(kg["unmet_demand"].sum())
    if K <= 0:
        return 0.0
    d = dc[dc["units"].to_numpy() > 0]
    full = pd.MultiIndex.from_arrays([pd.to_datetime(d["date"]).dt.normalize().to_numpy(),
                                      d["product_id"].astype(str).to_numpy()])
    look = pd.MultiIndex.from_arrays([pd.to_datetime(kg["date"]).dt.normalize().to_numpy(),
                                      kg["product_id"].astype(str).to_numpy()])
    empty = ~look.isin(full)
    return _rate(float(kg["unmet_demand"].to_numpy()[empty].sum()), K)


# ---------------------------------------------------------------------------
# Store stock: broken pairs, size deviation
# ---------------------------------------------------------------------------


def _stock_c(stock: pd.DataFrame, idx: _CellIndex, C: int) -> np.ndarray:
    h = _cell(idx, stock["store_id"], stock["product_id"])
    ok = h >= 0
    return np.bincount(h[ok], stock["units"].to_numpy(dtype=np.int64)[ok], minlength=C).astype(np.int64)


def pair_universe(w, cell_map, date_) -> np.ndarray:
    """bool[C]: the cells in the universe of accountable pairs (module note) on `date_`."""
    t = _ts(date_)
    d = int((t - _ts(w.calendar["date"].iloc[0])).days)
    o = cell_map.cell_option
    launch = w.options["launch_day"].to_numpy()[o]
    exit_ = w.options["exit_day"].to_numpy()[o]
    st = w.stores
    opening = pd.to_datetime(st["opening_date"]).to_numpy()
    closing = pd.to_datetime(st["closing_date"]).to_numpy()
    open_m = (np.isnat(opening) | (opening <= t.to_datetime64())) & (np.isnat(closing) | (closing > t.to_datetime64()))
    outlet = np.asarray(w.cell_outlet_transfer, dtype=bool)
    cell = (~cell_map.cell_online) & ~outlet & (launch <= d) & (d < exit_) & open_m[cell_map.cell_store]
    n_sizes = np.bincount(cell_map.pair, cell, minlength=len(cell_map.pair_store))
    return cell & (n_sizes[cell_map.pair] >= 2)


def broken_pairs(stock_c: np.ndarray, cell_map, universe_c: np.ndarray) -> dict[str, float]:
    """Broken-pair counts with their denominators (module note). `stock_c` [C] snapshot units."""
    OC = len(cell_map.pair_store)
    pair = np.bincount(cell_map.pair, universe_c, minlength=OC) > 0
    total = np.bincount(cell_map.pair, np.where(universe_c, stock_c, 0), minlength=OC)
    in_stock = pair & (total > 0)
    core = universe_c & np.isin(cell_map.sku_size[cell_map.cell_sku], CORE_SIZES)
    missing = np.bincount(cell_map.pair, core & (stock_c <= 0), minlength=OC) > 0
    broken = in_stock & missing
    n_in_stock = int(in_stock.sum())
    return {
        "in_stock_pairs": float(n_in_stock),
        "empty_pairs": float(int(pair.sum()) - n_in_stock),
        "broken_pairs": float(int(broken.sum())),
        "broken_pair_share_pct": _rate(int(broken.sum()), n_in_stock),
    }


def size_deviation(stock_c: np.ndarray, shares_c: np.ndarray, cell_map, universe_c: np.ndarray) -> float:
    """Mean of TVD(stock distribution, size share) over in-stock pairs × 100."""
    OC = len(cell_map.pair_store)
    s = np.where(universe_c, stock_c, 0).astype(float)
    p = np.where(universe_c, shares_c, 0.0)
    st = np.bincount(cell_map.pair, s, minlength=OC)
    pt = np.bincount(cell_map.pair, p, minlength=OC)
    in_stock = st > 0
    if not in_stock.any():
        return 0.0
    dist = np.divide(s, st[cell_map.pair], out=np.zeros_like(s), where=st[cell_map.pair] > 0)
    share = np.divide(p, pt[cell_map.pair], out=np.zeros_like(p), where=pt[cell_map.pair] > 0)
    tvd = 0.5 * np.bincount(cell_map.pair, np.where(universe_c, np.abs(dist - share), 0.0), minlength=OC)
    return 100.0 * float(tvd[in_stock].mean())


# ---------------------------------------------------------------------------
# FIFO: time to sale
# ---------------------------------------------------------------------------


def _cumulative_in_cell(h: np.ndarray, a: np.ndarray) -> np.ndarray:
    """The cumulative sum of `a` within each cell, for `h` sorted by cell."""
    if not len(h):
        return np.zeros(0, dtype=np.int64)
    total = a.cumsum()
    start_i = np.r_[0, np.flatnonzero(h[1:] != h[:-1]) + 1]
    before = np.r_[0, total[:-1]][start_i]
    return total - np.repeat(before, np.diff(np.r_[start_i, len(h)]))


def fifo_match(inflow: pd.DataFrame, outflow: pd.DataFrame) -> pd.DataFrame:
    """FIFO matching per cell.

    inflow   `cell, day, units, kind` (kind: str; sorted by cell, day, then the given order)
    outflow  `cell, day, units, kind`
    Returns per piece `cell, in_day, in_kind, out_day, out_kind, units`; a piece without an
    outflow (standing at the end of the window) has `out_kind` = "" and `out_day` = −1.
    Outflows beyond the inflows (inconsistent data) are not matched."""
    gi = inflow[inflow["units"] > 0].sort_values(["cell", "day"], kind="stable").reset_index(drop=True)
    ci = outflow[outflow["units"] > 0].sort_values(["cell", "day"], kind="stable").reset_index(drop=True)
    if gi.empty:
        return pd.DataFrame({"cell": [], "in_day": [], "in_kind": [], "out_day": [], "out_kind": [],
                             "units": []})
    K = np.int64(1) << 40
    g_h = gi["cell"].to_numpy(dtype=np.int64)
    g_a = gi["units"].to_numpy(dtype=np.int64)
    g_cum = _cumulative_in_cell(g_h, g_a)
    g_key = g_h * K + g_cum
    total_in = pd.Series(g_cum, index=g_h).groupby(level=0).max()

    c_h = ci["cell"].to_numpy(dtype=np.int64)
    c_a = ci["units"].to_numpy(dtype=np.int64)
    c_cum = _cumulative_in_cell(c_h, c_a)
    c_cum_clip = np.minimum(c_cum, total_in.reindex(c_h).fillna(0).to_numpy(dtype=np.int64))
    c_key = c_h * K + c_cum

    point = np.unique(np.concatenate([g_key, c_h * K + c_cum_clip]))
    point = point[point % K > 0]
    h = point // K
    previous = np.r_[np.int64(-1), point[:-1]]
    previous = np.where(np.r_[True, h[1:] != h[:-1]], h * K, previous)
    units = point - previous
    gi_i = np.searchsorted(g_key, point, side="left")
    ci_i = np.searchsorted(c_key, point, side="left")
    ci_ok = ci_i < len(c_key)
    ci_ok[ci_ok] &= (c_key[ci_i[ci_ok]] // K) == h[ci_ok]
    ci_s = np.where(ci_ok, ci_i, 0)
    return pd.DataFrame({
        "cell": h,
        "in_day": gi["day"].to_numpy()[gi_i],
        "in_kind": gi["kind"].to_numpy()[gi_i],
        "out_day": np.where(ci_ok, ci["day"].to_numpy()[ci_s] if len(ci) else -1, -1),
        "out_kind": np.where(ci_ok, ci["kind"].to_numpy()[ci_s] if len(ci) else "", ""),
        "units": units,
    })


def time_to_sale(run_, w, start: date, end: date) -> dict[str, float]:
    """`days_to_sale`, `shipped_sold`, `shipped_unsold` (module note)."""
    stock = _table(run_, "stock", ["store_id", "product_id", "units"], None, end)
    t0 = _last_snapshot(stock, start)
    day0 = _ts(w.calendar["date"].iloc[0])
    idx = _CellIndex(cell_key(w))

    def day(s):
        return ((pd.to_datetime(s).dt.normalize() - day0).dt.days).to_numpy(dtype=np.int64)

    sv = _table(run_, "shipment", ["arrival_date", "source", "destination", "product_id", "units", "type"],
                t0, end, column="date")
    # The arm's shipments: departure in the window, arrival in the window, destination physical
    arrived = _in_window(sv, t0, end, "arrival_date")     # arrival in the window (in transit, NaT, outside)
    arm = (sv["type"].astype(str) == REPL).to_numpy() & _in_window(sv, start, end) & arrived
    h_dest = _cell(idx, sv["destination"], sv["product_id"])
    arm_cells = np.unique(h_dest[arm & (h_dest >= 0)])
    if not len(arm_cells):
        return {"days_to_sale": 0.0, "shipped_sold": 0.0, "shipped_unsold": 0.0,
                "fifo_negative_units": 0.0}

    def relevant(h):
        return np.isin(h, arm_cells)

    # Inflows: the snapshot, arrivals (also those shipped before t0 whose arrival is in the window)
    sv_before = _table(run_, "shipment", ["date", "destination", "product_id", "units", "type"], t0, end,
                       column="arrival_date")
    sv_before = sv_before[(pd.to_datetime(sv_before["date"]).dt.normalize() < t0).to_numpy()]
    st = stock[(pd.to_datetime(stock["date"]).dt.normalize() == t0).to_numpy()]
    h_st = _cell(idx, st["store_id"], st["product_id"])
    h_before = _cell(idx, sv_before["destination"], sv_before["product_id"])
    sales = _table(run_, "sales", ["store_id", "product_id", "units"], t0, end)
    h_sa = _cell(idx, sales["store_id"], sales["product_id"])
    a_sa = sales["units"].to_numpy(dtype=np.int64)
    h_source = _cell(idx, sv["source"], sv["product_id"])
    d0 = int((t0 - day0).days)

    inflow = pd.concat([
        pd.DataFrame({"cell": h_st, "day": d0 - 1, "units": st["units"].to_numpy(dtype=np.int64),
                      "kind": "opening"})[relevant(h_st)],
        pd.DataFrame({"cell": h_before, "day": day(sv_before["arrival_date"]),
                      "units": sv_before["units"].to_numpy(dtype=np.int64), "kind": "other"})[relevant(h_before)],
        pd.DataFrame({"cell": h_dest, "day": day(sv["arrival_date"].fillna(t0)),
                      "units": sv["units"].to_numpy(dtype=np.int64),
                      "kind": np.where(arm, "arm", "other")})[relevant(h_dest) & arrived],
        pd.DataFrame({"cell": h_sa, "day": day(sales["date"]), "units": -a_sa, "kind": "return"})[
            relevant(h_sa) & (a_sa < 0)],
    ], ignore_index=True)
    outflow = pd.concat([
        pd.DataFrame({"cell": h_sa, "day": day(sales["date"]), "units": a_sa, "kind": "sale"})[
            relevant(h_sa) & (a_sa > 0)],
        pd.DataFrame({"cell": h_source, "day": day(sv["date"]),
                      "units": sv["units"].to_numpy(dtype=np.int64), "kind": "shipment"})[relevant(h_source)],
    ], ignore_index=True)
    p = fifo_match(inflow, outflow)
    k = p[p["in_kind"] == "arm"]
    sold = k[k["out_kind"] == "sale"]
    n = float(sold["units"].sum())
    mean_days = float(((sold["out_day"] - sold["in_day"]).clip(lower=0) * sold["units"]).sum()) / n \
        if n > 0 else 0.0
    matched = p[p["out_kind"] != ""]
    negative = float(matched.loc[(matched["out_day"] < matched["in_day"]).to_numpy(), "units"].sum())
    return {"days_to_sale": mean_days, "shipped_sold": n,
            "shipped_unsold": float(k.loc[k["out_kind"] == "", "units"].sum()),
            "fifo_negative_units": negative}


# ---------------------------------------------------------------------------
# All of them
# ---------------------------------------------------------------------------


def _shares(run_, w, cell_map, start: date) -> np.ndarray:
    """The arm's size shares: from the run's physical gross sales up to the start of the window."""
    sales = _table(run_, "sales", ["store_id", "product_id", "units"], None, _ts(start) - pd.Timedelta(days=1))
    sales = sales[sales["units"].to_numpy() > 0]
    idx = _CellIndex(cell_key(w))
    C = len(cell_map.cell_sku)
    total = _stock_c(sales, idx, C)
    return store_size_shares(total[None, :], cell_map, 1)


def _arm_cap(run_) -> float:
    k = run_.logs.get("replenishment")
    t = k.loc[k["item"] == "cap", "value"] if _is_arm_log(run_) else pd.Series(dtype=float)
    return float(t.iloc[0]) if len(t) else np.inf


def compute(run_, w, start: date = GAME_START, end: date = GAME_END, *,
            cap_ref: float | None = None) -> dict[str, float]:
    """The run's window metrics (module note). `w` the run's world (public fields only);
    `cap_ref` the fill denominator of an arm with an infinite cap."""
    cell_map = build_cell_map(w)
    idx = _CellIndex(cell_key(w))
    C = len(cell_map.cell_sku)

    truth = _table(run_, "truth", _TRUTH, start, end)
    truth = truth[_physical(truth)].reset_index(drop=True)
    result = customer_metrics(truth)

    if _is_arm_log(run_):
        week = week_table(run_)
        week = week[_in_window(week, start, end)] if len(week) else week
    else:
        week = _lumoda_week(run_, w, start, end)
    result |= week_metrics(week, _arm_cap(run_), cap_ref)
    dc = _table(run_, "dc_stock", ["product_id", "units"], start, end)
    result["dc_empty_loss_share_pct"] = dc_empty_loss_share(truth, dc)
    del truth, dc

    stock = _table(run_, "stock", ["store_id", "product_id", "units"], None, end)
    last = _last_snapshot(stock, end)
    st_last = stock[(pd.to_datetime(stock["date"]).dt.normalize() == last).to_numpy()]
    result["store_stock_end"] = float(st_last["units"].to_numpy()[_physical(st_last)].sum(dtype=np.int64))
    stock_c = _stock_c(st_last, idx, C)
    universe = pair_universe(w, cell_map, last)
    result |= broken_pairs(stock_c, cell_map, universe)
    result["size_deviation"] = size_deviation(stock_c, _shares(run_, w, cell_map, start), cell_map, universe)

    result |= time_to_sale(run_, w, start, end)

    # STR: physical sales in the window / (stock at the start of the window + inflows in the window)
    start_snap = _last_snapshot(stock, start)
    st_start = stock[(pd.to_datetime(stock["date"]).dt.normalize() == start_snap).to_numpy()]
    stock_start = float(st_start["units"].to_numpy()[_physical(st_start)].sum(dtype=np.int64))
    del stock
    sv = _table(run_, "shipment", ["destination", "units"], start_snap, end, column="arrival_date")
    inflow = float(sv["units"].to_numpy()[_physical(sv, "destination") & (sv["destination"].astype(str) != DC)
                                          .to_numpy()].sum(dtype=np.int64))
    sa = _table(run_, "sales", ["store_id", "units"], start, end)
    sales = float(sa["units"].to_numpy()[_physical(sa) & (sa["units"].to_numpy() > 0)].sum(dtype=np.int64))
    result["physical_sales_units"] = sales
    result["str"] = _rate(sales, stock_start + inflow)
    return {a: float(v) for a, v in result.items()}


def line_breakdown(run_, w, start: date = GAME_START, end: date = GAME_END) -> pd.DataFrame:
    """Per line: `demand_units, sales_units, lost_sales_rate, availability, store_stock_end,
    shipped_units` (physical, window). The total mixes NOS with Collection; what the same
    rule does to each shows here."""
    u_line = pd.Series(w.options["line"].to_numpy().astype(str)[np.asarray(w.sku_option)],
                       index=w.products["product_id"].astype(str).to_numpy())
    truth = _table(run_, "truth", ["store_id", "product_id", "demand", "own_sales", "unmet_demand",
                                   "substituted", "permanent_loss"], start, end)
    truth = truth[_physical(truth)]
    gl = truth["product_id"].astype(str).map(u_line).to_numpy()
    stock = _table(run_, "stock", ["store_id", "product_id", "units"], None, end)
    last = _last_snapshot(stock, end)
    st = stock[(pd.to_datetime(stock["date"]).dt.normalize() == last).to_numpy() & _physical(stock)]
    sl = st["product_id"].astype(str).map(u_line).to_numpy()
    sv = _table(run_, "shipment", ["destination", "product_id", "units", "type"], start, end)
    sv = sv[(sv["type"].astype(str) == REPL).to_numpy() & _physical(sv, "destination")]
    vl = sv["product_id"].astype(str).map(u_line).to_numpy()
    rows = []
    # Lines in canonical order (the Turkish edition's `sorted(set(...))` of the line labels)
    for line in ordering.sort_values(u_line.unique(), "line"):
        m = gl == line
        o = customer_metrics(truth[m])
        rows.append({"line": line, "demand_units": o["demand_units"], "sales_units": o["sales_units"],
                     "lost_sales_rate": o["lost_sales_rate"], "availability": o["availability"],
                     "store_stock_end": float(st["units"].to_numpy()[sl == line].sum(dtype=np.int64)),
                     "shipped_units": float(sv["units"].to_numpy()[vl == line].sum(dtype=np.int64))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Conservation
# ---------------------------------------------------------------------------


def _keeps_ledger(run_) -> bool:
    """Whether, by the meta, the arm keeps a shadow ledger (the unconstrained Lumoda arm
    does not)."""
    p = getattr(run_, "meta", {}).get("policies", {}).get("replenishment", {}).get("parameters", {})
    arm = p.get("arm") if isinstance(p, dict) else None
    if arm is None:
        return False
    return not (arm == "lumoda" and p.get("settings", {}).get("unconstrained"))


def check(run_) -> None:
    """Conservation: in the hidden truth own sales ≤ demand, unmet demand = demand − own
    sales, 0 ≤ permanent loss ≤ unmet demand; in the arm's log on every Monday the shadow
    ledger (closed + loose after reconciliation) − shipped = closed + loose after the
    dispatch. (The ledger's invariant with the DC is checked inside the run at every
    reconciliation; if it breaks the run stops with an `AssertionError`.) If the log of an
    arm that keeps a ledger (its log has `shipped_units`, or by its meta any arm other
    than the unconstrained Lumoda) lacks the `rec_*` / `ledger_*` items, also
    `AssertionError`. `compare_with_shipments` is the caller's job."""
    g = run_.table("truth", ["demand", "own_sales", "unmet_demand", "permanent_loss"])
    t, k = g["demand"].to_numpy(np.int64), g["own_sales"].to_numpy(np.int64)
    kr, kk = g["unmet_demand"].to_numpy(np.int64), g["permanent_loss"].to_numpy(np.int64)
    if (k > t).any() or (k < 0).any():
        raise AssertionError(f"sales exceed demand: {int(((k > t) | (k < 0)).sum())} cell-days")
    if (kr != t - k).any():
        raise AssertionError("unmet demand ≠ demand − own sales")
    if (kk < 0).any() or (kk > kr).any():
        raise AssertionError("permanent loss outside the unmet demand")
    del g
    if _is_arm_log(run_):
        h = week_table(run_)
        required = {"rec_closed_units", "rec_loose_units", "ledger_closed_units", "ledger_loose_units",
                    "shipped_units"}
        if "shipped_units" in h.columns or _keeps_ledger(run_):
            missing = required - set(h.columns)
            if missing:
                raise AssertionError(f"item missing from the log of an arm that keeps a ledger: {sorted(missing)}")
            before = h["rec_closed_units"] + h["rec_loose_units"] - h["shipped_units"]
            after = h["ledger_closed_units"] + h["ledger_loose_units"]
            if not np.allclose(before.to_numpy(float), after.to_numpy(float)):
                raise AssertionError("shadow ledger log: reconciliation − dispatch ≠ after the dispatch")
