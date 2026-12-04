"""Decision-time computations — on the engine's view (the in-engine twin).

Two jobs:

    daily_from_view(g, pool)    view (with the history record) → the shared daily
                                table form (`stock.daily_store` + `daily_online`)
                                + Simple's feature columns.
                                `censoring.decision_demand` takes it in the same form
                                as the daily table built from the published tables
                                (Ruling R5: two paths, one function).
    state_from_view(g, ids)     the chain state on the decision morning
                                (`candidate.STATE_COLUMNS`), the counterpart of
                                `candidate.state_from_tables` on the table path

and the helpers of the allocation rules (`CellIndex`, `cell_rates`, `adjusted`).

THE VIEW. The engine gives every policy an English view of its decision morning
(`engine` relabels the generator's view at the boundary): `g.world` (the public face
of the world: stores, products, options, calendar … under their English names, the
cell arrays), `g.day`, `g.date`, the stock arrays and the histories.

DAILY TABLE (R5). The engine must run with `simulate(..., history=True)` (Ruling R6;
`repeat_order.engine.run` turns it on when a policy carries `needs_history`): the view
then carries the before-sales stock history, the price change record and the Monday
snapshots. The rows are the shared definition's:

  * store cell-day: the cell has a snapshot on that week's Monday and on the next
    Monday (a full week), the store is open that day (opening ≤ day < closing,
    outside a refurbishment; `stores`, `store_events`), day ≥ the product's launch.
    The shared table's "never-stocked cell" rule (whole window) is not here; its
    decision-time counterpart is applied by `censoring.decision_demand` on both paths.
  * ONL SKU-day: launch ≤ day < exit.
  * `stock_before_sales` from the engine's record (physical: the shelf before sales;
    ONL: the next morning's DC stock + the day's net online sales), `gross_sales` =
    `sales_history`; day state: out_of_stock (stock_before_sales ≤ 0), sold_out
    (gross ≥ stock_before_sales), in_stock.
  * the window `WINDOW` (the published tables' and `prepare`'s window); row order the
    same as `prepare`'s file (year by year; stores first, then online; day, store,
    product); ids as `category` over all the world's ids, in canonical order.
  * no `net_sales` (the view has no return history; the estimator does not read it).

The features are added with the shared `features.add`, by putting the same tables as
the published ones into an in-memory DuckDB: the dimension tables (`product`,
`season`, `store`, `calendar`, `promotion`) are public fields of the world; the
`price` panel is built from the price change record with the published definition
(option × lane × week: the rate on the week's last day, only weeks overlapping the
cell window, 4 decimals), only for the weeks ENDED by the decision date
(week + 7 ≤ t). The decision date must be a Monday.

LEAK. This module reads only the view's fields and the world's public fields
(`tests/test_leak.py`, list of hidden fields); no row of today or later is in the
view.
"""

from dataclasses import dataclass
from datetime import date

import duckdb
import numpy as np
import pandas as pd
from retail_analytics import features, order
from retail_analytics import prepare as shared_prepare

from .candidate import STATE_COLUMNS

WINDOW = (date(2023, 1, 1), date(2025, 12, 31))   # the published tables, prepare.WINDOW
SIMPLE_FEATURES = list(shared_prepare.ESTIMATOR_FEATURES["simple"])
STATES = ["in_stock", "sold_out", "out_of_stock"]
LANES = ("mainline", "outlet", "online")
ONLINE_TYPE = "Online"
REFURBISHMENT = "refurbishment"
_NEVER = np.iinfo(np.int64).max // 4


@dataclass
class CellIndex:
    """The world's option → cell / SKU indexes (computed once)."""

    cells: list          # option → cell indexes (assortment order)
    skus: list           # option → SKU indexes

    @classmethod
    def build(cls, world) -> "CellIndex":
        O = len(world.options)
        co = np.asarray(world.cell_option)
        idx = np.argsort(co, kind="stable")
        bounds = np.searchsorted(co[idx], np.arange(O + 1))
        cells = [idx[bounds[o]:bounds[o + 1]] for o in range(O)]
        so = np.asarray(world.sku_option)
        idx_s = np.argsort(so, kind="stable")
        bounds_s = np.searchsorted(so[idx_s], np.arange(O + 1))
        skus = [idx_s[bounds_s[o]:bounds_s[o + 1]] for o in range(O)]
        return cls(cells=cells, skus=skus)


# ---------------------------------------------------------------------------
# Daily table (Ruling R5)
# ---------------------------------------------------------------------------


def _day(dates, day0: pd.Timestamp) -> np.ndarray:
    """Date(s) → engine day index (NaT → _NEVER)."""
    t = pd.to_datetime(pd.Series(np.atleast_1d(dates)))
    g = ((t - day0).dt.days).to_numpy(dtype=float)
    return np.where(np.isnan(g), _NEVER, g).astype(np.int64)


class DailyBuilder:
    """The fixed parts of a world (id universes, cell indexes, store calendar,
    dimension tables) and with them `__call__(g, pool)` → the daily table."""

    def __init__(self, world):
        w = world
        self.world = w
        self.co = np.asarray(w.cell_option, dtype=np.int64)
        self.cs = np.asarray(w.cell_sku, dtype=np.int64)
        self.cm = np.asarray(w.cell_store, dtype=np.int64)
        self.onl = np.asarray(w.cell_online, dtype=bool)
        self.outlet = np.asarray(w.cell_outlet_transfer, dtype=bool)
        self.lane = np.where(self.onl, 2, np.where(self.outlet, 1, 0))
        stores = w.stores
        products = w.products
        self.store_id = stores["store_id"].astype(str).to_numpy()
        self.product_id = products["product_id"].astype(str).to_numpy()
        self.option_id = w.options["option_id"].astype(str).to_numpy()
        # Category universes and codes (shared `stock._categories`: canonical order,
        # the whole table)
        self.store_cat = order.categories("store_id", self.store_id)
        self.product_cat = order.categories("product_id", self.product_id)
        self.option_cat = order.categories("option_id", set(products["option_id"].astype(str)))
        self.store_code = self.store_cat.get_indexer(self.store_id)
        self.product_code = self.product_cat.get_indexer(self.product_id)
        self.option_code = self.option_cat.get_indexer(self.option_id)
        self.online_m = (stores["type"].astype(str) == ONLINE_TYPE).to_numpy()
        onl_c = np.flatnonzero(self.onl)
        self.onl_cell = np.full(len(products), -1, dtype=np.int64)
        self.onl_cell[self.cs[onl_c]] = onl_c
        self.idx = CellIndex.build(w)
        self._day0 = None
        self._con = None

    # --- constants (on the first view, on the day-index axis) ---------------------
    def _prepare(self, g) -> None:
        day0 = pd.Timestamp(g.date).normalize() - pd.Timedelta(days=int(g.day))
        if self._day0 is not None:
            if day0 != self._day0:
                raise ValueError("DailyBuilder: the view's calendar changed")
            return
        if day0.dayofweek != 0:
            raise ValueError(f"engine day 0 must be a Monday: {day0.date()}")
        self._day0 = day0
        w = self.world
        stores = w.stores
        self.opening = _day(stores["opening_date"], day0)                    # NaT: never open
        closing = _day(stores["closing_date"], day0)
        self.closing = closing                                               # NaT: _NEVER
        ev = w.store_events
        ref = ev[ev["event"].astype(str) == REFURBISHMENT]
        position = {m: i for i, m in enumerate(self.store_id)}
        self.refurbishment = [(position[str(m)], int(b), int(e)) for m, b, e in zip(
            ref["store_id"], _day(ref["event_date"], day0), _day(ref["event_end_date"], day0))]
        products = w.products
        self.p_launch = _day(products["launch_date"], day0)
        self.p_exit = _day(products["exit_date"], day0)
        self.window = (int(_day(pd.Timestamp(WINDOW[0]), day0)[0]),
                       int(_day(pd.Timestamp(WINDOW[1]), day0)[0]))
        # the cell window of the (option, lane) pairs (the published `price` table's definition)
        pair = self.co * 3 + self.lane
        self.pairs, inverse = np.unique(pair, return_inverse=True)
        self.pair_open = np.full(len(self.pairs), _NEVER, dtype=np.int64)
        self.pair_close = np.full(len(self.pairs), -_NEVER, dtype=np.int64)
        np.minimum.at(self.pair_open, inverse, np.asarray(w.cell_open, dtype=np.int64))
        np.maximum.at(self.pair_close, inverse, np.asarray(w.cell_close, dtype=np.int64))
        con = duckdb.connect()
        for name, df in (("product", products), ("season", w.seasons), ("store", stores),
                         ("calendar", w.calendar), ("promotion", w.promotions)):
            con.register(name, df)
        self._con = con

    def is_open(self, m: np.ndarray, d: np.ndarray) -> np.ndarray:
        """Is store `m` open on day `d` (rule c of the shared `daily_store`)."""
        ok = (self.opening[m] <= d) & (d < self.closing[m])
        for tm, b, e in self.refurbishment:
            ok &= ~((m == tm) & (d >= b) & (d < e))
        return ok

    # --- pool ----------------------------------------------------------------------
    def _pool(self, pool: pd.DataFrame, t: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(option index, start day, end day) — end ≤ t; an id not in the world raises
        ValueError."""
        p = pool.drop_duplicates("option_id")
        mapping = pd.Index(self.option_id)
        o = mapping.get_indexer(p["option_id"].astype(str))
        if (o < 0).any():
            raise ValueError(f"an option of the pool is not in the world: {list(p['option_id'][o < 0][:5])}")
        start = _day(p["start"], self._day0)
        end = _day(p["end"], self._day0) if "end" in p.columns else np.full(len(p), _NEVER)
        return o, start, np.minimum(end, t)

    @staticmethod
    def _ranges(start: np.ndarray, end: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The days [start, end) per row: (owner row index, day)."""
        n = np.maximum(end - start, 0)
        owner = np.repeat(np.arange(len(n)), n)
        start_r = np.repeat(start, n)
        offset = np.arange(int(n.sum())) - np.repeat(np.cumsum(n) - n, n)
        return owner, start_r + offset

    def _snapshots(self, g, p0: int, p1: int) -> np.ndarray:
        """[week, C] bool: does the cell have a snapshot on the Mondays p0..p1."""
        F = np.zeros(((p1 - p0) // 7 + 1, len(self.co)), dtype=bool)
        for day, cells, *_ in g.stock_snapshots:
            if p0 <= day <= p1 and day % 7 == 0:
                F[(day - p0) // 7, np.asarray(cells)] = True
        return F

    def _rows(self, g, pool: pd.DataFrame):
        t = int(g.day)
        o, start, end = self._pool(pool, t)
        w_start, w_end = self.window
        start = np.maximum(start, w_start)
        end = np.minimum(end, w_end + 1)
        chosen = np.zeros(len(self.world.options), dtype=bool)
        chosen[o] = True
        o_start = np.full(len(chosen), _NEVER, dtype=np.int64)
        o_end = np.full(len(chosen), -_NEVER, dtype=np.int64)
        o_start[o], o_end[o] = start, end

        # Store cells
        c = np.flatnonzero(chosen[self.co] & ~self.onl)
        cb = np.maximum(o_start[self.co[c]], self.p_launch[self.cs[c]])
        ce = o_end[self.co[c]]
        i, d = self._ranges(cb, ce)
        c_r = c[i]
        if len(d):
            p = d - d % 7
            p0 = int(p.min())
            F = self._snapshots(g, p0, t)
            w0, w1 = (p - p0) // 7, (p - p0) // 7 + 1
            full = (w1 < F.shape[0])
            full[full] = F[w0[full], c_r[full]] & F[w1[full], c_r[full]]
            m = self.cm[c_r]
            keep = full & self.is_open(m, d)
            c_r, d = c_r[keep], d[keep]
        store = (d, c_r)

        # Online SKUs
        sk = np.flatnonzero(chosen[np.asarray(self.world.sku_option)])
        oc = self.onl_cell[sk]
        if (oc < 0).any():
            raise ValueError("a SKU has no ONL cell (the shared table counts every SKU online)")
        so_ = np.asarray(self.world.sku_option)[sk]
        ob = np.maximum(o_start[so_], self.p_launch[sk])
        oe = np.minimum(o_end[so_], self.p_exit[sk])
        i, d2 = self._ranges(ob, oe)
        online = (d2, oc[i])
        return store, online

    def _price(self, g, pool_o: np.ndarray) -> pd.DataFrame:
        """The price panel of the pool's options: the window weeks ended by the decision date."""
        t = int(g.day)
        w_start, w_end = self.window
        mondays = np.arange(w_start + (-w_start) % 7, w_end + 1, 7, dtype=np.int64)
        mondays = mondays[mondays + 7 <= t]
        ci = np.flatnonzero(np.isin(self.pairs // 3, pool_o))
        inside = ((mondays[None, :] + 7 > self.pair_open[ci, None])
                  & (mondays[None, :] < self.pair_close[ci, None]))
        a, b = np.nonzero(inside)
        pair = self.pairs[ci[a]]
        query = mondays[b] + 6
        parts = [p for p in g.price_history if len(p[1])]
        rate = np.zeros(len(pair))
        if parts:
            fd = np.concatenate([np.full(len(p[1]), p[0], dtype=np.int64) for p in parts])
            fo = np.concatenate([np.asarray(p[1], dtype=np.int64) for p in parts])
            fl = np.concatenate([np.asarray(p[2], dtype=np.int64) for p in parts])
            fr = np.concatenate([np.asarray(p[3], dtype=float) for p in parts])
            key = fo * 3 + fl
            BIG = 10_000_000
            # the same day: record order, the last one holds
            idx = np.lexsort((np.arange(len(fd)), fd, key))
            kf = key[idx] * BIG + fd[idx]
            j = np.searchsorted(kf, pair * BIG + query, side="right") - 1
            valid = (j >= 0) & (kf[np.maximum(j, 0)] // BIG == pair)
            rate = np.where(valid, fr[idx][np.maximum(j, 0)], 0.0)
        return pd.DataFrame({
            "week_start": (self._day0 + pd.to_timedelta(mondays[b], unit="D")).to_numpy("datetime64[ns]"),
            "option_id": self.option_id[pair // 3],
            "price_lane": np.array(LANES)[pair % 3],
            "markdown_rate": np.round(rate, 4),
        })

    def __call__(self, g, pool: pd.DataFrame, with_features: bool = True) -> pd.DataFrame:
        if g.before_sales_history is None:
            raise ValueError("daily_from_view: the view carries no history; run the engine with "
                             "history (repeat_order.engine.run: needs_history = True on the policy)")
        if int(g.day) % 7 != 0:
            raise ValueError(f"daily_from_view: the decision date must be a Monday (day {g.day})")
        self._prepare(g)
        (dm, cm), (do, co) = self._rows(g, pool)
        SO = np.asarray(g.before_sales_history)
        SA = np.asarray(g.sales_history)
        day = np.concatenate([dm, do])
        cell = np.concatenate([cm, co])
        channel = np.concatenate([np.zeros(len(dm), np.int8), np.ones(len(do), np.int8)])
        mk, uk = self.store_code[self.cm[cell]], self.product_code[self.cs[cell]]
        dates = (self._day0 + pd.to_timedelta(day, unit="D"))
        year = dates.year.to_numpy()
        idx = np.lexsort((uk, mk, day, channel, year))
        day, cell, mk, uk = day[idx], cell[idx], mk[idx], uk[idx]
        so = SO[day, cell].astype(np.int32)
        gross = SA[day, cell].astype(np.int32)
        state = np.where(so <= 0, 2, np.where(gross >= so, 1, 0)).astype(np.int8)
        df = pd.DataFrame({
            "date": dates.to_numpy("datetime64[ns]")[idx],
            "store_id": pd.Categorical.from_codes(mk, categories=self.store_cat),
            "product_id": pd.Categorical.from_codes(uk, categories=self.product_cat),
            "option_id": pd.Categorical.from_codes(self.option_code[self.co[cell]], categories=self.option_cat),
            "stock_before_sales": so,
            "gross_sales": gross,
            "day_state": pd.Categorical.from_codes(state, categories=STATES),
        })
        if not with_features:
            return df
        o, _, _ = self._pool(pool, int(g.day))
        self._con.register("price", self._price(g, o))
        return features.add(self._con, df, SIMPLE_FEATURES)


def daily_from_view(g, pool: pd.DataFrame, builder: DailyBuilder | None = None,
                    with_features: bool = True) -> pd.DataFrame:
    """The shared daily table rows of the decision pool (`option_id, start[, end]`),
    `[start, min(end, g.day))`, with Simple's features (module note). `builder`
    keeps the same world's constants between calls."""
    builder = builder if builder is not None else DailyBuilder(g.world)
    return builder(g, pool, with_features=with_features)


# ---------------------------------------------------------------------------
# State on the decision morning
# ---------------------------------------------------------------------------


def state_from_view(g, option_ids, idx: CellIndex | None = None) -> pd.DataFrame:
    """The chain state of the options on the decision morning (`STATE_COLUMNS`), from
    the view.

    The same definitions as the table path (`candidate.state_from_tables`): sold
    (gross sales up to yesterday evening, ONL included), shipped (DC to stores), str,
    rpt_count; the in-stock and broken store shares from this morning's Monday
    snapshot (the stores seen in the snapshot). The inventory parts in their order at
    the decision time: store and in transit after this morning's arrivals
    (`store_stock`, `in_transit`), DC after this morning's deliveries, on order the
    orders not delivered yet. Their totals (inventory position, ip) can only be
    smaller than the table path's, for two reasons (tied unit for unit in the test):
      * the quality rejection of an order delivered this morning: on the table path
        the order counts as open (full units), in the view it enters the DC net of the
        rejection;
      * goods that left a store for the DC this morning before the RPT decision (step
        4 closure transfer, step 6 recall): on the table path in the morning snapshot,
        in the view neither in the store nor in transit to a store (`in_transit` is
        only towards stores) nor in the DC.
    The option's exit day adds a third (a cell whose window closes is not in that
    morning's snapshot); the exit day is not a decision week (h ≤ 6)."""
    w = g.world
    idx = idx or CellIndex.build(w)
    mapping = pd.Index(w.options["option_id"].astype(str))
    ids = pd.Index(pd.unique(pd.Series(list(option_ids), dtype=object).astype(str)), name="option_id")
    o = mapping.get_indexer(ids)
    if (o < 0).any():
        raise ValueError(f"an option not in the world: {list(ids[o < 0][:5])}")
    snap = next((p for p in reversed(g.stock_snapshots or ()) if p[0] == g.day), None)
    stock_snap = np.full(len(w.cell_option), -1, dtype=np.int64)
    if snap is not None:
        stock_snap[np.asarray(snap[1])] = np.asarray(snap[2])
    cm = np.asarray(w.cell_store)
    on_order = {}
    for s in g.open_orders:
        on_order[s["option"]] = on_order.get(s["option"], 0) + int(np.sum(s["units"]))
    rows = []
    for oi in o:
        c = idx.cells[oi]
        fc = c[stock_snap[c] >= 0]
        if len(fc):
            mu, inverse = np.unique(cm[fc], return_inverse=True)
            full = np.bincount(inverse, stock_snap[fc] > 0, len(mu)) > 0
            empty = np.bincount(inverse, stock_snap[fc] == 0, len(mu)) > 0
            in_stock_share, broken_share = float(full.mean()), float((full & empty).mean())
        else:
            in_stock_share = broken_share = 0.0
        sold = float(g.sold_option[oi])
        shipped = float(g.shipped_option[oi])
        rows.append({
            "sold": sold, "shipped": shipped,
            "str": sold / shipped if shipped > 0 else 0.0,
            "dc_units": float(np.asarray(g.dc_stock)[idx.skus[oi]].sum()),
            "store_units": float(np.asarray(g.store_stock)[c].sum()),
            "in_transit": float(np.asarray(g.in_transit)[c].sum()),
            "on_order": float(on_order.get(int(oi), 0)),
            "in_stock_store_share": in_stock_share, "broken_store_share": broken_share,
            "rpt_count": int(g.rpt_count[oi]),
        })
    r = pd.DataFrame(rows, columns=list(STATE_COLUMNS))
    r.insert(0, "option_id", ids.to_numpy())
    return r


# ---------------------------------------------------------------------------
# Allocation helpers (cell rate adjusted for in-stock days)
# ---------------------------------------------------------------------------


def cell_rates(s: np.ndarray, st: np.ndarray, sku: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """The daily rate per cell (adjusted for in-stock days, assigned to out-of-stock).

    s, st     the cell's sales and in-stock days in the window
    An out-of-stock cell: the pooled rate of the same SKU's in-stock cells × weight /
    those cells' mean weight; if the SKU has no in-stock cell, the same at option
    level. For allocation shares (relaunch, `allocation`); not a demand estimate (that
    is `censoring.decision_demand`)."""
    s = s.astype(float)
    st = st.astype(float)
    stocked = st > 0
    rate = np.full(len(s), np.nan)
    rate[stocked] = s[stocked] / st[stocked]
    if (~stocked).any():
        if stocked.any():
            sk_u, inverse = np.unique(sku, return_inverse=True)
            n = len(sk_u)
            ss = np.bincount(inverse, np.where(stocked, s, 0.0), n)
            sst = np.bincount(inverse, np.where(stocked, st, 0.0), n)
            sw = np.bincount(inverse, np.where(stocked, weight, 0.0), n)
            sn = np.bincount(inverse, stocked.astype(float), n)
            r_sku = np.divide(ss, sst, out=np.full(n, np.nan), where=sst > 0)
            wbar = np.divide(sw, sn, out=np.full(n, np.nan), where=sn > 0)
            assigned = r_sku[inverse] * weight / wbar[inverse]
            r_opt = s[stocked].sum() / st[stocked].sum()
            assigned_o = r_opt * weight / max(weight[stocked].mean(), 1e-12)
            assigned = np.where(np.isnan(assigned), assigned_o, assigned)
            rate[~stocked] = assigned[~stocked]
        else:
            rate[~stocked] = 0.0
    return rate


def adjusted(g, cells: np.ndarray, weight: np.ndarray, start: int, end: int):
    """In the [start, end) window of `cells`: raw sales x, adjusted demand D and the
    cell rates (`cell_rates`; `weight` assigns the out-of-stock cells)."""
    if end <= start:
        return 0.0, 0.0, np.zeros(len(cells))
    S = np.asarray(g.sales_history)[start:end, cells]
    F = np.asarray(g.in_stock_history)[start:end, cells]
    s, st = S.sum(axis=0), F.sum(axis=0)
    rate = cell_rates(s, st, np.asarray(g.world.cell_sku)[cells], weight)
    return float(s.sum()), float((rate * (end - start)).sum()), rate
