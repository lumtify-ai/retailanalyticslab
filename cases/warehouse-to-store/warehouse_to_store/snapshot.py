"""The decision-time Simple forecast (the `rule_simple` arm): on the engine's `View`,
last week's censoring-corrected demand with the shared `demand.Simple(decision_date=t)`.

A copy of parts of the RPT case's `repeat_order/snapshot.py` (`DailyBuilder`) and
`repeat_order/censoring.py` (pool rows, decision-time demand): `cases/rpt/` and
`cases/shared/` do not change (RPT's run cache depends on their code digest; the
reason for Ruling R1). Differences: physical store cells only (the arms do not touch
online, R14); the decision pool is one common window (`[t − WINDOW_DAYS, t)`), not a
window per option; the rows carry the cell index (`cell`).

    decision_time_forecast(view, multipliers, cell_map)   float[pairs]: the [t−7, t−1]
                                                          demand estimate

**Forecast.** Per pair, the gross sales of `[t−7, t−1]` (every physical cell-day,
`sales_history`) + Simple's loss (only on the rows of the shared daily table: an
`out_of_stock` day λ̂, a day `sold_out` within the day E[D | D ≥ s] − s; the shared
`lost_sales.write_losses`). The Simple counterpart of the rule's censoring correction
(sales ÷ in-stock days × 7); the week factor and the safety stock are the caller's (the
arm's) job. Online pairs 0.

**Pool.** The in-stock days Simple learns from: the options of the physical cells with
an in-stock day or a sale in `[t − WINDOW_DAYS, t)`, in the same window. 28 days: the
±14-day neighbourhood of the target days (`[t−7, t−1]`; `Simple`'s neighbour days) is
cut at `t − 1` at decision time, so it reaches back to `t − 21` at the earliest; one
more week for the nearest-28-days fallback and the size share.

**Daily table** (`DailyBuilder`; RPT's `snapshot` note, the shared
`stock.daily_store` definition). The engine must run with the history record
(`engine.run(..., history=True)`; the policy carries `needs_history = True`): the
`View` then carries the before-sales stock history, the price change record and the
Monday snapshots. A store cell-day: the cell has a snapshot on that week's Monday and on
the next Monday (a full week), the store is open that day (opening ≤ day < closing,
outside a refurbishment), day ≥ the product's launch, day inside the published window.
`stock_before_sales` from the engine's record, `gross_sales` = `sales_history`; state:
out_of_stock (stock_before_sales ≤ 0), sold_out (gross ≥ stock_before_sales), in_stock.
A cell never stocked in the window (every day `out_of_stock`, no sales) drops (the
assortment at decision time). The features with the shared `features.add`, from the
world's public dimension tables (`product`, `season`, `store`, `calendar`,
`promotion`) and a `price` panel built from the price change record with the published
definition (only the weeks ended by the decision date). The id categories are in
canonical order (the Turkish edition sorts its ids as text): the rows, the codes and
Simple's pools come out in the Turkish edition's order.

**Multipliers** (`Multipliers`): known at decision time, built once before the game with
`prepare.multipliers_closed(con, daily_parquet, GAME_START)` (the caller's job).

LEAK. Reads only the `View`'s fields and the world's public fields; the rows of the
history arrays at `t` and later, the snapshots and price records after `t` are not
read (even when the array is longer; `test_snapshot_does_not_see_the_future`). This
module does not import `perakende_veri`, `warehouse_to_store.engine` or the referee.
"""

from datetime import date

import duckdb
import numpy as np
import pandas as pd
from retail_analytics import features, order
from retail_analytics import lost_sales as shared_lost_sales
from retail_analytics import prepare as shared_prepare
from retail_analytics.demand import Simple
from retail_analytics.multipliers import Multipliers, codes

from .source import CellMap

WINDOW = (date(2023, 1, 1), date(2025, 12, 31))   # the published tables (RPT `snapshot.WINDOW`)
WINDOW_DAYS = 28                                  # Simple's pool: [t − 28, t)
NEIGHBOUR_DAYS = 14                               # Simple's neighbourhood (the shared default)
SIMPLE_FEATURES = list(shared_prepare.ESTIMATOR_FEATURES["simple"])
OBSERVED = ("date", "store_id", "product_id", "option_id", "stock_before_sales", "gross_sales", "day_state")
STATES = ["in_stock", "sold_out", "out_of_stock"]
LANES = ("mainline", "outlet", "online")
REFURBISHMENT = "refurbishment"
_NEVER = np.iinfo(np.int64).max // 4


def _day(dates, day0: pd.Timestamp) -> np.ndarray:
    """Date(s) → engine day index (NaT → _NEVER)."""
    t = pd.to_datetime(pd.Series(np.atleast_1d(dates)))
    g = ((t - day0).dt.days).to_numpy(dtype=float)
    return np.where(np.isnan(g), _NEVER, g).astype(np.int64)


# ---------------------------------------------------------------------------
# Daily table (RPT `snapshot.DailyBuilder`, store cells only)
# ---------------------------------------------------------------------------


class DailyBuilder:
    """The fixed parts of a world (id universes, store calendar, dimension tables) and
    with them `__call__(view, options, start)` → the daily table."""

    def __init__(self, world):
        w = world
        self.w = w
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
        # Category universes and codes (the shared `stock._categories`: canonical order,
        # the whole table; the Turkish edition sorts the ids as text)
        self.store_cat = order.categories("store_id", self.store_id)
        self.product_cat = order.categories("product_id", self.product_id)
        self.option_cat = order.categories("option_id", set(products["option_id"].astype(str)))
        self.store_code = self.store_cat.get_indexer(self.store_id)
        self.product_code = self.product_cat.get_indexer(self.product_id)
        self.option_code = self.option_cat.get_indexer(self.option_id)
        self._day0 = None
        self._con = None

    # --- constants (on the first view, on the day-index axis) ---------------------
    def _prepare(self, view) -> None:
        day0 = pd.Timestamp(view.date).normalize() - pd.Timedelta(days=int(view.day))
        if self._day0 is not None:
            if day0 != self._day0:
                raise ValueError("DailyBuilder: the view's calendar changed")
            return
        if day0.dayofweek != 0:
            raise ValueError(f"engine day 0 must be a Monday: {day0.date()}")
        self._day0 = day0
        w = self.w
        stores = w.stores
        self.opening = _day(stores["opening_date"], day0)                   # NaT: never open
        self.closing = _day(stores["closing_date"], day0)                   # NaT: _NEVER
        ev = w.store_events
        ref = ev[ev["event"].astype(str) == REFURBISHMENT]
        position = {m: i for i, m in enumerate(self.store_id)}
        self.refurbishment = [(position[str(m)], int(b), int(e)) for m, b, e in zip(
            ref["store_id"], _day(ref["event_date"], day0), _day(ref["event_end_date"], day0))]
        self.p_launch = _day(w.products["launch_date"], day0)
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
        for name, df in (("product", w.products), ("season", w.seasons), ("store", stores),
                         ("calendar", w.calendar), ("promotion", w.promotions)):
            con.register(name, df)
        self._con = con

    def is_open(self, m: np.ndarray, d: np.ndarray) -> np.ndarray:
        """Is store `m` open on day `d` (rule c of the shared `daily_store`)."""
        ok = (self.opening[m] <= d) & (d < self.closing[m])
        for tm, b, e in self.refurbishment:
            ok &= ~((m == tm) & (d >= b) & (d < e))
        return ok

    @staticmethod
    def _ranges(start: np.ndarray, end: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The days [start, end) per row: (owner row index, day)."""
        n = np.maximum(end - start, 0)
        owner = np.repeat(np.arange(len(n)), n)
        start_r = np.repeat(start, n)
        offset = np.arange(int(n.sum())) - np.repeat(np.cumsum(n) - n, n)
        return owner, start_r + offset

    def _snapshots(self, view, p0: int, p1: int) -> np.ndarray:
        """[week, C] bool: does the cell have a snapshot on the Mondays p0..p1."""
        F = np.zeros(((p1 - p0) // 7 + 1, len(self.co)), dtype=bool)
        for day, cells, *_ in view.stock_snapshots:
            if p0 <= day <= p1 and day % 7 == 0:
                F[(day - p0) // 7, np.asarray(cells)] = True
        return F

    def _rows(self, view, options: np.ndarray, start: int) -> tuple[np.ndarray, np.ndarray]:
        """(day, cell): the `[start, t)` days of the store cells of `options` (module note)."""
        t = int(view.day)
        w_start, w_end = self.window
        chosen = np.zeros(len(self.w.options), dtype=bool)
        chosen[options] = True
        c = np.flatnonzero(chosen[self.co] & ~self.onl)
        cb = np.maximum(max(start, w_start), self.p_launch[self.cs[c]])
        ce = np.full(len(c), min(t, w_end + 1), dtype=np.int64)
        i, d = self._ranges(cb, ce)
        c_r = c[i]
        if len(d):
            p = d - d % 7
            p0 = int(p.min())
            F = self._snapshots(view, p0, t)
            w0, w1 = (p - p0) // 7, (p - p0) // 7 + 1
            full = (w1 < F.shape[0])
            full[full] = F[w0[full], c_r[full]] & F[w1[full], c_r[full]]
            keep = full & self.is_open(self.cm[c_r], d)
            c_r, d = c_r[keep], d[keep]
        return d, c_r

    def _price(self, view, options: np.ndarray) -> pd.DataFrame:
        """The options' price panel: the window weeks ended by the decision date."""
        t = int(view.day)
        w_start, w_end = self.window
        mondays = np.arange(w_start + (-w_start) % 7, w_end + 1, 7, dtype=np.int64)
        mondays = mondays[mondays + 7 <= t]
        ci = np.flatnonzero(np.isin(self.pairs // 3, options))
        inside = ((mondays[None, :] + 7 > self.pair_open[ci, None])
                  & (mondays[None, :] < self.pair_close[ci, None]))
        a, b = np.nonzero(inside)
        pair = self.pairs[ci[a]]
        query = mondays[b] + 6
        parts = [p for p in view.price_history if len(p[1])]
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

    def __call__(self, view, options: np.ndarray, start: int) -> pd.DataFrame:
        """The store cell-days `[start, view.day)` of `options` (option indexes): `cell`
        + `OBSERVED` + Simple's features; rows in (day, store, product) order."""
        if view.before_sales_history is None:
            raise ValueError("decision-time Simple: the View carries no history; run the engine "
                             "with history=True (the policy carries needs_history = True)")
        if int(view.day) % 7 != 0:
            raise ValueError(f"the decision date must be a Monday (day {view.day})")
        self._prepare(view)
        day, cell = self._rows(view, np.asarray(options, dtype=np.int64), start)
        mk, uk = self.store_code[self.cm[cell]], self.product_code[self.cs[cell]]
        idx = np.lexsort((uk, mk, day))
        day, cell, mk, uk = day[idx], cell[idx], mk[idx], uk[idx]
        so = np.asarray(view.before_sales_history)[day, cell].astype(np.int32)
        gross = np.asarray(view.sales_history)[day, cell].astype(np.int32)
        state = np.where(so <= 0, 2, np.where(gross >= so, 1, 0)).astype(np.int8)
        df = pd.DataFrame({
            "cell": cell,
            "date": (self._day0 + pd.to_timedelta(day, unit="D")).to_numpy("datetime64[ns]"),
            "store_id": pd.Categorical.from_codes(mk, categories=self.store_cat),
            "product_id": pd.Categorical.from_codes(uk, categories=self.product_cat),
            "option_id": pd.Categorical.from_codes(self.option_code[self.co[cell]], categories=self.option_cat),
            "stock_before_sales": so,
            "gross_sales": gross,
            "day_state": pd.Categorical.from_codes(state, categories=STATES),
        })
        self._con.register("price", self._price(view, np.asarray(options, dtype=np.int64)))
        return features.add(self._con, df, SIMPLE_FEATURES)


# ---------------------------------------------------------------------------
# Estimate (RPT `censoring` pool rows + decision-time demand)
# ---------------------------------------------------------------------------


def _stocked(daily: pd.DataFrame) -> pd.DataFrame:
    """The rows of the cells with at least one in-stock / sold-out day or a sale in the window."""
    m, _ = codes(daily["store_id"])
    u, products = codes(daily["product_id"])
    key = m.astype(np.int64) * (len(products) + 1) + u
    inverse = pd.factorize(key)[0]
    open_ = ((daily["day_state"] != "out_of_stock").to_numpy() | (daily["gross_sales"].to_numpy() > 0)).astype(float)
    stocked = np.bincount(inverse, open_, inverse.max() + 1 if len(inverse) else 0) > 0
    return daily[stocked[inverse]].reset_index(drop=True)


def decision_time_loss(daily: pd.DataFrame, t, multipliers: Multipliers) -> pd.DataFrame:
    """`cell, date, lost_sales`: the rows of `daily` (`DailyBuilder`'s output) before
    `t`, of stocked cells; Simple's loss on an `out_of_stock` / `sold_out` row, 0 on an
    in-stock row. If the pool has no in-stock day, an empty table (nothing for Simple to
    learn)."""
    t = pd.Timestamp(t).normalize()
    g = _stocked(daily[(daily["date"] < t).to_numpy()].reset_index(drop=True))
    out = g[["cell", "date"]].copy()
    out["lost_sales"] = 0.0
    if not (g["day_state"] == "in_stock").any():
        return out.iloc[:0]
    k = Simple(NEIGHBOUR_DAYS, multipliers=multipliers, decision_date=t)
    k.fit(g)
    target = np.flatnonzero((g["day_state"] != "in_stock").to_numpy())
    if len(target):
        h = g.iloc[target]
        kd = shared_lost_sales.write_losses(h[list(OBSERVED)], k.predict(h))
        out.iloc[target, out.columns.get_loc("lost_sales")] = kd["lost_sales"].to_numpy()
    return out


def decision_time_forecast(view, multipliers: Multipliers, cell_map: CellMap, *,
                           builder: DailyBuilder | None = None) -> np.ndarray:
    """float[pairs]: the `[t−7, t−1]` demand estimate = gross sales + Simple's loss
    (module note); online pairs 0. `builder` keeps the same world's constants between
    calls."""
    t = int(view.day)
    if t < WINDOW_DAYS:
        raise ValueError(f"decision-time Simple needs {WINDOW_DAYS} days of history (day {t})")
    builder = builder if builder is not None else DailyBuilder(view.world)
    if builder.w is not view.world:
        raise ValueError("the builder belongs to another world (build it again at the start of a run)")
    S = np.asarray(view.sales_history)
    F = np.asarray(view.in_stock_history)
    physical = ~cell_map.cell_online
    P = len(cell_map.pair_store)
    gross = np.where(physical, S[t - 7:t].sum(axis=0, dtype=np.int64), 0)
    forecast = np.bincount(cell_map.pair, weights=gross, minlength=P)

    start = t - WINDOW_DAYS
    active = physical & ((S[start:t] > 0).any(axis=0) | F[start:t].any(axis=0))
    options = np.unique(cell_map.cell_option[active])
    if not options.size:
        return forecast
    d = pd.Timestamp(view.date).normalize()
    loss = decision_time_loss(builder(view, options, start), d, multipliers)
    last = loss[(loss["date"] >= d - pd.Timedelta(days=7)).to_numpy()]
    return forecast + np.bincount(cell_map.pair[last["cell"].to_numpy()], weights=last["lost_sales"].to_numpy(),
                                  minlength=P)
