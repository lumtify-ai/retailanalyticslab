"""Demand on a stock-out day: the estimators (spec §4.4).

Lost sales is a backward-looking measure: the demand of a stock-out day
(`out_of_stock`, `sold_out`) is built from the in-stock days of the same cell and
option. Common interface:

    k.fit(observations)       observations = the in-stock days of the whole window +
                              the `features.add` columns (neighbour and history pool)
    k.predict(cell_days)      expected daily demand (float64, >= 0, finite); order and
                              index are the input's

The pool is `in_stock` days only (`sold_out` is censored); the target is
`gross_sales`. Naive and Simple learn no parameters; Simple's multipliers
(`multipliers.learn`, 2023–2024) are given to its constructor. The size share is
product-specific and 2025's new options are not in 2023–2024, so the estimator builds
it from its own pool (`multipliers.size_share_codes`; the chain share if store ×
option has < 30 in-stock SKU-days); `Multipliers.size_share` is read by no estimator
(ML also builds the share from its pool). A SKU never stocked in a store takes the
chain share and the shares of the same store × option are rescaled to 1 (so the total
does not exceed 1 while its siblings' shares already sum to 1).

**Size.** Demand is measured at store × option level. An option's sales on a day
`s_j` (sales of the sizes in stock that day), denominator `P_j` (the sum of the shares
of the sizes in stock that day); option rate Σ s_j ÷ Σ P_j (in Simple Σ profile_j ×
P_j). A SKU's demand is rate × its own share. When only M is out of stock, the rate
is built correctly from S and L.

**Naive** (`window_days=28`, `min_in_stock=7`): the mean sales of the cell's in-stock
days among the 28 calendar days before d. With fewer than 7 in-stock days, the store
× option rate over the same 28 days × size share; if the option was not in stock in
the store in those 28 days, the last 28 in-stock option-days of the same store ×
option before d (its own older history); if none, the chain fallback (the past 28
days, otherwise the chain's last 28 option-days); if none either, the last resort.
Backwards only.

**Simple** (`neighbour_days=14`): `λ_opt = Σ_j s_j / Σ_j (profile_j × P_j)`, j over
the days within ±14 of d (d included: when sibling sizes are in stock that day) on
which the option has at least one size in stock; the estimate is `λ_opt × profile_d
× share_s`. With no day in ±14, the nearest 28 in-stock option-days (from both sides,
by distance; if one end of the gap is open, from one side only — the life-cycle
multiplier extrapolates). If the option was never in stock in the store, the chain
fallback, otherwise the last resort.

**Simple at a decision date** (`decision_date=t`, the decision Monday): rows on and
after `t` affect nothing. The pool (size share, relative rate, last resort, option
and chain indexes) is the `date < t` in-stock rows only; the neighbourhood is
`[d − 14, min(d + 14, t − 1)]`, the nearest 28 days only from behind. Only cell-days
before `t` are estimated (a target on or after `t`: ValueError). The multipliers are
given to the constructor from what is known at the decision date
(`prepare.multipliers_closed`). `None` is today's Simple (backward-looking; the
lost-sales numbers).

**Chain fallback.** The store's relative rate `r_m`: how fast an option sells on an
in-stock day there, relative to the chain — `(Σ s ÷ Σ profile × P)` in the store's
line × subcategory segment ÷ the same in the chain's segment (all in-stock days of
the pool; profile 1 in Naive). Not the store's share of sales: a channel carrying
many options (online) does not sell any one option faster for its larger share; the
line split measures Outlet options at the rate of Outlet stores. If the store has
no in-stock day in the segment, its relative rate in the subcategory, else over all
its sales; an unknown store 1. The chain rate `Σ s / Σ (profile × P × r_m)` over the
option-days of the stores carrying the option: the rate per option-day of a store at
the chain's average speed (the sales of a few carrying stores are not scaled up to
the chain total). The target's estimate is chain rate × `r_target` × profile_d ×
share_s. The window is ±14 in Simple (else the nearest 28 chain option-days), the
past 28 days in Naive (else the last 28 option-days).

**Last resort** (option never in the pool): the mean sales per in-stock SKU-day of
the store × subcategory; else of the subcategory; else of the pool.

**ML** (`sample=4_000_000`, `seed=20261004`): LightGBM Poisson, fixed
hyperparameters (no tuning). The training rows are `sample` rows drawn with the seed
from the in-stock SKU-days of 2023–2024 (all if fewer); the pool is the in-stock days
of the whole window and serves the features only. Features: the numeric and flag
columns of `features`; categoricals `line, subcategory, price_segment, store_type,
city, channel`; the neighbour features at the `neighbour_rates` level, ±14 days: the
cell columns exclude the target day; the store × option columns INCLUDE the target
day (sibling sizes in stock the same day show, the same information as Simple) and
subtract, for a row in the pool (`day_state == "in_stock"`, training rows included),
its own SKU-day's sales and day, so the target's own sales do not leak; a stock-out
target row is not in the pool, so nothing is subtracted. The pool is the whole
window's symmetric pool (as in Simple): the ±14 neighbours of late-2024 training rows
include early-2025 days (neighbour information, not target leakage). The size share
(as in Simple, from the pool); three features derived from these (`cell_rate`,
`option_rate` = sales ÷ days, `option_share` = option neighbour sales × size share ÷
28). The target is `gross_sales`. It reads observable columns only (not `referee`
and not `lost_sales`; an in-stock row's own `gross_sales` is read only to subtract it
from the pool). Prediction runs in chunks; memory is bounded by the float32 feature
matrix. LightGBM `deterministic` and `force_row_wise` make it repeatable.

The training sample is drawn by row position and LightGBM bins categoricals by their
codes: both follow the canonical order of ids and labels (`order`), which is why the
ML numbers equal the Turkish edition's.

**Vectorised.** The pool (store × SKU × day, store × option × day, option × day) is
reduced to sorted int64 keys and cumulative sums; each target's window is
`searchsorted`, O(log n), the nearest 28 days by binary search. No Python per row.
"""

from datetime import date
from typing import Protocol

import lightgbm as lgb
import numpy as np
import pandas as pd

from retail_analytics import multipliers as _m
from retail_analytics.multipliers import Multipliers, codes, day_numbers, in_stock_only

NDAYS = 1 << 16         # the key's day field: days since 1970 (to 2149)
FALLBACK_DAYS = 28      # Simple: the nearest this many in-stock days when ± has none


class Estimator(Protocol):
    def fit(self, observations: pd.DataFrame) -> None: ...
    def predict(self, cell_days: pd.DataFrame) -> pd.Series: ...


# ------------------------------------------------------------------ index

class _Index:
    """Sorted table keyed by (group, day); cumulative sums of the values.

    Rows with the same key are summed. `span` gives the [lo, hi) positions of a day
    range, `total` that range's sum."""

    def __init__(self, group: np.ndarray, day: np.ndarray, **values: np.ndarray):
        key = group.astype(np.int64) * NDAYS + day.astype(np.int64)
        order_ = np.argsort(key, kind="stable")
        a = key[order_]
        del key
        new = np.ones(len(a), dtype=bool)
        new[1:] = a[1:] != a[:-1]
        starts = np.flatnonzero(new)
        self.key = a[starts]
        del a, new
        self.cum = {}
        for name, v in values.items():
            t = (np.add.reduceat(np.asarray(v, dtype=np.float64)[order_], starts) if len(starts)
                 else np.zeros(0))
            self.cum[name] = np.concatenate([[0.0], np.cumsum(t)])

    def span(self, group: np.ndarray, low: np.ndarray, high: np.ndarray):
        """Day range [low, high] (both included); group < 0 gives an empty range."""
        base = np.where(group >= 0, group, -1).astype(np.int64) * NDAYS
        lo = np.searchsorted(self.key, base + low, "left")
        hi = np.searchsorted(self.key, base + high, "right")
        hi = np.where(group >= 0, hi, lo)
        return lo, hi

    def total(self, name: str, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        return self.cum[name][hi] - self.cum[name][lo]

    def last_k(self, group: np.ndarray, day: np.ndarray, k: int):
        """The group's last k keys before `day` (day excluded): [lo, hi)."""
        base = np.where(group >= 0, group, -1).astype(np.int64) * NDAYS
        first = np.searchsorted(self.key, base, "left")
        hi = np.searchsorted(self.key, base + day, "left")
        hi = np.where(group >= 0, hi, first)
        return np.maximum(first, hi - k), hi

    def nearest(self, group: np.ndarray, day: np.ndarray, k: int):
        """The group's k keys nearest to `day` (both sides, by distance; ties go to the
        past): [lo, lo + kk), kk = min(k, the group's number of keys)."""
        A = self.key
        base = np.where(group >= 0, group, -1).astype(np.int64) * NDAYS
        first = np.searchsorted(A, base, "left")
        end = np.searchsorted(A, base + NDAYS, "left")
        end = np.where(group >= 0, end, first)
        kk = np.minimum(k, end - first)
        if len(A) == 0:
            return first, first
        t = base + day
        lo, hi = first.copy(), end - kk
        last_i = len(A) - 1
        while True:
            active = lo < hi
            if not active.any():
                break
            mid = (lo + hi) // 2
            left = t - A[np.minimum(mid, last_i)]
            right = A[np.minimum(mid + kk, last_i)] - t
            forward = active & (left > right)
            lo = np.where(forward, mid + 1, lo)
            hi = np.where(active & ~forward, mid, hi)
        return lo, lo + kk


# ------------------------------------------------------------------ codes

def _match(series: pd.Series, categories: pd.Index) -> np.ndarray:
    """A column in the pool's category order (int64; unknown / empty -1)."""
    if isinstance(series.dtype, pd.CategoricalDtype):
        lookup = categories.get_indexer(series.cat.categories)
        code = series.cat.codes.to_numpy()
        return np.where(code >= 0, lookup[np.maximum(code, 0)], -1).astype(np.int64)
    return categories.get_indexer(series).astype(np.int64)


class _Codes:
    """The pool's id universes (store, SKU, option, subcategory, line)."""

    def __init__(self, df: pd.DataFrame, sub: bool = True):
        self.m, self.stores = codes(df["store_id"])
        self.u, self.products = codes(df["product_id"])
        self.o, self.options = codes(df["option_id"])
        if sub:
            self.a, self.subs = codes(df["subcategory"])
            self.l, self.lines = codes(df["line"])
        self.day = day_numbers(df["date"])
        self.nm, self.nu, self.no = len(self.stores), len(self.products), len(self.options)

    def release(self) -> None:
        """Releases the pool's row arrays (the category universes stay)."""
        self.m = self.u = self.o = self.a = self.l = self.day = None

    @property
    def nseg(self) -> int:
        return len(self.lines) * len(self.subs)

    def segment(self, l, a):
        """line × subcategory code (-1 unknown)."""
        return np.where((l >= 0) & (a >= 0), l.astype(np.int64) * len(self.subs) + a, -1)

    def target_segment(self, df: pd.DataFrame):
        return self.segment(_match(df["line"], self.lines), _match(df["subcategory"], self.subs))

    def target(self, df: pd.DataFrame, sub: bool = True):
        """The pool codes of target rows: (m, u, o, a, day)."""
        m = _match(df["store_id"], self.stores)
        u = _match(df["product_id"], self.products)
        o = _match(df["option_id"], self.options)
        a = _match(df["subcategory"], self.subs) if sub else None
        return m, u, o, a, day_numbers(df["date"]).astype(np.int64)

    def cell(self, m, u):
        return np.where((m >= 0) & (u >= 0), m.astype(np.int64) * self.nu + u, -1)

    def mo(self, m, o):
        return np.where((m >= 0) & (o >= 0), m.astype(np.int64) * self.no + o, -1)


# --------------------------------------------------------------- neighbours

NEIGHBOUR_COLUMNS = ["neighbour_cell_sales", "neighbour_cell_days", "neighbour_option_sales",
                     "neighbour_option_days"]


class _Neighbours:
    """The pool's store × SKU and store × option indexes; neighbour totals.

    Built once; `compute` is called for each target set (ML predicts in chunks, the
    indexes are not rebuilt)."""

    def __init__(self, k: _Codes, s: np.ndarray, neighbour_days: int):
        self.k, self.neighbour_days = k, neighbour_days
        one = np.ones(len(s))
        self.cell = _Index(k.cell(k.m, k.u), k.day, s=s, n=one)
        self.option = _Index(k.mo(k.m, k.o), k.day, s=s, n=one)

    def compute(self, target: pd.DataFrame, in_pool: np.ndarray | None = None
                ) -> dict[str, np.ndarray]:
        """Neighbour totals (int32). Without `in_pool` both levels exclude day d
        (`neighbour_rates`). With it (bool, is the target row an in-stock row of the
        pool): the cell excludes d; the store × option window [d − k, d + k] INCLUDES
        d, and rows in the pool have their own SKU-day (its sales and 1 day)
        subtracted. So sibling sizes in stock the same day show (the same information
        as Simple); nothing is subtracted for a stock-out target row, which is not in
        the pool."""
        m, u, o, _, day = self.k.target(target, sub=False)
        out = {}
        for name, index, group in (("cell", self.cell, self.k.cell(m, u)),
                                   ("option", self.option, self.k.mo(m, o))):
            total = {"sales": 0.0, "days": 0.0}
            if name == "option" and in_pool is not None:
                lo, hi = index.span(group, day - self.neighbour_days, day + self.neighbour_days)
                own = in_pool.astype(np.float64)
                total["sales"] = (index.total("s", lo, hi)
                                  - own * target["gross_sales"].to_numpy(np.float64))
                total["days"] = index.total("n", lo, hi) - own
            else:
                for low, high in ((day - self.neighbour_days, day - 1),
                                  (day + 1, day + self.neighbour_days)):
                    lo, hi = index.span(group, low, high)
                    total["sales"] = total["sales"] + index.total("s", lo, hi)
                    total["days"] = total["days"] + index.total("n", lo, hi)
            for b, v in total.items():
                out[f"neighbour_{name}_{b}"] = np.rint(
                    np.broadcast_to(v, (len(target),))).astype(np.int32)
        return out


def neighbour_rates(daily: pd.DataFrame, neighbour_days: int,
                    target: pd.DataFrame | None = None) -> pd.DataFrame:
    """For every cell-day, the two-sided (day excluded) in-stock sales total and in-stock
    day count.

    The pool is the in-stock rows of `daily` (all rows if there is no `day_state`).
    Window [d − neighbour_days, d + neighbour_days], d excluded. Columns (int32):
    `neighbour_cell_sales`, `neighbour_cell_days` (same store × SKU),
    `neighbour_option_sales`, `neighbour_option_days` (same store × option, all sizes;
    days = in-stock SKU-days). Without `target`, for the rows of `daily`; with it, for
    its rows (order and index the target's)."""
    pool = in_stock_only(daily)
    target = daily if target is None else target
    nb = _Neighbours(_Codes(pool, sub=False), pool["gross_sales"].to_numpy(np.float64),
                     neighbour_days)
    return pd.DataFrame(nb.compute(target), index=target.index)[NEIGHBOUR_COLUMNS]


# ------------------------------------------------------------------ pool

class _Pool:
    """The estimators' shared pool tables: size share, relative rate, last resort."""

    def __init__(self, observations: pd.DataFrame):
        df = in_stock_only(observations)
        k = self.k = _Codes(df)
        s = df["gross_sales"].to_numpy(np.float64)
        self.s = s

        # size share (store × SKU, chain SKU, SKU count per option)
        self.pm_key, self.pm_share, self.pz, ocount = _m.size_share_codes(k.m, k.u, k.o, s, k.nu)
        self.ocount = np.zeros(k.no)
        self.ocount[:len(ocount)] = ocount
        # store × option share total: when SKUs not stocked in the store take the chain
        # share, the total becomes 1 + (their chain share); the shares are divided by it
        opt_u = np.full(k.nu, -1, dtype=np.int64)
        opt_u[k.u] = k.o
        self.opt_u = opt_u
        zshare = np.where(np.isfinite(self.pz), self.pz, 0.0)
        zop = np.bincount(np.maximum(opt_u, 0), weights=np.where(opt_u >= 0, zshare, 0.0),
                          minlength=k.no)
        pm_m, pm_u = self.pm_key // k.nu, self.pm_key % k.nu
        mo, inverse = np.unique(pm_m * k.no + opt_u[pm_u], return_inverse=True)
        present = np.bincount(inverse, weights=zshare[pm_u], minlength=len(mo))
        self.mo_key = mo
        self.mo_total = 1.0 + np.maximum(zop[mo % k.no] - present, 0.0)

        # last-resort rates: mean per in-stock SKU-day of the store × subcategory
        na = len(k.subs)
        ok = (k.m >= 0) & (k.a >= 0)
        i = k.m[ok] * na + k.a[ok]
        S = np.bincount(i, weights=s[ok], minlength=k.nm * na).reshape(k.nm, na)
        N = np.bincount(i, minlength=k.nm * na).reshape(k.nm, na).astype(np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            self.rate_ma = np.where(N > 0, S / N, np.nan)
            self.rate_a = np.where(N.sum(0) > 0, S.sum(0) / N.sum(0), np.nan)
        self.rate_all = float(s.sum() / len(s)) if len(s) else 0.0

    def build_relative_rate(self, denom: np.ndarray) -> None:
        """Relative rate: (Σ s ÷ Σ denom) in the store ÷ the same in the chain; three
        levels: line × subcategory, subcategory, the whole store.

        denom per row is profile × size share (Σ denom = Σ_j profile_j × P_j)."""
        k = self.k

        def ratio(group, ng):
            ok = (k.m >= 0) & (group >= 0)
            i = k.m[ok].astype(np.int64) * ng + group[ok]
            S = np.bincount(i, weights=self.s[ok], minlength=k.nm * ng).reshape(k.nm, ng)
            D = np.bincount(i, weights=denom[ok], minlength=k.nm * ng).reshape(k.nm, ng)
            with np.errstate(divide="ignore", invalid="ignore"):
                return (S / D) / (S.sum(0) / D.sum(0))[None, :]

        r_m = ratio(np.zeros(len(k.m), dtype=np.int64), 1)[:, 0]
        self.r_m = np.where(np.isfinite(r_m), r_m, 1.0)
        r_a = ratio(k.a, len(k.subs))
        self.r_a = np.where(np.isfinite(r_a), r_a, self.r_m[:, None])
        r_s = ratio(k.segment(k.l, k.a), k.nseg)
        a_s = np.arange(k.nseg) % len(k.subs)           # the segment's subcategory
        self.r_s = np.where(np.isfinite(r_s), r_s, self.r_a[:, a_s])

    def relative_rate(self, m, sg, a) -> np.ndarray:
        """The store's relative rate in the segment (line × subcategory); without a
        segment the subcategory, without that the store; an unknown store 1."""
        result = np.ones(len(m))
        known = (m >= 0) & (sg >= 0)
        result[known] = self.r_s[m[known], sg[known]]
        sub = (m >= 0) & (sg < 0) & (a >= 0)
        result[sub] = self.r_a[m[sub], a[sub]]
        none = (m >= 0) & (sg < 0) & (a < 0)
        result[none] = self.r_m[m[none]]
        return result

    def release(self) -> None:
        """Releases the row arrays once the indexes are built."""
        self.s = None
        self.k.release()

    def share(self, m, u, o) -> np.ndarray:
        """The SKU's size share: the store share; else the chain's; else 1 / the
        option's SKU count; else 1. If the store × option has shares of its own the
        total is rescaled to 1."""
        k = self.k
        result = np.full(len(m), np.nan)

        def find(keys, wanted):
            if len(keys) == 0:
                return np.zeros(len(wanted), dtype=np.int64), np.zeros(len(wanted), dtype=bool)
            j = np.minimum(np.searchsorted(keys, wanted), len(keys) - 1)
            return j, (wanted >= 0) & (keys[j] == wanted)

        j, found = find(self.pm_key, np.where((m >= 0) & (u >= 0),
                                              m.astype(np.int64) * k.nu + u, -1))
        result[found] = self.pm_share[j[found]]
        empty = np.isnan(result) & (u >= 0)
        result[empty] = self.pz[u[empty]]
        empty = np.isnan(result) & (o >= 0)
        with np.errstate(divide="ignore"):
            result[empty] = np.where(self.ocount[o[empty]] > 0, 1.0 / self.ocount[o[empty]],
                                     np.nan)
        result = np.where(np.isnan(result), 1.0, result)
        j, found = find(self.mo_key, np.where((m >= 0) & (o >= 0),
                                              m.astype(np.int64) * k.no + o, -1))
        result[found] /= self.mo_total[j[found]]
        return result

    def last_resort(self, m, a) -> np.ndarray:
        result = np.full(len(m), np.nan)
        ok = (m >= 0) & (a >= 0)
        result[ok] = self.rate_ma[m[ok], a[ok]]
        empty = np.isnan(result) & (a >= 0)
        result[empty] = self.rate_a[a[empty]]
        return np.where(np.isnan(result), self.rate_all, result)


_IDENTITY = ("store_id", "product_id", "option_id", "subcategory", "line")   # `_Codes` universes


def _before_decision(df: pd.DataFrame, decision_date: pd.Timestamp) -> pd.DataFrame:
    """Rows with `date < decision_date`; unused categories of the id columns are
    dropped (the pool's code universe comes only from rows before the decision
    date)."""
    pick = (df["date"] < decision_date).to_numpy()
    df = df[pick].copy(deep=False)          # filtering copies; the shallow copy only clears the flag
    for c in _IDENTITY:
        if c in df.columns and isinstance(df[c].dtype, pd.CategoricalDtype):
            df[c] = df[c].cat.remove_unused_categories()
    return df


def _finite(name: str, x: np.ndarray) -> np.ndarray:
    """NaN/inf poison the cumulative sum and fall back silently: an explicit error."""
    if not np.isfinite(x).all():
        n = int((~np.isfinite(x)).sum())
        raise ValueError(f"{name}: non-finite value in {n} rows (check the input columns: "
                         "discount_rate, weekday, channel, age_days ...)")
    return x


def _series(value: np.ndarray, df: pd.DataFrame) -> pd.Series:
    value = np.where(np.isfinite(value), np.maximum(value, 0.0), 0.0)
    return pd.Series(value.astype(np.float64), index=df.index, name="estimated_demand")


def _divide(num: np.ndarray, denom: np.ndarray, ok: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(ok & (denom > 0), num / denom, np.nan)


# ------------------------------------------------------------------- Naive

class Naive:
    """The mean of the cell's in-stock days among its last `window_days` calendar days."""

    def __init__(self, window_days: int = 28, min_in_stock: int = 7):
        self.window_days = window_days
        self.min_in_stock = min_in_stock

    def fit(self, observations: pd.DataFrame) -> None:
        h = self._pool = _Pool(observations)
        k = h.k
        share = _finite("size share", h.share(k.m, k.u, k.o))
        h.build_relative_rate(share)
        self._cell = _Index(k.cell(k.m, k.u), k.day, s=h.s)
        self._mo = _Index(k.mo(k.m, k.o), k.day, s=h.s, p=share)
        self._chain = _Index(k.o, k.day, s=h.s,
                             p=share * h.relative_rate(k.m, k.segment(k.l, k.a), k.a))
        h.release()

    def predict(self, cell_days: pd.DataFrame) -> pd.Series:
        h = self._pool
        m, u, o, a, day = h.k.target(cell_days)
        low, high = day - self.window_days, day - 1

        lo, hi = self._cell.span(h.k.cell(m, u), low, high)
        n = hi - lo
        estimate = _divide(self._cell.total("s", lo, hi), n.astype(np.float64),
                           n >= self.min_in_stock)
        rest = np.flatnonzero(np.isnan(estimate))
        if len(rest) == 0:
            return _series(estimate, cell_days)

        share = h.share(m[rest], u[rest], o[rest])
        mk, ok_, ak, dk = m[rest], o[rest], a[rest], day[rest]
        sk = h.k.target_segment(cell_days)[rest]

        def rate(index, lo, hi):
            return _divide(index.total("s", lo, hi), index.total("p", lo, hi), hi > lo)

        # store × option: the past 28 days, else the last 28 in-stock option-days
        group = h.k.mo(mk, ok_)
        v = rate(self._mo, *self._mo.span(group, dk - self.window_days, dk - 1))
        none = np.isnan(v)
        v[none] = rate(self._mo, *self._mo.last_k(group[none], dk[none], FALLBACK_DAYS))
        # chain: the past 28 days, else the chain's last 28 option-days; × relative rate
        none = np.flatnonzero(np.isnan(v))
        if len(none):
            z = rate(self._chain, *self._chain.span(ok_[none], dk[none] - self.window_days,
                                                    dk[none] - 1))
            zn = np.isnan(z)
            z[zn] = rate(self._chain, *self._chain.last_k(ok_[none][zn], dk[none][zn],
                                                          FALLBACK_DAYS))
            v[none] = z * h.relative_rate(mk[none], sk[none], ak[none])
        t = v * share
        none = np.isnan(t)
        t[none] = h.last_resort(mk[none], ak[none])
        estimate[rest] = t
        return _series(estimate, cell_days)


# ------------------------------------------------------------------ Simple

class Simple:
    """The in-stock option-days within ±`neighbour_days` of the stock-out day, adjusted
    by the day profile.

    `decision_date=t` (the decision Monday): no row on or after `t` affects the
    estimate. `fit` builds the pool from the `date < t` in-stock rows (size share,
    relative rate, last resort, option and chain indexes); unused categories of the id
    columns are dropped, so a store or option seen only after `t` does not enter the
    pool's code universe either. `predict` cuts the neighbourhood at
    `[d − neighbour_days, min(d + neighbour_days, t − 1)]`; the nearest-28-days
    fallback picks from the pool, so only from before `t`. Only cell-days before `t`
    are estimated: a target row with `date >= t` raises ValueError. The multipliers
    are given to the constructor; learning them from what is known at the decision
    date (`prepare.multipliers_closed`) is the caller's job. `None`: the whole pool,
    both sides (today's behaviour, exactly)."""

    def __init__(self, neighbour_days: int = 14, *, multipliers: Multipliers,
                 decision_date: date | pd.Timestamp | None = None):
        self.neighbour_days = neighbour_days
        self.multipliers = multipliers
        self.decision_date = (None if decision_date is None
                              else pd.Timestamp(decision_date).normalize())
        self._t_day = (None if decision_date is None
                       else int(day_numbers(pd.Series([self.decision_date]))[0]))

    def fit(self, observations: pd.DataFrame) -> None:
        df = in_stock_only(observations)
        if self.decision_date is not None:
            df = _before_decision(df, self.decision_date)
        h = self._pool = _Pool(df)
        k = h.k
        denom = (_finite("day profile", _m.day_profile(df, self.multipliers).to_numpy())
                 * _finite("size share", h.share(k.m, k.u, k.o)))
        h.build_relative_rate(denom)
        self._mo = _Index(k.mo(k.m, k.o), k.day, s=h.s, p=denom)
        self._chain = _Index(k.o, k.day, s=h.s,
                             p=denom * h.relative_rate(k.m, k.segment(k.l, k.a), k.a))
        h.release()

    def _rate(self, index: _Index, group: np.ndarray, day: np.ndarray) -> np.ndarray:
        """±neighbour_days (at a decision date the upper end is cut at t − 1); else the
        nearest FALLBACK_DAYS keys. NaN if the group is not in the pool."""
        high = day + self.neighbour_days
        if self._t_day is not None:
            high = np.minimum(high, self._t_day - 1)
        lo, hi = index.span(group, day - self.neighbour_days, high)
        rate = _divide(index.total("s", lo, hi), index.total("p", lo, hi), hi > lo)
        rest = np.flatnonzero(np.isnan(rate))
        if len(rest):
            lo, hi = index.nearest(group[rest], day[rest], FALLBACK_DAYS)
            rate[rest] = _divide(index.total("s", lo, hi), index.total("p", lo, hi), hi > lo)
        return rate

    def predict(self, cell_days: pd.DataFrame) -> pd.Series:
        h = self._pool
        m, u, o, a, day = h.k.target(cell_days)
        if self._t_day is not None and (day >= self._t_day).any():
            n = int((day >= self._t_day).sum())
            raise ValueError(f"Simple: {n} target rows on or after decision_date "
                             f"({self.decision_date.date()}); at a decision date only "
                             "earlier days are estimated")
        scale = _finite("day profile", _m.day_profile(cell_days, self.multipliers).to_numpy())
        scale = scale * h.share(m, u, o)
        rate = self._rate(self._mo, h.k.mo(m, o), day)
        rest = np.flatnonzero(np.isnan(rate))
        if len(rest):
            sk = h.k.target_segment(cell_days)[rest]
            rate[rest] = (self._rate(self._chain, o[rest], day[rest])
                          * h.relative_rate(m[rest], sk, a[rest]))
        estimate = rate * scale
        rest = np.isnan(estimate)
        estimate[rest] = h.last_resort(m[rest], a[rest])
        return _series(estimate, cell_days)


# --------------------------------------------------------------------- ML

ML_NUMERIC = ["weekday", "holiday", "black_friday", "markdown_start_week", "markdown_rate",
              "promotion_rate", "discount_rate", "age_days", "size_order", "area_sqm",
              "list_price", "cost_price"]
ML_CATEGORICAL = ["line", "subcategory", "price_segment", "store_type", "city", "channel"]
ML_TRAINING_YEARS = (pd.Timestamp("2023-01-01"), pd.Timestamp("2024-12-31"))
ML_CHUNK = 2_000_000    # prediction chunk (rows): bounds the float32 matrix and neighbour arrays


class ML:
    """LightGBM (Poisson): learns from the in-stock SKU-days of 2023–2024, estimates any day."""

    def __init__(self, sample: int = 4_000_000, seed: int = 20261004, neighbour_days: int = 14):
        self.sample, self.seed, self.neighbour_days = sample, seed, neighbour_days

    def fit(self, observations: pd.DataFrame) -> None:
        df = in_stock_only(observations)
        h = self._pool = _Pool(df)
        k = h.k
        day = k.day
        first, last = (int(day_numbers(pd.Series([t]))[0]) for t in ML_TRAINING_YEARS)
        candidates = np.flatnonzero((day >= first) & (day <= last))
        del day
        if len(candidates) == 0:
            raise ValueError("ML: no in-stock rows in 2023–2024 (training uses this period only)")
        if len(candidates) > self.sample:
            candidates = np.sort(np.random.default_rng(self.seed).choice(
                candidates, self.sample, replace=False))
        self._neighbours = _Neighbours(k, h.s, self.neighbour_days)
        h.release()
        training = df.iloc[candidates]
        self._categories = {c: pd.Index(training[c].astype("category")
                                        .cat.remove_unused_categories().cat.categories)
                            for c in ML_CATEGORICAL}
        x = self._matrix(training)
        self._columns = list(x.columns)
        self._training_rows = len(x)
        y = training["gross_sales"].to_numpy(np.float64)
        self._model = None
        if y.sum() == 0:                  # a Poisson target does not accept a zero total: demand 0
            return
        self._model = lgb.LGBMRegressor(
            objective="poisson", num_leaves=63, learning_rate=0.05, n_estimators=400,
            min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            random_state=self.seed, n_jobs=-1, verbose=-1,
            deterministic=True, force_row_wise=True)
        self._model.fit(x, y)

    def _matrix(self, df: pd.DataFrame) -> pd.DataFrame:
        """The rows' feature matrix (float32 + categorical); neighbour features and size
        share from the pool. An in-stock row is in the pool (its own SKU-day is
        subtracted from the neighbour option total); membership is `day_state ==
        "in_stock"` (all in stock if there is no such column)."""
        h = self._pool
        m, u, o, _, _ = h.k.target(df, sub=False)
        in_pool = ((df["day_state"] == "in_stock").to_numpy() if "day_state" in df.columns
                   else np.ones(len(df), bool))
        col = self._neighbours.compute(df, in_pool)
        col["size_share"] = h.share(m, u, o).astype(np.float32)
        # derived features: a Poisson tree does not find a ratio or a product by itself
        # (0 days: NaN)
        for name in ("cell", "option"):
            sales = col[f"neighbour_{name}_sales"].astype(np.float32)
            days = col[f"neighbour_{name}_days"].astype(np.float32)
            col[f"{name}_rate"] = np.divide(sales, days, out=np.full(len(df), np.nan, np.float32),
                                            where=days > 0)
        col["option_share"] = (col["neighbour_option_sales"].astype(np.float32)
                               * col["size_share"] / np.float32(2 * self.neighbour_days))
        for c in ML_NUMERIC:
            col[c] = df[c].to_numpy().astype(np.float32)
        for c in ML_CATEGORICAL:
            col[c] = pd.Categorical(df[c], categories=self._categories[c])
        return pd.DataFrame(col)

    def predict(self, cell_days: pd.DataFrame) -> pd.Series:
        result = np.zeros(len(cell_days))
        if self._model is None:
            return _series(result, cell_days)
        for i in range(0, len(cell_days), ML_CHUNK):
            x = self._matrix(cell_days.iloc[i:i + ML_CHUNK])
            result[i:i + ML_CHUNK] = self._model.predict(x[self._columns])
        return _series(result, cell_days)
