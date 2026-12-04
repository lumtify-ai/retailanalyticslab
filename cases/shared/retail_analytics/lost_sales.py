"""Lost sales: writes up and totals the loss of stock-out days (spec §4.5).

The input is the daily table (`stock.daily_store` / `stock.daily_online`) with an
expected daily demand λ̂ per row (from the `demand` estimators). The caller passes
only `out_of_stock` and `sold_out` rows; an `in_stock` row is accepted too (loss 0).

    out_of_stock  sales 0, demand wholly unmet; lost_sales = λ̂, lost_sales_plain = λ̂
    sold_out      stock ran out during the day: demand is known to have exceeded the
                  sales (s = stock_before_sales = gross_sales). For D ~ Poisson(λ̂)
                      lost_sales       = E[D | D >= s] - s
                      lost_sales_plain = max(0, λ̂ - s)        (for comparison)
                  lost_sales >= lost_sales_plain: E[D | D >= s] >= max(λ̂, s).
    in_stock      lost_sales = lost_sales_plain = 0

**Poisson conditional excess.** Since k·p(k) = λ·p(k-1),
E[D | D >= s] = λ·P(D >= s-1) / P(D >= s) and P(D >= s-1) = P(D >= s) + p(s-1);
excess = λ - s + s·p(s) / P(D >= s) (s >= 1). Computed in two regions:

    s <= λ    P(D >= s) = 1 - Σ_{k<s} p(k) >= ~1/2: no cancellation; the pmf in log
              space (`math.lgamma`), rows with the same s vectorised together.
    s >  λ    P(D >= s)/p(s) = 1 + T, T = λ/(s+1) + λ²/((s+1)(s+2)) + ...
              a finite series with ratio λ/(s+k) < 1; excess = λ - s·T/(1+T).
              p(s) is never computed, so there is no underflow for s >> λ and no
              tail approximation (λ/(s+1)) is needed; the excess agrees with it and
              corrects it with the tail's higher orders.

Rows with P(D >= s) < 1e-12 (tail rows) are counted for information only, logged,
and found in `attrs["tail_rows"]` of the `write_losses` output; these rows are also
computed with the exact formula above.

`summary(lost_df, level, con)` totals the lost units, TRY at ticket price and gross
margin: ticket = `list_price × (1 − discount_rate)` (the day's rate),
lost_value = Σ lost_sales × ticket, lost_margin = Σ lost_sales × (ticket − cost_price).
"""

import logging
import math

import duckdb
import numpy as np
import pandas as pd

from retail_analytics import features

log = logging.getLogger(__name__)

TAIL_THRESHOLD = 1e-12   # a row is a "tail row" if P(D >= s) is below this
_SERIES_CAP = 1_000_000  # cap on the upper series iterations (λ/(s+k) < 1: hundreds in practice)


def _lgamma_table(largest: int) -> np.ndarray:
    """lgamma(k + 1), k = 0 .. largest."""
    return np.fromiter((math.lgamma(k + 1) for k in range(largest + 1)),
                       dtype=np.float64, count=largest + 1)


def _lower_region(lam: np.ndarray, s: int) -> np.ndarray:
    """s <= λ: for rows with the same `s`, excess = λ - s + s·p(s) / (1 - cdf(s-1))."""
    lg = _lgamma_table(s)
    log_lam = np.log(lam)
    cdf = np.zeros_like(lam)
    for k in range(s):
        cdf += np.exp(-lam + k * log_lam - lg[k])
    ps = np.exp(-lam + s * log_lam - lg[s])
    return lam - s + s * ps / (1.0 - cdf)


def _upper_region(lam: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, int]:
    """s > λ: excess = λ - s·T/(1+T); (excess, number of rows with P(D >= s) < threshold)."""
    sf = s.astype(np.float64)
    term = lam / (sf + 1.0)
    total = term.copy()
    active = np.arange(len(lam))
    for j in range(2, _SERIES_CAP):
        active = active[term[active] > 1e-17 * (1.0 + total[active])]
        if not len(active):
            break
        term[active] *= lam[active] / (sf[active] + j)
        total[active] += term[active]
    excess = lam - sf * total / (1.0 + total)
    # log P(D >= s) = log p(s) + log(1 + T)
    unique, inverse = np.unique(s, return_inverse=True)
    lg = np.fromiter((math.lgamma(int(k) + 1) for k in unique), np.float64, len(unique))[inverse]
    log_q = -lam + sf * np.log(lam) - lg + np.log1p(total)
    return excess, int(np.count_nonzero(log_q < math.log(TAIL_THRESHOLD)))


def poisson_conditional_excess_count(lam: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, int]:
    """`poisson_conditional_excess` and the number of rows with P(D >= s) < 1e-12."""
    lam = np.asarray(lam, dtype=np.float64)
    s = np.asarray(s)
    if lam.shape != s.shape or lam.ndim != 1:
        raise ValueError(f"lam and s must be 1-d of the same length: {lam.shape} / {s.shape}")
    if not np.isfinite(lam).all():
        raise ValueError("lam must be finite")
    if (lam < 0).any():
        raise ValueError("lam cannot be negative")
    if len(s) and s.min() < 0:
        raise ValueError("s cannot be negative")
    s = s.astype(np.int64)

    result = np.zeros(len(lam))
    zero_s = (s == 0) & (lam > 0)
    result[zero_s] = lam[zero_s]
    positive = (s > 0) & (lam > 0)
    lower = np.flatnonzero(positive & (s <= lam))
    upper = np.flatnonzero(positive & (s > lam))
    for value in np.unique(s[lower]):
        idx = lower[s[lower] == value]
        result[idx] = _lower_region(lam[idx], int(value))
    tail = 0
    if len(upper):
        result[upper], tail = _upper_region(lam[upper], s[upper])
    result = np.maximum(result, 0.0)
    log.info("tail rows: %d rows with P(D >= s) < %g (of %d computed rows)",
             tail, TAIL_THRESHOLD, len(lam))
    return result, tail


def poisson_conditional_excess(lam: np.ndarray, s: np.ndarray) -> np.ndarray:
    """E[D | D >= s] - s, D ~ Poisson(lam); 0 for lam = 0, lam for s = 0."""
    return poisson_conditional_excess_count(lam, s)[0]


def _align(estimate: pd.Series, index: pd.Index) -> np.ndarray:
    """Aligns the estimate to `index` (no copy if the indexes are equal); a missing row
    is an error."""
    if not estimate.index.equals(index):
        if not (index.is_unique and estimate.index.is_unique):
            raise ValueError("cannot align the estimate with the daily table (index not unique)")
        estimate = estimate.reindex(index)
        if estimate.isna().any():
            raise ValueError("cannot align the estimate with the daily table (missing row)")
    return estimate.to_numpy(dtype=np.float64)


def write_losses(daily: pd.DataFrame, estimate: pd.Series) -> pd.DataFrame:
    """Adds `estimated_demand`, `sales`, `lost_sales`, `lost_sales_plain` to the daily table.

    `estimate` is aligned on the index of `daily` (λ̂ >= 0, finite). `sales` =
    `gross_sales`. The new frame shares the input columns (no copy).
    `attrs["tail_rows"]`: number of rows with P(D >= s) < 1e-12."""
    lam = _align(estimate, daily.index)
    if not np.isfinite(lam).all():
        raise ValueError("the estimate must be finite")
    if (lam < 0).any():
        raise ValueError("the estimate cannot be negative")

    state = daily["day_state"]
    out_of_stock = (state == "out_of_stock").to_numpy()
    sold_out = (state == "sold_out").to_numpy()
    s = daily["stock_before_sales"].to_numpy()

    lost = np.zeros(len(daily))
    plain = np.zeros(len(daily))
    lost[out_of_stock] = plain[out_of_stock] = lam[out_of_stock]
    idx = np.flatnonzero(sold_out)
    lost[idx], tail = poisson_conditional_excess_count(lam[idx], s[idx])
    plain[idx] = np.maximum(0.0, lam[idx] - s[idx])

    out = daily.copy(deep=False)
    out["estimated_demand"] = lam
    out["sales"] = daily["gross_sales"].to_numpy()
    out["lost_sales"] = lost
    out["lost_sales_plain"] = plain
    out.attrs["tail_rows"] = tail
    return out


def _prices(con: duckdb.DuckDBPyConnection, product_id: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """(list_price, cost_price) per row, from the `product` table as float64."""
    price = con.execute("select product_id::varchar as product_id, list_price::double as list, "
                        "cost_price::double as cost from product").fetchdf().set_index("product_id")
    cat = (product_id if isinstance(product_id.dtype, pd.CategoricalDtype)
           else product_id.astype("category"))
    f = price.reindex(cat.cat.categories.astype(str))
    code = cat.cat.codes.to_numpy()
    if (code < 0).any() or f.to_numpy()[np.unique(code)].size and \
            np.isnan(f.to_numpy()[np.unique(code)]).any():
        raise ValueError("a product_id without a price in the product table")
    return f["list"].to_numpy()[code], f["cost"].to_numpy()[code]


def summary(lost_df: pd.DataFrame, level: list[str], con: duckdb.DuckDBPyConnection
            ) -> pd.DataFrame:
    """Lost units, TRY and gross margin totalled by the `level` columns (sorted by level).

    The `level` columns may be in `lost_df` or are derived: `year`, `week` (the
    Monday of the week) from `date`; one of `features.FEATURES` (`channel`,
    `category`, `line`, ...) through `features.add`. An empty `level` is the chain
    total (one row). If `discount_rate` is missing it is added through
    `features.add`. Prices are read from the `product` table as float64;
    `discount_rate` is rounded to 7 decimals to clear float32 noise."""
    level = list(level)
    derived = {"year", "week"}
    missing = [c for c in level if c not in lost_df.columns and c not in derived]
    unknown = [c for c in missing if c not in features.FEATURES]
    if unknown:
        raise ValueError(f"unknown level column: {unknown}")
    wanted = ([] if "discount_rate" in lost_df.columns else ["discount_rate"]) + \
        [c for c in missing if c != "discount_rate"]
    df = features.add(con, lost_df, wanted) if wanted else lost_df

    list_price, cost = _prices(con, df["product_id"])
    rate = np.round(df["discount_rate"].to_numpy(dtype=np.float64), 7)
    ticket = list_price * (1.0 - rate)
    units = df["lost_sales"].to_numpy(dtype=np.float64)
    value = pd.DataFrame({"lost_units": units, "lost_value": units * ticket,
                          "lost_margin": units * (ticket - cost)}, index=df.index)

    keys = {}
    for c in level:
        if c == "year" and c not in df.columns:
            keys[c] = df["date"].dt.year.astype("int32")
        elif c == "week" and c not in df.columns:
            keys[c] = (df["date"] - pd.to_timedelta(df["date"].dt.dayofweek, unit="D")
                       ).dt.normalize()
        else:
            keys[c] = df[c]
    if not level:
        return value.sum().to_frame().T
    value = pd.concat([pd.DataFrame(keys, index=df.index), value], axis=1)
    return value.groupby(level, observed=True, sort=True).sum().reset_index()
