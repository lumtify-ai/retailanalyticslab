"""Rule-based need (v4): weekly sales, special-day factors, safety stock families, the rule
forecast, the store's size distribution, the split to sizes.

The input everywhere is a `[day, C]` daily matrix (C = the world's number of cells, ONL
cells included): `sales` gross sales, `in_stock` bool "stock before sales > 0 that day".
Same meaning as `View.sales_history` / `in_stock_history` or the offline
`source.daily_sales_matrix` / `daily_in_stock_matrix`. Store–option (pair) totals come from
`source.CellMap` (`cell_map.pair`: the cell's pair index) with `bincount`; the number of
sizes per option is not assumed fixed (one-size STD options, accessories).

**Time.** The decision day `decision_day` (Monday morning) is a row index and the rows from
that day on are NEVER read: "the last 7 days" = `[decision−7, decision−1]`. `calendar` (the
world's `calendar` table: `date`, `is_holiday`, `is_black_friday`) must have its rows on
the same days as the matrix rows (if the offline matrix starts on `start`, the calendar is
cut from that day too). The calendar knows the future (holidays are announced in
advance): `week_factor` looks as far as `decision+7`.

**Cost.** The decision functions are called every Monday; they read only the last
7 / 28 / 56 days. The two functions given the full history (`special_day_factors`,
`store_size_shares`) run once before the game.

**Censoring correction (`in_stock`).** Sales cannot be observed on a day without stock; the
rate becomes `sales / in-stock days`. A pair's "in-stock day": a day on which at least one
of its cells is in stock. This definition closes the offline matrix's two flaws: a day with
sales counts as in stock (a sale is never without stock; the shared table does not count
~4.9 thousand cell-days as "eligible") and the last three days of the data (permanently
`False` in the matrix) never enter a decision window. If the window has no in-stock day the
sales are 0 too and the rate is taken as 0: that window says nothing about demand (no
division by zero); demand for a pair without any stock must come from other information
(e.g. a category mean), this module does not invent it.

**Order.** Categories and size sets are grouped through `np.unique`-style codes. The
grouping does not depend on the order of the codes (each group sums its cells in cell
order), but the codes and the special-day factors' key order follow the Turkish edition's
order (`ordering`, canonical category order; `_SIZE_SET_ORDER`).

This module does not import `perakende_veri`, `warehouse_to_store.engine` or the referee.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from . import ordering
from .source import CellMap

_Z = 1.65   # statistical family: the z value of a 95% service level
BF_SUFFIX = "|black_friday"   # the key of the Black Friday factor: "<category>|black_friday"

# Size sets in the order of their Turkish labels (Erkek Harf, Erkek Numara, Kadın Harf,
# Kadın Numara, Standart, Unisex Harf, Unisex Numara sort as text in this order); the
# shared keys do not know size sets
_SIZE_SET_ORDER = ("Men's Alpha", "Men's Numeric", "Women's Alpha", "Women's Numeric", "One Size",
                   "Unisex Alpha", "Unisex Numeric")


def _size_set_key(v: str) -> tuple:
    try:
        return (_SIZE_SET_ORDER.index(v), v)
    except ValueError:
        return (len(_SIZE_SET_ORDER), v)


def _unique_codes(values: np.ndarray, key) -> tuple[np.ndarray, np.ndarray]:
    """`np.unique(values, return_inverse=True)` with the distinct values in the order of
    `key` (the Turkish edition's text order) instead of the English text order."""
    values = np.asarray(values)
    distinct = sorted(set(values.tolist()), key=key)
    pos = {v: i for i, v in enumerate(distinct)}
    inverse = np.fromiter((pos[v] for v in values.tolist()), dtype=np.int64, count=len(values))
    return np.array(distinct, dtype=object), inverse


def _category_codes(categories: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return _unique_codes(categories, lambda v: ordering.key("category", v))


# ---------------------------------------------------------------------------
# Calendar
# ---------------------------------------------------------------------------


def _special_days(calendar: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(public holiday, Black Friday) bool arrays. In the v4 calendar the BF Friday is
    `is_holiday` too, but its traffic is the opposite of a holiday's (the shared
    `multipliers`); measurement separates them too (holiday factor ≈ 0.6, a BF day ≈ 3.5
    times). BF is a special day of its own and does not mix into the holiday factor. If the
    `is_black_friday` column is missing (the v2 form) BF is empty."""
    holiday = calendar["is_holiday"].to_numpy(dtype=bool)
    bf = (calendar["is_black_friday"].to_numpy(dtype=bool) if "is_black_friday" in calendar
          else np.zeros_like(holiday))
    return holiday & ~bf, bf


def _weekday(calendar: pd.DataFrame) -> np.ndarray:
    """Monday 0 … Sunday 6 (from `calendar.date`; which day row 0 is does not matter)."""
    return pd.DatetimeIndex(calendar["date"]).weekday.to_numpy()


# ---------------------------------------------------------------------------
# Cell → pair totals (only the window asked for)
# ---------------------------------------------------------------------------


def _pair_count(cell_map: CellMap) -> int:
    return len(cell_map.pair_store)


def _pair_sum(x_c: np.ndarray, cell_map: CellMap) -> np.ndarray:
    """float[pairs]: the pair total of a `[C]` vector."""
    return np.bincount(cell_map.pair, weights=x_c, minlength=_pair_count(cell_map))


def _window(sales: np.ndarray, cell_map: CellMap, start: int, end: int) -> np.ndarray:
    """float[pairs]: the pair sales total of rows `[start, end)`. 0 if `start < 0`: a window
    reaching before the start of the data counts as 0 as a whole, no partial total."""
    if start < 0:
        return np.zeros(_pair_count(cell_map))
    return _pair_sum(sales[start:end].sum(axis=0, dtype=np.int64), cell_map)


def in_stock_days(
    in_stock: np.ndarray, sales: np.ndarray, cell_map: CellMap, decision_day: int, days: int
) -> np.ndarray:
    """float[pairs]: the pair's number of in-stock days in `[decision−days, decision−1]` —
    days on which at least one of its cells was in stock or sold (a sale is never without
    stock). The part before the start of the data is not counted."""
    start = max(decision_day - days, 0)
    out = np.zeros(_pair_count(cell_map))
    for d in range(start, decision_day):
        seen_c = in_stock[d] | (sales[d] > 0)
        seen = np.zeros(_pair_count(cell_map), dtype=bool)
        seen[cell_map.pair[seen_c]] = True
        out += seen
    return out


def _rate(total: np.ndarray, days: np.ndarray) -> np.ndarray:
    """total / days; 0 if days is 0 (module note: a fully censored window)."""
    rate = np.zeros_like(total)
    np.divide(total, days, out=rate, where=days > 0)
    return rate


def weekly(sales: np.ndarray, cell_map: CellMap, decision_day: int, weeks: int) -> np.ndarray:
    """float[weeks, pairs]: the pair sales totals of the `weeks` 7-day blocks before the
    decision day; the newest block in the last row (`[decision−7, decision−1]`). A block
    reaching before the start of the data is 0."""
    out = np.zeros((weeks, _pair_count(cell_map)))
    for i in range(weeks):
        end = decision_day - 7 * (weeks - 1 - i)   # block [end−7, end)
        out[i] = _window(sales, cell_map, end - 7, end)
    return out


# ---------------------------------------------------------------------------
# Special-day factors
# ---------------------------------------------------------------------------


def _category_daily(
    sales: np.ndarray, cell_map: CellMap, n: int
) -> tuple[np.ndarray, np.ndarray]:
    """(categories[K], float[n, K]): the daily sales of physical cells per category, the
    first `n` rows. Online cells are left out: online traffic does not behave like a
    physical store's on a holiday."""
    categories, cat_o = _category_codes(cell_map.option_category)
    K = len(categories)
    cat_c = np.where(cell_map.cell_online, K, cat_o.reshape(-1)[cell_map.cell_option])  # K: the bin
    out = np.zeros((n, K))
    step = 64
    for start in range(0, n, step):
        block = sales[start : min(start + step, n)]
        b = block.shape[0]
        key = (cat_c[None, :] + (K + 1) * np.arange(b)[:, None]).ravel()
        total = np.bincount(key, weights=block.ravel(), minlength=b * (K + 1))
        out[start : start + b] = total.reshape(b, K + 1)[:, :K]
    return categories, out


def special_day_factors(
    sales: np.ndarray, cell_map: CellMap, calendar: pd.DataFrame, end_day: int
) -> dict[str, float]:
    """category → factor (physical stores).

    For every public holiday h before `end_day` (day < end_day): category sales(h) / the
    mean category sales of the days within ±14 days of h that fall on the same weekday and
    are not special (neither a holiday nor BF). The factor is the mean of these ratios. The
    comparison window is cut at `end_day` too: if the +14 window of a holiday close to h
    passes `end_day`, days not yet realised do not leak into the denominator. A day without
    comparison days or with a denominator of 0 is skipped in that category.

    Black Friday days are measured separately the same way and come back under the key
    `"<category>|black_friday"` (`BF_SUFFIX`); they do not mix into the holiday factor
    (see `_special_days`)."""
    if end_day > sales.shape[0] or end_day > len(calendar):
        raise ValueError(f"end_day {end_day}: sales {sales.shape[0]}, calendar {len(calendar)} rows")
    categories, cat_daily = _category_daily(sales, cell_map, end_day)
    holiday, bf = _special_days(calendar)
    special, wd = holiday | bf, _weekday(calendar)

    out: dict[str, float] = {}
    for suffix, event in (("", holiday), (BF_SUFFIX, bf)):
        ratios: dict[str, list] = {str(cat): [] for cat in categories}
        for h in np.flatnonzero(event[:end_day]):
            window = np.arange(max(h - 14, 0), min(h + 14, end_day - 1) + 1)
            candidates = window[(wd[window] == wd[h]) & ~special[window]]
            if candidates.size == 0:
                continue
            for i, cat in enumerate(categories):
                denominator = cat_daily[candidates, i].mean()
                if denominator > 0:
                    ratios[str(cat)].append(cat_daily[h, i] / denominator)
        out |= {cat + suffix: float(np.mean(r)) for cat, r in ratios.items() if r}
    return out


def week_factor(
    calendar: pd.DataFrame, decision_day: int, day_factor: float, bf_factor: float = 1.0
) -> float:
    """(Σ_{decision+1..decision+7} f) / (Σ_{decision−7..decision−1} f); on a public holiday
    f = day_factor, on Black Friday f = bf_factor, otherwise 1. Numerator: the week to cover
    from the delivery (the next day) to the next delivery; denominator: the observed week
    the forecast rests on."""
    holiday, bf = _special_days(calendar)
    if decision_day + 7 >= len(holiday):
        raise ValueError(f"the calendar does not cover decision_day+7 ({decision_day + 7}; "
                         f"{len(holiday)} rows)")
    f = np.where(bf, bf_factor, np.where(holiday, day_factor, 1.0))

    denominator = f[max(decision_day - 7, 0) : max(decision_day, 0)].sum()
    return 1.0 if denominator == 0 else float(f[decision_day + 1 : decision_day + 8].sum() / denominator)


# ---------------------------------------------------------------------------
# Safety stock, forecast
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SafetyStock:
    family: Literal["fixed", "ros", "statistical"]
    value: float = 0.0   # fixed: units; ros: days; statistical: not used (z = 1.65)


def safety_stock(
    sales: np.ndarray,
    cell_map: CellMap,
    decision_day: int,
    setting: SafetyStock,
    in_stock: np.ndarray | None = None,
) -> np.ndarray:
    """float[pairs]. fixed: `value`. ros: sales of the last 28 days / 28 × `value`.
    statistical: 1.65 × std(the last 8 weekly totals, ddof=1) × √1.

    If `in_stock` is given the ros family divides by the number of in-stock days of the
    last 28 days instead of 28 (censoring correction; 0 if no in-stock day). The
    statistical family does not use `in_stock`: the spread is measured from uncorrected
    weekly sales."""
    P = _pair_count(cell_map)
    if setting.family == "fixed":
        return np.full(P, setting.value, dtype=float)
    if setting.family == "ros":
        total = _window(sales, cell_map, decision_day - 28, decision_day)
        if in_stock is None:
            return total / 28.0 * setting.value
        return _rate(total, in_stock_days(in_stock, sales, cell_map, decision_day, 28)) * setting.value
    if setting.family == "statistical":
        return _Z * weekly(sales, cell_map, decision_day, 8).std(axis=0, ddof=1)
    raise ValueError(f"Unknown safety stock family: {setting.family}")


def rule_forecast(
    sales: np.ndarray,
    cell_map: CellMap,
    decision_day: int,
    factors: dict[str, float],
    in_stock: np.ndarray | None = None,
    *,
    calendar: pd.DataFrame,
) -> np.ndarray:
    """float[pairs]: sales of the last 7 days × the week factor. The week factor is computed
    with the holiday factor of the option's category (`factors[category]`) and the Black
    Friday factor (`factors[category + BF_SUFFIX]`); a factor without a key is 1.

    If `in_stock` is given: (sales of the last 7 days / in-stock days of the last 7 days) ×
    7 × the week factor: the censored-demand correction; 0 if no in-stock day. If not, the
    division by calendar days stays.

    `calendar` (keyword): the week factor reads the future's holidays from it
    (`week_factor`)."""
    last7 = _window(sales, cell_map, decision_day - 7, decision_day)
    if in_stock is not None:
        last7 = _rate(last7, in_stock_days(in_stock, sales, cell_map, decision_day, 7)) * 7.0
    return last7 * pair_week_factor(cell_map, calendar, decision_day, factors)


def pair_week_factor(
    cell_map: CellMap, calendar: pd.DataFrame, decision_day: int, factors: dict[str, float]
) -> np.ndarray:
    """float[pairs]: `week_factor` by the category of the pair's option (holiday
    `factors[category]`, Black Friday `factors[category + BF_SUFFIX]`; a factor without a
    key is 1). The multiplier of `rule_forecast`; also to carry another forecast (e.g. the
    raw 7 days of the decision-time Simple) to the same week."""
    categories, cat_o = _category_codes(cell_map.option_category)
    multiplier = np.array([
        week_factor(calendar, decision_day, factors.get(str(k), 1.0), factors.get(str(k) + BF_SUFFIX, 1.0))
        for k in categories])
    return multiplier[cat_o.reshape(-1)[cell_map.pair_option]]


# ---------------------------------------------------------------------------
# Size split
# ---------------------------------------------------------------------------


def store_size_shares(sales: np.ndarray, cell_map: CellMap, end_day: int) -> np.ndarray:
    """float[C]: the share the cell takes of its pair's target (summing to 1 within a pair).

    The past sales (day < `end_day`) of the store's options in the same category and size
    set are pooled by size order; every cell of that size order takes the pool's share (a
    new option has no history of its own). If the store–category–set group has no sales at
    all, the chain's size curve (`sku_size_share`). The result is rescaled within the pair:
    sizes outside the assortment (sizes without a cell of the pair) carry no share.

    If the group sold but none of the pair's sizes did (e.g. the group sold only the size
    the pair does not range), the pool share would be 0 throughout the pair and a pair with
    a target would never receive anything: that pair falls back to the chain curve (to equal
    sizes if that is 0 too)."""
    if end_day > sales.shape[0]:
        raise ValueError(f"end_day {end_day}: sales {sales.shape[0]} rows")
    sales_c = sales[:end_day].sum(axis=0, dtype=np.int64).astype(float)

    # Groups "<category>|<size set>" in the Turkish order: by category, then by size set
    # (no Turkish category label is a prefix of another, so the text order of the joined
    # labels is the order of the pair)
    groups = np.array([f"{c}|{s}" for c, s in zip(cell_map.option_category.tolist(),
                                                  cell_map.option_size_set.tolist())], dtype=object)
    _, group_o = _unique_codes(
        groups, lambda v: (ordering.key("category", v.split("|", 1)[0]), _size_set_key(v.split("|", 1)[1])))
    G = int(group_o.max()) + 1 if len(group_o) else 0
    sku_o, sku_b = cell_map.sku_option, cell_map.sku_size
    B = int(sku_b.max()) + 1 if len(sku_b) else 0
    store_count = int(cell_map.cell_store.max()) + 1
    group_c = group_o.reshape(-1)[cell_map.cell_option]
    size_c = sku_b[cell_map.cell_sku]
    sg = cell_map.cell_store.astype(np.int64) * G + group_c        # store–group
    sgb = sg * B + size_c                                          # store–group–size
    pool = np.bincount(sgb, weights=sales_c, minlength=store_count * G * B)
    total = np.bincount(sg, weights=sales_c, minlength=store_count * G)[sg]
    chain = cell_map.sku_size_share[cell_map.cell_sku]
    share = np.where(total > 0, pool[sgb] / np.where(total > 0, total, 1.0), chain)
    for fallback in (chain, np.ones_like(share)):                  # fallback for a pair at 0
        empty = _pair_sum(share, cell_map)[cell_map.pair] <= 0
        if not empty.any():
            break
        share = np.where(empty, fallback, share)
    return _ratio(share, _pair_sum(share, cell_map)[cell_map.pair])


def _ratio(share: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    out = np.zeros_like(share)
    np.divide(share, denominator, out=out, where=denominator > 0)
    return out


def split_to_sizes(
    target_pair: np.ndarray,
    shares: np.ndarray,
    stock_c: np.ndarray,
    in_transit_c: np.ndarray,
    cell_map: CellMap,
) -> np.ndarray:
    """int64[C] need = max(round(target × share) − stock − in transit, 0).

    The v4 difference: goods in transit count (in v2 only the shelf stock). `target_pair`
    [pairs] in cell-map order, `shares` / `stock_c` / `in_transit_c` [C]."""
    target = np.round(np.asarray(target_pair, dtype=float)[cell_map.pair] * shares)
    return np.maximum(target - stock_c - in_transit_c, 0).astype(np.int64)
