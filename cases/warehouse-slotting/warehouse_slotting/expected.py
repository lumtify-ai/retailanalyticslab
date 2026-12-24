"""The pick lines expected of a product over the horizon ahead, and the rate-of-sale window W.

The day of the decision is G; only the lines of days before G are read (`Daily.before`). The horizon is `[G, last_day]`, both ends
included; nothing is counted after the product's exit date (that day included).

- **A product with a history** (first line ≥ 14 days ago): the daily mean of the last W weeks × the days of the horizon. If the product is
  newer than the window, the mean is taken since its first line.
- **A new product** (no history, launched less than 14 days ago or still to come): an age profile counted from the launch. The ages that fall on
  the days of the horizon are added up; age starts at −3, because the stores' initial allocation is picked 3 days before the launch.
- **A product that is not new but has no history** (continuity products included): the mean of W weeks again. Its days without lines are an
  absence of demand; the denominator counts not from its first line but from the first day it could be sold. Without any line it is 0.

**The profile** is that of the products launched in the period before the one that contains G; the periods are those of Lumoda's slotting. Products
launched in G's own period do not take part, even if they can be seen at the decision. If there was no launch in the period before, all
launches before G; if there is none of those either, 0. Continuity products never take part. A cell is subcategory and size; with fewer than 5
products it is the subcategory, and if that has too few as well, all new products.

The value of an age is the cell's lines / product-days; a product-day counts only if it is before G, inside the data and not after the
product's exit. The period before can be shorter than this one: after the last age seen, the mean of the last seven ages seen is used. An
earlier age that was never seen is 0 (only in cells launched before the start of the data).
"""

from __future__ import annotations

from collections import defaultdict
from typing import NamedTuple

import numpy as np
import pandas as pd

from .constants import CAL, STOCK_LEAD_DAYS
from .history import Daily
from .slotting import PERIOD_STARTS, _day_no, _sample

HISTORY_DAYS = 14      # a product whose first line is this many days old has a history
AGE_START = -STOCK_LEAD_DAYS  # the profile starts with the stores' initial allocation
CELL_LEAST = 5
TAIL_DAYS = 7          # the last ages not seen are the mean of this many last ages; one week, so that the weekdays are balanced
W_GRID = (1, 2, 4, 8, 13)  # weeks
W_HORIZON = 28         # W is chosen by how well it predicts the lines of this many days ahead
NEVER = 1 << 30        # a day that never comes


class _Profile(NamedTuple):
    """One row per cell. `cumulative[h, j]`: total of the first `j` ages; `tail[h]`: the value of every later age."""
    cell: dict  # (subcategory, size), subcategory or None (all new products) -> row
    cumulative: np.ndarray
    tail: np.ndarray

    def positions(self, subcategory, size) -> np.ndarray:
        h, all_ = self.cell, self.cell[None]
        return np.array([h.get((a, b), h.get(a, all_)) for a, b in zip(subcategory, size, strict=True)], np.int64)

    def total(self, position: np.ndarray, age: np.ndarray) -> np.ndarray:
        """Total of the ages from `AGE_START` to `age` (excluded)."""
        j, n = np.maximum(age - AGE_START, 0), self.cumulative.shape[1] - 1
        return self.cumulative[position, np.minimum(j, n)] + self.tail[position] * np.maximum(j - n, 0)


def _source(launch: np.ndarray, continuity: np.ndarray, day: int) -> np.ndarray:
    """The products that give the profile (day numbers since 1970)."""
    period = _day_no(PERIOD_STARTS)
    i = np.searchsorted(period, day, side="right") - 1
    if i >= 1 and (previous := ~continuity & (launch >= period[i - 1]) & (launch < period[i])).any():
        return previous
    return ~continuity & (launch < day)


def _profile(lines: np.ndarray, launch: np.ndarray, exit_: np.ndarray, subcategory: np.ndarray, size: np.ndarray) -> _Profile:
    """`lines`: the source products' days before the decision; `launch` and `exit_` are day numbers of that array."""
    t = lines.shape[1]
    if not len(lines) or not t:
        return _Profile({None: 0}, np.zeros((1, 1)), np.zeros(1))
    age = np.arange(AGE_START, (np.minimum(exit_, t - 1) - launch).max() + 1)
    day = launch[:, None] + age
    seen = (day >= 0) & (day < t) & (day <= exit_[:, None])
    value = np.where(seen, np.take_along_axis(lines, np.clip(day, 0, t - 1), axis=1), 0)

    member = defaultdict(list)
    for i, (a, b) in enumerate(zip(subcategory, size, strict=True)):
        for h in (None, a, (a, b)):
            member[h].append(i)
    member = {h: i for h, i in member.items() if h is None or len(i) >= CELL_LEAST}
    top, bottom = (np.array([d[i].sum(axis=0) for i in member.values()]) for d in (value, seen))
    mean = np.divide(top, bottom, out=np.zeros(top.shape), where=bottom > 0)
    tail = np.zeros(len(member))
    for h in range(len(member)):
        if len(ages_seen := np.flatnonzero(bottom[h])):
            last = ages_seen[-TAIL_DAYS:]
            tail[h] = top[h, last].sum() / bottom[h, last].sum()
            mean[h, ages_seen[-1] + 1:] = tail[h]
    cumulative = np.hstack([np.zeros((len(member), 1)), mean.cumsum(axis=1)])
    return _Profile({h: i for i, h in enumerate(member)}, cumulative, tail)


def expected(daily: Daily, product: pd.DataFrame, listing, day, last_day, w: int) -> pd.Series:
    """The lines expected of the products of `listing` in `[day, last_day]`, in the order of `listing`. `product`: `history.products`; `w` in weeks.

    `daily` must cover the day before the decision (`ValueError`); anything beyond is not read."""
    listing = pd.Index(listing)
    day, last_day = map(pd.Timestamp, (day, last_day))
    if last_day < day:
        raise ValueError(f"reversed horizon: {day.date()} … {last_day.date()}")
    if not len(listing):
        return pd.Series(dtype=float, index=listing, name="expected")
    g = daily.before(day)
    zero = _day_no(daily.days[:1])[0]
    t = (day - daily.days[0]).days  # the number of the decision day; the days of the past are 0 … t − 1
    if t != len(g.days):
        raise ValueError(f"the daily lines end before the decision day or start after it: {day.date()}")

    ui = pd.Index(product.product_id).get_indexer(listing)
    if (ui < 0).any():
        raise ValueError(f"unknown product: {_sample(listing[ui < 0])}")
    position = g.position(listing)
    # day numbers of the product table: the first day of the data is 0
    launch = _day_no(product.launch) - zero
    exit_ = np.where(product.exit.isna(), NEVER, _day_no(product.exit) - zero)
    continuity = product.continuity.to_numpy(bool)
    lau, exi = launch[ui], exit_[ui]
    end = np.minimum(exi, (last_day - daily.days[0]).days) + 1  # the day the horizon ends for the product (excluded)

    first = np.where(g.first[position] < 0, NEVER, g.first[position])
    with_history = first <= t - HISTORY_DAYS
    new = ~with_history & ~continuity[ui] & (lau > t - HISTORY_DAYS)

    # rate × days
    w_start = max(t - 7 * w, 0)
    denominator = t - np.maximum(np.where(with_history, first, np.maximum(lau + AGE_START, 0)), w_start)
    rate = g.lines[position, w_start:t].sum(axis=1) / np.maximum(denominator, 1)
    result = rate * np.maximum(end - t, 0)

    if new.any():
        source = np.flatnonzero(_source(launch + zero, continuity, t + zero))
        subcategory, size = product.subcategory.to_numpy(object), product["size"].to_numpy(object)
        p = _profile(g.lines[g.position(product.product_id.to_numpy(object)[source])], launch[source], exit_[source], subcategory[source], size[source])
        h = p.positions(subcategory[ui[new]], size[ui[new]])
        until = np.maximum(end[new], t)
        result[new] = np.maximum(p.total(h, until - lau[new]) - p.total(h, t - lau[new]), 0)
    return pd.Series(result, index=listing, name="expected")


def choose_w(daily: Daily, product: pd.DataFrame, window=CAL) -> tuple[int, pd.DataFrame]:
    """The rate-of-sale window: the element of `W_GRID` that predicts the lines of the next 28 days with the least error, the smaller one on ties.

    On every Monday of the window whose next 28 days are in the window too, the expected and the actual lines of the products with a history;
    error = Σ|expected − actual| / Σ actual, all Mondays together. Lines after the window are not read. Table: `w, mondays` (their
    number)`, absolute, actual, error`."""
    start, end = map(pd.Timestamp, window)
    daily = daily.before(end + pd.Timedelta(1, "D"))
    if daily.days[-1] != end:
        raise ValueError(f"the daily lines do not cover the window: {end.date()}")
    mondays = pd.date_range(start, end - pd.Timedelta(W_HORIZON - 1, "D"), freq="W-MON")
    absolute, actual = np.zeros(len(W_GRID)), 0
    known = daily.product.isin(product.product_id)
    for day in mondays:
        t = (day - daily.days[0]).days
        i = np.flatnonzero(known & (daily.first >= 0) & (daily.first <= t - HISTORY_DAYS))
        happened = daily.lines[i, t:t + W_HORIZON].sum(axis=1)
        actual += int(happened.sum())
        last_day = day + pd.Timedelta(W_HORIZON - 1, "D")
        absolute += [np.abs(expected(daily, product, daily.product[i], day, last_day, w).to_numpy() - happened).sum() for w in W_GRID]
    if not actual:
        raise ValueError(f"no lines to choose the rate-of-sale window from: {start.date()} … {end.date()}")
    table = pd.DataFrame({"w": W_GRID, "mondays": len(mondays), "absolute": absolute, "actual": actual, "error": absolute / actual})
    return W_GRID[int(np.argmin(absolute))], table
