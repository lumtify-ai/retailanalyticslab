"""The case's measure: total hours, gap to S0, lateness condition, headline arm, break-even and the error of the line forecast.

**Total hours** = picker hours + moving hours (`moving.hours`). Moving does not depend on the path. The gap is taken **per path** against S0 under the
same picking method, the median after that: the paths are other realisations of the same orders. The two picking methods (O, F) are never added up; every
function here takes the results of one method.

The lateness condition is the picking case's (`condition`): on every path neither late count exceeds S0's, and one does not make up for the other.
"""

from __future__ import annotations

import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from warehouse_picking.measure import condition_on_paths as condition

from . import moving
from .constants import ARM_ORDER, MOVE_MIN
from .expected import HISTORY_DAYS, expected
from .history import Daily

CLASSES = ("with_history", "new", "other")


@dataclass(frozen=True, eq=False)
class Result:
    """The measurement of an arm in a window (or in one of its years) under one picking method. `breakdown` and `working` are per path
    (`chunk.measure_chunk`), `nights` is the table of `moving.nights`, `decisions` the moving the arm counted itself (the fields of
    `arms.Decision`; empty for an arm that does not price moving), `digest` the digest of the slotting."""
    breakdown: dict[int, dict]
    working: dict[int, dict]
    nights: pd.DataFrame
    decisions: Sequence[Mapping]
    digest: str


def night_records(nights: pd.DataFrame) -> list[dict]:
    """The table of `moving.nights` in the form written to JSON; `night_table` builds it back."""
    return nights.assign(date=nights.date.dt.strftime("%Y-%m-%d")).to_dict("records")


def night_table(records: Sequence[Mapping]) -> pd.DataFrame:
    return pd.DataFrame(list(records), columns=["date", *moving.Night._fields, "transition"]).astype(
        {"date": "datetime64[ns]", "products": "int64", "loops": "int64", "walk_m": "float64", "transition": bool})


def total(breakdown: Mapping, nights: pd.DataFrame, minutes: float = MOVE_MIN) -> float:
    """Total hours of one path; `minutes` per product moved (and per closed loop)."""
    return breakdown["picker_hours"] + moving.hours(nights, minutes)


def totals(x: Result, minutes: float = MOVE_MIN) -> dict[int, float]:
    return {path: total(k, x.nights, minutes) for path, k in x.breakdown.items()}


def gap(arm: Mapping[int, float], s0: Mapping[int, float]) -> dict[int, float]:
    """Path -> the arm's gap to S0 (minus is a saving). Both sides must have the same paths (`ValueError`)."""
    if arm.keys() != s0.keys():
        raise ValueError(f"the paths do not match: {sorted(arm)} and {sorted(s0)}")
    return {path: arm[path] - s0[path] for path in sorted(s0)}


def median_(x: Mapping[int, float]) -> float:
    return statistics.median(x.values())


def headline_arm(method: Mapping[str, Result]) -> tuple[str | None, list[str]]:
    """Of the arms of one picking method, those of S1–S5 that pass the condition, in order of median total hours, and the first of them; `None` if none
    passes. The comparison arms are not candidates."""
    passing = [name for name in ARM_ORDER[1:] if name in method and condition(method[name].breakdown, method["S0"].breakdown).passed]
    passing.sort(key=lambda name: (median_(totals(method[name])), name))
    return (passing[0] if passing else None), passing


def break_even(gaps: Mapping[float, float]) -> float | None:
    """The first zero crossing of a table moving minutes -> gap, linear between two neighbouring points; `None` if there is none."""
    minutes = sorted(gaps)
    for a, b in zip(minutes, minutes[1:]):
        x, y = gaps[a], gaps[b]
        if x == 0:
            return float(a)
        if x * y < 0:
            return a + (b - a) * x / (x - y)
    return float(minutes[-1]) if gaps[minutes[-1]] == 0 else None


def window_daily(daily: Daily, window) -> pd.DataFrame:
    """The product-days of the window with a line: `product_id, date, lines, volume_dm3` (the input of the two measures of `side`)."""
    a, b = daily.days.searchsorted([pd.Timestamp(window[0]), pd.Timestamp(window[1]) + pd.Timedelta(1, "D")])
    i, k = np.nonzero(daily.lines[:, a:b])
    return pd.DataFrame({"product_id": daily.product.to_numpy(object)[i], "date": daily.days[a:b][k],
                         "lines": daily.lines[:, a:b][i, k], "volume_dm3": daily.volume[:, a:b][i, k]})


def forecast_error(daily: Daily, product: pd.DataFrame, listing, day, last_day, w: int) -> pd.DataFrame:
    """The forecast of the night of `day` for `[day, last_day]` against what happened: per class `products` (their number), `absolute` (Σ|expected −
    actual|), `expected`, `actual`. Additive; the error is `absolute / actual`. It **reads the future**: only for the limits in the report, it chooses
    nothing.

    The classes are the three ways of `expected`: `with_history` (first line ≥ 14 days ago), `new` (launch profile), `other`."""
    listing, day, last_day = pd.Index(listing), pd.Timestamp(day), pd.Timestamp(last_day)
    if not daily.days[0] <= day <= last_day <= daily.days[-1]:
        raise ValueError(f"the daily lines do not cover the horizon: {day.date()} … {last_day.date()}")
    a, b = daily.days.get_indexer([day, last_day])
    position, u = daily.position(listing), product.set_index("product_id").loc[listing]
    first = daily.before(day).first[position]
    with_history = (first >= 0) & (first <= a - HISTORY_DAYS)
    new = ~with_history & ~u.continuity.to_numpy(bool) & (u.launch > day - pd.Timedelta(HISTORY_DAYS, "D")).to_numpy()
    x = expected(daily, product, listing, day, last_day, w).to_numpy()
    y = daily.lines[position, a:b + 1].sum(axis=1)
    t = pd.DataFrame({"products": 1, "absolute": np.abs(x - y), "expected": x, "actual": y})
    return t.groupby(np.where(with_history, "with_history", np.where(new, "new", "other"))).sum().reindex(list(CLASSES), fill_value=0)
