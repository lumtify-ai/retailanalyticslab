"""The measured days and the input the arms see.

The scope is Monday deliveries only. `mondays` gives the Mondays with at least one delivery; `split_days`
splits them into calibration (2023) and headline (2024–2025) days.

`ArmInput` is everything an arm can read (spec §4.3): the eight tables of the route measurement core and
Lumoda's plan (`lumoda_route`). `delivery` and `lumoda_route` hold only the rows of `days`; the other tables
are whole. The tables are copies: even if an arm changes its input, the published tables the measurement reads
do not change.

`data` is duck-typed (anything with a `data.tables` dict); the measurement engine is not imported.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, fields

import pandas as pd

from . import constants as c


def _day_index(days) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(sorted(set(pd.DatetimeIndex(days).normalize())), name="date")


def mondays(data) -> pd.DatetimeIndex:
    """The Mondays with at least one delivery, sorted."""
    date = pd.to_datetime(data.tables["delivery"].date).dt.normalize()
    return _day_index(date[date.dt.dayofweek == c.MONDAY])


def split_days(days) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    """(calibration, headline). A day that is not a Monday or a year out of scope: `ValueError`."""
    d = _day_index(days)
    other = d[d.dayofweek != c.MONDAY]
    if len(other):
        raise ValueError(f"not a Monday: {[str(x.date()) for x in other[:5]]}")
    years = (c.CALIBRATION_YEAR, *c.HEADLINE_YEARS)
    out = d[~d.year.isin(years)]
    if len(out):
        raise ValueError(f"year out of scope (allowed {years}): {[str(x.date()) for x in out[:5]]}")
    return d[d.year == c.CALIBRATION_YEAR], d[d.year.isin(c.HEADLINE_YEARS)]


@dataclass(frozen=True, eq=False)
class ArmInput:
    days: pd.DatetimeIndex
    delivery: pd.DataFrame
    distance: pd.DataFrame
    vehicle_type: pd.DataFrame
    fleet: pd.DataFrame
    store_receiving: pd.DataFrame
    driver_rules: pd.DataFrame
    part_load_tariff: pd.DataFrame
    node: pd.DataFrame
    lumoda_route: pd.DataFrame

    def tables(self) -> dict[str, pd.DataFrame]:
        """The eight tables of the route measurement core (for the plan schedule and tests)."""
        return {name: getattr(self, name) for name in c.ROUTE_TABLES}

    def subset(self, delivery_ids: Iterable[str]) -> ArmInput:
        """The input of the given deliveries only: `delivery` and `lumoda_route` their rows, `days` their days.
        An unknown `delivery_id` or an empty set: `ValueError`."""
        ids = set(delivery_ids)
        if not ids:
            raise ValueError("empty delivery set")
        unknown = ids - set(self.delivery.delivery_id)
        if unknown:
            raise ValueError(f"delivery_id not in the input: {sorted(unknown)[:5]}")
        t = self.delivery[self.delivery.delivery_id.isin(ids)].reset_index(drop=True)
        lr = self.lumoda_route[self.lumoda_route.delivery_id.isin(ids)].reset_index(drop=True)
        other = {f.name: getattr(self, f.name).copy() for f in fields(self)
                 if f.name not in ("days", "delivery", "lumoda_route")}
        return ArmInput(days=_day_index(t.date), delivery=t.copy(), lumoda_route=lr.copy(), **other)


def arm_input(data, days) -> ArmInput:
    """The arm input of `days`. An empty day list or a day without deliveries: `ValueError`."""
    d = _day_index(days)
    if not len(d):
        raise ValueError("empty day list")
    tb = data.tables
    t = tb["delivery"]
    date = pd.to_datetime(t.date).dt.normalize()
    empty = d.difference(pd.DatetimeIndex(date.unique()))
    if len(empty):
        raise ValueError(f"day without deliveries: {[str(x.date()) for x in empty[:5]]}")
    lr = tb["lumoda_route"]
    of_days = {
        "delivery": t[date.isin(d)].reset_index(drop=True).copy(),
        "lumoda_route": lr[pd.to_datetime(lr.date).dt.normalize().isin(d)].reset_index(drop=True).copy(),
    }
    whole = {name: tb[name].copy() for name in c.READ_TABLES if name not in of_days}
    return ArmInput(days=d, **of_days, **whole)
