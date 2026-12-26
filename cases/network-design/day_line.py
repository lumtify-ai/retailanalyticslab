"""The day line: how far does the data set's day rule decide the days the networks gain? Used by the report (`report.py`); no arm runs.

The rule (`engine.TRANSIT_THRESHOLDS_KM`) turns the straight-line distance into days. Through a cross-dock the day is the Gebze–facility day
plus the facility–store day minus 1; with a DC the stock stands in the region, so the Gebze–facility day does not count. Here the number of
days a facility counts from Gebze is changed by hand and the days are worked out again with the engine's own functions (`assignment.fast`,
`measure.day_vector`).

It is outside `network_design`: the runner's freshness keys do not see this file.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from pathlib import Path

import pandas as pd
from network_design import arms, assignment, measure, transport
from network_design.engine import DC, EN_LAYER, GEBZE, TRANSIT_THRESHOLDS_KM, LogisticsData, read_seed


def read(start: str, end: str, folder: Path = EN_LAYER) -> LogisticsData:
    """From the published layer only the distances, the facilities, and the date, store and replenishment units of the window's deliveries."""
    p = Path(folder)
    t = pd.read_parquet(p / "delivery.parquet", columns=["date", "destination", "units_replenishment"])
    return LogisticsData({**{name: pd.read_parquet(p / f"{name}.parquet") for name in ("node", "distance", "candidate_facility")}, "delivery": t[t.date.between(start, end)]}, read_seed())


def facilities(data: LogisticsData) -> dict[str, dict]:
    """Candidate facility -> straight-line and road km to Gebze, the day it counts (`days`), the nearest line and the distance to it (plus:
    beyond it)."""
    m = data.tables["distance"].query("source == @DC").set_index("destination")
    out = {}
    for t in data.tables["candidate_facility"].facility_id:
        if t != GEBZE:
            km = float(m.straight_km[t])
            line = min(TRANSIT_THRESHOLDS_KM, key=lambda e: abs(km - e))
            out[t] = {"straight_km": km, "km": float(m.road_km[t]), "days": 1 + sum(km > e for e in TRANSIT_THRESHOLDS_KM), "line": line, "beyond": km - line}
    return out


def _counted_as(data: LogisticsData, facility: str, days: int) -> LogisticsData:
    """`facility` counts as `days` days from Gebze: its straight-line distance is moved to that step; its road, tariff and distance to the
    stores stay the same."""
    m = data.tables["distance"].copy()
    m.loc[(m.source == DC) & (m.destination == facility), "straight_km"] = (0.0, *(e + 1.0 for e in TRANSIT_THRESHOLDS_KM))[days - 1]
    return dataclasses.replace(data, tables=data.tables | {"distance": m})


def store_days(data: LogisticsData, arm: str, days: int | None = None, assigned: Mapping[str, str] | None = None) -> pd.DataFrame:
    """The arm's days, for the stores with goods in the window: `facility_id`, `days`, `days_a0`, `repl`. With `days` the second facility
    counts as that many days from Gebze. Without `assigned` the stores are tied again to the fastest facility with those days."""
    t = arms.ARMS[arm]
    v = arms.prepare_data(t, data if days is None else _counted_as(data, t.facilities[1], days))
    a = assignment.fast(t.facilities, v) if assigned is None else dict(assigned)
    repl = data.tables["delivery"].groupby("destination").units_replenishment.sum()
    x = pd.DataFrame({"days": measure.day_vector(measure.Arm(arm, t.facilities, transport.lumoda, a), v),
                      "days_a0": measure.day_vector(measure.Arm("A0", (GEBZE,), transport.lumoda), data)})
    return x.assign(facility_id=pd.Series(a), repl=repl).loc[lambda y: y.repl.notna()].sort_index()


def summary(x: pd.DataFrame) -> dict:
    """The number of stores tied, with a shorter day and with a longer day; `gain`: the mean days gained, weighted by replenishment units."""
    f = x.days_a0 - x.days
    return {"tied": int((x.facility_id != GEBZE).sum()), "sooner": int((f > 0).sum()), "later": int((f < 0).sum()), "gain": float((f * x.repl).sum() / x.repl.sum())}
