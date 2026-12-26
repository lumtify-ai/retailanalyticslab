"""The jobs that run in a worker process (all but sales, `sales_job`): read the data, cut it to the window, measure, write to their own
file.

Every line here decides a stored number, so the module is in the freshness key. Which jobs run is decided by `runner`.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
from collections.abc import Callable, Sequence
from pathlib import Path

import pandas as pd
from route_optimisation.ordering import sort_values

from . import arms, assignment, measure, mondays
from .arms import Spec
from .engine import GEBZE, LogisticsData
from .infrastructure import put_in_place, read_json, temporary_path, write_json

Read = Callable[[], LogisticsData]
Window = tuple[str, str]
Assignment = tuple[tuple[str, str], ...]


@dataclasses.dataclass(frozen=True)
class NetworkJob:
    """All the inputs of a network measurement; `file` carries them all."""

    spec: Spec
    path: int
    limit: int | None = None
    assignment: Assignment | None = None
    tariff: float = 1
    volume: int = 1

    @property
    def file(self) -> str:
        parts = [f"{self.spec.name}_p{self.path}"]
        if self.limit is not None:
            parts.append(f"l{self.limit}")
        if self.assignment is not None:
            parts.append("a" + hashlib.sha256(repr(sorted(self.assignment)).encode()).hexdigest()[:8])
        parts += [f"t{self.tariff:g}"] * (self.tariff != 1) + [f"v{self.volume}"] * (self.volume != 1)
        return "_".join(parts) + ".json"


@functools.lru_cache(maxsize=1)
def window_data(read: Read, window: Window) -> LogisticsData:
    """Only the deliveries in the window: a calibration job cannot see the goods of the headline period."""
    data = read()
    t = data.tables["delivery"]
    t = t[t.date.between(*map(pd.Timestamp, window))].reset_index(drop=True)
    return dataclasses.replace(data, tables=data.tables | {"delivery": t})


def network_job(read: Read, window: Window, job: NetworkJob, target: Path) -> None:
    data = arms.prepare_data(job.spec, window_data(read, window), job.tariff, job.volume)
    days = pd.date_range(*window)
    o = measure.measure(arms.build(job.spec, data, job.path, days, job.limit, job.assignment), data, job.path, days)
    write_json(o.to_dict(), target)


def read_measurement(path: Path) -> measure.Measurement:
    return measure.Measurement.from_dict(read_json(path))


def assignment_job(read: Read, window: Window, t: Spec, target: Path) -> None:
    """The assignment by cost. `stores_without_deliveries`: stores with no goods in the window; if there is no other store in its city
    either, it is tied to Gebze (`cities_left_to_gebze`)."""
    data = arms.prepare_data(t, window_data(read, window))
    a = assignment.cheap(t.facilities, data, arms.build_rule(t, data), pd.date_range(*window))
    d = data.tables["node"]
    city = d[d.type == "store"].set_index("node_id").city
    served = city.index.isin(data.tables["delivery"].destination)
    write_json({"assignment": a, "opens": any(x != GEBZE for x in a.values()),
                "cities": {x: sort_values((city[m] for m, y in a.items() if y == x), "city") for x in t.facilities[1:]},
                "stores_without_deliveries": sorted(city.index[~served]),
                "cities_left_to_gebze": sort_values(set(city[~served]) - set(city[served]), "city")}, target)


# --- The check with the route methods: Mondays only ---------------------------------------------------------


def all_mondays(window: Window) -> pd.DatetimeIndex:
    return pd.date_range(*window, freq="W-MON")


def plan_job(read: Read, window: Window, arm: str, day: pd.Timestamp, limit: int, target: Path) -> None:
    p = mondays.plan(arm, window_data(read, window), day, limit)
    temporary = temporary_path(target)
    p.to_parquet(temporary, index=False)
    put_in_place(temporary, target)


def mondays_job(read: Read, window: Window, arm: str, limit: int, plans: Sequence[Path], paths: Sequence[int], target: Path) -> None:
    """All the Mondays of the window measured path by path. K3 and K5 from the stored `plans`, K5_load from K5's; A0 and A2 are planned
    here. `stuck`: the deliveries beyond the limit K5 could not take back onto a truck."""
    data, days = window_data(read, window), all_mondays(window)
    served = days[days.isin(data.tables["delivery"].date)]
    if arm == "A0":
        plan = mondays.route_input(data, served, limit).lumoda_route
    elif arm == "A2":
        plan = pd.concat([mondays.plan("load", data, g, limit) for g in served], ignore_index=True)
    else:
        plan = pd.concat([pd.read_parquet(y) for y in plans], ignore_index=True)
        if arm == "K5_load":
            plan = mondays.convert(plan, data)
    write_json({"arm": arm, "limit": limit, "mondays": len(days), "stuck": mondays.stuck(data, days, limit),
                "paths": {y: mondays.measure(plan, data, y, days) for y in paths}}, target)
