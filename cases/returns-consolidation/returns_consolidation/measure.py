"""The measure of an arm: the engine's door and labour, the case's walking, and the two times added on top.

**Total hours** = checking and packing + closing cartons + walking + sorting at the desk + searching at the shelf. The first two and the limits of the
cartons are the engine's (`engine.measure_returns`); the walk is the metres of `walking.tour`. Sorting and searching are **extra** times per unit, not
measurements: the measure only carries how many units they are paid for, and `total` takes the seconds. The total is linear in every one of the seconds, so a
break-even or a map needs no new run.

Sorting is paid for every unit of an arm that sorts into K ≥ 2 zones at the desk; searching for every unit of a trip on which two or more cartons are open at
once. The extra time of the batch laid out in slot order is not known: its `sorted_units` is `None` and `total` refuses it.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields, replace

import numpy as np
import pandas as pd

from .arms import Arm, Trip, plan, trips
from .constants import DENSITY_DAYS, SEARCHING_SEC, SORTING_SEC
from .engine import CLOSING_SEC, PATHS, WALK_SPEED, LogisticsData, measure_returns
from .inputs import Inputs
from .walking import tour

CANDIDATES = ("R2", "R3", "R4")  # the arms of the map, in the order that breaks a tie
ANCHOR_M = 1e-6  # the most a tour with reserve and a single carton may differ from the engine (metres)


@dataclass(frozen=True)
class Components:
    """What can be added up over a period (path 0). `reserve`: do the cartons go through reserve."""
    processing_hours: float
    closing_hours: float
    walk_hours: float
    units: int
    sorted_units: int | None
    searched_units: int
    cartons: int
    trips: int
    stops: int
    km: float
    reserve: bool


@dataclass(frozen=True)
class Measurement(Components):
    """The measure of all the days; its fields can be written to JSON (`Measurement(**record)` builds it again).

    `carton_try` is the cost if every carton is bought new. `open_cartons_mean`/`_max`: the mean and the largest number of cartons standing open at the desk
    when a batch with returns ends; `open_cartons_unit_mean` weights the batches by their units (for a time paid per unit). `waiting_units`: units that do not
    leave the desk in the batch they came in. `capacity_breaches`: cartons that do not fit into the same reserve slot on the same day (the engine's count),
    `None` for an arm that does not go through reserve. `weekly` the Monday of the week, `yearly` the year -> the fields of `Components`
    (`total(Components(**x))`)."""
    carton_try: float
    fill: float
    kg_median: float
    kg_p95: float
    open_cartons_mean: float
    open_cartons_unit_mean: float
    open_cartons_max: int
    waiting_units: int
    capacity_breaches: int | None
    weekly: dict[str, dict]
    yearly: dict[str, dict]


def _cut(arm: Arm, data: LogisticsData, g: Inputs, days: pd.DatetimeIndex) -> Inputs:
    """The days of `g` the arm sees to plan `days`; `ValueError` if `g` does not hold all their returns."""
    arrival = data.tables["return_arrival"].date
    start, end = days.min(), days.max()
    if arm.reserve:
        start = arrival.min()
    elif arm.sorting == "density":
        start -= pd.Timedelta(DENSITY_DAYS, "D")
    d = g.returns[g.returns.date.between(start, end)].reset_index(drop=True)
    if len(d) != arrival.between(start, end).sum():
        raise ValueError(f"{arm.name}: the inputs lack returns of {start.date()} … {end.date()}")
    return replace(g, returns=d)


def _open_cartons(arm: Arm, p: pd.DataFrame, arrival: np.ndarray) -> pd.Series:
    """The cartons open at the desk when a batch ends, per (day, batch). From the first return of a zone until closing there is always exactly one open carton: the
    zones of the batch count when cartons are closed by batch, those of the day so far when by day."""
    t = pd.DataFrame({"day": p.date, "batch": arrival, "zone": p.sort_zone}).drop_duplicates().sort_values(["day", "batch"])
    if arm.closing == "batch":
        return t.groupby(["day", "batch"]).size()
    new = ~t.duplicated(["day", "zone"])
    return new.groupby([t.day, t.batch]).sum().groupby(level="day").cumsum()


def _waiting(p: pd.DataFrame, arrival: np.ndarray, tt: list[Trip]) -> int:
    leaves = pd.DataFrame([(t.day, k.no, t.batch) for t in tt for k in t.cartons], columns=["date", "carton_no", "leaves"])
    q = p[["date", "carton_no", "units"]].merge(leaves, on=["date", "carton_no"], how="left", validate="many_to_one")
    return int(q.units[arrival < q.leaves.to_numpy()].sum())


def _components(x: pd.DataFrame, reserve: bool, sorts: bool | None) -> dict:
    """The sum of the days, with the fields of `Components`."""
    d = {c: x[c].sum().item() for c in x}
    d |= {"sorted_units": None if sorts is None else d["units"] if sorts else 0, "reserve": reserve}
    return {f.name: d[f.name] for f in fields(Components)}


def measure(arm: Arm, data: LogisticsData, g: Inputs, K: int | None, days: pd.DatetimeIndex) -> Measurement:
    """Measures the arm on `days`, on path 0. The slotting is that of `g`: the engine sees `g.slotting` too.

    `g` may hold more than the measured days; an arm that goes to reserve is planned from the first day of the data, the density arm from 28 days before, and then
    cut. `ValueError` if `g` does not hold those days."""
    g = _cut(arm, data, g, days)
    p = plan(arm, g, K)
    p = p[p.date.isin(days)].reset_index(drop=True)
    engine = measure_returns(p, LogisticsData({**data.tables, "slotting": g.slotting}, data.seed), 0, days)
    k, summary = engine.carton, engine.summary

    tt = trips(arm, p, g)
    walked = [tour([(x.target, x.slots) for x in t.cartons], reserve=arm.reserve, open=arm.open) for t in tt]
    if arm.reserve and not arm.cart:  # the anchor: the engine's own walk per carton
        ours = pd.Series([y.m for y in walked], index=pd.MultiIndex.from_tuples([(t.day, t.cartons[0].no) for t in tt]))
        gap = (ours - k.set_index(["date", "carton_no"]).eval("putaway_m + redistribution_m")).abs()
        if not (gap <= ANCHOR_M).all():
            raise AssertionError(f"{arm.name}: the walk differs from the engine's ({gap.max()} m)")

    walk_sec = (k.putaway_m + k.redistribution_m) / WALK_SPEED
    daily = pd.DataFrame({"processing_hours": (k.labour_sec - CLOSING_SEC - walk_sec) / 3600,
                          "closing_hours": CLOSING_SEC / 3600, "units": k.units, "cartons": 1}).groupby(k.date).sum()
    searched = [sum(x.units for x in t.cartons) if arm.open and len(t.cartons) > 1 else 0 for t in tt]
    daily = daily.join(pd.DataFrame({
        "walk_hours": [y.m / WALK_SPEED / 3600 for y in walked], "km": [y.m / 1000 for y in walked],
        "stops": [y.stops for y in walked], "trips": 1, "searched_units": searched}).groupby([t.day for t in tt]).sum())

    sorts = None if arm.sorting == "in_order" else arm.zoned and K >= 2

    def periods(names: pd.Index) -> dict[str, dict]:
        return {period: _components(x, arm.reserve, sorts) for period, x in daily.groupby(names)}

    day = daily.index
    arrival = g.returns.batch.to_numpy()[pd.Index(g.returns.return_id).get_indexer(p.return_id)]
    opened = _open_cartons(arm, p, arrival)
    batch_units = p.units.groupby([p.date, arrival]).sum()  # in the same order as `opened`: (day, batch)
    return Measurement(
        **_components(daily, arm.reserve, sorts),
        carton_try=summary["carton_try"], fill=summary["carton_fill"],
        kg_median=float(k.weight.median()), kg_p95=float(k.weight.quantile(0.95)),
        open_cartons_mean=float(opened.mean()), open_cartons_unit_mean=float(np.average(opened, weights=batch_units)),
        open_cartons_max=int(opened.max()), waiting_units=_waiting(p, arrival, tt),
        capacity_breaches=summary["capacity_breaches"] if arm.reserve else None,
        weekly=periods((day - pd.to_timedelta(day.dayofweek, "D")).strftime("%Y-%m-%d")),
        yearly=periods(day.strftime("%Y")))


def processing_by_path(data: LogisticsData, plan0: pd.DataFrame, days: pd.DatetimeIndex) -> dict[int, float]:
    """Path -> hours of checking and packing. The engine assigns the worker from the arrival, so they do not depend on the plan: they are the same in every
    arm."""
    return {path: measure_returns(plan0, data, path, days).summary["processing_hours"] for path in PATHS}


def _coefficients(o: Components) -> dict[str, int]:
    """Time assumption -> how many times that second is paid."""
    if o.sorted_units is None:
        raise ValueError("an arm whose sorting time is not known has no total: `total_without_sorting`")
    return {"sorting_sec": o.sorted_units, "searching_sec": o.searched_units, "stop_sec": o.stops, "closing_sec": 0 if o.reserve else o.cartons}


def total(o: Components, processing: float | None = None, sorting_sec: float = SORTING_SEC, searching_sec: float = SEARCHING_SEC,
          stop_sec: float = 0.0, closing_sec: float = CLOSING_SEC) -> float:
    """Total hours. `processing`, if given, is the hours of checking and packing on another path (`processing_by_path`). `closing_sec` is only the closing of the
    cartons that go straight from the desk to the shelf; a carton that goes to reserve always pays the engine's time."""
    sec = {"sorting_sec": sorting_sec, "searching_sec": searching_sec, "stop_sec": stop_sec, "closing_sec": closing_sec}
    fixed = (o.processing_hours if processing is None else processing) + o.walk_hours + (o.closing_hours if o.reserve else 0.0)
    return fixed + sum(n * sec[name] for name, n in _coefficients(o).items()) / 3600


def total_without_sorting(o: Components, **seconds) -> float:
    """The total **without** sorting at the desk; the batch in slot order, whose sorting time is not known, is only ever quoted like this. `seconds` are those of
    `total`, except `sorting_sec`."""
    return total(replace(o, sorted_units=0), sorting_sec=0.0, **seconds)


def break_even(a: Components, b: Components, variable: str, **seconds) -> float | None:
    """At how many seconds of `variable` are the two totals equal? (`sorting_sec`, `searching_sec`, `stop_sec`, `closing_sec`.) The other times come from
    `seconds`, otherwise from the defaults of `total`. `None` if the two totals are parallel or meet only at a negative number of seconds."""
    ka, kb = _coefficients(a), _coefficients(b)
    if variable not in ka:
        raise ValueError(f"unknown time: {variable} ({', '.join(ka)})")
    slope = (ka[variable] - kb[variable]) / 3600
    if slope == 0:
        return None
    x = (total(b, **seconds, **{variable: 0.0}) - total(a, **seconds, **{variable: 0.0})) / slope
    return x if x >= 0 else None


def finding_break_even(large: Components, o: Components, **seconds) -> float | None:
    """How many seconds longer must it take to find an item in a large carton, per unit, for the lead of `large` over `o` to end? The engine does not count
    searching inside a carton, and a large carton holds more units. `None` if it is already behind."""
    x = (total(o, **seconds) - total(large, **seconds)) * 3600 / large.units
    return x if x >= 0 else None


def seconds_map(measurements: Mapping[str, Components], sec: Iterable[float] = range(31)) -> pd.DataFrame:
    """For every pair of the two extra times: which of R2, R3 and R4 takes the fewest hours (in this order if equal), and its gap to R0 and to R1 (minus is a
    saving)."""
    sec = list(sec)
    row = []
    for sorting in sec:
        for searching in sec:
            t = {name: total(measurements[name], sorting_sec=sorting, searching_sec=searching) for name in ("R0", "R1", *CANDIDATES)}
            winner = min(CANDIDATES, key=lambda name: round(t[name], 9))
            row.append((sorting, searching, winner, t[winner] - t["R0"], t[winner] - t["R1"]))
    return pd.DataFrame(row, columns=["sorting_sec", "searching_sec", "winner", "gap_r0", "gap_r1"])
