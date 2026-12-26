"""The arms: open facilities, transport rule, assignment.

The transport rules are closures and do not travel between processes. The runner therefore sends a `Spec`; the worker turns it
into the `measure.Arm` to be measured with `prepare_data` and `build`. A rule reads the tables of the data it is measured on: when
the tariff or the volume changes, so does the decision.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import pandas as pd

from . import assignment as _assignment
from . import engine as e
from . import inputs, transport
from .engine import DC, GEBZE, LogisticsData, RouteMeasurement, Rule
from .measure import Arm

FAST, CHEAP = "fast", "cheap"


@dataclass(frozen=True)
class Spec:
    name: str
    facilities: tuple[str, ...]  # the open facilities, Gebze included
    rule: str  # lumoda (830 km), limit, load, hindsight
    assignment: str | None = None  # `FAST` or `CHEAP`; none with Gebze alone
    cross_dock: bool = False  # Ankara is not a DC with stock but a cross-dock (`constants.ANKARA_CROSS_DOCK`)


_FACILITIES = {3: ("IZMIR", False), 4: ("ANKARA", True), 5: ("ANKARA", False), 6: ("ADANA", False)}


def _with_facility(suffix: str, rule: str) -> list[Spec]:
    return [Spec(f"A{i}{suffix}_{a}", (GEBZE, facility), rule, a, cross_dock)
            for i, (facility, cross_dock) in _FACILITIES.items() for a in (FAST, CHEAP)]


LADDER = {t.name: t for t in (Spec("A0", (GEBZE,), "lumoda"), Spec("A1", (GEBZE,), "limit"), Spec("A2", (GEBZE,), "load"),
                              *_with_facility("", "load"))}
# Not candidates for the headline: the facilities under today's rule, more than one facility, and "hindsight", which chooses by the
# measured cost.
CONTROLS = {t.name: t for t in (*_with_facility("x", "lumoda"),
                                Spec("multi_IA", (GEBZE, "IZMIR", "ANKARA"), "load", FAST),
                                Spec("multi_ID", (GEBZE, "IZMIR", "ADANA"), "load", FAST),
                                Spec("multi_AD", (GEBZE, "ANKARA", "ADANA"), "load", FAST),
                                Spec("multi_all", (GEBZE, "IZMIR", "ANKARA", "ADANA"), "load", FAST),
                                Spec("hindsight", (GEBZE,), "hindsight"))}
ARMS = LADDER | CONTROLS
CANDIDATES = tuple(name for name in LADDER if name not in ("A0", "A1"))  # the headline network is chosen from these


def baseline(name: str) -> str:
    """The Gebze-only arm an arm is compared with: the rule stays the same, only the facility is added."""
    return "A0" if ARMS[name].rule == "lumoda" else "A2"


def prepare_data(t: Spec, data: LogisticsData, tariff: float = 1, volume: int = 1) -> LogisticsData:
    """The data the arm is measured on. A table that does not change is not worked out again; `data` is not touched."""
    if t.cross_dock:
        data = inputs.cross_dock_ankara(data)
    if tariff != 1:
        data = inputs.tariff(data, tariff)
    return data if volume == 1 else inputs.volume(data, volume)


def build(t: Spec, data: LogisticsData, path: int, days, limit: float | None = None,
          assignment: Mapping[str, str] | Sequence[tuple[str, str]] | None = None) -> Arm:
    """`data` is `prepare_data`'s. `limit` belongs to A1 only, `assignment` to the arms with the cheap assignment only; both were
    chosen in CAL."""
    if (t.rule == "limit") != (limit is not None):
        raise ValueError(f"{t.name}: a limit is given to A1, always and only")
    if (t.assignment == CHEAP) != (assignment is not None):
        raise ValueError(f"{t.name}: an assignment is given to an arm with the cheap assignment, always and only")
    rule = build_rule(t, data, path, days, limit)
    return Arm(t.name, t.facilities, rule, _assignment.fast(t.facilities, data) if t.assignment == FAST else None if assignment is None else dict(assignment))


def build_rule(t: Spec, data: LogisticsData, path: int = 0, days=None, limit: float | None = None) -> Rule:
    match t.rule:
        case "lumoda":
            return transport.lumoda
        case "limit":
            return transport.limit(limit)
        case "load":
            return transport.by_load(data.tables)
        case "hindsight":
            return transport.chosen(hindsight_choice(data, path, days))
    raise ValueError(f"unknown rule: {t.rule}")


def hindsight_choice(data: LogisticsData, path: int, days) -> frozenset:
    """From Gebze alone, with all the goods on trucks, the deliveries whose **measured** trip cost is above part load. The only
    choice that sees the outcome: it cannot be used, it gives the most money the rule by load can miss."""
    o = e.measure_network([GEBZE], data, path, None, days, transport.chosen(frozenset())).route
    return transport.part_load_cheaper(o.stops, measured_costs(o, data))


def measured_costs(o: RouteMeasurement, data: LogisticsData) -> pd.DataFrame:
    """Gebze's trips with the columns of `transport.trip_costs`; `truck_try` is not the planned but the measured cost."""
    plan = o.stops[[*transport.TRIP, "sequence", "delivery_id", "share"]].merge(o.trips[[*transport.TRIP, "vehicle_type"]], on=transport.TRIP)
    planned = transport.trip_costs(plan, data.tables["delivery"], data.tables, DC)
    measured = o.trips[[*transport.TRIP, "cost_try"]].rename(columns={"cost_try": "truck_try"})
    return planned.drop(columns="truck_try").merge(measured, on=transport.TRIP)
