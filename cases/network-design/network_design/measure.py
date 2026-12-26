"""The network measurement: an arm (open facilities, transport rule, assignment) is measured with the engine
(`engine.measure_network`) and the case's own tables are added."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import engine as e
from . import transport
from .engine import DC, PART_LOAD_THRESHOLD_KM, LogisticsData, NetworkMeasurement, RouteMeasurement, Rule

TABLES = ("facilities", "stores", "weekly")


@dataclass(frozen=True)
class Arm:
    name: str
    facilities: tuple[str, ...]  # the open facilities, Gebze included
    rule: Rule
    assignment: Mapping[str, str] | None = None  # store -> facility; a store not given goes by the engine's default


@dataclass
class Measurement:
    """An arm measured on one path.

    `summary` adds to the engine's: `period_truck_try`, `period_part_load_try`; `repl_days` (the **target** day weighted by
    replenishment units: it is what the sales run sees, and gained days are counted from it); `day1_share`, `day2_share`,
    `day3_share` (the share of all units with a target of 1, 2, 3 days; what is missing from 1 is what a cross-dock takes 4 days
    for); `repl_actual_days` (with the days a truck stays on the road); `truck_deliveries`; `late` and `late_routed`
    (`late_counts`). From the engine: `mean_target_days` is the target day, `mean_actual_days` the actual one.

    `facilities` is the engine's table. `stores` is all the stores: `store_id, city, facility_id, target_days, deliveries, pallets,
    part_load_share` (by number of deliveries; empty without a delivery), `last_leg_try` (the cost of a trip is split over its
    pallets). `weekly` is the three variable items per week. TRY figures are period totals; only the `annual_*` fields of `summary`
    and `facilities` are annual.
    """

    name: str
    path: int
    summary: dict
    facilities: pd.DataFrame
    stores: pd.DataFrame
    weekly: pd.DataFrame

    def to_dict(self) -> dict:
        """The form written to JSON; `from_dict` builds it back."""
        return {"name": self.name, "path": self.path, "summary": self.summary, **{t: getattr(self, t).to_dict("list") for t in TABLES}}

    @classmethod
    def from_dict(cls, d: Mapping) -> Measurement:
        return cls(**{**d, **{t: pd.DataFrame(d[t]) for t in TABLES}})


def _assignment(arm: Arm, data: LogisticsData) -> pd.Series:
    return e.resolve_assignment(list(arm.facilities), arm.assignment, data)


def day_vector(arm: Arm, data: LogisticsData) -> pd.Series:
    """Store -> on which day after dispatch it should arrive (1–3, through a cross-dock 4 is possible); the engine's target day.
    All the stores."""
    return e.target_days(_assignment(arm, data), data)


def measure(arm: Arm, data: LogisticsData, path: int, days) -> Measurement:
    o = e.measure_network(list(arm.facilities), data, path, arm.assignment, days, arm.rule)
    t = o.deliveries.assign(week=_week(o.deliveries.date))
    last = pd.concat([x[["delivery_id", "cost_try"]] for x in (transport.split_by_pallet(o.route.stops, o.route.trips), o.route.part_load)])
    t["last_leg_try"] = t.delivery_id.map(last.groupby("delivery_id").cost_try.sum())
    return Measurement(arm.name, path, o.summary | _extra_summary(o, t, data), o.facilities, _stores(arm, t, data), _weekly(o, t, data))


def _week(date: pd.Series) -> pd.Series:
    """The Monday of the ISO week, `YYYY-MM-DD`."""
    return (date - pd.to_timedelta(date.dt.weekday, unit="D")).dt.strftime("%Y-%m-%d")


def _extra_summary(o: NetworkMeasurement, t: pd.DataFrame, data: LogisticsData) -> dict:
    units = t.units / t.units.sum()
    repl = t.delivery_id.map(data.tables["delivery"].set_index("delivery_id").units_replenishment)
    return {
        "period_truck_try": o.route.summary["cost_routed_try"], "period_part_load_try": o.route.summary["cost_part_load_try"],
        "repl_days": float((t.target_days * repl).sum() / repl.sum()),
        "repl_actual_days": float((t.actual_days * repl).sum() / repl.sum()),
        **{f"day{g}_share": float(units[t.target_days == g].sum()) for g in (1, 2, 3)},
        "truck_deliveries": int((~t.part_load).sum()), **late_counts(o.route, data),
    }


def late_counts(o: RouteMeasurement, data: LogisticsData) -> dict[str, int]:
    """`late`: deliveries on a truck that miss their window or their day. `late_routed`: the definition of the Route Optimisation
    series, these and the ones Lumoda sends by truck and the plan hands to part load."""
    d = o.stops
    late = set(d.delivery_id[d.window_breach | d.day_slip])
    # Lumoda sends by truck from Gebze only, up to its limit; which delivery goes by truck is known from the distance
    km = data.tables["distance"].query("source == @DC").set_index("destination").road_km
    pushed = set(o.part_load.delivery_id[o.part_load.destination.map(km) <= PART_LOAD_THRESHOLD_KM])
    return {"late": len(late), "late_routed": len(late | pushed)}


def _stores(arm: Arm, t: pd.DataFrame, data: LogisticsData) -> pd.DataFrame:
    node = data.tables["node"]
    m = node.loc[node.type == "store", ["node_id", "city"]].set_index("node_id").rename_axis("store_id")
    measured = t.groupby("destination").agg(deliveries=("delivery_id", "size"), pallets=("pallets", "sum"),
                                            part_load_share=("part_load", "mean"), last_leg_try=("last_leg_try", "sum"))
    m = m.assign(facility_id=_assignment(arm, data), target_days=day_vector(arm, data)).join(measured)
    filled = {"deliveries": 0, "pallets": 0, "last_leg_try": 0.0}
    return m.fillna(filled).astype({"deliveries": np.int64, "pallets": np.int64}).reset_index()


def _weekly(o: NetworkMeasurement, t: pd.DataFrame, data: LogisticsData) -> pd.DataFrame:
    handling = t.facility_id.map(data.tables["candidate_facility"].set_index("facility_id").handling_cost_per_pallet_try)
    h = t.assign(handling_try=t.pallets * handling).groupby("week")[["last_leg_try", "handling_try"]].sum()
    linehaul = o.linehaul.cost_try.groupby(_week(o.linehaul.period)).sum()
    return h.assign(linehaul_try=linehaul.reindex(h.index, fill_value=0.0)).reset_index()
