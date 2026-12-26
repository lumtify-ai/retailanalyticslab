"""A check with the route methods: does handing goods to part load still pay when a truck can call at several cities?

The methods belong to the Route Optimisation case (`route_optimisation`, unchanged) and plan Mondays only. No method of that series tried
to hand to part load the goods Lumoda sends by truck. Here it is tried in two ways:

- A distance limit. `route_optimisation` reads the part-load set not from the distance but from Lumoda's plan (`ArmInput.lumoda_route`);
  `route_input` builds that plan again with the given limit. The other tables of the input do not depend on the limit.
- The cost of a trip (`K5_load`). In a finished K5 plan the trips dearer than part load are converted.
"""

from __future__ import annotations

import dataclasses

import pandas as pd
from route_optimisation import arms as route_arms
from route_optimisation import inputs as route_inputs
from route_optimisation import plan_check
from route_optimisation.settings import Settings

from . import transport
from .engine import DC, LogisticsData, Rule, measure_routes
from .measure import late_counts

ARMS = ("load", "K3", "K5", "K5_load")
# Safety margin (min): the 2023 calibration of the Route Optimisation case chose 60 for both K3 and K5 (the settings of K3 and K5 in its
# calibration). It is not searched again under the new limits.
MARGIN_MIN = 60
SETTINGS = Settings(margin_min=MARGIN_MIN)


def _planned(rule: Rule, data: LogisticsData, days) -> pd.DataFrame:
    t = data.tables
    d = t["node"]
    store = d.loc[d.type == "store", ["node_id", "city"]].rename(columns={"node_id": "store_id"})
    return rule(t["delivery"], store, t["distance"], t["store_receiving"], days, DC)


def route_input(data: LogisticsData, days, limit_km: float) -> route_inputs.ArmInput:
    """The `route_optimisation` input of `days`; `lumoda_route` is the plan Lumoda builds with the limit `limit_km` (830: the published
    one)."""
    lumoda = _planned(transport.limit(limit_km), data, days)
    return route_inputs.arm_input(dataclasses.replace(data, tables=data.tables | {"lumoda_route": lumoda}), days)


def plan(arm: str, data: LogisticsData, day, limit_km: float) -> pd.DataFrame:
    """The arm's plan for one day, passed by the check of `route_optimisation` (if not, `plan_check.InvalidPlan`).

    - `load`: A2's rule (`transport.by_load`), every truck to a single city; `limit_km` is not used.
    - `K3`: combines cities. A store beyond the limit always goes by part load, one within it always by truck.
    - `K5`: K3 + the choice of vehicle + local search. It takes a store beyond the limit onto a truck if that is cheaper and not late in
      the plan; it does not hand a near one to part load. It cannot take back onto a truck a delivery that does not fit in one vehicle
      (`route_optimisation.vehicle.distant_candidates`): as the limit falls these stay with part load, so small limits look a little dear
      (`stuck`).
    - `K5_load`: in K5's plan the trips whose planned cost is above part load go over to it whole (`transport.convert_costly`). Taking a
      single stop out of a trip, or combining the rest again, is not tried.
    """
    if arm not in ARMS:
        raise ValueError(f"unknown arm: {arm}, expected {ARMS}")
    g = route_input(data, [day], limit_km)
    if arm == "load":
        p = _planned(transport.by_load(data.tables), data, [day])
    else:
        p = route_arms.ARMS[arm.removesuffix("_load")].plan(g, SETTINGS)
        if arm == "K5_load":
            p = convert(p, data)
    plan_check.check_plan(p, g)
    return p


def convert(plan: pd.DataFrame, data: LogisticsData) -> pd.DataFrame:
    """`K5_load` from a ready K5 plan; K5 is not built again (15–60 s per Monday)."""
    return transport.convert_costly(plan, data.tables["delivery"], data.tables, DC)


def stuck(data: LogisticsData, days, limit_km: float) -> dict:
    """The deliveries beyond the limit that do not fit in one vehicle: the ones K5 cannot take back onto a truck. Each on its own, with
    the planned cost: `truck_cheaper` how many of them would be cheaper by truck, `missed_try` the period total missed on those."""
    t = data.tables
    everything = _planned(transport.chosen(frozenset()), data, days)
    km = t["distance"].query("source == @DC").set_index("destination").road_km
    d = t["delivery"]
    d = d[d.delivery_id.isin(everything.delivery_id[everything.share < 1]) & (d.destination.map(km) > limit_km)]
    gap = []
    for x in d.delivery_id:
        single = dataclasses.replace(data, tables=t | {"delivery": d[d.delivery_id == x]})
        b = transport.trip_costs(_planned(transport.chosen(frozenset()), single, days), d, t, DC)
        gap.append(float(b.part_load_try.sum() - b.truck_try.sum()))
    return {"deliveries": len(d), "pallets": int(d.pallets.sum()), "mondays": int(d.date.nunique()),
            "truck_cheaper": sum(x > 0 for x in gap), "missed_try": sum((x for x in gap if x > 0), 0.0)}


def measure(plan: pd.DataFrame, data: LogisticsData, path: int, days) -> dict:
    """The plan of `days` (Mondays) measured on the path. If a Monday with deliveries is missing from the plan, or the plan has another
    day, `ValueError`: a missing day would quietly make the period cheaper.

    `annual_*` = period total × 365 / (7 × weeks); `weeks` runs from the first Monday to the last, weeks without a delivery included.
    `period_try` is the total of the Mondays in the plan; it is the TRY the Route Optimisation series writes (not brought to a year). The
    counts (trips, deliveries, late) are the period's. That series' headline is 105 Mondays, here 104: only the totals of 2023 are
    compared. `late` and `late_routed` are the two definitions of `measure.late_counts`."""
    days, planned = pd.DatetimeIndex(days), pd.DatetimeIndex(plan.date.unique())
    if (days.dayofweek != 0).any():
        raise ValueError("only Mondays are measured")
    date = data.tables["delivery"].date
    if len(gap := planned.symmetric_difference(days[days.isin(date)])):
        raise ValueError(f"the days of the plan are not the Mondays to be measured: {[f'{x:%Y-%m-%d}' for x in gap[:5]]}")
    o = measure_routes(plan, data, path)
    z = o.summary
    weeks = (days.max() - days.min()).days // 7 + 1
    return {
        **{f"annual_{name}": z[k] * 365 / (7 * weeks)
           for name, k in (("try", "cost_try"), ("truck_try", "cost_routed_try"), ("part_load_try", "cost_part_load_try"), ("km", "km"))},
        "period_try": z["cost_try"], "weeks": weeks, "trips": z["trips"], "truck_deliveries": z["deliveries"],
        "part_load_deliveries": z["part_load_deliveries"], **late_counts(o, data),
        "capacity_breaches": z["capacity_breaches"], "driver_breaches": z["driver_breaches"],
    }
