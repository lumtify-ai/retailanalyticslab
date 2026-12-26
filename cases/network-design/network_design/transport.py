"""Transport rules: do a facility's deliveries of the day go on its own truck or by part load?

A rule is a function with the signature and the output of the engine's Lumoda rule (`engine.lumoda_plan`); it is called once for
every open facility (`source`). All of them build Lumoda's trips as they are (city by city, in store order); only the border
between truck and part load changes. They see only what is known that morning: the load, the distance, the planned time, the two
tariffs. `engine.measure_network` puts the rule in the place of the engine's own.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from .engine import DC, PART_LOAD, Rule, driving_time, lumoda_plan, part_load_cost

TRIP = ["date", "route_no"]

lumoda: Rule = lumoda_plan


def limit(km: float) -> Rule:
    """A store further than `km` by road from the facility goes by part load, the rest by truck."""
    def rule(delivery, store, distance, store_receiving, days=None, source=DC):
        return lumoda_plan(delivery, store, distance, store_receiving, days, source, threshold_km=km)
    return rule


_all_by_truck = limit(np.inf)


def chosen(part_load_ids: frozenset) -> Rule:
    """The given deliveries go by part load, the rest by truck whatever the distance. The trips are built with all the deliveries,
    then the chosen ones are taken out; if only a part of a trip is chosen, `ValueError`."""
    def rule(delivery, store, distance, store_receiving, days=None, source=DC):
        return _to_part_load(_all_by_truck(delivery, store, distance, store_receiving, days, source), part_load_ids)
    return rule


def by_load(tables: Mapping[str, pd.DataFrame]) -> Rule:
    """For every trip Lumoda builds without a distance limit, the cheaper of the two ways (`convert_costly`). Tariffs from
    `tables`."""
    def rule(delivery, store, distance, store_receiving, days=None, source=DC):
        plan = _all_by_truck(delivery, store, distance, store_receiving, days, source)
        return convert_costly(plan, delivery, {**tables, "distance": distance, "store_receiving": store_receiving}, source)
    return rule


def convert_costly(plan: pd.DataFrame, delivery: pd.DataFrame, tables: Mapping[str, pd.DataFrame], source: str) -> pd.DataFrame:
    """The goods of the trips whose planned truck cost is above the part-load cost move to part load; on a tie the truck stays.
    Trips tied together by a split delivery (`group`) are decided together."""
    return _to_part_load(plan, part_load_cheaper(plan, trip_costs(plan, delivery, tables, source)))


def part_load_cheaper(plan: pd.DataFrame, cost: pd.DataFrame) -> frozenset:
    """The deliveries of the trips where part load is cheaper than the truck; `cost` with the columns of `trip_costs`, trips
    together by `group`."""
    g = cost.groupby("group")[["truck_try", "part_load_try"]].transform("sum")
    return frozenset(plan.merge(cost.loc[g.part_load_try < g.truck_try, TRIP], on=TRIP).delivery_id)


def _to_part_load(plan: pd.DataFrame, ids: frozenset) -> pd.DataFrame:
    """All the parts of the deliveries come down to one part-load row; the other trips stay as they are."""
    picked = plan.delivery_id.isin(ids)
    share = picked.groupby([plan[c] for c in TRIP]).transform("mean")
    if (picked & (share < 1) & (plan.vehicle_type != PART_LOAD)).any():
        raise ValueError("half a trip cannot be handed to part load: all the deliveries of the trip have to be chosen")
    p = plan[~(picked & plan.duplicated("delivery_id"))].copy()
    p.loc[picked, ["route_no", "vehicle_type", "departure_min", "sequence", "share"]] = [-1, PART_LOAD, np.nan, 0, 1.0]
    return p.sort_values([*TRIP, "sequence"], kind="stable", ignore_index=True)


# ---------------------------------------------------------------------------
# Planned cost
# ---------------------------------------------------------------------------


def _part_load_try(p: pd.DataFrame, tables: Mapping[str, pd.DataFrame], source: str) -> np.ndarray:
    km = tables["distance"].query("source == @source").set_index("destination").road_km
    return part_load_cost(p.pallets.to_numpy(), p.destination.map(km).to_numpy(), tables["part_load_tariff"])


def _loaded(plan: pd.DataFrame, delivery: pd.DataFrame) -> pd.DataFrame:
    """The plan's rows in stop order, with `destination` and the `pallets` of the row's share."""
    t = delivery.set_index("delivery_id")
    p = plan.sort_values([*TRIP, "sequence"], kind="stable", ignore_index=True)
    return p.assign(destination=p.delivery_id.map(t.destination), pallets=p.delivery_id.map(t.pallets) * p.share)


def trip_costs(plan: pd.DataFrame, delivery: pd.DataFrame, tables: Mapping[str, pd.DataFrame], source: str) -> pd.DataFrame:
    """Per truck trip `date, route_no, truck_try, part_load_try, group`; part-load rows are skipped.

    `truck_try` is the planned cost: trip charge + km × (the tour in stop order + the return from the last stop) + driver hour ×
    (out + back, with the compulsory breaks and rests, + unloading). Traffic, waiting for a store to open and the hire premium
    are not in it; leaving out the last two makes the truck look cheaper than it is, so the decision errs towards the truck.
    `part_load_try` is the cost of the same goods when each delivery pays by its own distance. `group`: trips tied by a shared
    split delivery carry the same number."""
    r = _loaded(plan[plan.vehicle_type != PART_LOAD], delivery)
    road = tables["distance"].set_index(["source", "destination"])[["road_km", "planned_min"]]
    receiving = tables["store_receiving"].set_index("store_id")
    before = r.groupby(TRIP).destination.shift().fillna(source)
    r[["km", "minutes"]] = road.reindex(pd.MultiIndex.from_arrays([before, r.destination])).to_numpy()
    r["unloading"] = r.destination.map(receiving.unload_fixed_min) + r.pallets * r.destination.map(receiving.unload_per_pallet_min)
    r["part_load_try"] = _part_load_try(r, tables, source)
    r["group"] = _groups(r)
    s = r.groupby(TRIP).agg(vehicle_type=("vehicle_type", "first"), last=("destination", "last"), km=("km", "sum"), minutes=("minutes", "sum"),
                            unloading=("unloading", "sum"), part_load_try=("part_load_try", "sum"), group=("group", "first")
                            ).reset_index()
    back = road.reindex(pd.MultiIndex.from_arrays([s["last"], np.full(len(s), source)]))
    v = tables["vehicle_type"].set_index("vehicle_type").loc[s.vehicle_type].reset_index()
    out_min, back_min = (driving_time(m / v.speed_factor.to_numpy(), tables["driver_rules"])
                         for m in (s.minutes.to_numpy(), back.planned_min.to_numpy()))
    s["truck_try"] = (v.cost_per_trip_try + v.cost_per_km_try * (s.km + back.road_km.to_numpy())
                      + v.driver_cost_per_hour_try * (out_min + back_min + s.unloading) / 60)
    return s[[*TRIP, "truck_try", "part_load_try", "group"]]


def _groups(r: pd.DataFrame) -> pd.Series:
    """The group of each row: the connected component of trips and the deliveries they share (the smallest trip number)."""
    group = r.groupby(TRIP).ngroup()
    while True:
        new = group.groupby(r.delivery_id).transform("min")
        new = new.groupby([r[c] for c in TRIP]).transform("min")
        if new.equals(group):
            return group
        group = new


def delivery_costs(plan: pd.DataFrame, delivery: pd.DataFrame, tables: Mapping[str, pd.DataFrame], source: str) -> pd.Series:
    """`delivery_id` -> planned TRY of the last leg: the truck cost is split evenly over the pallets of the trip, part load pays its
    own tariff."""
    p = _loaded(plan, delivery)
    by_part_load = p.vehicle_type == PART_LOAD
    cost = trip_costs(plan, delivery, tables, source).rename(columns={"truck_try": "cost_try"})
    r = split_by_pallet(p[~by_part_load], cost)
    p.loc[by_part_load, "cost_try"] = _part_load_try(p[by_part_load], tables, source)
    return pd.concat([x[["delivery_id", "cost_try"]] for x in (r, p[by_part_load])]).groupby("delivery_id").cost_try.sum()


def split_by_pallet(stops: pd.DataFrame, trips: pd.DataFrame) -> pd.DataFrame:
    """Splits the trip's `cost_try` over its stops by their share of the pallets; `stops` + `cost_try`."""
    d = stops.merge(trips[[*TRIP, "cost_try"]], on=TRIP, how="left")
    return d.assign(cost_try=d.cost_try * d.pallets / d.groupby(TRIP).pallets.transform("sum"))
