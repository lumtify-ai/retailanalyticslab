"""The details of the articles, path 0: cost per pallet by distance band, cities, freed trucks, goods newly moved to part load.

Three plans are measured, all from Gebze alone: A0, A2 and the plan in which all the goods go by truck (`all_truck`). What a trip costs by
truck and by part load is read from `all_truck`: distant cities have no truck in A0, nor have costly trips in A2. The cost of a trip is
split over its stores by pallets. TRY figures and counts are annual; the ones with `_week` in their name are weekly means.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from route_optimisation.ordering import sort_values

from . import arms, transport
from .engine import DC, GEBZE, PART_LOAD_THRESHOLD_KM, LogisticsData, RouteMeasurement, measure_network, part_load_cost
from .infrastructure import write_json
from .jobs import Read, Window, window_data


def details_job(read: Read, window: Window, target: Path) -> None:
    write_json(build(window_data(read, window), pd.date_range(*window)), target)


def build(data: LogisticsData, days: pd.DatetimeIndex) -> dict:
    rules = {"A0": transport.lumoda, "A2": transport.by_load(data.tables), "all_truck": transport.chosen(frozenset())}
    o = {name: measure_network([GEBZE], data, 0, None, days, rule).route for name, rule in rules.items()}
    m = {name: goods(x, data) for name, x in o.items()}
    s = trips(o["all_truck"], data)
    year = 365 / len(days)
    return {"band": _bands(m, data, year), "city": _cities(m, s, data, year),
            "truck": {name: _trucks(trips(o[name], data), len(days)) for name in ("A0", "A2")},
            "new_part_load": _moved(m, data, year)}


def goods(o: RouteMeasurement, data: LogisticsData) -> pd.DataFrame:
    """Per delivery: destination, pallets, by part load or not, `cost_try` of the last leg, km from Gebze."""
    d = pd.concat([transport.split_by_pallet(o.stops, o.trips).assign(part_load=False), o.part_load.assign(part_load=True)])
    d = d.groupby("delivery_id").agg(destination=("destination", "first"), pallets=("pallets", "sum"), part_load=("part_load", "any"), cost_try=("cost_try", "sum"))
    return d.assign(km=d.destination.map(_km(data))).sort_index()


def _km(data: LogisticsData) -> pd.Series:
    return data.tables["distance"].query("source == @DC").set_index("destination").road_km


def store_city(data: LogisticsData) -> pd.Series:
    d = data.tables["node"]
    return d[d.type == "store"].set_index("node_id").city


def trips(o: RouteMeasurement, data: LogisticsData) -> pd.DataFrame:
    """One row per truck trip: city, vehicle, load, km (round trip), measured cost by truck and by part load. `vehicle_days`: the calendar
    days the vehicle is on the road."""
    trip = o.trips.drop(columns="cost_try").merge(arms.measured_costs(o, data), on=transport.TRIP)
    first = o.stops.drop_duplicates(transport.TRIP)[[*transport.TRIP, "destination"]]
    vehicle = data.tables["vehicle_type"].set_index("vehicle_type")
    trip = trip.merge(first, on=transport.TRIP)
    return trip.assign(
        city=trip.destination.map(store_city(data)), pallet_places=trip.vehicle_type.map(vehicle.pallets),
        volume_places=trip.vehicle_type.map(vehicle.volume_m3) * 1000, departure_day=trip.departure_min // 1440,
        vehicle_days=trip.return_min // 1440 - trip.departure_min // 1440 + 1)


def _ratio(part: float, whole: float) -> float | None:
    return float(part / whole) if whole else None


def _bands(m: dict[str, pd.DataFrame], data: LogisticsData, year: float) -> list[dict]:
    """The distance bands of the tariff (km by road from Gebze). The truck cost is measured from `all_truck`, part load from the tariff."""
    tariff = data.tables["part_load_tariff"]
    h = m["all_truck"].assign(a2_part_load=m["A2"].part_load, by_tariff=lambda x: part_load_cost(x.pallets.to_numpy(), x.km.to_numpy(), tariff))
    band = np.searchsorted(tariff.km_to.to_numpy(float), h.km.to_numpy(float))  # (from, to], as in the engine
    out = []
    for i, x in enumerate(tariff.itertuples()):
        b = h[band == i]
        out.append({"km_from": x.km_from, "km_to": x.km_to, "stores": b.destination.nunique(), "pallets": b.pallets.sum() * year,
                    "truck_try_per_pallet": _ratio(b.cost_try.sum(), b.pallets.sum()), "part_load_try_per_pallet": _ratio(b.by_tariff.sum(), b.pallets.sum()),
                    "a2_part_load_pallet_share": _ratio(b.pallets[b.a2_part_load].sum(), b.pallets.sum())})
    return out


def _cities(m: dict[str, pd.DataFrame], s: pd.DataFrame, data: LogisticsData, year: float) -> list[dict]:
    """Per city the annual last leg and the median trip: the one in the middle when the city's trips are put in order of pallets, then of
    truck cost (the smaller for an even number), so a real trip."""
    city = store_city(data)
    g = {name: x.groupby(x.destination.map(city)) for name, x in m.items()}
    out = []
    for name in sort_values(g["all_truck"].groups, "city"):
        x = g["all_truck"].get_group(name)
        t = s[s.city == name].sort_values(["pallets", "truck_try", *transport.TRIP], kind="stable")
        middle = t.iloc[(len(t) - 1) // 2]
        a0, a2 = (g[k].get_group(name) for k in ("A0", "A2"))
        out.append({
            "city": name, "stores": x.destination.nunique(), "km": x.drop_duplicates("destination").km.mean(), "pallets": x.pallets.sum() * year,
            "a0_try": a0.cost_try.sum() * year, "a2_try": a2.cost_try.sum() * year, "all_truck_try": x.cost_try.sum() * year,
            "a0_part_load_pallet_share": _ratio(a0.pallets[a0.part_load].sum(), a0.pallets.sum()),
            "a2_part_load_pallet_share": _ratio(a2.pallets[a2.part_load].sum(), a2.pallets.sum()),
            "trips": len(t) * year, "pallet_fill": _ratio(t.pallets.sum(), t.pallet_places.sum()),
            "volume_fill": _ratio(t.volume_dm3.sum(), t.volume_places.sum()),
            "median_trip": {"date": f"{middle.date:%Y-%m-%d}", "stops": middle.stops,
                            **{k: middle[k] for k in ("pallets", "km", "vehicle_type", "is_hired", "duration_min", "truck_try", "part_load_try")}}})
    return out


def _trucks(s: pd.DataFrame, n_days: int) -> dict:
    """Weekly trips and vehicle days, by vehicle type; `most`: the most vehicles on the road on one day. `fill` is of the pallet places."""
    weeks = n_days / 7

    def summary(x: pd.DataFrame) -> dict:
        n = x.vehicle_days.astype(int).to_numpy()
        first = x.date + pd.to_timedelta(x.departure_day, unit="D")
        days = first.repeat(n) + pd.to_timedelta(np.concatenate([np.arange(i) for i in n]) if len(n) else [], unit="D")
        return {"trips_week": len(x) / weeks, "vehicle_days_week": x.vehicle_days.sum() / weeks, "hired_trips_week": x.is_hired.sum() / weeks,
                "most": int(days.value_counts().max()) if len(x) else 0, "cost_try": x.truck_try.sum() * 365 / n_days,
                "fill": _ratio(x.pallets.sum(), x.pallet_places.sum())}

    return {**summary(s), "type": {name: summary(s[s.vehicle_type == name]) for name in sort_values(s.vehicle_type, "vehicle_type")}}


def _moved(m: dict[str, pd.DataFrame], data: LogisticsData, year: float) -> dict:
    """`moved`: the goods Lumoda sends by truck and A2 hands to part load, at both costs. `taken_back`: the ones Lumoda hands to part load
    and A2 takes onto a truck."""
    x = m["A0"].join(m["A2"][["cost_try", "part_load"]], rsuffix="_a2")

    def summary(b: pd.DataFrame) -> dict:
        return {"deliveries": len(b) * year, "pallets": b.pallets.sum() * year, "a0_try": b.cost_try.sum() * year, "a2_try": b.cost_try_a2.sum() * year}

    return {"threshold_km": PART_LOAD_THRESHOLD_KM, "moved": summary(x[~x.part_load & x.part_load_a2]), "taken_back": summary(x[x.part_load & ~x.part_load_a2])}
