"""The story scene (article 1, spec §5.2): Lumoda on the headline Mondays, on path 0.

(a) **The city at the limit.** Among the cities whose planned driving from the DC to their stores
(`distance.planned_min`, multiplier 1; the median of the city's stores) is at most `SCENE_NEAR_MIN` minutes from the
daily driving limit (`driver_rules.max_daily_driving_min`, 9 hours), the city Lumoda is latest in: the count of
late deliveries (a share with a `window_breach` or a `day_slip`), the count of routed deliveries; at a tie the
order of the names.

(b) **The distant city's part load.** The part-load TRY of `SCENE_FAR_CITY` (Erzurum): in total and per Monday
(divided by the headline day count), the count of part-load deliveries. Part load has no time model: lateness is
not claimed for the distant city. The distant city's planned driving and routed deliveries (0 at Lumoda), the
part-load tariff (per pallet, by km band) and, of the stores Lumoda sends by part load, the one nearest to the DC,
and of those it routes, the farthest (km).

(c) **The Lumoda facts the story rests on** (Ruling R42: every claim of the article is in the report). The trip
count and trips per Monday; the departures (`departure_min`, minutes from the Monday's 00:00) and the trips that
leave the next day; the departure's time band; the trips that call at more than one city; in every (Monday,
vehicle type) set with a hired trip, whether every own vehicle of that type is on a trip. For every city at the
limit: trips, Mondays with deliveries, with one trip and with a late delivery; vehicle types; the most common
departure hour; trips with a rest (`rest_min` > 0); the most common arrival day (actual arrival, from the Monday);
the range of the store windows' opening and closing. All from the published tables and Lumoda's path-0
measurement.

`costs` (article 2) and `window` (article 3) give those articles' facts by the same rule (R42): the tariff, the
lines of the driver hours, the measured form of Lumoda's rule and the windows; K2's trips against Lumoda's, the
margin it holds and the lates of the cities at the limit. `consolidation` (article 4) and `vehicle` (article 5)
give K3's and K4's. Plans are read from the cache, no arm runs; the planned schedule is the measurement core's
schedule without multipliers (`engine.planned_routes`).

**Order.** Where the Turkish edition breaks a tie or orders a result by the text of a city, tour or vehicle-type
label, the English labels go through `ordering` (the Turkish order).
"""

from __future__ import annotations

import math

import pandas as pd

from . import arms, engine, inputs, measure, ordering
from . import constants as c


def cities_at_limit(data) -> pd.DataFrame:
    """Per city the planned driving (median of its stores, min) and its distance to the limit; the near ones."""
    t = data.tables
    d = t["node"]
    m = t["distance"]
    store = d[d.type == "store"][["node_id", "city"]]
    x = m[m.source == c.DC].merge(store, left_on="destination", right_on="node_id")
    limit = float(t["driver_rules"].max_daily_driving_min.iloc[0])
    city = x.groupby("city").planned_min.median().rename("driving_min").to_frame()
    city = city.reindex(ordering.sort_values(city.index, "city"))  # the Turkish groupby order
    city.index.name = "city"
    city["limit_min"] = limit
    city["distance_min"] = city.driving_min - limit
    city["near"] = city.distance_min.abs() <= c.SCENE_NEAR_MIN
    return city.sort_values("driving_min")


def _counts(series: pd.Series, kind: str | None = None) -> dict:
    """Value → count (by value; for JSON the key is text). `kind`: a label kind of `ordering`."""
    n = series.value_counts()
    index = ordering.sort_values(n.index, kind) if kind else sorted(n.index)
    return {str(k): int(n[k]) for k in index}


def _most_common(series: pd.Series) -> tuple[int, int]:
    """(the most common value, how many times); at a tie the smaller value."""
    n = series.value_counts()
    top = int(min(n[n == n.max()].index))
    return top, int(n[top])


def _city_facts(ci, d, sf, delivery, sr, store) -> dict:
    """A city at the limit: its trips and windows (module note, (c))."""
    sc = sf[sf.city == ci]
    dc = d[d.city == ci]
    tc = delivery[delivery.city == ci]
    hour, hour_n = _most_common((sc.departure_min % 1440 // 60).astype(int))
    ad, ad_n = _most_common((dc.drop_duplicates("delivery_id").actual_arrival_min // 1440).astype(int))
    p = sr[sr.store_id.isin(store[store.city == ci].node_id)]
    daily = sc.groupby("date").size()
    return {
        "trips": int(len(sc)),
        "mondays": int(tc.date.nunique()),
        "one_trip_mondays": int((daily == 1).sum()),
        "late_mondays": int(tc[tc.late].date.nunique()),
        "vehicles": _counts(sc.vehicle_type, "vehicle_type"),
        "departure_hour": hour,
        "departure_hour_trips": hour_n,
        "rested_trips": int((sc.rest_min > 0).sum()),
        "arrival_day": ad,
        "arrival_day_deliveries": ad_n,
        "window_start_min": [float(p.window_start_min.min()), float(p.window_start_min.max())],
        "window_end_min": [float(p.window_end_min.min()), float(p.window_end_min.max())],
    }


def scene(run) -> dict:
    """`run` is a `runner.Runner`: Lumoda's headline, path-0 measurement comes from it (module note)."""
    from .runner import day_sets  # circular import: runner imports this module

    v = run.data
    head = day_sets(v)["headline"]
    o = run.lumoda_measurement(head, 0)
    city_of = v.tables["node"].set_index("node_id").city
    cities = cities_at_limit(v)
    near = cities[cities.near]

    d = o.stops.assign(late=o.stops.window_breach | o.stops.day_slip, city=o.stops.destination.map(city_of))
    dlv = d.groupby("delivery_id").agg(late=("late", "any"), city=("city", "first"), date=("date", "first"))
    count = dlv.groupby("city").agg(late=("late", "sum"), deliveries=("late", "size"))
    cand = count[count.index.isin(near.index)].reset_index().sort_values(
        ["late", "city"], ascending=[False, True],
        key=lambda col: col.map(lambda x: ordering.key("city", x)[0]) if col.name == "city" else col)
    if cand.empty:
        raise ValueError(f"no routed city within {c.SCENE_NEAR_MIN} min of the driving limit")
    top = cand.iloc[0]
    trips_top = d[d.city == top.city].drop_duplicates(["date", "route_no"])

    p = o.part_load.assign(city=o.part_load.destination.map(city_of))
    far = p[p.city == c.SCENE_FAR_CITY]

    t = v.tables
    store = t["node"][t["node"].type == "store"][["node_id", "city"]]
    km = t["distance"][t["distance"].source == c.DC].set_index("destination")
    city_count = d.groupby(["date", "route_no"]).city.agg(city_count="nunique", city="first")
    sf = o.trips.merge(city_count, left_on=["date", "route_no"], right_index=True, how="left")
    sf_days = sf.date.nunique()
    own = t["fleet"][t["fleet"].ownership == "own"].groupby("vehicle_type").size()
    sets = sf.groupby(["date", "vehicle_type"]).agg(hired=("is_hired", "sum"),
                                                     own=("is_hired", lambda x: int((~x).sum())))
    sets = sets[sets.hired > 0].reset_index()
    full = sets.own >= sets.vehicle_type.map(own).fillna(0)
    band = (sf.departure_min % 1440 // 360).astype(int).map({0: "00–06", 1: "06–12", 2: "12–18", 3: "18–24"})
    far_stores = store[store.city == c.SCENE_FAR_CITY].node_id
    tariff = t["part_load_tariff"]
    return {
        "near_cities": {str(ci): {"driving_min": float(r.driving_min), "late": int(count.late.get(ci, 0)),
                                  "deliveries": int(count.deliveries.get(ci, 0)),
                                  **_city_facts(ci, d, sf, dlv, t["store_receiving"], store)}
                        for ci, r in near.iterrows()},
        "lumoda": {
            "trips": int(len(sf)),
            "mondays": int(sf_days),
            "trips_per_monday": float(len(sf) / len(head)),
            "departure_min_earliest": float(sf.departure_min.min()),
            "departure_min_latest": float(sf.departure_min.max()),
            "next_day_departures": int(((sf.departure_min >= 1440) & (sf.departure_min < 2880)).sum()),
            "departure_band": {k: int(n) for k, n in band.value_counts().sort_index().items()},
            "multi_city_trips": int((sf.city_count > 1).sum()),
            "hired_trips": int(sf.is_hired.sum()),
            "hired_sets": int(len(sets)),
            "hired_sets_fleet_full": int(full.sum()),
            "daily_rest_min": float(t["driver_rules"].daily_rest_min.iloc[0]),
        },
        "far_driving_min": float(km.planned_min.reindex(far_stores).median()),
        "far_routed_deliveries": int((dlv.city == c.SCENE_FAR_CITY).sum()),
        "part_load_nearest_km": float(km.road_km.reindex(p.destination.unique()).min()),
        "routed_farthest_km": float(km.road_km.reindex(d.destination.unique()).max()),
        "part_load_tariff": [[float(r.km_from), None if math.isinf(r.km_to) else float(r.km_to),
                              float(r.cost_per_pallet_try)] for r in tariff.itertuples()],
        "limit_min": float(cities.limit_min.iloc[0]),
        "city": str(top.city),
        "driving_min": float(cities.driving_min[top.city]),
        "late": int(top.late),
        "deliveries": int(top.deliveries),
        "trips": int(len(trips_top)),
        "day_count": int(len(head)),
        "far_city": c.SCENE_FAR_CITY,
        "far_part_load_try": float(far.cost_try.sum()),
        "far_part_load_try_per_monday": float(far.cost_try.sum() / len(head)),
        "far_part_load_deliveries": int(far.delivery_id.nunique()),
        "far_part_load_pallets": float(far.pallets.sum()),
        "part_load_try": float(p.cost_try.sum()),
    }


# ---------------------------------------------------------------------------
# Article 2: the cost of a trip
# ---------------------------------------------------------------------------

DURATION_ITEMS = ("driving", "break", "rest", "wait", "unload")


def _duration_h(trips: pd.DataFrame) -> dict:
    """The trips' duration (from departure to the return to the DC; the driver hours are paid by it) and its
    lines, hours."""
    d = {k: float(trips[f"{k}_min"].sum() / 60) for k in DURATION_ITEMS}
    d["total"] = float(trips.duration_min.sum() / 60)
    return d


def _planned(plan: pd.DataFrame, data) -> pd.DataFrame:
    """The stops of the planned schedule (multipliers 1) and every stop's margin to its window's close (min;
    −∞ for a stop that slips a day): the close relative to `target_date` minus the handover."""
    d = engine.planned_routes(plan, data).stops.copy()
    sr = data.tables["store_receiving"].set_index("store_id")
    rel = (pd.to_datetime(d.target_date) - pd.to_datetime(d.date)).dt.days
    d["rel"] = rel
    d["margin_left_min"] = (rel * 1440 + d.destination.map(sr.window_end_min) - d.handover_min).where(
        ~d.day_slip, -math.inf)
    return d


def costs(run, days) -> dict:
    """Article 2's facts (module note): Lumoda's plan on `days` and its path-0 measurement."""
    v = run.data
    t = v.tables
    a = t["vehicle_type"].sort_values("pallets", kind="stable")
    fleet = t["fleet"][t["fleet"].ownership == "own"].groupby("vehicle_type").size()
    tariff = {str(r.vehicle_type): {"pallets": float(r.pallets), "cost_per_trip_try": float(r.cost_per_trip_try),
                                    "cost_per_km_try": float(r.cost_per_km_try),
                                    "driver_cost_per_hour_try": float(r.driver_cost_per_hour_try),
                                    "own_vehicles": int(fleet.get(r.vehicle_type, 0))}
              for r in a.itertuples()}
    o = run.lumoda_measurement(days, 0)
    d = _planned(arms.k0_lumoda(inputs.arm_input(v, days)), v)
    d = d.sort_values(["date", "route_no", "sequence"], kind="stable")
    trip = d.groupby(["date", "route_no"], sort=True)
    ascending = trip.destination.agg(lambda x: list(x) == sorted(x))
    first = d[d.sequence == 1].drop_duplicates(["date", "route_no"])
    first_arrival = first.planned_arrival_min - first.rel * 1440
    rule_min = float(engine.LUMODA_FIRST_ARRIVAL_MIN)
    late = d[d.window_breach | d.day_slip]
    sr = t["store_receiving"]
    length = sr.window_end_min - sr.window_start_min
    return {
        "tariff": tariff,
        "hire_premium": float(engine.HIRE_PREMIUM),
        "part_load_threshold_km": float(engine.PART_LOAD_THRESHOLD_KM),
        "trips": int(len(o.trips)),
        "duration_h": _duration_h(o.trips),
        "rested_trips": int((o.trips.rest_min > 0).sum()),
        "rule": {
            "trips": int(trip.ngroups),
            "sequence_ascending": int(ascending.sum()),
            # the departure is rounded down (the engine's Lumoda plan): the planned arrival is at most 1 min early
            "first_arrival_min": rule_min,
            "first_arrival_by_rule": int(((first_arrival <= rule_min + c.EPS)
                                          & (first_arrival > rule_min - 1 - c.EPS)).sum()),
            "plan_late_deliveries": int(late.delivery_id.nunique()),
            "plan_late_trips": int(len(late.drop_duplicates(["date", "route_no"]))),
        },
        "window": {"stores": int(len(sr)),
                   "opening_min": [float(sr.window_start_min.min()), float(sr.window_start_min.max())],
                   "closing_min": [float(sr.window_end_min.min()), float(sr.window_end_min.max())],
                   "length_min": [float(length.min()), float(length.median()), float(length.max())]},
    }


# ---------------------------------------------------------------------------
# Article 3: order and window (K2)
# ---------------------------------------------------------------------------


def _trips(plan: pd.DataFrame) -> pd.DataFrame:
    """The plan's trips, indexed by (date, delivery set, the how-many-th trip of the same set): vehicle type, stop
    order, departure, first delivery."""
    r = plan[plan.vehicle_type != c.PART_LOAD].sort_values(["date", "route_no", "sequence"], kind="stable")
    g = r.groupby(["date", "route_no"], sort=True)
    x = pd.DataFrame({"vtype": g.vehicle_type.first(), "order": g.delivery_id.agg(tuple),
                      "departure": g.departure_min.first()})
    x["set"] = x.order.map(lambda z: tuple(sorted(z)))
    x["first"] = x.order.str[0]
    x = x.reset_index()
    # a split delivery's same (day, set) is more than one trip: numbered in route_no order
    x["n"] = x.groupby(["date", "set"], sort=False).cumcount()
    return x.set_index(["date", "set", "n"])


def _most_common_hour(departure: pd.Series) -> tuple[int | None, int]:
    """The most common departure hour (the hour's start: 9 → 09:00–09:59) and its trip count; without trips
    (None, 0)."""
    return _most_common((departure % 1440 // 60).astype(int)) if len(departure) else (None, 0)


def _median(x: pd.Series) -> float | None:
    """The median; None if empty (null in JSON)."""
    return float(x.median()) if len(x) else None


def window(run, days, settings) -> dict:
    """Article 3's facts (module note): the cached plan on `days` of the headline arm K2 against Lumoda's."""
    v = run.data
    t = v.tables
    a2 = settings["K2"]
    p0 = arms.k0_lumoda(inputs.arm_input(v, days))
    p2 = run.plan(arms.ARMS["K2"], a2, days, build=False)
    s0, s2 = _trips(p0), _trips(p2)
    shared = s2.index.intersection(s0.index)
    x0, x2 = s0.loc[shared], s2.loc[shared]
    diff = x2.departure - x0.departure
    l0 = run.lumoda_measurement(days, 0)
    o2 = measure.measure_late(p2, v, 0, l0)

    margins = sorted((g for g in c.GRID_MARGIN_MIN if g <= a2.margin_min), reverse=True)
    left = _planned(p2, v).groupby(["date", "route_no"]).margin_left_min.min()
    bucket = left.map(lambda k: next((str(g) for g in margins if k >= g - c.EPS), "none"))
    sr = t["store_receiving"]

    city_of = t["node"].set_index("node_id").city
    destination = t["delivery"].set_index("delivery_id").destination
    cities = cities_at_limit(v)
    near = list(cities[cities.near].index)
    late = {"lumoda": {}, "k2": {}}
    for y in c.PATHS:
        ly = run.lumoda_measurement(days, y)
        for name, o in (("lumoda", ly), ("k2", measure.measure_late(p2, v, y, ly))):
            g, pushed = measure.late_sets(o, ly)
            late[name][str(y)] = pd.Series(sorted(g | pushed), dtype=object).map(destination).map(city_of).value_counts()
    first_city = {name: x["first"].map(destination).map(city_of) for name, x in (("lumoda", s0), ("k2", s2))}
    # in the planned schedule every delivery's margin to its window's close, by the delivery's city
    plan_stops = {name: _planned(p, v).assign(city=lambda z: z.destination.map(city_of))
                  for name, p in (("lumoda", p0), ("k2", p2))}
    per_city = {}
    for ci in near:
        d = {f"{name}_late": {y: int(late[name][y].get(ci, 0)) for y in late[name]} for name in late}
        for name, x in (("lumoda", s0), ("k2", s2)):
            departure = x.departure[first_city[name] == ci]
            hour, n = _most_common_hour(departure)
            d[f"{name}_departure_hour"], d[f"{name}_departure_hour_trips"] = hour, n
            d[f"{name}_departure_median_min"] = _median(departure)  # minutes from the Monday's 00:00
            stops = plan_stops[name][plan_stops[name].city == ci]
            d[f"{name}_plan_margin_median_min"] = _median(stops.margin_left_min)
            d[f"{name}_plan_late"] = int((stops.window_breach | stops.day_slip).sum())
        d["departure_shift_median_min"] = _median(diff[x0["first"].map(destination).map(city_of) == ci])  # matched trips
        per_city[str(ci)] = d
    return {
        "trips": int(len(s2)),
        "lumoda_trips": int(len(s0)),
        "same_set": int(len(shared)),
        "same_type": int((x0.vtype == x2.vtype).sum()),
        "same_hired": int((_hired(l0.trips, x0) == _hired(o2.trips, x2)).sum()),
        "multi_stop": int((x0.order.map(len) >= 2).sum()),
        "order_changed": int((x0.order != x2.order).sum()),
        "departure_later": int((diff > c.EPS).sum()),
        "departure_earlier": int((diff < -c.EPS).sum()),
        "departure_same": int((diff.abs() <= c.EPS).sum()),
        "departure_diff_median_min": float(diff.median()) if len(diff) else math.nan,
        "duration_h": {"lumoda": _duration_h(l0.trips), "k2": _duration_h(o2.trips)},
        "margin_min": int(a2.margin_min),
        "margin_bucket": {k: int(n) for k, n in bucket.value_counts().items()},
        "windows_shorter_than_margin": int(((sr.window_end_min - sr.window_start_min) < a2.margin_min).sum()),
        "stores": int(len(sr)),
        "cities": per_city,
    }


def _hired(trips: pd.DataFrame, x: pd.DataFrame) -> pd.Series:
    """The measured hired flag of `x`'s trips (`_trips` rows) (the fleet order comes from the measurement)."""
    k = trips.set_index(["date", "route_no"]).is_hired
    return pd.Series(k.reindex(pd.MultiIndex.from_arrays([x.index.get_level_values("date"), x.route_no])).to_numpy(),
                     index=x.index)


# ---------------------------------------------------------------------------
# Article 4: combining cities (K3)
# ---------------------------------------------------------------------------


def _routed(plan: pd.DataFrame, tables) -> pd.DataFrame:
    """The plan's routed rows, in visiting order, with the delivery's city."""
    city_of = tables["node"].set_index("node_id").city
    destination = tables["delivery"].set_index("delivery_id").destination
    r = plan[plan.vehicle_type != c.PART_LOAD].sort_values(["date", "route_no", "sequence"], kind="stable")
    return r.assign(city=r.delivery_id.map(destination).map(city_of))


def _late_ids(run, days, plan: pd.DataFrame | None, path: int) -> set:
    """The plan's late deliveries on `path` (late ∪ pushed, `measure.late_sets`); Lumoda's if `plan` is None."""
    ly = run.lumoda_measurement(days, path)
    o = ly if plan is None else measure.measure_late(plan, run.data, path, ly)
    g, pushed = measure.late_sets(o, ly)
    return g | pushed


def _by_city(ids, tables) -> pd.Series:
    city_of = tables["node"].set_index("node_id").city
    destination = tables["delivery"].set_index("delivery_id").destination
    return pd.Series(sorted(ids), dtype=object).map(destination).map(city_of).value_counts()


def _symmetric(m: pd.DataFrame) -> bool:
    """Is every (a, b) km of the distance table equal to (b, a)'s (a pair without a twin is not symmetric)."""
    x = m.merge(m, left_on=["source", "destination"], right_on=["destination", "source"], how="left")
    return bool(((x.road_km_x - x.road_km_y).abs() <= c.EPS).all())


def _pair(t, days, cities: dict, lumoda_routed: set, k3_trips: pd.Series, r: pd.DataFrame) -> dict | None:
    """The city pair: the routed city at the limit Lumoda is latest in on path 0 (at a tie the order of the
    names) and the other routed city at the limit nearest to it by the median km between their stores (the
    neighbour)."""
    cand = sorted((ci for ci in cities if ci in lumoda_routed),
                  key=lambda ci: (-cities[ci]["lumoda_late"]["0"], ordering.key("city", ci)))
    if len(cand) < 2:
        return None
    d = t["node"]
    stores = {ci: set(d[(d.type == "store") & (d.city == ci)].node_id) for ci in cand}
    m = t["distance"]

    def km(a, b) -> pd.Series:
        return m[m.source.isin(a) & m.destination.isin(b)].road_km

    city = cand[0]
    nearness = {ci: float(km(stores[city], stores[ci]).median()) for ci in cand[1:]}
    neighbour = min(nearness, key=lambda ci: (nearness[ci], ordering.key("city", ci)))
    a, b = stores[city], stores[neighbour]
    dc_a, b_dc = float(km({c.DC}, a).median()), float(km(b, {c.DC}).median())
    dlv = t["delivery"][pd.to_datetime(t["delivery"].date).dt.normalize().isin(days)]
    city_of = d.set_index("node_id").city
    pal = dlv.assign(city=dlv.destination.map(city_of)).groupby(["date", "city"]).pallets.sum().unstack(fill_value=0)
    sr = t["store_receiving"].set_index("store_id")
    cap = t["vehicle_type"].set_index("vehicle_type").pallets
    capacity = float(min(cap[sr.max_vehicle_type[x]] for x in a | b))
    both = pal[(pal[city] > 0) & (pal[neighbour] > 0)]
    shared = k3_trips[k3_trips.map(lambda sl: city in sl and neighbour in sl)]
    shared_days = pal.loc[sorted(set(shared.index.get_level_values("date")))]
    city_trips = r[(r.city == city) & r.date.isin(shared_days.index)]
    return {
        "city": city, "neighbour": neighbour,
        "km_dc_city": dc_a, "km_neighbour_dc": b_dc, "km_between": nearness[neighbour],
        "distance_symmetric": bool(_symmetric(m)),
        "pallets_city_median": float(pal[city][pal[city] > 0].median()),
        "pallets_neighbour_median": float(pal[neighbour][pal[neighbour] > 0].median()),
        "capacity_pallets": capacity,
        "both_mondays": int(len(both)),
        "fitting_mondays": int(((both[city] + both[neighbour]) <= capacity).sum()),
        "shared_trips": int(len(shared)),
        "shared_mondays": int(len(shared_days)),
        "shared_fitting_mondays": int(((shared_days[city] + shared_days[neighbour]) <= capacity).sum()),
        "shared_city_over_mondays": int((shared_days[city] > capacity).sum()),
        "shared_city_split": int((city_trips.share < 1 - c.EPS).sum()),
        "shared_city_trips": sorted(city_trips.groupby("date").route_no.nunique().astype(int).tolist()),
    }


def consolidation(run, days, settings) -> dict:
    """Article 4's facts (R42): K3's cached plan on `days`. Trips and multi-city trips (the cities a trip calls
    at, in visiting order); deliveries with a share on a multi-city trip and the lates per path
    (`measure.late_sets`: late ∪ pushed); for the cities at the limit (SCENE (a)) Lumoda's and K3's lates, their
    deliveries on multi-city trips and their shared cities (on the same multi-city trip; `before`: the city
    before its partner); the city pair (`_pair`: including, on the Mondays they meet on one trip, whether their
    loads fit one vehicle and whether the city's own load exceeds the vehicle; on those Mondays the city's split
    deliveries and the count of trips carrying the city's goods); the weekly driving limit. Also: late
    deliveries in K3's plan (the measurement core, multipliers 1); Mondays with a hired vehicle (planned
    measurement), Lumoda and K3; the position of a delivery's city on its trip (on a multi-city trip 1, 2, 3+;
    one-city trips `single`) and the tours per city (the trip's cities in order): deliveries and lates per
    path. No arm runs, no plan is built."""
    v = run.data
    t = v.tables
    a3 = settings["K3"]
    p3 = run.plan(arms.ARMS["K3"], a3, days, build=False)
    r = _routed(p3, t)
    trip = r.groupby(["date", "route_no"], sort=True)
    trip_cities = trip.city.agg(lambda x: list(dict.fromkeys(x)))
    multi = trip_cities[trip_cities.map(len) > 1]
    multi_dlv = set(r.merge(multi.index.to_frame(index=False), on=["date", "route_no"]).delivery_id)
    tour = trip_cities.map(lambda sl: ordering.TOUR_SEPARATOR.join(map(str, sl))).rename("tour")
    r = r.join(tour, on=["date", "route_no"])
    first = r.drop_duplicates("delivery_id")  # the trip of the delivery's first piece
    seq_no = first.apply(lambda q: q.tour.split(ordering.TOUR_SEPARATOR).index(str(q.city)) + 1, axis=1)
    position_of = pd.Series(["single" if ordering.TOUR_SEPARATOR not in tr else ("3+" if n >= 3 else str(n))
                             for tr, n in zip(first.tour, seq_no)], index=first.delivery_id.to_numpy())
    position = {k_: {"deliveries": int((position_of == k_).sum()), "late": {}} for k_ in ("1", "2", "3+", "single")}
    city_tour = r.drop_duplicates(["delivery_id", "tour"])[["delivery_id", "city", "tour"]]
    groups = dict(list(city_tour.groupby(["city", "tour"], sort=False)))
    tours: dict[str, dict] = {}
    for ci, tr in sorted(groups, key=lambda k_: (ordering.key("city", k_[0]), ordering.key("tour", k_[1]))):
        x = groups[(ci, tr)]
        tours.setdefault(str(ci), {})[str(tr)] = {"deliveries": int(len(x)), "late": {}, "_ids": set(x.delivery_id)}

    late, late_multi = {}, {}
    city_late = {"lumoda": {}, "k3": {}}
    for y in c.PATHS:
        lg, kg = _late_ids(run, days, None, y), _late_ids(run, days, p3, y)
        late[str(y)], late_multi[str(y)] = len(kg), len(kg & multi_dlv)
        city_late["lumoda"][str(y)], city_late["k3"][str(y)] = _by_city(lg, t), _by_city(kg, t)
        kk = position_of.reindex(sorted(kg)).dropna()
        for k_ in position:
            position[k_]["late"][str(y)] = int((kk == k_).sum())
        for c_tour in tours.values():
            for z in c_tour.values():
                z["late"][str(y)] = int(len(z["_ids"] & kg))

    cities = {}
    for ci in cities_at_limit(v).query("near").index:
        ids = set(r.delivery_id[r.city == ci])
        shared: dict[str, dict] = {}
        for sl in multi:
            if ci in sl:
                for z in sl:
                    if z != ci:
                        x = shared.setdefault(str(z), {"trips": 0, "before": 0})
                        x["trips"] += 1
                        x["before"] += int(sl.index(ci) < sl.index(z))
        cities[str(ci)] = {
            **{f"{name}_late": {y: int(n.get(ci, 0)) for y, n in city_late[name].items()} for name in city_late},
            "deliveries": int(len(ids)), "multi_city_deliveries": int(len(ids & multi_dlv)), "shared": shared,
            "tours": {tr: {"deliveries": z["deliveries"], "late": z["late"]} for tr, z in tours.get(str(ci), {}).items()}}

    p0 = arms.k0_lumoda(inputs.arm_input(v, days))
    lumoda_routed = set(_routed(p0, t).city)
    o3, o0 = engine.planned_routes(p3, v), engine.planned_routes(p0, v)
    plan_late = o3.stops[o3.stops.window_breach | o3.stops.day_slip]
    return {
        "trips": int(len(trip_cities)),
        "multi_city_trips": int(len(multi)),
        "deliveries": int(r.delivery_id.nunique()),
        "multi_city_deliveries": int(len(multi_dlv)),
        "late": late,
        "late_multi_city": late_multi,
        "margin_min": int(a3.margin_min),
        "weekly_driving_min": float(t["driver_rules"].max_weekly_driving_min.iloc[0]),
        "cities": cities,
        "plan_late": int(plan_late.delivery_id.nunique()),
        "hired_mondays": {name: int(o.trips.groupby("date").is_hired.any().sum()) for name, o in (("K0", o0), ("K3", o3))},
        "mondays": int(len(days)),
        "position": position,
        "pair": _pair(t, pd.DatetimeIndex(days), cities, lumoda_routed, trip_cities, r),
    }


# ---------------------------------------------------------------------------
# Article 5: vehicle and loading (K4)
# ---------------------------------------------------------------------------


def vehicle(run, days, settings) -> dict:
    """Article 5's facts (R42). The own-vehicle option alone of Lumoda's part-load deliveries, with K4's own
    settings and from its own code (`vehicle.distant_candidates`: a one-stop own-vehicle trip; one that fits no
    vehicle or is over the driving limit is no candidate): candidates, the median of own-vehicle TRY ÷ part-load
    TRY, those cheaper alone and those that, cheaper, do not take their own vehicle because they are late in the
    plan (R18). In K4's cached plan the deliveries moved from Lumoda's part load to an own vehicle (city, the
    trips carrying them, the trips carrying only such deliveries, the lates per path); the trips in a type
    larger than the smallest fitting type that carries the load (`timing.fitting_types`); the planned TRY of K3
    and K4 (the measurement core, multipliers 1). No plan is built."""
    from . import consolidation as _consolidation
    from . import sequence as _sequence
    from . import timing as _timing
    from . import vehicle as _vehicle

    v = run.data
    t = v.tables
    g = inputs.arm_input(v, days)
    a4 = settings["K4"]
    _, part = _sequence.lumoda(g)
    part0 = set(part.delivery_id)
    ratio, cheap, cheap_late = [], 0, 0
    for day in g.days:
        u = _vehicle.distant_candidates(day, g, a4)
        for r in u.candidates:
            i = r.stops[0]
            ratio.append(r.cost / u.part_load_cost[i])
            if r.cost < u.part_load_cost[i] - c.EPS:
                cheap += 1
                cheap_late += int(i not in u.own_vehicle)

    p4 = run.plan(arms.ARMS["K4"], a4, days, build=False)
    r4 = _routed(p4, t)
    carried = set(r4.delivery_id) & part0
    trip = r4.groupby(["date", "route_no"], sort=True).delivery_id.agg(set)
    carrying = trip[trip.map(lambda x: bool(x & carried))]
    b = _timing.context(g)
    larger = 0
    for _, x in r4.groupby(["date", "route_no"], sort=True):
        load = _consolidation.load(list(x.delivery_id), [float(p) for p in x.share], b)
        larger += int(x.vehicle_type.iloc[0] != _timing.fitting_types(load, list(x.delivery_id), g)[0])
    planned = {}
    for name in ("K3", "K4"):
        o = engine.planned_routes(run.plan(arms.ARMS[name], settings[name], days, build=False), v)
        routed, part_load = float(o.trips.cost_try.sum()), float(o.part_load.cost_try.sum())
        planned[name] = {"routed": routed, "part_load": part_load, "total": routed + part_load}
    return {
        "lumoda_part_load": int(len(part0)),
        "candidates": int(len(ratio)),
        "ratio_median": float(pd.Series(ratio).median()) if ratio else math.nan,
        "alone_cheaper": int(cheap),
        "alone_cheaper_late_in_plan": int(cheap_late),
        "to_own_vehicle": int(len(carried)),
        "to_own_vehicle_city": {str(ci): int(n) for ci, n in _by_city(carried, t).items()},
        "to_own_vehicle_trips": int(len(carrying)),
        "only_distant_trips": int(carrying.map(lambda x: x <= part0).sum()),
        "to_own_vehicle_late": {str(y): int(len(_late_ids(run, days, p4, y) & carried)) for y in c.PATHS},
        "trips": int(len(trip)),
        "larger_type": int(larger),
        "planned": planned,
    }
