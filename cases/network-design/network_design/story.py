"""The scene of the story (the bill of a real city) and the measures of the report that are not in the run. It chooses no arm, limit or
network.

    cd cases/network-design
    ..\\..\\.venv\\Scripts\\python -m network_design.story      # after the run, a few minutes

**The rule of the scene** was written without looking at the results: a city is a candidate if, for more than half of its trips, Lumoda sends
the goods by truck and the rule by load (A2) hands them to part load; of the candidates the one whose annual truck cost is nearest to the
median of the candidates is taken, on a tie the first in the alphabet (`scene`). The bill of the cities is in `run.json` (`details`); here
the things it does not have are measured (path 0): how many of the city's trips moved, the cost of the network with the Ankara DC open
split over the cities, how the newly moved deliveries spread over the stores, the swing in the cost of the deliveries whose way did not
change (`measure_window`); the difference of the rule that sees the hire premium of the second facility (`premium`, the calibration year
only). The gross profit of the headline sales runs in the calibration year is also read from the stored records (`cal_gross_profit`); no
simulation runs.

It is written to `output/story.json`; its key carries those of the calibration (the assignments come from there) and of the details, and
this module. This module is not in the runner's keys.
"""

from __future__ import annotations

import dataclasses
import statistics
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import pandas as pd
from route_optimisation.ordering import sort_values

from . import arms, assignment, details, inputs, jobs, measure, runner, sales, transport
from .engine import DC, GEBZE, HIRE_PREMIUM, VEHICLE_PALLETS, LogisticsData, NetworkMeasurement, Rule, measure_network
from .infrastructure import code_digest, digest, read_json, write_json

MOST = 0.5


def key(data_key: str | None = None) -> str:
    a = runner.keys(data_key)
    return digest(a["calibration"], a["details"], code_digest("network_design", ["story"]))


def write(read: jobs.Read = inputs.read, windows: Mapping = runner.WINDOWS, folder: Path = runner.OUTPUT, data_key: str | None = None) -> None:
    """`new_deliveries` is there for both windows: the late stores were chosen in the calibration, measured in the headline period.
    `store`: store -> city."""
    k = runner.Runner(folder, 0, read, data_key=data_key, windows=windows)
    assignments = k.calibration()["chosen"]["assignment"]
    d = {name: measure_window(jobs.window_data(read, p), pd.date_range(*p)) for name, p in windows.items()}
    write_json({"key": key(data_key), "headline": d["headline"], "cal": {"new_deliveries": d["cal"]["new_deliveries"]},
                "premium": premium(jobs.window_data(read, windows["cal"]), pd.date_range(*windows["cal"]), assignments),
                "cal_gross_profit": cal_gross_profit(k), "store": details.store_city(read()).to_dict()}, folder / "story.json")


def cal_gross_profit(k: runner.Runner) -> dict[str, dict[str, float]]:
    """Identity of the day vector -> path -> annual gross profit of the calibration year, from the records of the headline sales runs: the
    headline runs from the start of 2023, `run.json` carries only the headline window."""
    out = {}
    for y in sorted(k._path("sales", "sales", k.windows["headline"][1]).glob("*_p*.json")):
        identity, path = y.stem.rsplit("_p", 1)
        out.setdefault(identity, {})[path] = sales.gross_profit(read_json(y), k.windows["cal"])
    return out


# ---------------------------------------------------------------------------
# Measure
# ---------------------------------------------------------------------------


def measure_window(data: LogisticsData, days: pd.DatetimeIndex) -> dict:
    """`moved_trip_share`: city -> the share of its trips that moved (the trips of the plan in which all the goods go by truck).
    `new_deliveries`: store -> newly moved deliveries in the window. `ankara_dc`: `_ankara_dc`. `unchanged`: the deliveries that go the same
    way in A0 and in A2 (by truck in both or by part load in both); `swinging`: the ones whose cost changed in the window, `cost_try`:
    annual A0 − A2. Gebze's own vehicles are given to the day's trips in order; when an earlier trip moves to part load, a later one slips
    from a hired vehicle to an own one."""
    everything = _measure(data, days, transport.chosen(frozenset())).route
    a0, a2 = (details.goods(_measure(data, days, k).route, data) for k in (transport.lumoda, transport.by_load(data.tables)))
    new = ~a0.part_load & a2.part_load
    # the goods of a trip always move together: a trip goes to a single city, the rule does not split a trip
    trip = everything.stops.assign(moved=everything.stops.delivery_id.map(new), city=everything.stops.destination.map(details.store_city(data)))
    trip = trip.groupby(transport.TRIP).agg(city=("city", "first"), moved=("moved", "any"))
    same = a0.part_load == a2.part_load
    gap = (a0.cost_try - a2.cost_try)[same]
    share = trip.groupby("city").moved.mean().to_dict()
    return {"unchanged": {"deliveries": int(same.sum()), "swinging": int((gap.abs() > 0.005).sum()), "cost_try": float(gap.sum() * 365 / len(days))},
            "moved_trip_share": {x: share[x] for x in sort_values(share, "city")},
            "new_deliveries": a0.destination[new].value_counts().sort_index().to_dict(), "ankara_dc": _ankara_dc(data, days)}


def _measure(data: LogisticsData, days: pd.DatetimeIndex, rule: Rule, facility: Sequence[str] = ()) -> NetworkMeasurement:
    return measure_network([GEBZE, *facility], data, 0, None, days, rule)


def premium_seen(tables: Mapping[str, pd.DataFrame]) -> Rule:
    """The rule by load, knowing that the second facility's trucks are hired: the trip charge with `HIRE_PREMIUM` (as the engine's)."""
    vehicle = tables["vehicle_type"].set_index("vehicle_type")
    dear = tables | {"vehicle_type": vehicle.assign(cost_per_trip_try=vehicle.cost_per_trip_try * HIRE_PREMIUM).reset_index()}
    plain, with_premium = transport.by_load(tables), transport.by_load(dear)

    def rule(delivery, store, distance, store_receiving, days=None, source=DC):
        return (plain if source == DC else with_premium)(delivery, store, distance, store_receiving, days, source)
    return rule


def premium(data: LogisticsData, days: pd.DatetimeIndex, assignments: Mapping[str, Mapping[str, str]]) -> dict[str, dict]:
    """Candidate network with a second facility -> `cost_try`: the annual cost of the rule that sees the premium minus that of the one that
    does not; `deliveries`: the deliveries whose way changed."""
    out = {}
    for name in (x for x in arms.CANDIDATES if len(arms.ARMS[x].facilities) > 1):
        t = arms.ARMS[name]
        v = arms.prepare_data(t, data)
        arm = measure.Arm(name, t.facilities, transport.by_load(v.tables), assignment.fast(t.facilities, v) if t.assignment == arms.FAST else assignments[name])
        a, b = (measure.measure(k, v, 0, days).summary for k in (arm, dataclasses.replace(arm, rule=premium_seen(v.tables))))
        out[name] = {"cost_try": b["annual_cost_try"] - a["annual_cost_try"], "deliveries": a["truck_deliveries"] - b["truck_deliveries"]}
    return out


def _ankara_dc(data: LogisticsData, days: pd.DatetimeIndex) -> dict[str, dict]:
    """With the Ankara DC open (A5, fast assignment) city -> annual last leg, linehaul, handling. The linehaul is split over the pallets that
    pass through the DC. `facility`: what serves the city's stores; `days`, `days_a0`: their target days, there and today."""
    o = _measure(data, days, transport.by_load(data.tables), ["ANKARA"])
    a, year, t = o.facilities.set_index("facility_id"), 365 / len(days), data.tables["delivery"].set_index("delivery_id")
    d = o.deliveries.merge(details.goods(o.route, data)[["cost_try"]], left_on="delivery_id", right_index=True)
    d = d.assign(city=d.destination.map(details.store_city(data)), days_a0=d.delivery_id.map((t.arrival_date - t.date).dt.days),
                 **{k: d.pallets * d.facility_id.map(a[k] / a.pallets) for k in ("linehaul_try", "handling_try")})
    g = d.groupby("city")
    return {name: {"facility": sorted(set(x.facility_id)), "days": sorted(set(x.target_days)), "days_a0": sorted(set(x.days_a0)),
                   "pallets": x.pallets.sum() * year, "last_leg_try": x.cost_try.sum() * year,
                   **{k: x[k].sum() * year for k in ("linehaul_try", "handling_try")}} for name in sort_values(d.city, "city") for x in (g.get_group(name),)}


# ---------------------------------------------------------------------------
# Scene
# ---------------------------------------------------------------------------


def scene(cities: Sequence[Mapping], measured: Mapping) -> dict | None:
    """The chosen city, its median trip, its annual bill today and by load, its bill and day if the Ankara DC opened. `cities` is `details`'s,
    `measured` `measure_window`'s. If no city is a candidate, `None`: the rule is not loosened."""
    candidates = sorted((x for x in cities if measured["moved_trip_share"][x["city"]] > MOST), key=lambda x: x["city"])
    if not candidates:
        return None
    median = statistics.median(x["all_truck_try"] for x in candidates)
    x = min(candidates, key=lambda x: round(abs(x["all_truck_try"] - median), 6))  # on a tie `min` takes the first, so the first in the alphabet
    trip, dc = x["median_trip"], measured["ankara_dc"][x["city"]]
    items = {k: dc[k] for k in ("last_leg_try", "linehaul_try", "handling_try")}
    return {"candidates": [y["city"] for y in candidates], "median_try": median, "moved_trip_share": measured["moved_trip_share"][x["city"]],
            **{k: x[k] for k in ("city", "stores", "trips", "all_truck_try", "a0_try", "a2_try", "a2_part_load_pallet_share", "pallet_fill")},
            "annual_pallets": x["pallets"], "store_km": x["km"],
            **{k: trip[k] for k in ("date", "stops", "pallets", "km", "vehicle_type", "is_hired", "duration_min", "truck_try", "part_load_try")},
            "fill": trip["pallets"] / VEHICLE_PALLETS[trip["vehicle_type"]],
            "a5_items": items, "a5_try": sum(items.values()), "facility": dc["facility"], "days_a0": dc["days_a0"], "days_a5": dc["days"]}


if __name__ == "__main__":
    write()
    print(f"{runner.OUTPUT / 'story.json'} written", file=sys.stderr)
