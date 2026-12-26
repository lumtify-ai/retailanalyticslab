"""Which store is served from which facility: the one that delivers earliest (`fast`) or the cheapest (`cheap`). Both return
store -> facility."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from . import engine as e
from . import transport
from .engine import CROSS_DOCK, GEBZE, LINEHAUL_VEHICLE, LogisticsData, Rule, facility_node


def fast(open_: Sequence[str], data: LogisticsData) -> dict[str, str]:
    """The engine's default: the facility that delivers earliest, on a tie the one with the shorter road."""
    return e.fast_assignment(open_, data).to_dict()


def cheap(open_: Sequence[str], data: LogisticsData, rule: Rule, days) -> dict[str, str]:
    """A city is tied to the facility that takes its goods of `days` most cheaply; a city is not split.

    For every facility a plan is built as if all the stores were tied to it; the city's cost is the planned last leg + the
    linehaul's share per pallet + handling. The linehaul is spread over the pallets of all the stores, so it counts as full (in the
    facility's favour). On a tie, and for a city without a delivery on those days, Gebze."""
    t = data.tables
    store = t["node"].loc[t["node"].type == "store", ["node_id", "city"]].rename(columns={"node_id": "store_id"})
    delivery = t["delivery"][t["delivery"].date.isin(pd.DatetimeIndex(days))]
    city = store.set_index("store_id").city
    cost = {}
    for x in (GEBZE, *(x for x in open_ if x != GEBZE)):
        source = facility_node(x)
        plan = rule(delivery, store, t["distance"], t["store_receiving"], source=source)
        tl = delivery.delivery_id.map(transport.delivery_costs(plan, delivery, t, source))
        cost[x] = (tl + delivery.pallets * _cost_per_pallet(x, delivery, t)).groupby(delivery.destination.map(city)).sum()
    choice = pd.DataFrame(cost).idxmin(axis=1)  # on a tie the first column: Gebze
    return city.map(choice).fillna(GEBZE).to_dict()


def _cost_per_pallet(facility: str, delivery: pd.DataFrame, tables) -> float:
    """The cost per pallet of passing goods through the facility: linehaul (every day to a cross-dock, once a week to a DC, in whole
    artics) and handling. 0 in Gebze."""
    if facility == GEBZE:
        return 0.0
    a = tables["candidate_facility"].set_index("facility_id").loc[facility]
    date = delivery.date
    period = date if a.facility_type == CROSS_DOCK else date - pd.to_timedelta(date.dt.weekday, unit="D")
    artic_pallets = tables["vehicle_type"].set_index("vehicle_type").pallets[LINEHAUL_VEHICLE]
    artics = np.ceil(delivery.pallets.groupby(period).sum() / artic_pallets).sum()
    artic_try = tables["linehaul_tariff"].set_index("facility_id").artic_trip_cost_try[facility]
    return float(artics * artic_try / delivery.pallets.sum() + a.handling_cost_per_pallet_try)
