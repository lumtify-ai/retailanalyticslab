"""K4 Vehicle and load: K3's consolidation, with two decisions on top.

**Distant delivery** (`distant_candidates`). Lumoda's part-load deliveries also become merge candidates. The
candidate is the delivery's own one-stop vehicle route (the smallest fitting type that carries the load, the
stepped departure, `consolidation.build_route`); a delivery that fits no type or is over the driving limit on its
own is no candidate and stays part load. Its cost alone (`merge`'s `solo_cost`) is
`min(part-load TRY, own-vehicle TRY)`; if it has breaches planned at margin 0 with its own vehicle, its own
vehicle is no option and its cost is the part-load TRY. Part load has no time model, so the candidate's breaches
count as 0 in merge condition 3: the merged route carrying it plans no more breaches than its routed part.
After merging, a candidate left alone stays part load unless its own-vehicle TRY is cheaper than part load (and
without a breach). Lumoda's routed delivery is not pushed to part load.

**Type** (`type_options`). In every fitting type of the route (`timing.fitting_types`: load and
`max_vehicle_type`) K2's trip step (`window.choose_trip`) gives the order and the departure; the TRY with an own
vehicle (`consolidation.route_cost`). A type is no option if it is over the driving limit
(`window.within_driving_limit`) or plans more breaches at margin 0 than the merge's type (the smallest type
that carries the load); the merge's type is always an option.

**Fleet** (`choose_fleet`). Per day every route starts with its cheapest option (at a tie the smaller type).
The day's TRY is the sum of the own TRYs plus, per type, the routes beyond the own fleet × `cost_per_trip ×
(HIRE_PREMIUM − 1)`; which route is hired does not change the sum. Then greedy improvement: the single change
that lowers the day's TRY most (moving a route to another of its options with a free own vehicle) is applied,
while the improvement exceeds `EPS`; at a tie the route order, then the smaller type. The change's difference is
the real difference in the day's TRY (Ruling R19): if the type left was full its premium goes, if the type entered
is full its premium is added. With the free-own-vehicle condition the second is always 0; as the difference is
real every step lowers the day's TRY and the improvement ends whatever the condition.

**Plan** (`day_plan`). Within a type the routes in order of the first stop's `delivery_id` (at a tie the stop and
share sequences); the first `own` are own, the rest hired (the plan's intent). `route_no` within the day in
(hired, first stop, stops, shares) order: in every type the own routes come first, so the engine's hire count
(`timing.plan_trips`) matches the intent.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np
import pandas as pd

from . import consolidation, sequence, timing, window
from .consolidation import Route
from .constants import DC, EPS, PART_LOAD
from .engine import HIRE_PREMIUM
from .inputs import ArmInput
from .settings import Settings

DIMENSIONS = ("pallets", "volume", "weight")


class Distant(NamedTuple):
    candidates: list[Route]         # one-stop, breaches counted as 0, in `delivery_id` order
    solo_cost: dict[str, float]     # the cost alone in the merge
    part_load_cost: dict[str, float]
    own_vehicle: frozenset[str]     # goes by its own vehicle if left alone (without a breach and cheaper than part load)


@dataclass(frozen=True)
class Option:
    stops: tuple[str, ...]
    shares: tuple[float, ...]
    departure_min: float
    cost: float     # planned TRY with an own vehicle
    breaches: int   # breaches planned at margin 0


@dataclass(frozen=True)
class VehicleRoute:
    route_no: int
    vehicle: str
    hired: bool  # the plan's intent
    stops: tuple[str, ...]
    shares: tuple[float, ...]
    departure_min: float


def _of_day(df: pd.DataFrame, date) -> pd.DataFrame:
    return df[pd.to_datetime(df.date).dt.normalize() == pd.Timestamp(date).normalize()]


def own_vehicle_allowed(r: Route) -> bool:
    """R18: a distant delivery goes alone by its own vehicle only if it plans no breach at margin 0
    (`r`: the delivery's one-stop `consolidation.build_route` route)."""
    return r.breaches == 0


def distant_candidates(date, g: ArmInput, settings: Settings) -> Distant:
    """The module note's candidates from the day's Lumoda part-load deliveries."""
    _, part_load = sequence.lumoda(g)
    p = _of_day(part_load, date)
    pcost = {t: float(x) for t, x in zip(p.delivery_id, timing.part_load_cost(p, g))}
    candidates, solo, own = [], {}, set()
    for t in sorted(pcost):
        r = consolidation.build_route((t,), (1.0,), g, settings)
        if r is None or not window.within_driving_limit(r.stops, r.shares, r.vehicle, g, settings):
            continue
        if own_vehicle_allowed(r) and r.cost < pcost[t] - EPS:
            own.add(t)
        solo[t] = min(r.cost, pcost[t]) if own_vehicle_allowed(r) else pcost[t]
        candidates.append(replace(r, breaches=0))
    return Distant(candidates, solo, pcost, frozenset(own))


def type_options(date, r: Route, g: ArmInput, settings: Settings) -> dict[str, Option]:
    """The route's type options, small to large (module note). `r.vehicle` is always among them."""
    b = timing.context(g)
    option = {}
    for vt in timing.fitting_types(consolidation.load(r.stops, r.shares, b), r.stops, g):
        dr, pr, dep = window.choose_trip(date, 0, DC, vt, list(r.stops), list(r.shares), g, settings)
        if vt != r.vehicle and not window.within_driving_limit(dr, pr, vt, g, settings):
            continue
        s = timing.schedule(dr, pr, vt, dep, g)
        option[vt] = Option(tuple(dr), tuple(pr), dep, consolidation.route_cost(s, vt, g), s.breaches)
    base = option[r.vehicle].breaches
    return {t: o for t, o in option.items() if t == r.vehicle or o.breaches <= base}


def choose_fleet(cost: Sequence[Mapping[str, float]], g: ArmInput) -> list[str]:
    """The type per route: `cost[i]` the i-th route's option → own TRY. The cheapest start and the greedy
    improvement (module note)."""
    b = timing.context(g)
    own = {t: b.vehicle[t].own for t in b.types}
    extra = {t: b.vehicle[t].trip_cost * (HIRE_PREMIUM - 1) for t in b.types}
    ranked = [sorted(s, key=lambda t: b.vehicle[t].rank) for s in cost]
    vtype = []
    for s, sr in zip(cost, ranked):
        best = sr[0]
        for t in sr[1:]:
            if s[t] < s[best] - EPS:
                best = t
        vtype.append(best)
    n = Counter(vtype)
    while True:
        best = None
        for i, (s, sr) in enumerate(zip(cost, ranked)):
            t = vtype[i]
            for u in sr:
                if u == t or n[u] >= own[u]:
                    continue
                d = s[u] - s[t] - (extra[t] if n[t] > own[t] else 0.0) + (extra[u] if n[u] >= own[u] else 0.0)
                if d < -EPS and (best is None or d < best[0] - EPS):
                    best = (d, i, u)
        if best is None:
            return vtype
        _, i, u = best
        n[vtype[i]] -= 1
        n[u] += 1
        vtype[i] = u


def day_routes(date, g: ArmInput, settings: Settings) -> tuple[list[Route], list[str]]:
    """The day's routes before the type choice (the fixed pieces, then the merged routes; in the order they
    enter `day_plan`'s type options) and the deliveries left to part load (in `delivery_id` order)."""
    fixed, candidates = consolidation.initial_routes(date, g, settings)
    distant = distant_candidates(date, g, settings)
    every = [*candidates, *distant.candidates]
    end = consolidation.merge(every, consolidation.savings([r.stops[0] for r in every], g, settings),
                              g, settings, distant.solo_cost)
    lone_distant = {r.stops[0] for r in end if len(r.stops) == 1 and r.stops[0] in distant.solo_cost}
    left = lone_distant - distant.own_vehicle
    part_load = sorted(set(distant.part_load_cost) - {t for r in end for t in r.stops} | left)
    return [*fixed, *(r for r in end if not (len(r.stops) == 1 and r.stops[0] in left))], part_load


def day_plan(date, g: ArmInput, settings: Settings) -> tuple[list[VehicleRoute], list[str]]:
    """The day's routes (in `route_no` order) and the deliveries left to part load (in `delivery_id` order)."""
    routes, part_load = day_routes(date, g, settings)
    return vehicle_routes([type_options(date, r, g, settings) for r in routes], g), part_load


def vehicle_routes(options: Sequence[Mapping[str, Option]], g: ArmInput) -> list[VehicleRoute]:
    """The fleet and the plan from the type options per route (`type_options`, in route order): the type by
    `choose_fleet`, own or hired and `route_no` by the module note's **Plan** rule."""
    vtypes = choose_fleet([{t: s.cost for t, s in o.items()} for o in options], g)
    chosen = [o[t] for o, t in zip(options, vtypes)]

    own = {t: timing.context(g).vehicle[t].own for t in set(vtypes)}
    hired = [False] * len(chosen)
    for t in own:
        idx = sorted((i for i, x in enumerate(vtypes) if x == t),
                     key=lambda i: (chosen[i].stops[0], chosen[i].stops, chosen[i].shares))
        for i in idx[own[t]:]:
            hired[i] = True
    order = sorted(range(len(chosen)), key=lambda i: (hired[i], chosen[i].stops[0],
                                                      chosen[i].stops, chosen[i].shares))
    return [VehicleRoute(no, vtypes[i], hired[i], chosen[i].stops, chosen[i].shares,
                         chosen[i].departure_min) for no, i in enumerate(order)]


def k4_vehicle(g: ArmInput, settings: Settings) -> pd.DataFrame:
    """K4: K3's consolidation, part load ↔ own vehicle for distant deliveries, type and own fleet / hired."""
    _, lumoda_part_load = sequence.lumoda(g)
    routes, part_load = [], []
    for date in g.days:
        r, p = day_plan(date, g, settings)
        routes += [(date, x.route_no, DC, x.vehicle, x.departure_min, list(x.stops), list(x.shares)) for x in r]
        part_load += p
    return sequence.build_plan(routes, lumoda_part_load[lumoda_part_load.delivery_id.isin(part_load)])


def binding_dimension(plan: pd.DataFrame, g: ArmInput) -> pd.Series:
    """Per route the name of the largest of the pallet, volume and weight fill ratios (load / the type's
    capacity) (`DIMENSIONS`; at a tie the earlier), counted. Index `DIMENSIONS`, a dimension without a route 0."""
    b = timing.context(g)
    r = plan[plan.vehicle_type != PART_LOAD]
    names = []
    for _, d in r.groupby(["date", "route_no"], sort=True):
        vt = d.vehicle_type.iloc[0]
        y = consolidation.load(list(d.delivery_id), [float(x) for x in d.share], b)
        names.append(DIMENSIONS[int(np.argmax(y / b.vehicle[vt].capacity))])
    return pd.Series(Counter(names), dtype="int64").reindex(list(DIMENSIONS), fill_value=0).rename("routes")
