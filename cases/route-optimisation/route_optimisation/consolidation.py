"""K3 Consolidation: the savings method (Clarke-Wright). Lumoda does not combine cities; K3 starts each day with
every routed delivery on a one-stop route and joins the ends with the largest savings.

**Start** (`initial_routes`). Lumoda's part-load set stays part load. A routed delivery is one piece if it fits
the largest type its store allows (`max_vehicle_type`). If it does not, it is split by Lumoda's rule: `piece` is
the number of whole pallets that fit that type; while the remainder exceeds `piece`, a full piece of `piece`
pallets is split off. The full pieces are fixed one-stop routes; only the remaining piece enters the merging.

**Savings** (`savings`). For ordered pairs (a, b):
`s = km(DC, a) + km(b, DC) − savings_lambda × km(a, b)`; only `s > EPS`, in `(−s, a, b)` order.

**Merge** (`merge`). The pairs are scanned once in this order. The joined `ri + rj` replaces `ri` and `rj` if all
of these hold:

1. `ri ≠ rj`; a is `ri`'s last stop, b `rj`'s first (no reversal: the window's direction binds).
2. The load fits `timing.fitting_types`; the type is the smallest fitting type that carries the load (Lumoda's
   type rule; the fleet comes in K4).
3. The departure is `window.departure` (R7's steps, at `settings.margin_min`); the breaches planned at margin 0
   do not exceed the sum of the parts' (Ruling R14). A lower margin held is no obstacle: the binding guarantee is
   the late condition of the measurement, which calibration provides.
4. The planned driving × (1 + `driving_margin`) does not exceed the weekly driving limit
   (`window.within_driving_limit`; the trip step at the end chooses with the same check, R16).
5. The planned TRY is lower than the sum of the parts' (hire premium excluded; for a one-stop part, the value of
   `solo_cost` if given).

**End** (`k3_consolidation`). Every route gets K2's trip step (`window.choose_trip`: the move-forward candidates
from the merge order and the stepped departure); the merge order is the first candidate, the one chosen is not
riskier. `route_no` within the day in order of the first stop's `delivery_id` (at a tie the stop and share
sequences).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import sequence, timing, window
from .constants import DC, EPS
from .inputs import ArmInput
from .settings import Settings


@dataclass(frozen=True)
class Route:
    stops: tuple[str, ...]
    shares: tuple[float, ...]
    vehicle: str
    departure_min: float
    cost: float         # planned TRY, hire premium excluded
    breaches: int       # breaches planned at margin 0 (`Departure.breaches0`)


def route_cost(s: timing.Schedule, vehicle_type: str, g: ArmInput) -> float:
    """The schedule's planned TRY, with an own vehicle: `cost_per_trip + km × cost_per_km + duration / 60 ×
    hour_cost` (`timing.route_cost`)."""
    return timing.route_cost(s, vehicle_type, g)


def load(stops: Sequence[str], shares: Sequence[float], b: timing.Context) -> np.ndarray:
    """The load of the stops with their shares: (pallets, volume_dm3, weight_kg)."""
    y = np.zeros(3)
    for t, p in zip(stops, shares):
        d = b.delivery[t]
        y += p * np.array([d.pallets, d.volume_dm3, d.weight_kg])
    return y


def build_route(stops: tuple[str, ...], shares: tuple[float, ...], g: ArmInput, settings: Settings,
                vehicle_type: str | None = None) -> Route | None:
    """The stops in this order: the type (if not given, the smallest fitting type that carries the load; `None`
    if there is none), the stepped departure, the TRY. It does not look at the driving limit."""
    if vehicle_type is None:
        fitting = timing.fitting_types(load(stops, shares, timing.context(g)), stops, g)
        if not fitting:
            return None
        vehicle_type = fitting[0]
    k = window.departure(list(stops), list(shares), vehicle_type, g, settings)
    s = timing.schedule(stops, shares, vehicle_type, k.departure_min, g)
    return Route(tuple(stops), tuple(shares), vehicle_type, k.departure_min, route_cost(s, vehicle_type, g),
                 k.breaches0)


def _day_deliveries(date, g: ArmInput) -> list[str]:
    """The day's routed deliveries (outside Lumoda's part-load set), in `delivery_id` order."""
    _, part_load = sequence.lumoda(g)
    t = g.delivery
    day = pd.to_datetime(t.date).dt.normalize() == pd.Timestamp(date).normalize()
    return sorted(set(t.delivery_id[day]) - set(part_load.delivery_id))


def initial_routes(date, g: ArmInput, settings: Settings) -> tuple[list[Route], list[Route]]:
    """The day's starting routes: `(fixed, candidates)`. The fixed routes are the full pieces of split
    deliveries; the candidates are the one-piece deliveries and the remaining pieces, in `delivery_id` order."""
    b = timing.context(g)
    fixed, candidates = [], []
    for t in _day_deliveries(date, g):
        d = b.delivery[t]
        whole = np.array([d.pallets, d.volume_dm3, d.weight_kg])
        if timing.fitting_types(whole, [t], g):
            candidates.append(build_route((t,), (1.0,), g, settings))
            continue
        u = b.max_type[d.node]
        if u < 0:
            raise ValueError(f"the delivery's store is not in store_receiving: {t}")
        cap = b.vehicle[b.types[u]].capacity
        pallets = int(d.pallets)
        unit = whole / pallets
        piece = int(min(cap[0], np.floor(cap[1] / unit[1] + EPS), np.floor(cap[2] / unit[2] + EPS)))
        if piece < 1:
            raise ValueError(f"not even one pallet fits a {b.types[u]}: {t}")
        left = pallets
        while left > piece:
            fixed.append(build_route((t,), (piece / pallets,), g, settings))
            left -= piece
        candidates.append(build_route((t,), (left / pallets,), g, settings))
    return fixed, candidates


def savings(stops: Iterable[str], g: ArmInput, settings: Settings) -> list[tuple[float, str, str]]:
    """`(s, a, b)`: the ordered pairs with `s = km(DC, a) + km(b, DC) − savings_lambda × km(a, b) > EPS`, in
    `(−s, a, b)` order."""
    b = timing.context(g)
    ids = sorted(set(stops))
    no = {t: b.delivery[t].node for t in ids}
    lam = settings.savings_lambda
    s = [(b.km[b.dc][no[p]] + b.km[no[q]][b.dc] - lam * b.km[no[p]][no[q]], p, q)
         for p in ids for q in ids if p != q]
    return sorted((x for x in s if x[0] > EPS), key=lambda x: (-x[0], x[1], x[2]))


def merge(start: list[Route], candidates: Iterable[tuple[float, str, str]], g: ArmInput,
          settings: Settings, solo_cost: dict | None = None) -> list[Route]:
    """The merge step of the module note. `candidates` are `(s, a, b)` pairs, in the order to scan
    (`savings`). `solo_cost`: `delivery_id` → the value that stands for its one-stop route's TRY (in condition
    5). The routes returned are sorted by the first stop's `delivery_id`, then the stop and share sequences.
    A delivery cannot be on more than one route."""
    routes = dict(enumerate(start))
    seen = [t for r in start for t in r.stops]
    if len(seen) != len(set(seen)):
        raise ValueError("a delivery on more than one starting route")
    head = {r.stops[0]: i for i, r in routes.items()}
    tail = {r.stops[-1]: i for i, r in routes.items()}
    solo_cost = solo_cost or {}

    def cost(r: Route) -> float:
        if len(r.stops) == 1 and r.stops[0] in solo_cost:
            return float(solo_cost[r.stops[0]])
        return r.cost

    new_no = len(start)
    for _, a, b in candidates:
        i, j = tail.get(a), head.get(b)
        if i is None or j is None or i == j:
            continue
        ri, rj = routes[i], routes[j]
        m = build_route(ri.stops + rj.stops, ri.shares + rj.shares, g, settings)
        if m is None:
            continue
        if m.breaches > ri.breaches + rj.breaches:
            continue
        if not window.within_driving_limit(m.stops, m.shares, m.vehicle, g, settings):
            continue
        if not m.cost < cost(ri) + cost(rj) - EPS:
            continue
        del routes[i], routes[j], tail[a], head[b]
        routes[new_no] = m
        head[m.stops[0]] = tail[m.stops[-1]] = new_no
        new_no += 1
    return sorted(routes.values(), key=lambda r: (r.stops[0], r.stops, r.shares))


def k3_consolidation(g: ArmInput, settings: Settings) -> pd.DataFrame:
    """K3: per day merging by the savings method, then K2's trip step on every route."""
    _, part_load = sequence.lumoda(g)
    routes = []
    for date in g.days:
        fixed, candidates = initial_routes(date, g, settings)
        if not fixed and not candidates:
            continue
        end = merge(candidates, savings([r.stops[0] for r in candidates], g, settings), g, settings)
        chosen = []
        for r in [*fixed, *end]:
            dr, pr, dep = window.choose_trip(date, 0, DC, r.vehicle, list(r.stops), list(r.shares), g, settings)
            chosen.append((tuple(dr), tuple(pr), r.vehicle, dep))
        chosen.sort(key=lambda x: (x[0][0], x[0], x[1]))
        routes += [(date, no, DC, vt, dep, list(dr), list(pr))
                   for no, (dr, pr, vt, dep) in enumerate(chosen)]
    return sequence.build_plan(routes, part_load)
