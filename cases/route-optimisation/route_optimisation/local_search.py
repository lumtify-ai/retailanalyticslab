"""K5 Combined: a local search per day on top of K4's day.

**State** (`State`). The day's routes with their contents before the type choice, `(stops, shares)`: the order
that enters K2's trip step; and the part-load deliveries. The start is K4's day (`vehicle.day_routes`, in the
same order); so `local_rounds = 0` is exactly K4.

**Building and the measure.** A route content is built by K4's rule: `consolidation.build_route` (the smallest
fitting type that carries the load, the stepped departure, the breaches at margin 0), then
`vehicle.type_options` (K2's trip step in every fitting type). The day's types are chosen by
`vehicle.choose_fleet`. The day's TRY is the chosen own TRYs + per type the routes beyond the own fleet ×
`cost_per_trip × (HIRE_PREMIUM − 1)` + the part-load TRY: the `timing.plan_cost(...)["total"]` of the day's plan
(tested in the Turkish edition). The day's breaches are the sum of the chosen options' breaches at margin 0,
the plan's planned breaches.

**Moves**, in every round in this order; routes scanned in the state's order, stops in the route's order:
1. Move: a stop of a route (a delivery or a share of a split delivery, with its share) to every position of
   another route (first to last); if the stop is a Lumoda part-load delivery (distant), to part load too. Then
   every distant delivery in part load (in `delivery_id` order) to every position of every route. Not to a
   route that carries another share of the same delivery. No new route is opened; a route left empty is
   dropped.
2. Swap: one stop of each of two routes trade places, each to the other's position.
3. Intra-trip 2-opt: the stops `i..j` of a route are reversed.
Lumoda's routed delivery is not pushed to part load.

**Acceptance.** The move's new routes hold K3's conditions (with `consolidation.merge`'s checks): 2. they fit a
type (`build_route` not `None`); 3. the sum of the new routes' breaches at margin 0 (`Route.breaches`, R14) does
not exceed the routes they replace, part load counting 0 (R18); 4. the driving limit
(`window.within_driving_limit`, R16). A distant delivery's route left alone has no breach at margin 0 (R18,
`vehicle.own_vehicle_allowed`: K4's own-vehicle rule). The day's breaches do not grow either: the fleet step can
change the type of an untouched route as well, the day's total covers it. The first move that lowers the day's
TRY by more than `EPS` is applied and the round ends. At most `settings.local_rounds` rounds; a round without a
move ends the search.

**Pruning** (speed only; it does not change the result). A lower bound of the move's day TRY: the cheapest
option of the untouched routes + the new routes' lower bounds (`Day.lower_bound`) + the part-load TRY (the hire
premium ≥ 0). If the lower bound is not below the day's TRY by `EPS`, the move is skipped without being built.
The lower bound of a route content is, over its fitting types, the smallest
`cost_per_trip + KM × cost_per_km + (PM / speed + unloading) / 60 × hour_cost`. KM and PM are lower bounds of the
km and the planned driving minutes of every tour through the DC and the stops: the sum of the cheapest legs into
every point (or of the cheapest out of every point); no triangle inequality is needed (the distance table's km
does not satisfy it everywhere). A route's duration cannot be shorter than its driving and unloading; breaks and
waits ≥ 0.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Sequence
from typing import NamedTuple

import pandas as pd

from . import consolidation, sequence, timing, vehicle, window
from .consolidation import Route
from .constants import DC, EPS
from .engine import HIRE_PREMIUM
from .inputs import ArmInput
from .settings import Settings
from .vehicle import Option, VehicleRoute

Content = tuple[tuple[str, ...], tuple[float, ...]]  # (stops, shares)


class State(NamedTuple):
    routes: tuple[Content, ...]  # in the order that enters K2's trip step
    part_load: tuple[str, ...]   # in `delivery_id` order


class Move(NamedTuple):
    state: State                 # after the move
    removed: tuple[Content, ...]  # the routes that give up their place
    added: tuple[Content, ...]   # the new routes (a route left empty is not one)


class Search(NamedTuple):
    state: State
    rounds: int  # rounds run, the last round without a move included
    moves: int   # moves accepted


def _tour_lower_bound(nodes: Sequence[int], m: list[list[float]]) -> float:
    """A lower bound of `m`'s sum over every closed tour through `nodes` (each once): the larger of the sum of
    the cheapest legs into every point and the sum of the cheapest legs out of every point."""
    n = len(nodes)
    into = sum(min(m[nodes[u]][nodes[v]] for u in range(n) if u != v) for v in range(n))
    out = sum(min(m[nodes[u]][nodes[v]] for v in range(n) if v != u) for u in range(n))
    return max(into, out)


class Day:
    """A day's search: the building caches (per content), the measure and the moves."""

    def __init__(self, date, g: ArmInput, settings: Settings):
        self.date, self.g, self.settings = pd.Timestamp(date), g, settings
        self.b = timing.context(g)
        _, lp = sequence.lumoda(g)
        p = lp[pd.to_datetime(lp.date).dt.normalize() == self.date.normalize()]
        self.pcost = {t: float(x) for t, x in zip(p.delivery_id, timing.part_load_cost(p, g))}
        self.extra = {t: a.trip_cost * (HIRE_PREMIUM - 1) for t, a in self.b.vehicle.items()}
        self._route: dict[Content, Route | None] = {}
        self._options: dict[Content, dict[str, Option]] = {}
        self._lower: dict[Content, float | None] = {}

    # --- building ------------------------------------------------------------------------

    def start(self) -> State:
        routes, part_load = vehicle.day_routes(self.date, self.g, self.settings)
        return State(tuple((r.stops, r.shares) for r in routes), tuple(part_load))

    def route(self, content: Content) -> Route | None:
        if content not in self._route:
            self._route[content] = consolidation.build_route(*content, self.g, self.settings)
        return self._route[content]

    def valid(self, content: Content) -> bool:
        """K3's conditions 2 and 4."""
        r = self.route(content)
        return r is not None and window.within_driving_limit(r.stops, r.shares, r.vehicle, self.g, self.settings)

    def options(self, content: Content) -> dict[str, Option]:
        if content not in self._options:
            self._options[content] = vehicle.type_options(self.date, self.route(content), self.g, self.settings)
        return self._options[content]

    def cheapest(self, content: Content) -> float:
        return min(s.cost for s in self.options(content).values())

    def lower_bound(self, content: Content) -> float | None:
        """A lower bound of the TRY of every type option of the content (module note); `None` if it fits no
        type."""
        if content in self._lower:
            return self._lower[content]
        d, p = content
        b = self.b
        types = timing.fitting_types(consolidation.load(d, p, b), d, self.g)
        value = None
        if types:
            h = [b.delivery[t].node for t in d]
            km = _tour_lower_bound([b.dc, *h], b.km)
            pm = _tour_lower_bound([b.dc, *h], b.planned_min)
            unload = sum(b.unload_fixed[x] + q * b.delivery[t].pallets * b.unload_pallet[x]
                         for t, q, x in zip(d, p, h))
            value = min(a.trip_cost + km * a.km_cost + (pm / a.speed + unload) / 60 * a.hour_cost
                        for a in (b.vehicle[t] for t in types))
        self._lower[content] = value
        return value

    # --- the measure ---------------------------------------------------------------------

    def evaluate(self, d: State) -> tuple[float, int, list[str]]:
        """The day's TRY, the day's breaches and the type per route (module note)."""
        options = [self.options(r) for r in d.routes]
        vtypes = vehicle.choose_fleet([{t: s.cost for t, s in x.items()} for x in options], self.g)
        n = Counter(vtypes)
        cost = (sum(x[t].cost for x, t in zip(options, vtypes))
                + sum(self.extra[t] * max(0, k - self.b.vehicle[t].own) for t, k in n.items())
                + sum(self.pcost[t] for t in d.part_load))
        return cost, sum(x[t].breaches for x, t in zip(options, vtypes)), vtypes

    def vehicle_routes(self, d: State) -> list[VehicleRoute]:
        return vehicle.vehicle_routes([self.options(r) for r in d.routes], self.g)

    # --- search --------------------------------------------------------------------------

    def moves(self, d: State) -> Iterator[Move]:
        """The module note's moves, in order."""
        R = d.routes

        def new(changed: dict[int, Content | None], part_load: tuple[str, ...] = d.part_load) -> State:
            rot = (changed[m] if m in changed else r for m, r in enumerate(R))
            return State(tuple(r for r in rot if r is not None), part_load)

        # 1. move
        for i, (da, pa) in enumerate(R):
            for k, t in enumerate(da):
                a2 = (da[:k] + da[k + 1:], pa[:k] + pa[k + 1:]) if len(da) > 1 else None
                rest = (a2,) if a2 else ()
                for j, (db, pb) in enumerate(R):
                    if j == i or t in db:
                        continue
                    for q in range(len(db) + 1):
                        b2 = (db[:q] + (t,) + db[q:], pb[:q] + (pa[k],) + pb[q:])
                        yield Move(new({i: a2, j: b2}), (R[i], R[j]), (*rest, b2))
                if t in self.pcost:
                    yield Move(new({i: a2}, tuple(sorted((*d.part_load, t)))), (R[i],), rest)
        for t in d.part_load:
            rest_p = tuple(x for x in d.part_load if x != t)
            for j, (db, pb) in enumerate(R):
                for q in range(len(db) + 1):
                    b2 = (db[:q] + (t,) + db[q:], pb[:q] + (1.0,) + pb[q:])
                    yield Move(new({j: b2}, rest_p), (R[j],), (b2,))
        # 2. swap
        for i, (da, pa) in enumerate(R):
            for j in range(i + 1, len(R)):
                db, pb = R[j]
                for k, s in enumerate(da):
                    if s in db:
                        continue
                    for q, u in enumerate(db):
                        if u in da:
                            continue
                        a2 = (da[:k] + (u,) + da[k + 1:], pa[:k] + (pb[q],) + pa[k + 1:])
                        b2 = (db[:q] + (s,) + db[q + 1:], pb[:q] + (pa[k],) + pb[q + 1:])
                        yield Move(new({i: a2, j: b2}), (R[i], R[j]), (a2, b2))
        # 3. intra-trip 2-opt
        for i, (da, pa) in enumerate(R):
            for k in range(len(da) - 1):
                for q in range(k + 1, len(da)):
                    a2 = (da[:k] + da[k:q + 1][::-1] + da[q + 1:], pa[:k] + pa[k:q + 1][::-1] + pa[q + 1:])
                    yield Move(new({i: a2}), (R[i],), (a2,))

    def _improves(self, h: Move, cost0: float, breaches0: int, base: float) -> bool:
        """Is the move accepted and does it lower the day's TRY (`base`: the routes' cheapest options)."""
        lower = [self.lower_bound(r) for r in h.added]
        if any(x is None for x in lower):
            return False
        fixed = base - sum(self.cheapest(r) for r in h.removed) + sum(self.pcost[t] for t in h.state.part_load)
        if fixed + sum(lower) >= cost0 - EPS:
            return False
        if not all(self.valid(r) for r in h.added):
            return False
        if any(len(r[0]) == 1 and r[0][0] in self.pcost and not vehicle.own_vehicle_allowed(self.route(r))
               for r in h.added):
            return False
        if sum(self.route(r).breaches for r in h.added) > sum(self.route(r).breaches for r in h.removed):
            return False
        if fixed + sum(self.cheapest(r) for r in h.added) >= cost0 - EPS:
            return False
        cost, breaches, _ = self.evaluate(h.state)
        return breaches <= breaches0 and cost < cost0 - EPS

    def round(self, d: State) -> State | None:
        """One round: the state after the first accepted move; `None` if there is none."""
        cost0, breaches0, _ = self.evaluate(d)
        base = sum(self.cheapest(r) for r in d.routes)
        for h in self.moves(d):
            if self._improves(h, cost0, breaches0, base):
                return h.state
        return None

    def search(self) -> Search:
        """At most `settings.local_rounds` rounds from K4's day; a round without a move ends the search."""
        d, rounds, moves = self.start(), 0, 0
        while rounds < self.settings.local_rounds:
            rounds += 1
            new = self.round(d)
            if new is None:
                break
            d, moves = new, moves + 1
        return Search(d, rounds, moves)


def search_day(date, g: ArmInput, settings: Settings) -> Search:
    """The day's search: the last state, the rounds run and the moves accepted."""
    return Day(date, g, settings).search()


def _plan(days: Sequence[tuple[Day, State]], g: ArmInput) -> pd.DataFrame:
    _, lp = sequence.lumoda(g)
    routes, part_load = [], []
    for day, d in days:
        routes += [(day.date, x.route_no, DC, x.vehicle, x.departure_min, list(x.stops), list(x.shares))
                   for x in day.vehicle_routes(d)]
        part_load += d.part_load
    return sequence.build_plan(routes, lp[lp.delivery_id.isin(part_load)])


def state_plan(date, d: State, g: ArmInput, settings: Settings) -> pd.DataFrame:
    """The plan of a day's state: the routes by K4's type, fleet and `route_no` rule, the part-load rows
    Lumoda's."""
    return _plan([(Day(date, g, settings), d)], g)


def k5_combined(g: ArmInput, settings: Settings) -> pd.DataFrame:
    """K5: a local search per day on top of K4's day (move, swap, intra-trip 2-opt)."""
    days = []
    for date in g.days:
        day = Day(date, g, settings)
        days.append((day, day.search().state))
    return _plan(days, g)
