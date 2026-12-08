"""K2 Window: the trips are K1's; in every trip the order and the departure are chosen by the delivery window.

A margin's "move-forward" sequence starts from K1's order: with the candidate's departure at that margin, the
first stop planned as a breach at that margin (handover after `window_end − margin` or slipping a day) is moved
one place forward and becomes the new candidate; the sequence ends when there is no breaching stop, when it is
the first stop or when the order has been seen before, after at most n² steps. At margin g the candidate orders
are the union of the sequences of `margin_steps(g)` (g and the grid's smaller margins), without repeats, in
order of first appearance (Ruling R11): so g's candidates cover the candidates of every smaller grid margin and
a large margin does not miss the order a small margin finds.

An order's departure is stepped (Ruling R7; a large margin does not make a trip riskier than a small one):
1. If there is a departure without a breach at margin `settings.margin_min`, the latest of them
   (`timing.latest_departure`).
2. Otherwise the latest breach-free departure of the largest of `GRID_MARGIN_MIN`'s smaller margins that has
   one.
3. If no margin (0 included) has one, the one among `departure_candidates` with the fewest breaches at margin
   0; at a tie the lower TRY, then the earlier. On the same order and vehicle the TRY grows with the duration;
   the duration is compared.

The choice among orders is the lexicographically smallest of (the margin held, large to small — step 3 comes
after all of them —, the breaches at margin 0, the planned TRY); a TRY tie within `EPS`, at a tie the earlier
candidate. The breaches at margin 0 are above zero only in step 3. Only orders whose planned driving
× (1 + `settings.driving_margin`) does not exceed the weekly driving limit can be chosen (Ruling R16; the same
check as K3's merge condition 4); if none passes, the input order stays with its own departure.

The sequences, departures and trip TRYs are kept in a cache per input (`ArmInput` object; `weakref`: gone with
the input). The key is the order, the shares, the vehicle type and `Settings`; the result depends only on them
and on the input's tables, the cache is only speed.
"""

from __future__ import annotations

import dataclasses
import weakref
from collections.abc import Sequence
from typing import NamedTuple

import pandas as pd

from . import sequence, timing
from .constants import DC, EPS, GRID_MARGIN_MIN
from .engine import DC_READY_MIN
from .inputs import ArmInput
from .settings import Settings


class Departure(NamedTuple):
    departure_min: float
    margin_min: int | None  # the safety margin held without a breach; None: no margin without a breach
    breaches0: int          # breaches planned at margin 0 (0 if a margin was held)


def departure_candidates(stops: Sequence[str], vehicle_type: str, g: ArmInput, settings: Settings) -> list[float]:
    """Step 3's departures, late to early, without repeats: the grid, `DC_READY_MIN` and the order's departure
    by Lumoda's rule (K1's departure; so K1's order gives no more breaches than K1)."""
    k = [*timing.departure_grid(stops, vehicle_type, g, settings), float(DC_READY_MIN),
         timing.lumoda_departure(stops[0], vehicle_type, g)]
    return sorted(set(k), reverse=True)


def margin_steps(margin_min: int) -> list[int]:
    """The margins steps 1 and 2 try, large to small: its own margin and the grid's smaller ones."""
    return [margin_min, *sorted((x for x in GRID_MARGIN_MIN if x < margin_min), reverse=True)]


def departure(stops: Sequence[str], shares: Sequence[float], vehicle_type: str, g: ArmInput,
              settings: Settings) -> Departure:
    """The order's departure, with the module note's three steps. Steps 1 and 2 are `timing.latest_departure`'s
    search at every margin (the same grid, the same order); the result is exactly the same, only fewer schedules
    are built (Ruling R32, equality tested in the Turkish edition):
    - a departure's schedule is built once and every margin's breaches are read from it
      (`timing.ScheduleReader`);
    - if the grid's i-th departure and its last departure are in the break band at the first stop
      (`ScheduleReader.in_break_band`), every departure between them has the i-th's schedule after the first
      handover: the same breaches at every margin, the duration `return − departure`. The search stops at the
      i-th; step 3 reads these departures' values from the i-th."""
    schedules: dict[float, timing.Schedule] = {}

    def sc(k: float) -> timing.Schedule:
        s = schedules.get(k)
        if s is None:
            s = schedules[k] = timing.schedule(stops, shares, vehicle_type, k, g)
        return s

    reader = timing.ScheduleReader(stops, g)
    grid = timing.departure_grid(stops, vehicle_type, g, settings)
    last, band = len(grid), None  # the scanned grid length; the position of the band's first departure
    last_in_band = None  # is the grid's last departure in the break band (looked at once, when needed)
    for margin in margin_steps(settings.margin_min):
        i = 0
        while i < last:
            s = sc(grid[i])
            if reader.breaches(s, margin) == 0:
                return Departure(grid[i], margin, 0)
            if band is None and last_in_band is not False and reader.in_break_band(s):
                if last_in_band is None:
                    last_in_band = reader.in_break_band(sc(grid[-1]))
                if last_in_band:
                    band, last = i, i + 1
            i += 1
    position = {k: i for i, k in enumerate(grid)}
    best = None
    for k in departure_candidates(stops, vehicle_type, g, settings):
        if band is not None and position.get(k, -1) > band:
            sb = sc(grid[band])
            breaches, duration = sb.breaches, sb.return_min - k
        else:
            s = sc(k)
            breaches, duration = s.breaches, s.duration_min
        if (best is None or breaches < best[0]
                or (breaches == best[0] and duration < best[1] - EPS)
                or (breaches == best[0] and abs(duration - best[1]) <= EPS and k < best[2])):
            best = (breaches, duration, k)
    return Departure(best[2], None, best[0])


def first_breach(stops: Sequence[str], shares: Sequence[float], vehicle_type: str, departure_min: float,
                 g: ArmInput, margin_min: int) -> int | None:
    """The position (from 0) of the first stop planned as a breach; `None` if there is none. A stop's schedule
    does not depend on the stops after it, so a prefix's breaches are those up to that stop."""
    if timing.schedule(stops, shares, vehicle_type, departure_min, g, margin_min=margin_min).breaches == 0:
        return None
    for j in range(len(stops)):
        if timing.schedule(stops[:j + 1], shares[:j + 1], vehicle_type, departure_min, g,
                           margin_min=margin_min).breaches > 0:
            return j
    raise AssertionError("no breach found in the prefixes")  # pragma: no cover


def trip_cost(date, route_no, source, vehicle_type, departure_min, stops, shares, g) -> float:
    """The trip's planned TRY, by the one-trip plan's `timing.plan_trips` (the hire premium depends on the set
    of trips; it is fixed among the candidates). The choice uses `_cost`: the same value, without a DataFrame."""
    p = sequence.build_plan([(date, route_no, source, vehicle_type, departure_min, stops, shares)], pd.DataFrame())
    return float(timing.plan_trips(p, g).cost_try.iloc[0])


def order_key(k: Departure) -> tuple[int, int]:
    """The part of the choice among orders before the TRY: the margin held, large to small, then the breaches
    at margin 0 (step 3 comes after every margin)."""
    return (-k.margin_min if k.margin_min is not None else 1, k.breaches0)


_CACHES: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _cache(g: ArmInput) -> dict:
    b = _CACHES.get(g)
    if b is None:
        b = _CACHES[g] = {"departure": {}, "sequence": {}, "cost": {}, "driving": {}}
    return b


def _departure(r: tuple, p: tuple, vehicle_type: str, g: ArmInput, settings: Settings) -> Departure:
    cache = _cache(g)["departure"]
    key = (r, p, vehicle_type, settings)
    if key not in cache:
        cache[key] = departure(list(r), list(p), vehicle_type, g, settings)
    return cache[key]


def _cost(date, route_no, source, vehicle_type, departure_min, r: tuple, p: tuple, g: ArmInput) -> float:
    """`trip_cost` without a DataFrame (Ruling R21; equality tested in the Turkish edition): in a one-trip plan
    the trip is its type's first vehicle; hired if the type has no own vehicle (or it leaves from outside the
    `DC`)."""
    cache = _cache(g)["cost"]
    key = (date, route_no, source, vehicle_type, departure_min, r, p)
    if key not in cache:
        hired = source != DC or timing.context(g).vehicle[vehicle_type].own == 0
        cache[key] = timing.route_cost(timing.schedule(r, p, vehicle_type, departure_min, g), vehicle_type, g, hired)
    return cache[key]


def _driving(r: tuple, p: tuple, vehicle_type: str, g: ArmInput) -> float:
    """The order's planned driving (it does not depend on the departure)."""
    cache = _cache(g)["driving"]
    key = (r, p, vehicle_type)
    if key not in cache:
        cache[key] = timing.schedule(r, p, vehicle_type, 0.0, g).driving_min
    return cache[key]


def within_driving_limit(r: Sequence[str], p: Sequence[float], vehicle_type: str, g: ArmInput,
                         settings: Settings) -> bool:
    """Does the planned driving × (1 + `settings.driving_margin`) stay within the weekly driving limit (R16)."""
    return (_driving(tuple(r), tuple(p), vehicle_type, g) * (1.0 + settings.driving_margin)
            <= timing.context(g).rules[4] + EPS)


def move_forward_sequence(stops: Sequence[str], shares: Sequence[float], vehicle_type: str, g: ArmInput,
                          settings: Settings) -> tuple[tuple[tuple[str, ...], tuple[float, ...]], ...]:
    """The move-forward sequence of margin `settings.margin_min`: `(order, shares)` candidates, the given order
    first."""
    cache = _cache(g)["sequence"]
    key = (tuple(stops), tuple(shares), vehicle_type, settings)
    if key in cache:
        return cache[key]
    n = len(stops)
    r, p = list(stops), list(shares)
    seq, seen = [], set()
    for _ in range(n * n + 1):
        seen.add(tuple(r))
        seq.append((tuple(r), tuple(p)))
        k = _departure(tuple(r), tuple(p), vehicle_type, g, settings)
        j = first_breach(r, p, vehicle_type, k.departure_min, g, settings.margin_min)
        if j is None or j == 0:
            break
        r[j - 1], r[j] = r[j], r[j - 1]
        p[j - 1], p[j] = p[j], p[j - 1]
        if tuple(r) in seen:
            break
    cache[key] = tuple(seq)
    return cache[key]


def candidate_orders(stops: Sequence[str], shares: Sequence[float], vehicle_type: str, g: ArmInput,
                     settings: Settings, margins: Sequence[int] | None = None) -> list[tuple[tuple, tuple]]:
    """The candidate orders: the move-forward sequence of every margin of `margins` (if not given,
    `margin_steps(settings.margin_min)`), joined in this order, without repeats, in order of first appearance."""
    if margins is None:
        margins = margin_steps(settings.margin_min)
    candidates, seen = [], set()
    for q in margins:
        for r, p in move_forward_sequence(stops, shares, vehicle_type, g, dataclasses.replace(settings, margin_min=q)):
            if r not in seen:
                seen.add(r)
                candidates.append((r, p))
    return candidates


def choose_trip(date, route_no, source, vehicle_type, stops: list[str], shares: list[float],
                g: ArmInput, settings: Settings, margins: Sequence[int] | None = None):
    """The K2 order and departure of a trip given in K1's order: `(stops, shares, departure_min)`. A candidate
    over the driving limit is not chosen; if none passes, the input order (R16).
    `margins` is for tests only (before R11 a single sequence: `[settings.margin_min]`)."""
    best = None
    for r, p in candidate_orders(stops, shares, vehicle_type, g, settings, margins):
        if not within_driving_limit(r, p, vehicle_type, g, settings):
            continue
        k = _departure(r, p, vehicle_type, g, settings)
        key = order_key(k)
        cost = _cost(date, route_no, source, vehicle_type, k.departure_min, r, p, g)
        if (best is None or key < best[0]
                or (key == best[0] and cost < best[1] - EPS)):
            best = (key, cost, list(r), list(p), k.departure_min)
    if best is None:
        r, p = tuple(stops), tuple(shares)
        return list(r), list(p), _departure(r, p, vehicle_type, g, settings).departure_min
    return best[2], best[3], best[4]


def k2_window(g: ArmInput, settings: Settings) -> pd.DataFrame:
    """K2: K1's trips; the order from the union of the move-forward sequences (R11), the departure stepped (R7)."""
    k1 = sequence.k1_sequence(g, settings)
    routes = []
    for date, route_no, source, vt, stops, shares in sequence.trips(k1):
        r, p, k = choose_trip(date, route_no, source, vt, stops, shares, g, settings)
        routes.append((date, route_no, source, vt, k, r, p))
    _, part_load = sequence.lumoda(g)
    return sequence.build_plan(routes, part_load)
