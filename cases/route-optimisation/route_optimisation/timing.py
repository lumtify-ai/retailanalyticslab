"""The plan schedule and the plan cost: the one measure the arms judge candidates by.

The schedule the route engine documents (steps 1–4 of the module note of the engine's route core, `rota`),
every multiplier 1; the arm cannot import the engine, so it is written again here, and in the Turkish edition a
test ties it to the engine's planned schedule (`rota_olc_cekirdek(plan, tables, gizli=None)`) within 1e-6. Per
route, in minutes, from the delivery's `date`:

1. Leave the `DC` at `departure_min`. A leg's driving is `planned_min / speed_factor`. The mandatory breaks
   come from `driver_rules`: after the continuous-driving limit a break; after the daily driving limit, if more
   driving is left, a rest.
2. If the arrival is before the target day, wait until the target day's window opens; if it is on the same day
   before the window, wait until the window opens. A wait longer than a break counts as the break, longer than
   a rest as the rest.
3. If the handover (the start of unloading) is after the window closes or falls on a day after the target day,
   the stop is a breach.
4. Unloading is `fixed + pallets × per-pallet minutes`. The return to the `DC` after the last stop enters the
   km, the time and the TRY.

A route's TRY is `cost_per_trip × (HIRE_PREMIUM if hired) + km × cost_per_km + duration / 60 ×
driver_cost_per_hour`. Hired: within (date, source, type) in `route_no` order, a route beyond the type's own
vehicle count; a route not leaving the `DC` has no own vehicle. Part-load TRY is `pallets × tariff(km)`.
"""

from __future__ import annotations

import weakref
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .constants import DC, EPS, PART_LOAD
from .engine import DC_READY_MIN, HIRE_PREMIUM, LUMODA_FIRST_ARRIVAL_MIN
from .inputs import ArmInput


@dataclass(frozen=True)
class _Delivery:
    node: int
    target_rel: int  # target day − delivery day (days)
    pallets: float
    volume_dm3: float
    weight_kg: float


@dataclass(frozen=True)
class _Vehicle:
    rank: int  # by pallet capacity, small to large
    capacity: np.ndarray  # pallets, volume_dm3, weight_kg
    speed: float
    trip_cost: float
    km_cost: float
    hour_cost: float
    own: int  # the DC's own vehicle count


@dataclass(frozen=True, eq=False)
class Context:
    """The schedule's arrays from an `ArmInput` (built once per input)."""
    no: dict[str, int]  # node_id -> node_no
    dc: int
    km: list[list[float]]
    planned_min: list[list[float]]
    window_start: list[float]
    window_end: list[float]
    unload_fixed: list[float]
    unload_pallet: list[float]
    max_type: list[int]  # node_no -> rank of the largest allowed type (-1 for a node that is not a store)
    delivery: dict[str, _Delivery]
    vehicle: dict[str, _Vehicle]
    types: tuple[str, ...]  # small to large
    rules: tuple[float, float, float, float, float]
    tariff_from: np.ndarray
    tariff_cost: np.ndarray


_CONTEXTS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def context(g: ArmInput) -> Context:
    b = _CONTEXTS.get(g)
    if b is None:
        b = _CONTEXTS[g] = _build(g)
    return b


def _build(g: ArmInput) -> Context:
    node = g.node.sort_values("node_no")
    n = len(node)
    if not (node.node_no.to_numpy() == np.arange(n)).all():
        raise ValueError("node_no must be 0..n-1")
    no = dict(zip(node.node_id, node.node_no.astype(int)))
    m = g.distance
    k, h = m.source.map(no), m.destination.map(no)
    if k.isna().any() or h.isna().any():
        raise ValueError("an id in distance that is not a node")
    km = np.full((n, n), np.nan)
    pdk = np.full((n, n), np.nan)
    km[k.to_numpy(int), h.to_numpy(int)] = m.road_km.to_numpy(float)
    pdk[k.to_numpy(int), h.to_numpy(int)] = m.planned_min.to_numpy(float)

    a = g.vehicle_type.sort_values("pallets", kind="stable").reset_index(drop=True)
    types = tuple(a.vehicle_type)
    own = g.fleet[g.fleet.ownership == "own"].vehicle_type.value_counts()
    vehicle = {r.vehicle_type: _Vehicle(i, np.array([r.pallets, r.volume_m3 * 1000, r.payload_kg], dtype=float),
                                        float(r.speed_factor), float(r.cost_per_trip_try), float(r.cost_per_km_try),
                                        float(r.driver_cost_per_hour_try), int(own.get(r.vehicle_type, 0)))
               for i, r in enumerate(a.itertuples())}

    sr = g.store_receiving
    sno = sr.store_id.map(no)
    if sno.isna().any():
        raise ValueError("a store in store_receiving that is not a node")
    sno = sno.to_numpy(int)
    if not sr.max_vehicle_type.isin(types).all():
        raise ValueError("an unknown max_vehicle_type in store_receiving")

    def array(value, empty=np.nan):
        x = np.full(n, empty, dtype=float)
        x[sno] = np.asarray(value, dtype=float)
        return x.tolist()

    t = g.delivery
    date = pd.to_datetime(t.date).dt.normalize()
    rel = (pd.to_datetime(t.arrival_date).dt.normalize() - date).dt.days
    hno = t.destination.map(no)
    if hno.isna().any():
        raise ValueError("a delivery's destination is not a node")
    delivery = {i: _Delivery(int(hn), int(r), float(p), float(v), float(w))
                for i, hn, r, p, v, w in zip(t.delivery_id, hno, rel, t.pallets, t.volume_dm3, t.weight_kg)}

    dr = g.driver_rules.iloc[0]
    rules = (float(dr.max_continuous_driving_min), float(dr.break_min), float(dr.max_daily_driving_min),
             float(dr.daily_rest_min), float(dr.max_weekly_driving_min))
    tar = g.part_load_tariff.sort_values("km_from")
    return Context(
        no=no, dc=no[DC], km=km.tolist(), planned_min=pdk.tolist(),
        window_start=array(sr.window_start_min), window_end=array(sr.window_end_min),
        unload_fixed=array(sr.unload_fixed_min), unload_pallet=array(sr.unload_per_pallet_min),
        max_type=[int(x) for x in array(sr.max_vehicle_type.map({x: i for i, x in enumerate(types)}), -1)],
        delivery=delivery, vehicle=vehicle, types=types, rules=rules,
        tariff_from=tar.km_from.to_numpy(float), tariff_cost=tar.cost_per_pallet_try.to_numpy(float))


# ---------------------------------------------------------------------------
# Driver rules: driving + mandatory breaks and rests
# ---------------------------------------------------------------------------


def _drive(t: float, cont: float, duty: float, driving: float, rules) -> tuple[float, float, float]:
    """Drives `driving` min, adding the breaks and rests needed; `(t, cont, duty)`. `cont` is the driving
    since the last break, `duty` since the last rest."""
    limit, break_min, day_limit, rest_min, _ = rules
    left = driving
    while left > EPS:
        if duty >= day_limit - EPS:
            t += rest_min
            duty = cont = 0.0
        elif cont >= limit - EPS:
            t += break_min
            cont = 0.0
        step = max(min(left, limit - cont, day_limit - duty), 0.0)
        t += step
        cont += step
        duty += step
        left -= step
    return t, cont, duty


def _driving_time(driving: float, rules) -> float:
    """The time a rested driver takes for `driving` min of driving (mandatory breaks included)."""
    return _drive(0.0, 0.0, 0.0, driving, rules)[0]


# ---------------------------------------------------------------------------
# Route schedule
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Schedule:
    departure_min: float
    arrival_min: np.ndarray    # planned arrival per stop
    handover_start_min: np.ndarray   # handover per stop (the start of unloading, after the wait)
    return_min: float
    driving_min: float         # driving without breaks, rests and waits
    km: float
    breaches: int              # stops whose handover is after `window_end − margin_min` or slips a day
    over_driving_limit: bool   # driving_min × driving_factor > the weekly driving limit

    @property
    def duration_min(self) -> float:
        return self.return_min - self.departure_min


class ScheduleReader:
    """Reads the schedules of one stop sequence (built with any departure and margin); the departure search
    reads one schedule at every margin (Ruling R32). The stops' limits are read once."""

    def __init__(self, stops: Sequence[str], g: ArmInput):
        b = context(g)
        self._limit = [(d.target_rel, b.window_end[d.node]) for d in (_dlv(b, t) for t in stops)]
        _, self._break_min, _, self._rest_min, _ = b.rules

    def breaches(self, s: Schedule, margin_min: int) -> int:
        """The breach count with margin `margin_min`: the same as `schedule(..., margin_min=margin_min).breaches`,
        with the same operations (the handover times do not depend on the margin)."""
        n = 0
        for (rel, end), start in zip(self._limit, s.handover_start_min.tolist()):
            tday = start // 1440
            if tday > rel or start - tday * 1440 > end - margin_min + EPS:
                n += 1
        return n

    def in_break_band(self, s: Schedule) -> bool:
        """Is the wait at the first stop at least a break but less than a rest (with `schedule`'s comparison).
        Two such departures have the same schedule after the first handover: the handover is the window
        opening (not dependent on the departure), the wait resets continuous driving, the daily driving is the
        first leg's (not dependent on the departure). As the departure grows the first arrival does not fall
        and the wait does not grow; so every departure between two departures in the band is in the band too."""
        w = float(s.handover_start_min[0]) - float(s.arrival_min[0])
        return w >= self._break_min - EPS and not w >= self._rest_min - EPS


def _dlv(b: Context, delivery_id: str) -> _Delivery:
    try:
        return b.delivery[delivery_id]
    except KeyError:
        raise ValueError(f"delivery_id not in the input: {delivery_id}") from None


def _vehicle(b: Context, vehicle_type: str) -> _Vehicle:
    try:
        return b.vehicle[vehicle_type]
    except KeyError:
        raise ValueError(f"unknown vehicle_type: {vehicle_type}") from None


def schedule(stops: Sequence[str], shares: Sequence[float], vehicle_type: str, departure_min: float,
             g: ArmInput, margin_min: int = 0, driving_factor: float = 1.0) -> Schedule:
    """`stops` (delivery_id, in visiting order) and their shares with a `vehicle_type` leaving the `DC` at
    `departure_min`; steps 1–4 of the module note, every multiplier 1. `margin_min` affects only `breaches`,
    `driving_factor` only `over_driving_limit`."""
    if len(stops) == 0 or len(stops) != len(shares):
        raise ValueError("the stop list is empty or not as long as the shares")
    b = context(g)
    a = _vehicle(b, vehicle_type)
    limit, break_min, _, rest_min, weekly = b.rules
    t = float(departure_min)
    cont = duty = 0.0
    at = b.dc
    km = driving_total = 0.0
    n = len(stops)
    arrival, handover = np.empty(n), np.empty(n)
    breaches = 0
    for j, (tid, share) in enumerate(zip(stops, shares)):
        d = _dlv(b, tid)
        h = d.node
        driving = b.planned_min[at][h] / a.speed
        t, cont, duty = _drive(t, cont, duty, driving, b.rules)
        km += b.km[at][h]
        driving_total += driving
        at = h
        arrival[j] = t
        day = t // 1440
        start_w = b.window_start[h]
        if day < d.target_rel:
            start = d.target_rel * 1440 + start_w
        elif t - day * 1440 < start_w:
            start = day * 1440 + start_w
        else:
            start = t
        w = start - t
        if w >= break_min - EPS:
            cont = 0.0
        if w >= rest_min - EPS:
            duty = 0.0
        handover[j] = start
        tday = start // 1440
        if tday > d.target_rel or start - tday * 1440 > b.window_end[h] - margin_min + EPS:
            breaches += 1
        t = start + (b.unload_fixed[h] + (share * d.pallets) * b.unload_pallet[h])
    driving = b.planned_min[at][b.dc] / a.speed
    t, cont, duty = _drive(t, cont, duty, driving, b.rules)
    km += b.km[at][b.dc]
    driving_total += driving
    return Schedule(departure_min=float(departure_min), arrival_min=arrival, handover_start_min=handover, return_min=t,
                    driving_min=driving_total, km=km, breaches=breaches,
                    over_driving_limit=driving_total * driving_factor > weekly + EPS)


# ---------------------------------------------------------------------------
# Departure
# ---------------------------------------------------------------------------


def _first_leg(b: Context, d: _Delivery, a: _Vehicle) -> float:
    return _driving_time(b.planned_min[b.dc][d.node] / a.speed, b.rules)


def lumoda_departure(first: str, vehicle_type: str, g: ArmInput) -> float:
    """Lumoda's departure: back from the first stop (`first`, delivery_id) so that the planned arrival is the
    target day's `LUMODA_FIRST_ARRIVAL_MIN` (rounded down to the minute); not earlier than `DC_READY_MIN`."""
    b = context(g)
    d = _dlv(b, first)
    leg = _first_leg(b, d, _vehicle(b, vehicle_type))
    return max(float(np.floor(d.target_rel * 1440 + LUMODA_FIRST_ARRIVAL_MIN - leg)), float(DC_READY_MIN))


def departure_grid(stops: Sequence[str], vehicle_type: str, g: ArmInput, settings) -> list[float]:
    """The candidates of the latest-departure search, late to early. The upper bound is the departure that
    brings the planned arrival at the first stop to its window end; from there down to `DC_READY_MIN` in steps
    of `settings.departure_step_min`. Empty if the upper bound is earlier than `DC_READY_MIN`."""
    if len(stops) == 0:
        raise ValueError("empty stop list")
    if settings.departure_step_min <= 0:
        raise ValueError("departure_step_min must be positive")
    b = context(g)
    d = _dlv(b, stops[0])
    top = d.target_rel * 1440 + b.window_end[d.node] - _first_leg(b, d, _vehicle(b, vehicle_type))
    n = int(np.floor((top - DC_READY_MIN + EPS) / settings.departure_step_min)) + 1
    return [top - i * settings.departure_step_min for i in range(max(n, 0))]


def latest_departure(stops: Sequence[str], shares: Sequence[float], vehicle_type: str,
                     g: ArmInput, settings) -> float | None:
    """The latest departure without a breach: the first candidate of `departure_grid` with `breaches == 0`
    (safety margin `settings.margin_min`). `None` if there is none."""
    for k in departure_grid(stops, vehicle_type, g, settings):
        if schedule(stops, shares, vehicle_type, k, g, margin_min=settings.margin_min).breaches == 0:
            return k
    return None


# ---------------------------------------------------------------------------
# Vehicle type
# ---------------------------------------------------------------------------


def fitting_types(load: np.ndarray, stops: Sequence[str], g: ArmInput) -> list[str]:
    """The types `load` (pallets, volume_dm3, weight_kg) fits in that do not exceed the stops' smallest
    `max_vehicle_type`, small to large."""
    b = context(g)
    top = min(b.max_type[_dlv(b, t).node] for t in stops)
    y = np.asarray(load, dtype=float)
    return [t for t in b.types
            if b.vehicle[t].rank <= top and bool((y <= b.vehicle[t].capacity + EPS).all())]


# ---------------------------------------------------------------------------
# Plan cost
# ---------------------------------------------------------------------------


def _plan(plan: pd.DataFrame) -> pd.DataFrame:
    p = plan.reset_index(drop=True).copy()
    p["date"] = pd.to_datetime(p.date).dt.normalize()
    p["share"] = p["share"].astype(float) if "share" in p else 1.0
    return p


TRIP_COLUMNS = ("date", "route_no", "source", "vehicle_type", "departure_min", "stops", "km", "driving_min",
                "return_min", "duration_min", "breaches", "is_hired", "cost_try")


def route_cost(s: Schedule, vehicle_type: str, g: ArmInput, hired: bool = False) -> float:
    """The schedule's planned TRY, with `plan_trips`'s formula:
    `cost_per_trip × (HIRE_PREMIUM if hired) + km × cost_per_km + duration / 60 × hour_cost`."""
    a = _vehicle(context(g), vehicle_type)
    return a.trip_cost * (HIRE_PREMIUM if hired else 1.0) + s.km * a.km_cost + s.duration_min / 60 * a.hour_cost


def plan_trips(plan: pd.DataFrame, g: ArmInput) -> pd.DataFrame:
    """The planned schedule and TRY per route, in (date, route_no) order. The departure is the route's first
    filled `departure_min`; the schedule builds every route from the `DC` (the plan check checks the source)."""
    b = context(g)
    p = _plan(plan)
    r = p[p.vehicle_type != PART_LOAD].sort_values(["date", "route_no", "sequence"], kind="stable")
    rows = []
    for (date, route_no), d in r.groupby(["date", "route_no"], sort=True):
        vt = d.vehicle_type.iloc[0]
        dep = d.departure_min.dropna()
        if dep.empty:
            raise ValueError(f"route without departure_min: {date.date()}/{route_no}")
        s = schedule(list(d.delivery_id), list(d.share), vt, float(dep.iloc[0]), g)
        rows.append((date, int(route_no), d.source.iloc[0], vt, s.departure_min, len(d), s.km,
                     s.driving_min, s.return_min, s.duration_min, s.breaches))
    s = pd.DataFrame(rows, columns=list(TRIP_COLUMNS[:-2]))
    if s.empty:
        return s.assign(is_hired=pd.Series(dtype=bool), cost_try=pd.Series(dtype=float))
    # own vehicle order within (date, source, type) by route_no; only the DC has own vehicles
    order = s.sort_values(["date", "source", "vehicle_type", "route_no"]).groupby(
        ["date", "source", "vehicle_type"]).cumcount().reindex(s.index).to_numpy()
    a = s.vehicle_type.map(lambda x: b.vehicle[x])
    own = np.where(s.source.to_numpy() == DC, [x.own for x in a], 0)
    s["is_hired"] = order >= own
    s["cost_try"] = (np.array([x.trip_cost for x in a]) * np.where(s.is_hired, HIRE_PREMIUM, 1.0)
                     + s.km.to_numpy() * np.array([x.km_cost for x in a])
                     + s.duration_min.to_numpy() / 60 * np.array([x.hour_cost for x in a]))
    return s


def part_load_cost(plan: pd.DataFrame, g: ArmInput) -> np.ndarray:
    """TRY per part-load row: `share × pallets × tariff(road km from the source)`; the tariff band is
    right-open by `km_from`."""
    b = context(g)
    p = _plan(plan)
    p = p[p.vehicle_type == PART_LOAD]
    if p.empty:
        return np.zeros(0)
    d = [_dlv(b, t) for t in p.delivery_id]
    pallets = p.share.to_numpy() * np.array([x.pallets for x in d])
    km = np.array([b.km[b.no[k]][x.node] for k, x in zip(p.source, d)])
    band = np.clip(np.searchsorted(b.tariff_from, km, side="left") - 1, 0, len(b.tariff_from) - 1)
    return pallets * b.tariff_cost[band]


def plan_cost(plan: pd.DataFrame, g: ArmInput) -> dict:
    """The plan's planned TRY: `routed`, `part_load`, `total` and the `hired_trips` count."""
    s = plan_trips(plan, g)
    routed = float(s.cost_try.sum()) if len(s) else 0.0
    part = float(part_load_cost(plan, g).sum())
    return {"routed": routed, "part_load": part, "total": routed + part,
            "hired_trips": int(s.is_hired.sum()) if len(s) else 0}
