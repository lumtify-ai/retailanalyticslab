"""Distance to optimum: a set-partitioning model on small samples (PuLP/CBC).

It measures how far the heuristic ladder is from the optimum on small samples: one-day, one-region inputs of at
most `PULP_MAX_DELIVERIES` deliveries. The exact model does not run on the FULL layer.

**Pieces** (`pieces`). The units to partition are those of K3's start (`consolidation.initial_routes`): a
delivery Lumoda routes is one piece if it fits the largest type it allows, otherwise full pieces and a
remainder; K5 carries only these pieces as well. A delivery Lumoda sends by part load (distant) is one piece with
share 1 and has a part-load option; its TRY is K4's/K5's: `timing.part_load_cost` of Lumoda's part-load row.
Lumoda's routed delivery is not pushed to part load. The same (delivery, share) can occur more than once (equal
full pieces): the piece's multiplicity.

**Routes** (`enumerate_routes`). Piece sequences are searched depth first; a route carries one piece of a
delivery. A prefix is pruned if its load fits no `timing.fitting_types` type or if in no fitting type it has a
departure without a breach at `settings.margin_min` (`timing.latest_departure`). The pruning loses nothing:
adding grows the load and only narrows the allowed types; in an extension the prefix's stops see the same
schedule with the same departure, so a departure at which the prefix breaches also breaches in the extension.
For the same reason the extension's latest departure without a breach is searched on the grid after the
prefix's, and the result is `latest_departure`'s own. A route whose planned driving × (1 +
`settings.driving_margin`) exceeds the weekly limit is no column (R16); this is not pruning, the extension is
still searched. The value per (set, type) is the own-vehicle TRY (`timing.route_cost`) of the cheapest order at
the latest departure without a breach; at a tie the one found first. There is one row per type: when the own
fleet is full, a set's dearer type can beat the cheaper type with its hire premium.

**Model** (`solve_exact`). Per column an integer x_r (from 0 to the smallest multiplicity of the route's
pieces), per distant piece a binary part-load y_p. Every piece is covered as many times as its multiplicity.
Per type `Σ x_r − own_t ≤ k_t`, k_t ≥ 0 the integer count of hired routes. The objective
`Σ cost_r x_r + Σ k_t × cost_per_trip_t × (HIRE_PREMIUM − 1) + Σ part-load TRY × y_p`: the day plan's
`timing.plan_cost`. CBC starts warm with every piece's route alone (or its part load); if `time_s` runs out the
best plan and CBC's lower bound return. Every route of the plan has no breach at `settings.margin_min`. At
safety margin 0 every route of K5 is a column (R24, R25): K2's departure at margin 0 is the latest departure
without a breach, K5's type and fleet options are in the columns and the hired variable; so exact ≤ K5.

**Samples and distance** (`samples`, `optimality_gap`; Ruling R26). The (date, region) sets of the headline
Mondays; the region is that of the delivery's destination node. The set is the deliveries going by own vehicle
in K5's full-day plan (`Settings()`, safety margin 0), and they number `PULP_MIN_DELIVERIES` to
`PULP_MAX_DELIVERIES`. For the exact model to be built, every piece of the set Lumoda routes must have a route
of its own without a breach. The fitting sets are ordered by (date, region), shuffled with `PULP_SEED`, and the
first `PULP_SAMPLES` are taken. In the distance K5 and the exact model run on the same subset (`g.subset(ids)`),
and both TRYs are the plan's `timing.plan_cost` (multipliers 1).

**Order.** The Turkish edition sorts the region and vehicle-type labels as text in four places: the rows of
`enumerate_routes`, the (date, region) order of the samples, the sample label, and the names of the hired
variables (PuLP hands its variables to CBC in name order). Here they sort in the Turkish order (`ordering`), so
the model CBC sees is the Turkish model, column for column: the hired variable of a type is
`hired_<rank>_<type>`, with the rank of its Turkish label.
"""

from __future__ import annotations

import os
import re
import tempfile
import time
import warnings
from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pulp

from . import consolidation, inputs, local_search, ordering, sequence, timing
from .constants import (DC, EPS, PART_LOAD, PULP_MAX_DELIVERIES, PULP_MIN_DELIVERIES, PULP_SAMPLES, PULP_SEED,
                        PULP_TIME_LIMIT_S)
from .engine import HIRE_PREMIUM
from .inputs import ArmInput
from .settings import Settings

Piece = tuple[str, float]  # (delivery_id, share)

ROUTE_COLUMNS = ("members", "order", "shares", "vehicle_type", "departure_min", "cost")
GAP_COLUMNS = ("sample", "n", "k5_cost", "exact_cost", "lower_bound", "optimal", "gap_pct", "time_s")


def _one_day(g: ArmInput) -> pd.Timestamp:
    if len(g.days) != 1:
        raise ValueError(f"the exact model needs one day; the input has {len(g.days)}")
    return pd.Timestamp(g.days[0])


def _lumoda_part_load(g: ArmInput, date) -> pd.DataFrame:
    _, lp = sequence.lumoda(g)
    return lp[pd.to_datetime(lp.date).dt.normalize() == pd.Timestamp(date).normalize()]


def pieces(g: ArmInput, settings: Settings) -> tuple[Counter, dict[str, float]]:
    """The day's pieces (with their multiplicities) and the part-load TRY of the distant deliveries (module
    note)."""
    date = _one_day(g)
    fixed, candidates = consolidation.initial_routes(date, g, settings)
    count: Counter = Counter((r.stops[0], float(r.shares[0])) for r in [*fixed, *candidates])
    p = _lumoda_part_load(g, date)
    pcost = {t: float(x) for t, x in zip(p.delivery_id, timing.part_load_cost(p, g))}
    for t in pcost:
        count[(t, 1.0)] += 1
    return count, pcost


def enumerate_routes(g: ArmInput, settings: Settings) -> pd.DataFrame:
    """Every valid route, with the cheapest order per (set, type) (module note). Columns `ROUTE_COLUMNS`:
    `members` the sorted (delivery_id, share) pieces, `order` and `shares` in visiting order; rows in
    (`members`, `vehicle_type`) order (the type in the Turkish order of its label)."""
    _one_day(g)
    b = timing.context(g)
    count, _ = pieces(g, settings)
    kinds = sorted(count)
    loads = {p: consolidation.load((p[0],), (p[1],), b) for p in kinds}
    weekly = b.rules[4]
    grids: dict[tuple[str, str], list[float]] = {}
    best: dict[tuple, tuple] = {}

    def grid(first: str, vt: str) -> list[float]:
        if (first, vt) not in grids:
            grids[(first, vt)] = timing.departure_grid([first], vt, g, settings)
        return grids[(first, vt)]

    def search(seq: tuple[str, ...], shares: tuple[float, ...], load: np.ndarray, types: dict[str, int] | None):
        for p in kinds:
            if p[0] in seq:
                continue
            d2, p2, y2 = seq + (p[0],), shares + (p[1],), load + loads[p]
            new, schedules = {}, {}
            for vt in timing.fitting_types(y2, d2, g):
                if types is not None and vt not in types:
                    continue
                gr = grid(d2[0], vt)
                i = 0 if types is None else types[vt]
                while i < len(gr):
                    s = timing.schedule(d2, p2, vt, gr[i], g, margin_min=settings.margin_min)
                    if s.breaches == 0:
                        new[vt], schedules[vt] = i, s
                        break
                    i += 1
            if not new:
                continue
            members = tuple(sorted(zip(d2, p2)))
            for vt, s in schedules.items():
                if s.driving_min * (1.0 + settings.driving_margin) > weekly + EPS:
                    continue
                cost = timing.route_cost(s, vt, g)
                old = best.get((members, vt))
                if old is None or cost < old[0] - EPS:
                    best[(members, vt)] = (cost, d2, p2, s.departure_min)
            search(d2, p2, y2, new)

    search((), (), np.zeros(3), None)
    rows = [(u, d, p, vt, k, cost) for (u, vt), (cost, d, p, k)
            in sorted(best.items(), key=lambda kv: (kv[0][0], ordering.key("vehicle_type", kv[0][1])))]
    return pd.DataFrame(rows, columns=list(ROUTE_COLUMNS))


@dataclass(frozen=True, eq=False)
class ExactResult:
    cost: float         # the plan's planned TRY (`timing.plan_cost` total)
    lower_bound: float  # CBC's lower bound; the objective value if optimal
    optimal: bool
    plan: pd.DataFrame


_NUMBER = r"(-?[0-9.]+(?:e[+-]?[0-9]+)?)"


def _cbc_summary(log: str) -> tuple[str | None, float | None, float | None]:
    """(result line, objective value, lower bound) from the summary part of CBC's log."""
    result = re.search(r"^Result - (.+)$", log, re.M)
    objective = re.search(r"^Objective value:\s+" + _NUMBER, log, re.M)
    lower = re.search(r"^Lower bound:\s+" + _NUMBER, log, re.M)
    return (result.group(1).strip() if result else None, float(objective.group(1)) if objective else None,
            float(lower.group(1)) if lower else None)


def solve_exact(g: ArmInput, settings: Settings, time_s: int = PULP_TIME_LIMIT_S) -> ExactResult:
    """The set-partitioning model (module note). A piece without a column: `ValueError`; if CBC finds no plan
    in time: `RuntimeError`. If not optimal and CBC's log has no lower bound, `lower_bound` is NaN."""
    date = _one_day(g)
    b = timing.context(g)
    count, pcost = pieces(g, settings)
    rot = enumerate_routes(g, settings)
    route_pieces = [tuple(zip(d, p)) for d, p in zip(rot.order, rot.shares)]
    covered = {x for r in route_pieces for x in r} | {(t, 1.0) for t in pcost}
    missing = sorted(set(count) - covered)
    if missing:
        raise ValueError(f"pieces on no valid route: {missing[:5]}")

    m = pulp.LpProblem("exact", pulp.LpMinimize)
    x = [m.add_variable(f"x{i}", 0, min(count[q] for q in r), cat="Integer") for i, r in enumerate(route_pieces)]
    y = {t: m.add_variable(f"y{j}", 0, 1, cat="Integer") for j, t in enumerate(sorted(pcost))}
    types = sorted(set(rot.vehicle_type), key=lambda t: b.vehicle[t].rank)
    k = {t: m.add_variable(f"hired_{ordering.rank('vehicle_type', t)}_{t}", 0, cat="Integer") for t in types}
    extra = {t: b.vehicle[t].trip_cost * (HIRE_PREMIUM - 1) for t in types}
    m += (pulp.lpSum(float(c) * v for c, v in zip(rot.cost, x)) + pulp.lpSum(extra[t] * k[t] for t in types)
          + pulp.lpSum(pcost[t] * v for t, v in y.items()))
    within: dict[Piece, list] = {q: [] for q in count}
    for v, r in zip(x, route_pieces):
        for q in r:
            within[q].append(v)
    for j, q in enumerate(sorted(count)):
        m += pulp.lpSum(within[q]) + (y[q[0]] if q[0] in y and q[1] == 1.0 else 0) == count[q], f"cover{j}"
    for t in types:
        m += pulp.lpSum(v for v, vt in zip(x, rot.vehicle_type) if vt == t) - b.vehicle[t].own <= k[t], f"fleet_{t}"

    # warm start: every piece alone with its cheapest route or by part load (if every piece has such an
    # option; otherwise CBC solves without a start)
    alone: dict[Piece, int] = {}
    for i, r in enumerate(route_pieces):
        if len(r) == 1 and (r[0] not in alone or rot.cost.iloc[i] < rot.cost.iloc[alone[r[0]]]):
            alone[r[0]] = i
    warm = all(q in alone or q[0] in y for q in count)
    if warm:
        tally: Counter = Counter()
        for v in (*x, *y.values()):
            v.setInitialValue(0)
        for q in sorted(count):
            if q[0] in y and (q not in alone or pcost[q[0]] <= rot.cost.iloc[alone[q]]):
                y[q[0]].setInitialValue(1)
                continue
            x[alone[q]].setInitialValue(count[q])
            tally[rot.vehicle_type.iloc[alone[q]]] += count[q]
        for t in types:
            k[t].setInitialValue(max(0, tally[t] - b.vehicle[t].own))

    with tempfile.TemporaryDirectory() as folder:
        # On Windows CBC opens the warm-start file relative to the working folder: the files (`keepFiles`, with
        # the problem's name) are in a temporary folder, which is the working folder while solving.
        log_path = os.path.join(folder, "cbc.log")
        with warnings.catch_warnings():  # PuLP 4's notice that PULP_CBC_CMD goes away
            warnings.simplefilter("ignore", DeprecationWarning)
            solver = pulp.PULP_CBC_CMD(msg=False, timeLimit=time_s, warmStart=warm, keepFiles=True,
                                       logPath=log_path)
        old = os.getcwd()
        os.chdir(folder)
        try:
            m.solve(solver)
        finally:
            os.chdir(old)
        with open(log_path, encoding="utf-8", errors="replace") as f:
            result, _, lower = _cbc_summary(f.read())
    if m.sol_status not in (pulp.LpSolutionOptimal, pulp.LpSolutionIntegerFeasible):
        raise RuntimeError(f"CBC found no plan: {pulp.LpStatus[m.status]} ({result})")
    optimal = m.sol_status == pulp.LpSolutionOptimal and result is not None and result.startswith("Optimal")

    routes = []
    for v, d, p, vt, dep in zip(x, rot.order, rot.shares, rot.vehicle_type, rot.departure_min):
        routes += [(d, p, vt, float(dep))] * int(round(v.varValue or 0))
    routes.sort(key=lambda r: (r[0][0], r[0], r[1], b.vehicle[r[2]].rank))
    part_load = [t for t, v in y.items() if round(v.varValue or 0) == 1]
    lp = _lumoda_part_load(g, date)
    plan = sequence.build_plan([(date, no, DC, vt, dep, list(d), list(p))
                                for no, (d, p, vt, dep) in enumerate(routes)],
                               lp[lp.delivery_id.isin(part_load)])
    cost = timing.plan_cost(plan, g)["total"]
    if optimal:
        lower_bound = float(pulp.value(m.objective))
    else:  # CBC stopped without writing a lower bound: NaN; the run goes on, the distance prints "unknown"
        lower_bound = lower if lower is not None else float("nan")
    return ExactResult(cost=float(cost), lower_bound=lower_bound, optimal=optimal, plan=plan)


# ---------------------------------------------------------------------------
# Samples and distance
# ---------------------------------------------------------------------------


def _region(g: ArmInput) -> pd.Series:
    """delivery_id → the region of the destination node."""
    region = g.node.set_index("node_id").region
    return pd.Series(g.delivery.destination.map(region).to_numpy(), index=g.delivery.delivery_id.to_numpy())


def _buildable(g: ArmInput, settings: Settings) -> bool:
    """Has every piece Lumoda routes a route of its own without a breach (can the exact model be built)."""
    date = _one_day(g)
    b = timing.context(g)
    fixed, candidates = consolidation.initial_routes(date, g, settings)
    for r in [*fixed, *candidates]:
        d, p = r.stops, r.shares
        if not any(timing.latest_departure(d, p, vt, g, settings) is not None
                   for vt in timing.fitting_types(consolidation.load(d, p, b), d, g)):
            return False
    return True


def samples(data, days, *, k5_plan: pd.DataFrame | None = None, minimum: int = PULP_MIN_DELIVERIES,
            maximum: int = PULP_MAX_DELIVERIES, count: int = PULP_SAMPLES) -> list[frozenset[str]]:
    """Ruling R26's samples (module note), in (date, region) order. Only the headline Mondays of `days` are
    used. `k5_plan` is the K5 plan (`Settings()`) of those days if computed already; otherwise it is built here
    (minutes per day)."""
    _, headline = inputs.split_days(days)
    if not len(headline):
        return []
    a = Settings()
    g = inputs.arm_input(data, headline)
    if k5_plan is None:
        k5_plan = local_search.k5_combined(g, a)
    own = k5_plan[k5_plan.vehicle_type != PART_LOAD]
    own = own[pd.to_datetime(own.date).dt.normalize().isin(headline)]
    region = _region(g)
    date = pd.Series(pd.to_datetime(g.delivery.date).dt.normalize().to_numpy(),
                     index=g.delivery.delivery_id.to_numpy())
    ids = pd.Index(sorted(set(own.delivery_id)))
    sets = pd.DataFrame({"delivery_id": ids, "date": date.loc[ids].to_numpy(), "region": region.loc[ids].to_numpy()})
    groups = dict(list(sets.groupby(["date", "region"], sort=False)))
    fitting = []
    for t, rg in sorted(groups, key=lambda k: (k[0], ordering.key("region", k[1]))):
        s = frozenset(groups[(t, rg)].delivery_id)
        if minimum <= len(s) <= maximum and _buildable(inputs.arm_input(data, [t]).subset(s), a):
            fitting.append((t, rg, s))
    chosen = sorted(np.random.default_rng(PULP_SEED).permutation(len(fitting))[:count])
    return [fitting[i][2] for i in chosen]


def optimality_gap(data, samples: list[frozenset[str]], settings_k5: Settings,
                   time_s: int = PULP_TIME_LIMIT_S) -> pd.DataFrame:
    """Per sample the planned TRY of K5 and of the exact model on the same subset; `gap_pct` = (K5 − exact) /
    exact × 100, against `lower_bound` if the exact model is not optimal (an upper bound of the gap: "at
    most"). The `time_s` column is the exact model's wall-clock time. `attrs["margin_min"]` is the settings'
    safety margin. The distance is measured at safety margin 0 only (R24; exact ≤ K5 holds by construction only
    there): another margin is a `ValueError`. In a sample whose lower bound is unknown (`lower_bound` NaN)
    `gap_pct` is NaN."""
    if settings_k5.margin_min != 0:
        raise ValueError(f"the distance is measured at safety margin 0 (R24); given {settings_k5.margin_min}")
    t = data.tables["delivery"]
    date = pd.Series(pd.to_datetime(t.date).dt.normalize().to_numpy(), index=t.delivery_id.to_numpy())
    rows = []
    for ids in samples:
        day = date.loc[sorted(ids)].unique()
        if len(day) != 1:
            raise ValueError("a sample must be one day's deliveries")
        g = inputs.arm_input(data, [day[0]]).subset(ids)
        regions = ordering.joined(_region(g), "region")
        k5_cost = timing.plan_cost(local_search.k5_combined(g, settings_k5), g)["total"]
        start = time.perf_counter()
        s = solve_exact(g, settings_k5, time_s)
        elapsed = time.perf_counter() - start
        base = s.cost if s.optimal else s.lower_bound
        rows.append((f"{pd.Timestamp(day[0]).date()} {regions}", len(ids), k5_cost, s.cost, s.lower_bound,
                     s.optimal, (k5_cost - base) / base * 100, elapsed))
    u = pd.DataFrame(rows, columns=list(GAP_COLUMNS))
    u.attrs["margin_min"] = settings_k5.margin_min
    return u
