"""The optimisation model: the transfer plan of the `opt`, `opt_set` and `oracle` arms (spec §0, R8, R10,
R19, R21). A decision module: its input is the decision-day input and the cell demand
(`forecast.horizon_demand` or the oracle input, the same schema).

**Marginal value (R10).** A cell's horizon demand D1 ~ Poisson(mu_full) (the full-price phase) and D2 ~
Poisson(mu_markdown) (the markdown phase), independent. The k-th unit in a cell sells first at full price,
then in the markdown, and if unsold it is worth the salvage value:

    v(k) = price_full · P(D1 ≥ k) + price_markdown · [P(D1 + D2 ≥ k) − P(D1 ≥ k)] + salvage_try · [1 − P(D1 + D2 ≥ k)]

With `price_full ≥ price_markdown ≥ salvage_try` v is decreasing; the program needs that (`ValueError` for
an increasing v).

**Program (R19: one program per season).** A route is a distinct (donor, receiver) store pair and pays
carriage once over all options; so all options are in one integer program.

- Receiver cell: the `need_table` sizes of an eligible candidate pair (`eligibility.candidates(g).eligible`;
  the R18 filter is there), need n = ratio − stock. The gain of the j-th unit arriving at a receiver cell
  with stock s0 is v(s0 + j), j = 1…n: the final stock does not exceed the ratio.
- Donor cell: in `opt` every stocked cell of the option in the `eligible` stores (full sets and candidates
  that are not receivers included), if its size appears in a receiver's need in that option; with
  `donor_broken_only` only the cells of broken pairs. The loss of the j-th unit leaving a donor with stock
  s0 is v(s0 − j + 1), j = 1…s0.
- As v decreases, the receiver's gain is concave and the donor's loss convex: the unit-by-unit [0, 1]
  continuous increment variables fill in order by themselves, no binaries are needed.
- x[d, r, o, s] ≥ 0 integer (arc); y[d, r] binary route, x ≤ upper_bound(arc) · y (per arc: tighter than
  the total link). A store cannot be both receiver and donor in one option: an (option, store) with arcs in
  both directions gets a binary role (inflow ≤ need · role, outflow ≤ stock · (1 − role)). `set_condition`:
  a binary z per receiver, inflow to every broken size ≥ z, total inflow ≤ need · z (complete it or take
  nothing); z is also the receiver's role.
- Objective: Σ gain − Σ loss − (picking + wear × cost) × Σ x − carriage × Σ y (TRY; the empty plan 0).

**Reductions (only the safe ones).** (i) A receiver unit with v(s0 + j) ≤ the per-unit cost drops (that
unit raises the objective in no plan). With `set_condition` the first unit of a broken size does not drop
(completion may force it). (ii) The upper bound of the arc (d → r) is the largest k whose best case is
profitable: gain_r(k) − loss_d(k) − cost > 0 (an arc carrying k units moves at least k units into the
receiver and at least k out of the donor; the last unit's gain cannot exceed gain_r(k), its loss cannot go
below loss_d(k), and taking that unit back does not lower the objective). An arc with bound 0 drops. With
`set_condition` the bound of an arc to a broken size is at least 1. With `set_condition` a receiver left
without any arc to one of its broken sizes cannot be completed and does not enter the program.

**Solver (Ruling R16).** On the real program (≈ 4,000 candidate routes) CBC cannot close the full program
in reasonable time (Task 7 report). Two phases: (1) the LP relaxation of the full program; its objective is
a valid upper bound (`lp_bound`). (2) The narrowed integer program: only the routes open in the LP (y_LP >
1e-6) and, with the set condition, only the receivers open in the LP (z_LP > 1e-6); the role variables of
the remaining stores stay in place. CBC serial (PuLP 3.3.2's CBC 2.10.3; `threads` is not given, Block
transfer's lesson), `CBC_OPTIONS`, `gapRel = GAP_REL`, node limit `NODE_LIMIT`, no time limit (the same
input gives the same plan). Narrowing may miss the optimum; `gap = (bound − objective) ÷ |bound|` bounds the
loss. `bound` is `lp_bound` without the set condition; with it the LP is loose (complete or nothing), so the
cut root-node bound of the full program is computed too (Rulings R18, R19; CBC defaults, node limit 0) and
`bound = min(lp_bound, root_bound)`. If the root finds a better integer solution of the full program than
the narrowed program, the plan is that one (`source = "root"`, else `"narrowed"`). Status "optimal" (within
gapRel in the narrowed program), "node_limit" (the best solution at the node limit), "infeasible" (no
integer solution: the empty plan).

**Order.** The program's cells, arcs, routes and receivers are built in canonical order
(`ordering.sort_tuples`; the Turkish edition sorts the id tuples as text): the arc index names the
variables (`x<i>`, `u<i>`, `w<i>`; `y<j>`, `z<j>`, `role<j>` by the canonical route, receiver and store
order), PuLP passes the variables to CBC sorted by name, and the column order steers CBC's search. The
variable prefixes keep the Turkish edition's name order (`role` sorts before `u` as `rol` does); the
constraint names only name rows (CBC reads them renamed, in the order they were added).
"""

import math
import os
import re
import tempfile
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import pulp

from broken_sizes import constants, eligibility, ordering, plan
from broken_sizes.constants import CostPackage
from broken_sizes.source import DecisionInput

_DEMAND_COLUMNS = ["store_id", "product_id", "mu_full", "mu_markdown", "price_full", "price_markdown"]
_ORDERS = (1, 2, 3, 4, 5)
PROBLEM_NAME = "broken_sizes"

# PuLP's solution status: `solve()` returns Optimal also for CBC stopping at the node limit with a
# feasible solution; `sol_status` carries the proof (Block transfer's `solvers.mip`).
_STATUSES = {pulp.LpSolutionOptimal: "optimal", pulp.LpSolutionIntegerFeasible: "node_limit"}
_LP_THRESHOLD = 1e-6        # a route / receiver counted open in the LP relaxation (R16)
# The CBC 2.10.3 PuLP carries (`PULP_CBC_CMD`'s binary); `PULP_CBC_CMD` warns about PuLP 4.0, so the same
# binary is called through `COIN_CMD`.
_CBC = pulp.PULP_CBC_CMD.pulp_cbc_path
# Canonical keys of the program's tuples (module note "Order")
_CELL = ordering.tuple_key("store_id", "option_id", None)            # (store, option, size)
_PAIR = ordering.tuple_key("store_id", "option_id")                  # (store, option)
_ROUTE = ordering.tuple_key("store_id", "store_id")                  # (donor, receiver)
_OPTION_STORE = ordering.tuple_key("option_id", "store_id")          # (option, store)


def _tail(mu: float, n: int) -> np.ndarray:
    """P(D ≥ k), k = 1…n, D ~ Poisson(mu) (probabilities in log space, a cumulative sum: non-increasing in k)."""
    if mu == 0.0:
        return np.zeros(n)
    i = np.arange(n)
    log_fact = np.concatenate([[0.0], np.cumsum(np.log(np.arange(1, n)))]) if n > 0 else np.zeros(0)
    prob = np.exp(-mu + i * math.log(mu) - log_fact)
    return np.clip(1.0 - np.cumsum(prob), 0.0, 1.0)


def marginal_values(mu_full: float, mu_markdown: float, price_full: float, price_markdown: float,
                    salvage_try: float, n_max: int) -> np.ndarray:
    """The expected value v(k) of the k-th unit in a cell for k = 1…n_max (module note; index k − 1)."""
    if not (np.isfinite(mu_full) and np.isfinite(mu_markdown) and mu_full >= 0 and mu_markdown >= 0):
        raise ValueError(f"demand must be a finite non-negative number: mu_full {mu_full}, mu_markdown {mu_markdown}")
    if n_max < 0:
        raise ValueError(f"negative n_max: {n_max}")
    s1 = _tail(float(mu_full), int(n_max))
    s12 = _tail(float(mu_full) + float(mu_markdown), int(n_max))
    # v = pf·S1 + pm·(S12 − S1) + st·(1 − S12), in this order so that it stays decreasing in floating point
    return salvage_try + (price_full - price_markdown) * s1 + (price_markdown - salvage_try) * s12


def last_bound(log: str) -> float | None:
    """The best bound (maximisation, TRY) from a CBC 2.10.3 log: the `Upper bound:` line if a gap is left,
    the objective itself at a proven optimum (a copy of Block transfer's `solvers.mip.last_bound`; that
    case is read-only here)."""
    upper = re.search(r"^Upper bound:\s+(\S+)", log, re.MULTILINE)
    if upper:
        return float(upper.group(1))
    if re.search(r"^Result - Optimal solution found\s*$", log, re.MULTILINE):
        objective = re.search(r"^Objective value:\s+(\S+)", log, re.MULTILINE)
        if objective:
            return float(objective.group(1))
    return None


class _Values:
    """Marginal values per cell (store, option, size); reads demand and price once."""

    def __init__(self, g: DecisionInput, demand: pd.DataFrame, salvage_rate: float):
        if not set(_DEMAND_COLUMNS) <= set(demand.columns):
            raise ValueError(f"the demand columns must be {_DEMAND_COLUMNS}: {list(demand.columns)}")
        if demand.duplicated(["store_id", "product_id"]).any():
            raise ValueError("demand must have one row per (store_id, product_id)")
        self.demand = {(m, u): (a, b, c, d) for m, u, a, b, c, d in demand[_DEMAND_COLUMNS].itertuples(index=False)}
        sku = g.cells.drop_duplicates(["option_id", "size_order"]).set_index(["option_id", "size_order"])
        self.product = sku.product_id.to_dict()
        self.list_price = sku.list_price.astype(float).to_dict()
        self.cost = sku.cost_price.astype(float).to_dict()
        self.salvage_rate = float(salvage_rate)
        self._v: dict = {}

    def __call__(self, m: str, o: str, s: int, n: int) -> np.ndarray:
        """v(1…n) (at least n long; cached)."""
        k = (m, o, s)
        v = self._v.get(k)
        if v is None or len(v) < n:
            row = self.demand.get((m, self.product[(o, s)]))
            if row is None:
                raise ValueError(f"demand missing: store {m}, product {self.product[(o, s)]}")
            mf, mm, pf, pm = row
            v = marginal_values(mf, mm, pf, pm, self.salvage_rate * self.list_price[(o, s)], max(n, 1))
            if (np.diff(v) > 1e-9 * max(1.0, abs(pf))).any():
                raise ValueError(f"the marginal value increases ({m}, {o}, {s}): needs price_full ≥ "
                                 "price_markdown ≥ salvage")
            self._v[k] = v
        return v[:n]


def _empty_info(set_condition, donor_broken_only, package, salvage_rate, seconds) -> dict:
    return {"solution": "model", "status": "optimal", "source": "narrowed", "objective": 0.0, "lp_bound": 0.0,
            "gap_lp": 0.0, "root_bound": None, "root_bound_missing": False, "root_objective": None, "bound": 0.0,
            "gap": 0.0, "cbc_bound": 0.0, "cbc_gap": 0.0, "narrowed_status": "optimal", "root_seconds": 0.0,
            "variable_count": 0, "binary_count": 0, "constraint_count": 0, "lp_variable_count": 0,
            "lp_constraint_count": 0, "arc_count": 0, "arcs_narrowed": 0, "candidate_routes": 0,
            "lp_open_routes": 0, "narrowed_routes": 0,
            "build_seconds": seconds, "lp_seconds": 0.0, "mip_seconds": 0.0, "total_seconds": seconds,
            "route_count": 0, "receiver_count": 0, "completed_receivers": [], "set_condition": set_condition,
            "donor_broken_only": donor_broken_only, "salvage_rate": float(salvage_rate),
            "package": {"picking_unit_try": package.picking_unit_try,
                        "carriage_route_try": package.carriage_route_try, "wear_rate": package.wear_rate}}


def solve(g: DecisionInput, demand: pd.DataFrame, salvage_rate: float, package: CostPackage, *,
          set_condition: bool, donor_broken_only: bool, arm: str) -> plan.Plan:
    """One program over all the season's options (module note). `demand` [store_id, product_id, mu_full,
    mu_markdown, price_full, price_markdown] must cover the receiver and donor cells (`ValueError` if not);
    a cell's salvage value is `salvage_rate × list_price`. `info` (R16): status ("optimal" | "node_limit" |
    "infeasible"), source ("narrowed" | "root"), objective (the plan's TRY value, from its moves), lp_bound,
    gap_lp, root_bound, root_objective and root_bound_missing (only with the set condition), bound and gap
    (R18: the full program's best bound and the gap to it), cbc_bound, cbc_gap and narrowed_status (of the
    narrowed program), variable / binary / constraint counts (narrowed; lp_* the full program), arc and
    route counts (candidate_routes all, lp_open_routes open in the LP, narrowed_routes in the narrowed
    program), phase times (build_seconds, lp_seconds, root_seconds, mip_seconds, total_seconds), the plan's
    route and receiver counts, the completed receivers ([option_id, store_id])."""
    t0 = time.perf_counter()
    cand = eligibility.candidates(g)
    receiver_pair = set(zip(cand.store_id[cand.eligible], cand.option_id[cand.eligible]))
    broken_pair = set(zip(cand.store_id[cand.reason != "store"], cand.option_id[cand.reason != "store"]))
    eligible_m = set(g.stores.store_id[g.stores.eligible.astype(bool)])
    stock = g.cells.groupby(["store_id", "option_id", "size_order"]).stock.sum()
    stock = {k: int(a) for k, a in stock.items()}
    value = _Values(g, demand, salvage_rate)

    def unit(o, s):
        return package.picking_unit_try + package.wear_rate * value.cost[(o, s)]

    # receiver cells: (r, o, s) → (s0, gains) (reduction i)
    receiver = {}
    nt = eligibility.need_table(g)
    for r, o, s, n in ordering.sort_tuples(nt.itertuples(index=False, name=None), "store_id", "option_id"):
        if (r, o) not in receiver_pair:
            continue
        s0 = stock.get((r, o, s), 0)
        gain = value(r, o, s, s0 + n)[s0:s0 + n]
        units = int((gain > unit(o, s)).sum())
        if set_condition and s0 == 0:
            units = max(units, 1)
        if units > 0:
            receiver[(r, o, s)] = (s0, gain[:units])
    needed = {(o, s) for _, o, s in receiver}

    # donor cells: (d, o, s) → (s0, losses increasing)
    donor = {}
    for (d, o, s) in sorted(stock, key=_CELL):
        s0 = stock[(d, o, s)]
        if s0 > 0 and d in eligible_m and (o, s) in needed and (not donor_broken_only or (d, o) in broken_pair):
            donor[(d, o, s)] = (s0, value(d, o, s, s0)[::-1])
    donor_os = defaultdict(list)
    for d, o, s in donor:
        donor_os[(o, s)].append(d)

    # arcs (reduction ii)
    arcs = []                                                        # (d, r, o, s, upper bound)
    for (r, o, s), (s0_r, gain) in receiver.items():
        forced = set_condition and s0_r == 0
        for d in donor_os[(o, s)]:
            if d == r:
                continue
            s0_d, loss = donor[(d, o, s)]
            k = min(len(gain), s0_d)
            upper = int((gain[:k] - loss[:k] - unit(o, s) > 0).sum())       # a decreasing difference: a prefix
            if forced:
                upper = max(upper, 1)
            if upper > 0:
                arcs.append((d, r, o, s, upper))
    if set_condition:
        arcs = _completable(arcs, receiver, stock)
    candidate_routes = len({(d, r) for d, r, *_ in arcs})
    build_seconds = time.perf_counter() - t0
    if not arcs:
        return plan.empty(arm, g.season, _empty_info(set_condition, donor_broken_only, package, salvage_rate,
                                                     time.perf_counter() - t0))

    # phase 1 (R16): the LP relaxation of the full program; its objective is a valid upper bound
    t1 = time.perf_counter()
    pr, x_full, y, z, _ = _build(arcs, receiver, donor, stock, unit, package, set_condition)
    pr.solve(pulp.COIN_CMD(path=_CBC, msg=False, mip=False))
    if pr.status != pulp.LpStatusOptimal:                            # the empty plan is feasible in the LP too
        raise RuntimeError(f"the LP relaxation could not be solved: {pulp.LpStatus[pr.status]}")
    lp_bound = float(pulp.value(pr.objective))
    lp_variables, lp_constraints = pr.numVariables(), pr.numConstraints()
    open_routes = {r for r, yr in y.items() if (yr.value() or 0.0) > _LP_THRESHOLD}
    open_receivers = {k for k, zr in z.items() if (zr.value() or 0.0) > _LP_THRESHOLD}
    lp_seconds = time.perf_counter() - t1

    # phase 1b (R18, R19): with the set condition the LP is loose (complete or nothing); the full program's
    # cut root-node bound (CBC defaults, node limit 0). An integer solution found at the root is the full
    # program's and is feasible.
    root_bound, root_seconds, root_moves = None, 0.0, None
    if set_condition:
        t3 = time.perf_counter()
        root_status, root_bound = _cbc(pr, nodes=0, options=(), gap_rel=None)
        if root_status in _STATUSES:
            root_moves = _moves(arcs, x_full, value.product, arm, g.season)
        root_seconds = time.perf_counter() - t3

    # phase 2: the narrowed program (the routes open in the LP; with the set condition the receivers open in it)
    narrowed = [a for a in arcs
                if (a[0], a[1]) in open_routes and (not set_condition or (a[1], a[2]) in open_receivers)]
    if set_condition:
        narrowed = _completable(narrowed, receiver, stock)
    t2 = time.perf_counter()
    if narrowed:
        pr, x, _, _, binaries = _build(narrowed, receiver, donor, stock, unit, package, set_condition)
        sol_status, cbc_bound = _cbc(pr, nodes=constants.NODE_LIMIT, options=constants.CBC_OPTIONS,
                                     gap_rel=constants.GAP_REL)
        status = _STATUSES.get(sol_status, "infeasible")
        variables, constraints = pr.numVariables(), pr.numConstraints()
    else:                                                            # the LP opened no route: the empty plan is best
        status, x, binaries, variables, constraints, cbc_bound = "optimal", [], 0, 0, 0, 0.0
    mip_seconds = time.perf_counter() - t2

    narrowed_status = status
    h = (_moves(narrowed, x, value.product, arm, g.season) if status != "infeasible"
         else plan.empty(arm, g.season, {}).moves)
    objective = _plan_objective(h, stock, value, unit, package)
    cbc_gap = None if cbc_bound is None else _gap(cbc_bound, objective)
    source, root_objective = "narrowed", None
    if root_moves is not None:                                       # R19: if the root's solution is better, it is the plan
        root_objective = _plan_objective(root_moves, stock, value, unit, package)
        if status == "infeasible" or root_objective > objective + 1e-6:
            h, objective, source = root_moves, root_objective, "root"
            if status == "infeasible":
                status = "node_limit"                                # the full program's solution at the node limit
    bound = lp_bound if root_bound is None else min(lp_bound, root_bound)
    gap_lp, gap = (_gap(lp_bound, objective), _gap(bound, objective))

    arrived = h.groupby(["receiver", "option_id", "size_order"]).units.sum().to_dict()
    completed = [[o, r] for o, r in sorted(set(zip(h.option_id, h.receiver)), key=_OPTION_STORE)
                 if all(stock.get((r, o, s), 0) + arrived.get((r, o, s), 0) >= 1 for s in _ORDERS)]
    info = _empty_info(set_condition, donor_broken_only, package, salvage_rate, 0.0)
    info.update({
        "status": status, "source": source, "objective": objective, "lp_bound": lp_bound, "gap_lp": gap_lp,
        "root_bound": root_bound, "root_bound_missing": set_condition and root_bound is None,
        "root_objective": root_objective, "bound": bound, "gap": gap, "cbc_bound": cbc_bound, "cbc_gap": cbc_gap,
        "narrowed_status": narrowed_status,
        "variable_count": variables, "binary_count": binaries, "constraint_count": constraints,
        "lp_variable_count": lp_variables, "lp_constraint_count": lp_constraints, "arc_count": len(arcs),
        "arcs_narrowed": len(narrowed), "candidate_routes": candidate_routes, "lp_open_routes": len(open_routes),
        "narrowed_routes": len({(d, r) for d, r, *_ in narrowed}),
        "route_count": len(set(zip(h.donor, h.receiver))), "receiver_count": len(set(zip(h.option_id, h.receiver))),
        "completed_receivers": completed, "build_seconds": build_seconds, "lp_seconds": lp_seconds,
        "root_seconds": root_seconds, "mip_seconds": mip_seconds, "total_seconds": time.perf_counter() - t0})
    return plan.Plan(arm=arm, season=g.season, moves=h, info=info)


def _gap(bound: float, objective: float) -> float:
    """(bound − objective) ÷ |bound| (0 if the bound is at or below the objective)."""
    return (bound - objective) / max(abs(bound), 1e-9) if bound - objective > 1e-6 else 0.0


def _moves(arcs: list, x: list, product: dict, arm: str, season: str) -> pd.DataFrame:
    """The move table from the solved program's arc values (rounded units > 0; the plan order)."""
    rows = []
    for i, (d, r, o, s, _) in enumerate(arcs):
        n = int(round(x[i].value() or 0.0))
        if n > 0:
            rows.append((o, product[(o, s)], s, d, r, n))
    if not rows:
        return plan.empty(arm, season, {}).moves
    return plan.sort_moves(pd.DataFrame(rows, columns=plan.COLUMNS)
                           .astype({"size_order": "int64", "units": "int64"})).reset_index(drop=True)


def _cbc(pr: pulp.LpProblem, nodes: int, options: tuple, gap_rel: float | None) -> tuple[int, float | None]:
    """Serial CBC (node limit `nodes`, no time limit; CBC's default if `options` and `gap_rel` are empty):
    (PuLP's solution status, the best bound from the CBC log; None if it cannot be read)."""
    handle, log_path = tempfile.mkstemp(prefix="broken_sizes_cbc_", suffix=".log")
    os.close(handle)
    try:
        pr.solve(pulp.COIN_CMD(path=_CBC, msg=False, gapRel=gap_rel, maxNodes=nodes, options=list(options),
                               logPath=log_path))
        with open(log_path, encoding="utf-8", errors="replace") as f:
            return pr.sol_status, last_bound(f.read())
    finally:
        os.remove(log_path)


def _completable(arcs: list, receiver: dict, stock: dict) -> list:
    """Set condition: the arcs of a receiver left without any arc to one of its broken sizes go (it cannot
    be completed, z = 0 is forced)."""
    with_arc = {(r, o, s) for _, r, o, s, _ in arcs}
    cannot = {(r, o) for r, o, _ in receiver
              if any(stock.get((r, o, s), 0) == 0 and (r, o, s) not in with_arc for s in _ORDERS)}
    return [a for a in arcs if (a[1], a[2]) not in cannot]


def _build(arcs: list, receiver: dict, donor: dict, stock: dict, unit, package: CostPackage, set_condition: bool):
    """The program over the arcs (module note): (problem, x list, y {route: variable}, z {(receiver, option):
    variable}, number of binaries)."""
    pr = pulp.LpProblem(PROBLEM_NAME, pulp.LpMaximize)
    x = [pr.add_variable(f"x{i}", 0, ub, cat="Integer") for i, (*_, ub) in enumerate(arcs)]
    inflow, outflow = defaultdict(list), defaultdict(list)           # cell → arc indexes
    for i, (d, r, o, s, _) in enumerate(arcs):
        inflow[(r, o, s)].append(i)
        outflow[(d, o, s)].append(i)
    ub = [a[4] for a in arcs]
    objective = []
    u_count = w_count = 0
    most_in, most_out = defaultdict(int), defaultdict(int)          # (store, option) → most inflow / outflow
    for k, idx in inflow.items():
        _, gain = receiver[k]
        n = min(len(gain), sum(ub[i] for i in idx))
        u = [pr.add_variable(f"u{u_count + j}", 0, 1) for j in range(n)]
        u_count += n
        objective += [(uj, float(gain[j])) for j, uj in enumerate(u)]
        pr += pulp.lpSum(x[i] for i in idx) == pulp.lpSum(u), f"inflow{u_count}"
        most_in[(k[0], k[1])] += n
    for k, idx in outflow.items():
        s0, loss = donor[k]
        n = min(s0, sum(ub[i] for i in idx))
        w = [pr.add_variable(f"w{w_count + j}", 0, 1) for j in range(n)]
        w_count += n
        objective += [(wj, -float(loss[j])) for j, wj in enumerate(w)]
        pr += pulp.lpSum(x[i] for i in idx) == pulp.lpSum(w), f"outflow{w_count}"
        most_out[(k[0], k[1])] += n
    y = {r: pr.add_variable(f"y{j}", cat="Binary")
         for j, r in enumerate(sorted({(d, r) for d, r, *_ in arcs}, key=_ROUTE))}
    for i, (d, r, o, s, _) in enumerate(arcs):
        objective.append((x[i], -unit(o, s)))
        pr += x[i] - ub[i] * y[(d, r)] <= 0, f"route{i}"
    objective += [(yr, -package.carriage_route_try) for yr in y.values()]
    pr += pulp.LpAffineExpression(objective)

    in_mo, out_mo = defaultdict(list), defaultdict(list)
    for (m, o, _), idx in inflow.items():
        in_mo[(m, o)] += idx
    for (m, o, _), idx in outflow.items():
        out_mo[(m, o)] += idx
    binaries = len(y)
    z = {}
    if set_condition:
        for j, (r, o) in enumerate(sorted(in_mo, key=_PAIR)):
            z[(r, o)] = zr = pr.add_variable(f"z{j}", cat="Binary")
            for s in _ORDERS:
                if stock.get((r, o, s), 0) == 0:
                    pr += pulp.lpSum(x[i] for i in inflow[(r, o, s)]) - zr >= 0, f"zbroken{j}_{s}"
            pr += pulp.lpSum(x[i] for i in in_mo[(r, o)]) - most_in[(r, o)] * zr <= 0, f"ztotal{j}"
        binaries += len(z)
    for j, mo in enumerate(sorted(set(in_mo) & set(out_mo), key=_PAIR)):
        role = z.get(mo)
        if role is None:
            role = pr.add_variable(f"role{j}", cat="Binary")
            binaries += 1
            pr += pulp.lpSum(x[i] for i in in_mo[mo]) - most_in[mo] * role <= 0, f"rolein{j}"
        pr += pulp.lpSum(x[i] for i in out_mo[mo]) + most_out[mo] * role <= most_out[mo], f"roleout{j}"
    return pr, x, y, z, binaries


def _plan_objective(h: pd.DataFrame, stock: dict, value: _Values, unit, package: CostPackage) -> float:
    """The plan's objective value from its moves (independent of the program's increment variables): Σ cell
    [V(final) − V(initial)] − per-unit cost × units − carriage × distinct routes; V(f) = Σ_{k ≤ f} v(k)."""
    change = defaultdict(int)
    cost = 0.0
    for o, s, d, r, n in h[["option_id", "size_order", "donor", "receiver", "units"]].itertuples(index=False):
        change[(r, o, s)] += n
        change[(d, o, s)] -= n
        cost += unit(o, s) * n
    total = 0.0
    for (m, o, s), dd in change.items():
        s0 = stock.get((m, o, s), 0)
        v = value(m, o, s, max(s0, s0 + dd))
        total += float(v[:s0 + dd].sum() - v[:s0].sum())
    return total - cost - package.carriage_route_try * len(set(zip(h.donor, h.receiver)))
