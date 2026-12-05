"""`model`: marginal values and the season program (R10, R19, R21). Tested on small hand-built
`DecisionInput`s; the tests marked `data` solve the AW24 and SS25 programs on the published v4 (path 0).

World: size ratio 1-2-2-1-1, list price 100 TRY (full 100, markdown 70, salvage rate 0.2 → 20 TRY), cost
price 40 TRY. Test package: picking 5 TRY, wear 5% (7 TRY a unit), carriage 40 TRY a route. Demand
(mu_full, mu_markdown) is given per store × option and spread over the cells by a size multiplier.

Ported from the Turkish `vakalar/kiriklik/tests/test_model.py`: the same worlds, numbers and assertions.
Added here: `test_plan_invariant_under_english_ids` (the program is built in canonical order through
`broken_sizes.ordering`, so ids whose English text order differs from the canonical order give the same
plan and the same objective)."""

import ast
import itertools
import math
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pulp
import pytest

from broken_sizes import constants, eligibility, forecast, model, ordering, plan, source
from broken_sizes.constants import CostPackage

DECISION = date(2024, 12, 9)
LIST, COST, PRICE_FULL, PRICE_MARKDOWN, SALVAGE = 100.0, 40.0, 100.0, 70.0, 0.2
PACKAGE = CostPackage(5.0, 40.0, 0.05)
UNIT = PACKAGE.picking_unit_try + PACKAGE.wear_rate * COST          # 7 TRY
SIZE_MULTIPLIER = (0.6, 1.0, 1.0, 0.8, 0.5)
CACHE = Path(__file__).resolve().parents[1] / "output" / "learning"


def _world(stocks: dict, stores: dict | None = None) -> source.DecisionInput:
    """`stocks`: {(store, option): the five sizes' stock}; DC stock and open orders 0 (every size
    unfillable). `stores`: {store: eligible} (all eligible if not given)."""
    rows = [(m, o, i + 1, s, 0, 0) for (m, o), st in stocks.items() for i, s in enumerate(st)]
    cells = pd.DataFrame(rows, columns=["store_id", "option_id", "size_order", "stock", "dc_stock", "open_orders"])
    cells["product_id"] = cells.option_id + "-" + cells.size_order.astype(str)
    cells["list_price"], cells["cost_price"] = LIST, COST
    if stores is None:
        stores = {m: True for m in cells.store_id.unique()}
    store = pd.DataFrame({"store_id": list(stores), "name": list(stores), "city": "X", "region": "Y",
                          "type": "Mall", "eligible": list(stores.values())})
    opt = pd.DataFrame({"option_id": sorted(cells.option_id.unique())})
    opt["launch_date"] = pd.Timestamp("2024-08-19")
    return source.DecisionInput(season="AW24", decision=DECISION, markdown=date(2025, 1, 2), exit=date(2025, 2, 24),
                                cells=cells, sales=pd.DataFrame(), in_stock=pd.DataFrame(), stores=store,
                                options=opt, calendar=pd.DataFrame(), promotions=pd.DataFrame())


def _demand(g, mu: dict) -> pd.DataFrame:
    """`mu`: {(store, option) or (store, option, size_order): (mu_full, mu_markdown)} (the size key first);
    a pair not given (0.2, 0.2). The size multiplier applies to every cell. All cells."""
    h = g.cells
    c = np.asarray(SIZE_MULTIPLIER)[h.size_order.to_numpy() - 1]
    m_ = [mu.get((m, o, s), mu.get((m, o), (0.2, 0.2)))
          for m, o, s in zip(h.store_id, h.option_id, h.size_order)]
    mf, mm = np.array([a for a, _ in m_]), np.array([b for _, b in m_])
    return pd.DataFrame({"store_id": h.store_id, "product_id": h.product_id, "mu_full": mf * c,
                         "mu_markdown": mm * c, "price_full": PRICE_FULL,
                         "price_markdown": PRICE_MARKDOWN})[forecast.COLUMNS]


def _solve(g, demand, set_condition=False, donor_broken_only=False, package=PACKAGE):
    return model.solve(g, demand, SALVAGE, package, set_condition=set_condition,
                       donor_broken_only=donor_broken_only, arm="opt_set" if set_condition else "opt")


# ---------------------------------------------------------------- independent valuation

def _total_value(t, f: int) -> float:
    """The expected value of a cell's stock of f units, Σ_{k ≤ f} v(k)."""
    if f <= 0:
        return 0.0
    return float(model.marginal_values(t.mu_full, t.mu_markdown, t.price_full, t.price_markdown,
                                       SALVAGE * LIST, f).sum())


class _Valuer:
    """The plan's objective from its move list, independent of the program: Σ cell [V(final) − V(initial)]
    − per-unit cost × units − carriage × distinct routes."""

    def __init__(self, g, demand, package=PACKAGE):
        self.stock = {(m, o, s): int(a) for m, o, s, a in
                      g.cells[["store_id", "option_id", "size_order", "stock"]].itertuples(index=False)}
        self.product = dict(zip(zip(g.cells.option_id, g.cells.size_order), g.cells.product_id))
        self.t = demand.set_index(["store_id", "product_id"])
        self.package = package
        self._v = {}

    def V(self, m, o, s, f):
        k = (m, o, s, f)
        if k not in self._v:
            self._v[k] = _total_value(self.t.loc[(m, self.product[(o, s)])], f)
        return self._v[k]

    def cell_change(self, change: dict) -> float:
        return sum(self.V(m, o, s, self.stock[(m, o, s)] + d) - self.V(m, o, s, self.stock[(m, o, s)])
                   for (m, o, s), d in change.items() if d)

    def objective(self, moves) -> float:
        change = {}
        for o, s, d, r, n in moves[["option_id", "size_order", "donor", "receiver", "units"]].itertuples(
                index=False):
            change[(r, o, s)] = change.get((r, o, s), 0) + n
            change[(d, o, s)] = change.get((d, o, s), 0) - n
        unit = self.package.picking_unit_try + self.package.wear_rate * COST
        routes = len(set(zip(moves.donor, moves.receiver)))
        return self.cell_change(change) - unit * moves.units.sum() - self.package.carriage_route_try * routes


def _brute_force(g, demand, set_condition, donor_broken_only) -> float:
    """The best objective by enumerating every integer plan (R21's constraints, written independently of
    the program).

    The feasible move vectors are enumerated per option (the options are linked only by route carriage),
    then every combination is joined, carriage paid over the distinct routes."""
    d = _Valuer(g, demand)
    cand = eligibility.candidates(g)
    receiver = set(map(tuple, cand.loc[cand.eligible, ["store_id", "option_id"]].to_numpy()))
    broken = set(map(tuple, cand.loc[cand.reason != "store", ["store_id", "option_id"]].to_numpy()))
    eligible_m = set(g.stores.store_id[g.stores.eligible])
    nt = eligibility.need_table(g)
    need = {(m, o, s): n for m, o, s, n in nt.itertuples(index=False) if (m, o) in receiver}
    choices = []
    for o in sorted(g.cells.option_id.unique()):
        arcs = [(v, a, s, min(st, n)) for (a, o2, s), n in sorted(need.items()) if o2 == o
                for (v, o3, s3), st in sorted(d.stock.items())
                if o3 == o and s3 == s and st > 0 and v != a and v in eligible_m
                and (not donor_broken_only or (v, o) in broken)]
        feasible = []
        for x in itertools.product(*[range(ub + 1) for *_, ub in arcs]):
            inflow, outflow = {}, {}
            for (v, a, s, _), n in zip(arcs, x):
                inflow[(a, s)] = inflow.get((a, s), 0) + n
                outflow[(v, s)] = outflow.get((v, s), 0) + n
            if any(n > need[(a, o, s)] for (a, s), n in inflow.items()):
                continue
            if any(n > d.stock[(v, o, s)] for (v, s), n in outflow.items()):
                continue
            receivers = {a for (a, s), n in inflow.items() if n}
            if receivers & {v for (v, s), n in outflow.items() if n}:
                continue
            if set_condition and any(inflow.get((a, s), 0) == 0 for a in receivers for s in range(1, 6)
                                     if d.stock[(a, o, s)] == 0):
                continue
            change = {(a, o, s): n for (a, s), n in inflow.items()}
            for (v, s), n in outflow.items():
                change[(v, o, s)] = change.get((v, o, s), 0) - n
            value = d.cell_change(change) - UNIT * sum(x)
            routes = frozenset((v, a) for (v, a, *_), n in zip(arcs, x) if n)
            feasible.append((value, routes))
        choices.append(feasible)
    best = -math.inf
    for combination in itertools.product(*choices):
        routes = frozenset().union(*(r for _, r in combination))
        best = max(best, sum(v for v, _ in combination) - PACKAGE.carriage_route_try * len(routes))
    return best


# ---------------------------------------------------------------- marginal value

def test_marginal_poisson_by_hand():
    v = model.marginal_values(1.0, 0.0, 100.0, 70.0, 0.0, 3)
    assert v.shape == (3,)
    assert v[0] == pytest.approx(100.0 * (1 - math.exp(-1)))
    assert v[1] == pytest.approx(100.0 * (1 - 2 * math.exp(-1)))
    # the second phase and salvage: D1 ~ P(1), D2 ~ P(0.5); v(1) = 100·P(D1≥1) + 70·[P(D≥1) − P(D1≥1)] + 20·P(D=0)
    w = model.marginal_values(1.0, 0.5, 100.0, 70.0, 20.0, 1)
    p1, p12 = 1 - math.exp(-1), 1 - math.exp(-1.5)
    assert w[0] == pytest.approx(100 * p1 + 70 * (p12 - p1) + 20 * (1 - p12))
    assert model.marginal_values(0.0, 0.0, 100.0, 70.0, 20.0, 2).tolist() == [20.0, 20.0]
    assert model.marginal_values(1.0, 1.0, 100.0, 70.0, 20.0, 0).shape == (0,)


def test_marginal_decreasing():
    rng = np.random.default_rng(7)
    for _ in range(50):
        mf, mm = rng.uniform(0, 30, 2)
        pf = rng.uniform(50, 1500)
        pm = pf * rng.uniform(0.3, 1.0)
        st = pm * rng.uniform(0.0, 1.0)
        v = model.marginal_values(mf, mm, pf, pm, st, 120)
        assert (np.diff(v) <= 0).all()
        assert v[0] <= pf + 1e-9 and v[-1] >= st - 1e-9
        assert v[-1] == pytest.approx(st, abs=1e-6)                  # far beyond demand only the salvage
    with pytest.raises(ValueError):
        model.marginal_values(-1.0, 0.0, 100.0, 70.0, 20.0, 3)


# ---------------------------------------------------------------- program

# Two options, three stores, at most 2 units a cell. O1: A (broken 1, 4) and C (broken 2) receiver
# candidates, B a full set. O2: B (broken 2, 3) and C (broken 1) receiver candidates, A a full set.
_BRUTE = {("A", "O1"): (0, 2, 2, 0, 1), ("B", "O1"): (1, 1, 2, 1, 1), ("C", "O1"): (2, 0, 1, 2, 1),
          ("A", "O2"): (1, 2, 1, 1, 1), ("B", "O2"): (1, 0, 0, 1, 1), ("C", "O2"): (0, 1, 2, 1, 1)}
_BRUTE_MU = {("A", "O1"): (1.6, 0.9), ("B", "O1"): (0.3, 0.3), ("C", "O1"): (0.9, 0.5),
             ("A", "O2"): (0.3, 0.2), ("B", "O2"): (1.4, 0.8), ("C", "O2"): (0.8, 0.4)}


@pytest.mark.parametrize("set_condition,donor_broken_only", [(False, False), (True, True), (False, True)])
def test_same_as_brute_force(set_condition, donor_broken_only):
    g = _world(_BRUTE)
    t = _demand(g, _BRUTE_MU)
    p = _solve(g, t, set_condition, donor_broken_only)
    best = _brute_force(g, t, set_condition, donor_broken_only)
    value = _Valuer(g, t).objective(p.moves)
    assert best > 0 and not p.moves.empty                              # the world is not trivial
    assert value == pytest.approx(p.info["objective"], abs=1e-6)
    assert best * (1 - constants.GAP_REL) - 1e-6 <= value <= best + 1e-6
    assert p.info["status"] == "optimal"
    assert p.info["bound"] >= p.info["objective"] - 1e-6
    # R16: the LP relaxation is a valid upper bound; gap_lp bounds the loss of narrowing
    b = p.info
    assert b["lp_bound"] >= best - 1e-6
    assert b["gap_lp"] == pytest.approx((b["lp_bound"] - b["objective"]) / b["lp_bound"], abs=1e-9)
    assert best - value <= b["gap_lp"] * b["lp_bound"] + 1e-6
    # R18: with the set condition the cut root bound too; bound = min(lp, root), without it bound = lp
    if set_condition:
        assert b["root_bound"] is not None and b["bound"] == min(b["lp_bound"], b["root_bound"])
    else:
        assert b["root_bound"] is None and b["bound"] == b["lp_bound"] and b["gap"] == b["gap_lp"]
    assert b["bound"] >= best - 1e-6
    assert b["gap"] == pytest.approx(max(0.0, b["bound"] - b["objective"]) / b["bound"], abs=1e-9)
    assert b["narrowed_routes"] <= b["candidate_routes"]


def test_brute_force_constraints_bind():
    # the set condition and the donor filter really change the best objective in this world (the
    # comparison is not vacuous)
    g = _world(_BRUTE)
    t = _demand(g, _BRUTE_MU)
    free = _brute_force(g, t, False, False)
    assert _brute_force(g, t, True, True) < free
    assert _brute_force(g, t, False, True) < free


def _single_unit_world(options):
    """A is broken only in size 4 in every option (need 1), B a weak full set: one unit's net gain is
    smaller than the carriage, two units' larger."""
    stock = {}
    for o in options:
        stock[("A", o)] = (1, 2, 2, 0, 1)
        stock[("B", o)] = (1, 2, 2, 1, 1)
    mu = {("A", o): (2.0, 1.0) for o in options} | {("B", o): (0.05, 0.05) for o in options}
    return _world(stock), mu


def test_shared_route_paid_once():
    g1, mu1 = _single_unit_world(["O1"])
    t1 = _demand(g1, mu1)
    d = _Valuer(g1, t1)
    net = d.cell_change({("A", "O1", 4): 1, ("B", "O1", 4): -1}) - UNIT
    package = CostPackage(PACKAGE.picking_unit_try, 1.5 * net, PACKAGE.wear_rate)     # net < carriage < 2·net
    assert _solve(g1, t1, package=package).moves.empty                                # one option does not carry the carriage
    g2, mu2 = _single_unit_world(["O1", "O2"])
    p = _solve(g2, _demand(g2, mu2), package=package)
    h = p.moves
    assert sorted(h.option_id) == ["O1", "O2"] and set(zip(h.donor, h.receiver)) == {("B", "A")}
    assert h.units.tolist() == [1, 1] and p.info["route_count"] == 1
    assert p.info["objective"] == pytest.approx(2 * net - package.carriage_route_try)  # carriage once


def test_set_condition_complete_or_nothing():
    # A broken in 2 and 3; D broken in 3 (it has size 2), no broken donor has size 3 → opt_set leaves A
    # alone, opt moves D's size 2.
    stock = {("A", "O1"): (1, 0, 0, 1, 1), ("D", "O1"): (1, 2, 0, 1, 1)}
    mu = {("A", "O1"): (3.0, 1.0), ("D", "O1"): (0.1, 0.1)}
    g = _world(stock)
    t = _demand(g, mu)
    assert _solve(g, t, True, True).moves.empty
    p = _solve(g, t)
    assert set(zip(p.moves.receiver, p.moves.size_order)) == {("A", 2)}
    # E broken in 1, has size 3 → opt_set completes A: every broken size ≥ 1, every size ≥ 1
    stock[("E", "O1")] = (0, 1, 2, 1, 1)
    mu[("E", "O1")] = (0.1, 0.1)
    g = _world(stock)
    q = _solve(g, _demand(g, mu), True, True)
    arrived = q.moves[q.moves.receiver == "A"].groupby("size_order").units.sum()
    assert arrived.get(2, 0) >= 1 and arrived.get(3, 0) >= 1
    assert q.info["completed_receivers"] == [["O1", "A"]]
    for (o, a), part in q.moves.groupby(["option_id", "receiver"]):           # every receiver is completed
        final = [stock[(a, o)][s - 1] + part.units[part.size_order == s].sum() for s in range(1, 6)]
        assert min(final) >= 1
    # A is weak in size 3: that unit alone is unprofitable (a separate route, a low value). opt takes only
    # size 2; opt_set carries size 3 too on the gain of size 2 (it must complete), or takes nothing.
    mu[("A", "O1", 3)] = (0.05, 0.05)
    g = _world(stock)
    t = _demand(g, mu)
    free = _solve(g, t, False, True).moves
    assert set(zip(free.receiver, free.size_order)) == {("A", 2)}
    q = _solve(g, t, True, True).moves
    assert {2, 3} <= set(q.size_order[q.receiver == "A"])
    assert _Valuer(g, t).objective(q) == pytest.approx(_brute_force(g, t, True, True), rel=constants.GAP_REL)


def test_receiver_takes_nothing_above_ratio():
    # A: 1 in size 2 (ratio 2), size 3 broken; a very strong receiver, a weak donor with plenty of stock:
    # the final stock does not exceed the ratio
    stock = {("A", "O1"): (1, 1, 0, 1, 1), ("B", "O1"): (5, 9, 9, 5, 5)}
    g = _world(stock)
    p = _solve(g, _demand(g, {("A", "O1"): (40.0, 20.0), ("B", "O1"): (0.1, 0.1)}))
    arrived = p.moves.groupby("size_order").units.sum().to_dict()
    assert arrived == {2: 1, 3: 2}
    assert set(p.moves.receiver) == {"A"}


def test_receiver_and_donor_not_same_option():
    # A broken in 1, C broken in 2; only each other holds the other's missing size. A strong in size 1, C in
    # size 2: the swap is profitable alone in both directions, but a store cannot be both receiver and donor
    # in one option.
    g = _world({("A", "O1"): (0, 2, 2, 1, 1), ("C", "O1"): (1, 0, 2, 1, 1)})
    t = _demand(g, {("A", "O1", 1): (3.0, 1.0), ("A", "O1"): (0.1, 0.1),
                    ("C", "O1", 2): (3.0, 1.0), ("C", "O1"): (0.1, 0.1)})
    d = _Valuer(g, t)
    for direction in ({("A", "O1", 1): 1, ("C", "O1", 1): -1}, {("C", "O1", 2): 2, ("A", "O1", 2): -2}):
        assert d.cell_change(direction) - UNIT * abs(sum(v for v in direction.values() if v > 0)) > \
            PACKAGE.carriage_route_try
    p = _solve(g, t)
    h = p.moves
    assert len(h) == 1
    assert not set(zip(h.receiver, h.option_id)) & set(zip(h.donor, h.option_id))
    # the brute force agrees it is the best
    assert _Valuer(g, t).objective(h) == pytest.approx(_brute_force(g, t, False, False), rel=constants.GAP_REL)
    # in different options the same store can receive and give: in O1 A receives and C gives, in O2 C
    # receives and A gives
    stock = {("A", "O1"): (0, 2, 2, 1, 1), ("C", "O1"): (1, 2, 2, 1, 1), ("C", "O2"): (1, 0, 2, 1, 1),
             ("A", "O2"): (1, 2, 2, 1, 1)}
    mu = {("A", "O1"): (3.0, 1.0), ("C", "O1"): (0.1, 0.1), ("C", "O2"): (3.0, 1.0), ("A", "O2"): (0.1, 0.1)}
    g2 = _world(stock)
    q = _solve(g2, _demand(g2, mu)).moves
    assert set(zip(q.option_id, q.donor, q.receiver)) == {("O1", "C", "A"), ("O2", "A", "C")}


def test_model_without_donors_empty():
    # one store: a receiver candidate, no donor
    g = _world({("A", "O1"): (1, 0, 2, 1, 1)})
    p = _solve(g, _demand(g, {}))
    assert p.moves.empty and p.arm == "opt" and p.info["status"] == "optimal" and p.info["objective"] == 0.0
    # the other store is broken in the same size too: no stock of that size
    g = _world({("A", "O1"): (1, 0, 2, 1, 1), ("B", "O1"): (1, 0, 1, 1, 1)})
    assert _solve(g, _demand(g, {}), True, True).moves.empty
    # no broken pair
    g = _world({("A", "O1"): (1, 2, 2, 1, 1), ("B", "O1"): (1, 2, 2, 1, 1)})
    p = _solve(g, _demand(g, {}))
    assert p.moves.empty and p.info["variable_count"] == 0
    # the donor store is not eligible
    g = _world({("A", "O1"): (1, 0, 2, 1, 1), ("B", "O1"): (1, 2, 2, 1, 1)}, {"A": True, "B": False})
    assert _solve(g, _demand(g, {("A", "O1"): (5.0, 2.0)})).moves.empty


def test_plan_and_info():
    g = _world(_BRUTE)
    p = _solve(g, _demand(g, _BRUTE_MU), True, True)
    assert isinstance(p, plan.Plan) and p.season == "AW24" and p.arm == "opt_set"
    assert list(p.moves.columns) == plan.COLUMNS
    assert [t.kind for t in p.moves.dtypes] == ["O", "O", "i", "O", "O", "i"]
    assert (p.moves.product_id == p.moves.option_id + "-" + p.moves.size_order.astype(str)).all()
    for k in ("status", "objective", "lp_bound", "gap_lp", "bound", "gap", "variable_count", "constraint_count",
              "candidate_routes", "narrowed_routes", "build_seconds", "lp_seconds", "root_seconds", "mip_seconds",
              "total_seconds", "root_bound", "cbc_bound", "cbc_gap", "route_count",
              "completed_receivers", "set_condition", "donor_broken_only"):
        assert k in p.info, k
    assert p.info["route_count"] == len(plan.routes(p.moves))
    assert p.info["cbc_gap"] == pytest.approx(0.0, abs=constants.GAP_REL)


def test_increasing_marginal_value_error():
    # R17: if the salvage (20 TRY) is above the markdown price v increases and the increment variables do
    # not fill in order → ValueError
    g = _world({("A", "O1"): (1, 0, 2, 1, 1), ("B", "O1"): (1, 2, 2, 1, 1)})
    t = _demand(g, {("A", "O1"): (0.5, 0.5)}).assign(price_full=10.0, price_markdown=5.0)
    with pytest.raises(ValueError, match="increases"):
        _solve(g, t)


@pytest.mark.parametrize("set_condition", [False, True])
def test_infeasible_empty_plan(monkeypatch, set_condition):
    # if CBC finds no integer solution (nor does the root) the plan is empty, status "infeasible"; the bound
    # falls back to the LP
    monkeypatch.setattr(model, "_cbc", lambda pr, nodes, options, gap_rel: (pulp.LpSolutionNoSolutionFound, None))
    g = _world(_BRUTE)
    p = _solve(g, _demand(g, _BRUTE_MU), set_condition, set_condition)
    b = p.info
    assert p.moves.empty and b["status"] == "infeasible" and b["objective"] == 0.0
    assert b["bound"] == b["lp_bound"] and b["root_bound_missing"] is set_condition


def test_root_solution_is_the_plan_when_better(monkeypatch):
    # if the narrowed program stays without a solution the root's solution of the full program is the plan (R19)
    real = model._cbc

    def fake(pr, nodes, options, gap_rel):
        return real(pr, nodes, options, gap_rel) if nodes == 0 else (pulp.LpSolutionNoSolutionFound, None)

    monkeypatch.setattr(model, "_cbc", fake)
    g = _world(_BRUTE)
    t = _demand(g, _BRUTE_MU)
    p = _solve(g, t, True, True)
    b = p.info
    assert b["source"] == "root" and b["status"] == "node_limit" and b["narrowed_status"] == "infeasible"
    assert not p.moves.empty and b["objective"] == pytest.approx(_Valuer(g, t).objective(p.moves), abs=1e-6)
    assert b["objective"] == b["root_objective"] <= _brute_force(g, t, True, True) + 1e-6
    assert _solve(g, t, True, True).info["source"] in ("root", "narrowed")


@pytest.mark.parametrize("set_condition", [False, True])
def test_same_input_same_plan(set_condition):
    g = _world(_BRUTE)
    t = _demand(g, _BRUTE_MU)
    p, q = _solve(g, t, set_condition, set_condition), _solve(g, t, set_condition, set_condition)
    assert p.identity == q.identity and not p.moves.empty
    assert p.info["objective"] == q.info["objective"]


def test_demand_missing_cell_error():
    g = _world({("A", "O1"): (1, 0, 2, 1, 1), ("B", "O1"): (1, 2, 2, 1, 1)})
    t = _demand(g, {})
    with pytest.raises(ValueError, match="demand"):
        _solve(g, t[t.store_id != "B"])


# ---------------------------------------------------------------- English ids (canonical order)

# Toy id → an English-shaped id with the same canonical order and a different text order: `ONL` sorts
# canonically after every store id but as text before `S…`; the colour codes WHT, ECR keep the toy order
# canonically (as their Turkish codes sort) but reverse it as text
_ENGLISH_IDS = {"A": "S001", "B": "S002", "C": "ONL", "O1": "M1-WHT", "O2": "M1-ECR"}


@pytest.mark.parametrize("set_condition", [False, True])
def test_plan_invariant_under_english_ids(set_condition):
    rename = _ENGLISH_IDS
    for kind, ids in (("store_id", ["A", "B", "C"]), ("option_id", ["O1", "O2"])):
        new = [rename[i] for i in ids]
        assert ordering.sort_values(new, kind) == new and sorted(new) != new
    g = _world(_BRUTE)
    p = _solve(g, _demand(g, _BRUTE_MU), set_condition, set_condition)
    g2 = _world({(rename[m], rename[o]): s for (m, o), s in _BRUTE.items()})
    q = _solve(g2, _demand(g2, {(rename[m], rename[o]): mu for (m, o), mu in _BRUTE_MU.items()}),
               set_condition, set_condition)
    m = p.moves
    expected = m.assign(option_id=m.option_id.map(rename), donor=m.donor.map(rename),
                        receiver=m.receiver.map(rename),
                        product_id=m.option_id.map(rename) + "-" + m.size_order.astype(str))
    assert not m.empty
    pd.testing.assert_frame_equal(q.moves, expected)
    # the same program in the same column order: the same numbers, exactly
    for k in ("status", "source", "objective", "lp_bound", "bound", "gap", "variable_count", "constraint_count",
              "arc_count", "candidate_routes", "narrowed_routes", "route_count"):
        assert q.info[k] == p.info[k], k
    assert q.info["completed_receivers"] == [[rename[o], rename[r]] for o, r in p.info["completed_receivers"]]


def test_model_import_lock():
    forbidden = ("perakende_veri", "retail_lab_data", "initial_allocation", "broken_sizes.referee",
                 "broken_sizes.simulation", "broken_sizes.metrics", "broken_sizes.game", "markdown_calendar")
    tree = ast.parse(Path(model.__file__).read_text(encoding="utf-8"))
    imported = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            imported |= {a.name for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            imported.add(n.module or "")
    assert not [a for a in imported if any(a == f or a.startswith(f + ".") for f in forbidden)]


# ---------------------------------------------------------------- real data

def _data_solution(data_con, season, set_condition):
    g = source.decision_input(data_con, season)
    lt = forecast.learnt(data_con, season, cache=CACHE)
    demand = forecast.horizon_demand(g, lt)
    t0 = time.perf_counter()
    p = model.solve(g, demand, lt.salvage, constants.COST_PACKAGES[constants.DECISION_PACKAGE],
                    set_condition=set_condition, donor_broken_only=set_condition,
                    arm="opt_set" if set_condition else "opt")
    seconds = time.perf_counter() - t0
    h = p.moves
    b = p.info
    print(f"\n{season} {p.arm}: status {b['status']}, source {b['source']}, LP {b['lp_bound']:.1f}, "
          f"objective {b['objective']:.1f}, "
          f"gap_lp {b['gap_lp']:.5f}, root {b['root_bound']}, bound {b['bound']:.1f}, gap {b['gap']:.5f}, "
          f"CBC narrowed bound {b['cbc_bound']} gap {b['cbc_gap']}, routes {b['candidate_routes']}/"
          f"{b['narrowed_routes']}, variables {b['variable_count']}/{b['lp_variable_count']}, "
          f"time {seconds:.1f} s (build {b['build_seconds']:.1f}, LP {b['lp_seconds']:.1f}, "
          f"root {b['root_seconds']:.1f}, MIP {b['mip_seconds']:.1f}); "
          f"moves {len(h)}, units {int(h.units.sum())}, plan routes {b['route_count']}, "
          f"receivers {b['receiver_count']}, completed {len(b['completed_receivers'])}")
    return g, p


def _consistent(g, p, set_condition):
    stock = g.cells.set_index(["store_id", "option_id", "size_order"]).stock
    h = p.moves
    for (m, o, b), units in h.groupby(["donor", "option_id", "size_order"]).units.sum().items():
        assert units <= stock[(m, o, b)]
    arrived = h.groupby(["receiver", "option_id", "size_order"]).units.sum()
    nt = eligibility.need_table(g).set_index(["store_id", "option_id", "size_order"]).need
    for k, units in arrived.items():
        assert units <= nt[k]
    cand = eligibility.candidates(g)
    assert set(zip(h.receiver, h.option_id)) <= set(zip(cand.store_id[cand.eligible], cand.option_id[cand.eligible]))
    assert not set(zip(h.receiver, h.option_id)) & set(zip(h.donor, h.option_id))
    if set_condition:
        broken = set(zip(cand.store_id[cand.reason != "store"], cand.option_id[cand.reason != "store"]))
        assert set(zip(h.donor, h.option_id)) <= broken
        assert len(p.info["completed_receivers"]) == h[["option_id", "receiver"]].drop_duplicates().shape[0]


@pytest.mark.data
@pytest.mark.parametrize("set_condition", [False, True])
def test_opt_aw24_solves(data_con, set_condition):
    g, p = _data_solution(data_con, "AW24", set_condition)
    assert p.info["status"] in ("optimal", "node_limit")          # R16
    assert p.info["gap"] <= 0.05                                   # R18
    _consistent(g, p, set_condition)


@pytest.mark.data
@pytest.mark.parametrize("set_condition", [False, True])
def test_opt_ss25_solves(data_con, set_condition):
    g, p = _data_solution(data_con, "SS25", set_condition)
    assert p.info["status"] in ("optimal", "node_limit")          # R16
    assert p.info["gap"] <= 0.05                                   # R18
    _consistent(g, p, set_condition)
