from dataclasses import replace

import pandas as pd
import pulp
import pytest

from block_transfer import ordering
from block_transfer.core.parameters import Parameters
from block_transfer.solvers import greedy, mip

P = replace(Parameters(), route_fixed_cost_try=0.0, min_route_units=1)


def candidate(donor, receiver, option, units, w):
    return dict(donor=donor, receiver=receiver, option_id=option, units=units, w=w)


def test_optimal_status_and_objective():
    df = pd.DataFrame([
        candidate("SA", "SB", "OPT1", 12, 500.0),
        candidate("SA", "SC", "OPT1", 12, 100.0),
        candidate("SA", "SC", "OPT2", 8, 600.0),
    ])
    plan = mip.solve(df, {"SB": 100, "SC": 100}, P)
    assert plan.status == "optimal"
    assert plan.moves.w.sum() == pytest.approx(1100.0)
    assert plan.objective == pytest.approx(1100.0)            # route fixed cost 0


def test_objective_subtracts_the_route_fixed_cost():
    p = replace(P, route_fixed_cost_try=100.0)
    df = pd.DataFrame([candidate("A", "J", "O1", 6, 500.0)])
    assert mip.solve(df, {"J": 100}, p).objective == pytest.approx(400.0)


# An example that needs branching: 8 blocks × 3 receivers (generalised assignment).
# The score is nearly proportional to the units (≈ 10 TRY/unit), capacity 29: the LP
# relaxation stays fractional and CBC cannot prove it at the root. A knapsack with
# three candidates does not do: CBC solves it at the root with cuts and the node
# limit never binds.
GAP_BLOCKS = [  # (units, score per receiver J0, J1, J2)
    (6, (62, 62, 66)), (10, (105, 105, 104)), (24, (241, 243, 247)),
    (25, (257, 259, 256)), (22, (228, 229, 225)), (6, (61, 66, 68)),
    (15, (157, 157, 159)), (10, (109, 103, 104)),
]


def gap_example():
    df = pd.DataFrame([
        candidate(f"V{b}", f"J{j}", f"O{b}", units, float(w))
        for b, (units, scores) in enumerate(GAP_BLOCKS)
        for j, w in enumerate(scores)
    ])
    return df, {"J0": 29, "J1": 29, "J2": 29}


def test_status_limit_at_the_node_limit():
    """PuLP returns LpStatusOptimal when it stops at a limit too; the status is read
    from sol_status.

    At a node limit of 1 CBC stops with a feasible solution (no proof) → "limit".
    Never "optimal"."""
    df, capacity = gap_example()
    plan = mip.solve(df, capacity, replace(P, mip_node_limit=1))
    assert plan.status == "limit"
    assert len(plan.moves) > 0 and plan.objective is not None
    # feasible: a block goes to one destination, capacity is not exceeded
    assert not plan.moves.duplicated(["donor", "option_id"]).any()
    assert (plan.moves.groupby("receiver").units.sum() <= 29).all()


def test_same_input_same_plan():
    df, capacity = gap_example()
    p = replace(P, mip_node_limit=1)
    a = mip.solve(df, capacity, p)
    b = mip.solve(df, capacity, p)
    pd.testing.assert_frame_equal(a.moves, b.moves)
    assert (a.status, a.objective) == (b.status, b.objective)


def test_mip_beats_greedy_at_capacity():
    # j's gap is 10: greedy takes the 10 units with w=10 (total 10);
    # the MIP takes the two blocks of 6 + 4 units (total 15)
    df = pd.DataFrame([
        candidate("A", "J", "O1", 10, 10.0),
        candidate("B", "J", "O2", 6, 8.0),
        candidate("C", "J", "O3", 4, 7.0),
    ])
    capacity = {"J": 10}
    assert greedy.solve(df, capacity, P).moves.w.sum() == pytest.approx(10.0)
    assert mip.solve(df, capacity, P).moves.w.sum() == pytest.approx(15.0)


def test_mip_combines_small_blocks_at_the_minimum_shipment():
    # A block's units are the donor's stock: (A,O2) is 3 in both candidates.
    # Greedy: O1→J (50), then O2→K (12 > 10) → the post-filter cancels both routes
    # (J: 4 < 6, K: 3 < 6) → total 0.
    # MIP: combines O1 and O2 at J (7 units ≥ 6) → 60.
    p = replace(P, min_route_units=6)
    df = pd.DataFrame([
        candidate("A", "J", "O1", 4, 50.0),
        candidate("A", "J", "O2", 3, 10.0),
        candidate("A", "K", "O2", 3, 12.0),
    ])
    capacity = {"J": 100, "K": 100}
    assert greedy.solve(df, capacity, p).moves.w.sum() == pytest.approx(0.0)
    m = mip.solve(df, capacity, p)
    assert m.moves.w.sum() == pytest.approx(60.0)


def test_route_fixed_cost_deters_a_small_gain():
    p = replace(P, route_fixed_cost_try=1000.0)
    df = pd.DataFrame([candidate("A", "J", "O1", 6, 500.0)])
    assert len(mip.solve(df, {"J": 100}, p).moves) == 0
    p2 = replace(P, route_fixed_cost_try=100.0)
    assert len(mip.solve(df, {"J": 100}, p2).moves) == 1


def test_empty_candidates_empty_plan():
    from block_transfer.solvers.plan import empty_moves
    plan = mip.solve(empty_moves(), {}, P)
    assert plan.status == "optimal" and len(plan.moves) == 0
    assert plan.objective == 0.0


def test_build_returns_the_model_and_variables():
    """The formulation must stay in one place: the report and the solver see the same build."""
    df = pd.DataFrame([
        dict(donor="SA", receiver="SB", option_id="OPT1", units=10, w=500.0),
        dict(donor="SA", receiver="SC", option_id="OPT2", units=8, w=400.0),
    ])
    model, x, y = mip.build(df, {"SB": 100, "SC": 100}, Parameters())
    assert len(x) == 2                                   # one x per candidate
    assert set(y) == {("SA", "SB"), ("SA", "SC")}        # one y per route
    assert len(model.constraints) > 0


def test_empty_capacity_row_for_a_store_category_that_receives_nothing():
    # The Turkish edition's receiver column is a categorical over every store, and
    # pandas yields every category of a single categorical key, so its model has a
    # capacity row for every store: an empty one for a store that receives nothing.
    # The rows come after the block rows, in canonical store order.
    df = pd.DataFrame([
        dict(donor="SA", receiver="SD", option_id="OPT1", units=10, w=500.0),
        dict(donor="SA", receiver="SB", option_id="OPT2", units=8, w=400.0),
    ])
    stores = ["SA", "SB", "SC", "SD", "ONL"]
    for column in ("donor", "receiver"):
        df[column] = pd.Categorical(df[column], categories=stores)
    capacity = {"SA": 0, "SB": 100, "SC": 7, "SD": 50}
    model, x, y = mip.build(df, capacity, Parameters())
    rows = list(model.constraints.values())
    blocks = 2                                           # (SA, OPT1), (SA, OPT2)
    capacity_rows = rows[blocks:blocks + len(stores)]
    # SA, SB, SC, SD, ONL: SA, SC and ONL receive nothing → empty rows, kept
    assert [len(c) for c in capacity_rows] == [0, 1, 0, 1, 0]
    assert [-c.constant for c in capacity_rows] == [0, 100, 7, 50, 0]
    # the receivers present, in canonical order
    assert [list(c.keys())[0].name for c in capacity_rows if len(c)] == ["x_1", "x_0"]
    # without categories only the receivers present get a row
    plain = df.astype({"donor": object, "receiver": object})
    model2, _, _ = mip.build(plain, capacity, Parameters())
    rows2 = list(model2.constraints.values())
    assert len(rows2) == len(rows) - 3
    assert all(len(c) for c in rows2)


def test_y_names_sort_in_canonical_store_order():
    # PuLP writes the columns sorted by variable name; the store ids are fixed width,
    # so y_<donor>_<receiver> sorts in canonical (donor, receiver) order.
    df = pd.DataFrame([
        dict(donor="S010", receiver="S002", option_id="OPT1", units=10, w=500.0),
        dict(donor="S002", receiver="S010", option_id="OPT2", units=8, w=400.0),
        dict(donor="S002", receiver="S003", option_id="OPT3", units=8, w=300.0),
    ])
    model, x, y = mip.build(df, {"S002": 100, "S003": 100, "S010": 100}, Parameters())
    names = [v.name for v in model.variables() if v.name.startswith("y_")]
    routes = sorted(y, key=lambda r: ordering.row_key(["donor", "receiver"], r))
    assert names == [f"y_{a}_{b}" for a, b in routes]
    assert list(y) == routes                             # y is built in canonical order too


def test_cbc_called_serial_with_gap_and_limits(monkeypatch):
    """threads=0 (serial), gapRel = p.mip_gap_rel, maxNodes = p.mip_node_limit. threads=1
    opens the parallel code path in CBC 2.10.3: hangs and crashes were seen on the same input."""
    seen = {}
    original = pulp.PULP_CBC_CMD

    def capture(**kwargs):
        seen.update(kwargs)
        return original(**kwargs)

    monkeypatch.setattr(pulp, "PULP_CBC_CMD", capture)
    df, capacity = gap_example()
    mip.solve(df, capacity, replace(P, mip_node_limit=7, mip_time_limit_s=60,
                                    mip_gap_rel=0.025))
    assert seen["threads"] == 0
    assert seen["maxNodes"] == 7
    assert seen["timeLimit"] == 60
    assert seen["gapRel"] == 0.025          # stopping rule: relative gap


def test_no_solution_status_error_and_empty_plan(monkeypatch):
    """If no integer solution is found within the time limit, CBC's variable values
    come from the LP relaxation: not a plan. Status "error", no moves."""
    original = pulp.LpProblem.solve

    def no_solution(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        self.sol_status = pulp.LpSolutionNoSolutionFound
        return result

    monkeypatch.setattr(pulp.LpProblem, "solve", no_solution)
    df, capacity = gap_example()
    plan = mip.solve(df, capacity, P)
    assert plan.status == "error"
    assert plan.objective is None
    assert len(plan.moves) == 0


# The last block of a CBC 2.10.3 log (shortened from real runs; a maximisation model).
LOG_WITHIN_TOLERANCE = """\
Cbc0011I Exiting as integer gap of 165097.16 less than 1e-10 or 0.5%
Cbc0001I Search completed - best objective -38904608.50914287, took 9546 iterations and 7 nodes (24.44 seconds)

Result - Optimal solution found (within gap tolerance)

Objective value:                38904608.50914287
Upper bound:                    39069705.674
Gap:                            -0.00
Enumerated nodes:               7
Total iterations:               9546
"""

LOG_NODE_LIMIT = """\
Cbc0003I Exiting on maximum nodes
Cbc0005I Partial search - best objective -828 (best possible -851.45534), took 1627 iterations and 1 nodes (0.10 seconds)

Result - Stopped on node limit

Objective value:                828.00000000
Upper bound:                    851.455
Gap:                            -0.03
Enumerated nodes:               1
Total iterations:               1627
"""

LOG_PROVEN_OPTIMUM = """\
Cbc0001I Search completed - best objective -828, took 2121 iterations and 8 nodes (0.13 seconds)

Result - Optimal solution found

Objective value:                828.00000000
Enumerated nodes:               8
Total iterations:               2121
"""


@pytest.mark.parametrize("log, expected", [
    (LOG_WITHIN_TOLERANCE, 39069705.674),
    (LOG_NODE_LIMIT, 851.455),
    (LOG_PROVEN_OPTIMUM, 828.0),        # full proof: bound = objective, CBC does not write it
    ("broken log", None),
], ids=["within_tolerance", "node_limit", "proven_optimum", "broken"])
def test_last_bound_read_from_the_log(log, expected):
    bound = mip.last_bound(log)
    if expected is None:
        assert bound is None
    else:
        assert bound == pytest.approx(expected)


def test_plan_carries_the_bound():
    df, capacity = gap_example()
    at_limit = mip.solve(df, capacity, replace(P, mip_node_limit=1))
    assert at_limit.status == "limit"
    assert at_limit.bound is not None and at_limit.bound >= at_limit.objective
    full = mip.solve(df, capacity, replace(P, mip_gap_rel=0.0))
    assert full.status == "optimal"
    assert full.bound == pytest.approx(full.objective)
