import pandas as pd

from block_transfer.core.parameters import Parameters
from block_transfer.solvers import greedy

P = Parameters()  # min_route_units=6


def candidate(donor, receiver, option, units, w):
    return dict(donor=donor, receiver=receiver, option_id=option, units=units, w=w)


def test_order_single_destination_and_stops_at_negative():
    df = pd.DataFrame([
        candidate("SA", "SB", "OPT1", 12, 500.0),
        candidate("SA", "SC", "OPT1", 12, 100.0),   # the same block, one destination → dropped
        candidate("SA", "SC", "OPT2", 8, 600.0),
        candidate("SB", "SC", "OPT3", 7, -50.0),    # w ≤ 0 → not taken
    ])
    plan = greedy.solve(df, {"SB": 1000, "SC": 1000}, P)
    assert plan.status == "heuristic"      # greedy claims no proof
    triples = set(zip(plan.moves.donor, plan.moves.receiver, plan.moves.option_id))
    assert triples == {("SA", "SB", "OPT1"), ("SA", "SC", "OPT2")}


def test_capacity_is_not_exceeded():
    df = pd.DataFrame([
        candidate("SA", "SB", "OPT1", 10, 500.0),
        candidate("SC", "SB", "OPT2", 8, 400.0),    # gap 12−10=2 < 8 → skipped
        candidate("SC", "SD", "OPT2", 8, 300.0),    # goes to SD
    ])
    plan = greedy.solve(df, {"SB": 12, "SD": 100}, P)
    pairs = set(zip(plan.moves.donor, plan.moves.receiver))
    assert pairs == {("SA", "SB"), ("SC", "SD")}


def test_minimum_shipment_route_post_filter():
    # Route SA→SB totals 4 < 6 → route cancelled; SA→SC 7 ≥ 6 → stays
    df = pd.DataFrame([
        candidate("SA", "SB", "OPT1", 4, 900.0),
        candidate("SA", "SC", "OPT2", 7, 100.0),
    ])
    plan = greedy.solve(df, {"SB": 100, "SC": 100}, P)
    assert set(plan.moves.receiver) == {"SC"}
    # The counter is tested here too: two candidates were selected and one cut by the
    # post-filter. `report.py` prints this value in the article's step table, so if
    # its non-zero form were not tested a published number would go untested.
    assert plan.counters["selected"] == 2
    assert plan.counters["min_route_cut"] == 1


def test_counters_right_and_adding_up():
    # 4 candidates with a positive score: 1 block, 1 capacity, 2 selected — all non-zero.
    df = pd.DataFrame([
        candidate("SA", "SB", "OPT1", 10, 900.0),   # selected, closes the (SA, OPT1) block
        candidate("SA", "SC", "OPT1", 10, 800.0),   # the same block → skipped
        candidate("SD", "SE", "OPT2", 10, 700.0),   # SE's gap 5 < 10 → skipped
        candidate("SF", "SG", "OPT3", 6, 600.0),    # selected
    ])
    plan = greedy.solve(df, {"SB": 100, "SC": 100, "SE": 5, "SG": 100}, P)
    assert plan.counters == {
        "positive": 4,
        "block": 1,
        "capacity": 1,
        "selected": 2,
        "min_route_cut": 0,
    }
    c = plan.counters
    assert c["positive"] == c["block"] + c["capacity"] + c["selected"]


def test_deterministic_equal_score():
    df = pd.DataFrame([
        candidate("SB", "SC", "OPT2", 6, 100.0),
        candidate("SA", "SC", "OPT1", 6, 100.0),
    ])
    p1 = greedy.solve(df, {"SC": 100}, P)
    p2 = greedy.solve(df.iloc[::-1].reset_index(drop=True), {"SC": 100}, P)
    assert p1.moves.donor.tolist() == p2.moves.donor.tolist() == ["SA", "SB"]


def test_ties_break_in_canonical_order_not_text_order():
    # English option ids sort differently from the Turkish ones as text: the Turkish
    # MDL0001-IND sorts before MDL0001-YSL, whose English is MDL0001-GRN ("GRN" < "IND"
    # as text). The tie in w must break in canonical (Turkish) order: IND first. With
    # one receiver of capacity 6 only the first one fits, so the order decides the plan.
    df = pd.DataFrame([
        candidate("SA", "SC", "MDL0001-GRN", 6, 100.0),
        candidate("SA", "SC", "MDL0001-IND", 6, 100.0),
    ])
    for frame in (df, df.iloc[::-1].reset_index(drop=True)):
        plan = greedy.solve(frame, {"SC": 6}, P)
        assert plan.moves.option_id.tolist() == ["MDL0001-IND"]
        assert plan.counters["capacity"] == 1


def test_objective_is_the_mip_objective_measure():
    # Greedy's objective is the MIP's objective function evaluated on the greedy plan:
    # Σw − route fixed cost × open routes. Two routes (SA→SB, SA→SC): 1100 − 2 × 500.
    df = pd.DataFrame([
        candidate("SA", "SB", "OPT1", 12, 500.0),
        candidate("SA", "SC", "OPT2", 8, 600.0),
    ])
    plan = greedy.solve(df, {"SB": 100, "SC": 100}, P)
    assert plan.objective == 100.0
