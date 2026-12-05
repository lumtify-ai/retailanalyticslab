"""`plan` and `rule`: the plan structure and the expert's rule (R20). Tested on hand-built `DecisionInput`s
(one option, five stores); the tests marked `data` check the plan's consistency on the published v4.

World: decision day 2024-12-09, size ratio 1-2-2-1-1. The score comes only from sales: `_world` gives every
store that many units of sales 3 days before the decision (the store's rank = the rank of its sales).

Ported from the Turkish `vakalar/kiriklik/tests/test_kural.py`: the same worlds, numbers and assertions.
Added here: `test_rule_plan_invariant_under_english_ids` (the rule orders through `broken_sizes.ordering`,
so ids whose English text order differs from the canonical order give the same plan)."""

import ast
import json
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from broken_sizes import constants, eligibility, ordering, plan, rule, source

DECISION = date(2024, 12, 9)
COLUMNS = ["option_id", "product_id", "size_order", "donor", "receiver", "units"]


def _pair(store, option, stocks, dc=(0,) * 5, open_orders=(0,) * 5):
    return [(store, option, i + 1, s, d, a) for i, (s, d, a) in enumerate(zip(stocks, dc, open_orders))]


def _world(rows, sales=(), stores=None, launch="2024-08-19") -> source.DecisionInput:
    """`rows`: (store, option, size_order, stock, dc_stock, open_orders). `sales`: (store, option,
    days_before, units), `days_before` how many days before the decision. `stores`: {store: eligible} (all
    eligible if not given)."""
    cells = pd.DataFrame(rows, columns=["store_id", "option_id", "size_order", "stock", "dc_stock", "open_orders"])
    cells["product_id"] = cells.option_id + "-" + cells.size_order.astype(str)
    cells["list_price"], cells["cost_price"] = 100.0, 40.0
    if stores is None:
        stores = {m: True for m in cells.store_id.unique()}
    store = pd.DataFrame({"store_id": list(stores), "name": list(stores), "city": "X", "region": "Y",
                          "type": "Mall", "eligible": list(stores.values())})
    s = pd.DataFrame([(m, f"{o}-3", pd.Timestamp(DECISION) - timedelta(days=days), units, 100.0 * units)
                      for m, o, days, units in sales], columns=["store_id", "product_id", "date", "units", "revenue"])
    opt = pd.DataFrame({"option_id": sorted(cells.option_id.unique())})
    opt["launch_date"] = pd.Timestamp(launch)
    return source.DecisionInput(season="AW24", decision=DECISION, markdown=date(2025, 1, 2), exit=date(2025, 2, 24),
                                cells=cells, sales=s, in_stock=pd.DataFrame(), stores=store, options=opt,
                                calendar=pd.DataFrame(), promotions=pd.DataFrame())


def _sales(**units):
    """{store: units} → a single sales row for O1, 3 days before the decision."""
    return [(m, "O1", 3, a) for m, a in units.items()]


def _moves(p) -> list[tuple]:
    return list(p.moves[["receiver", "donor", "size_order", "units"]].itertuples(index=False, name=None))


# ---------------------------------------------------------------- plan structure

def _sample_plan(arm="rule", season="AW24") -> plan.Plan:
    h = pd.DataFrame({"option_id": ["O1", "O1", "O2"], "product_id": ["O1-2", "O1-4", "O2-2"],
                      "size_order": [2, 4, 2], "donor": ["B", "C", "B"], "receiver": ["A", "A", "A"],
                      "units": [2, 1, 1]})
    return plan.Plan(arm=arm, season=season, moves=h, info={})


def test_plan_identity_independent_of_order():
    p = _sample_plan()
    shuffled = p.moves.iloc[[2, 0, 1]].reset_index(drop=True)
    q = plan.Plan(arm="rule", season="AW24", moves=shuffled, info={"other": 1})
    assert p.identity == q.identity and len(p.identity) == 64
    # the units dtype (int32 / float) does not change the identity
    r = plan.Plan(arm="rule", season="AW24", moves=p.moves.astype({"units": "int32"}), info={})
    assert r.identity == p.identity
    # the arm, the season and the content enter the identity
    assert _sample_plan(arm="rule_28").identity != p.identity
    assert _sample_plan(season="SS25").identity != p.identity
    h = p.moves.copy()
    h.loc[0, "units"] = 3
    assert plan.Plan(arm="rule", season="AW24", moves=h, info={}).identity != p.identity


def test_plan_schema_checked():
    h = _sample_plan().moves
    with pytest.raises(ValueError):
        plan.Plan(arm="rule", season="AW24", moves=h.drop(columns=["product_id"]), info={})
    with pytest.raises(ValueError):
        plan.Plan(arm="rule", season="AW24", moves=h.assign(units=[2, 0, 1]), info={})


def test_plan_key_unique_and_units_integer():
    h = _sample_plan().moves
    twice = pd.concat([h, h.iloc[[0]]], ignore_index=True)          # (O1, A, B, 2) twice
    with pytest.raises(ValueError, match="unique"):
        plan.Plan(arm="rule", season="AW24", moves=twice, info={})
    with pytest.raises(ValueError, match="integer"):
        plan.Plan(arm="rule", season="AW24", moves=h.assign(units=[2.0, 1.5, 1.0]), info={})
    # integer-valued floats are accepted and stored as int64; the plan keeps a defensive copy of its input;
    # the identity is computed once
    given = h.assign(units=[2.0, 1.0, 1.0])
    p = plan.Plan(arm="rule", season="AW24", moves=given, info={})
    assert p.moves.units.dtype == "int64" and p.moves is not given
    given.loc[0, "units"] = 7.0
    assert p.moves.units.tolist() == [2, 1, 1]
    k = p.identity
    p.moves.loc[0, "units"] = 5
    assert p.identity == k == _sample_plan().identity


def test_empty_plan_and_routes():
    b = plan.empty("rule", "AW24", {"note": "x"})
    assert b.moves.empty and list(b.moves.columns) == COLUMNS and b.info == {"note": "x"}
    assert plan.routes(b.moves).empty
    assert plan.empty("rule", "AW24", {}).identity == plan.empty("rule", "AW24", {"a": 1}).identity
    r = plan.routes(_sample_plan().moves)
    assert list(r.columns) == ["donor", "receiver", "units", "option_count"]
    # B → A two options (3 units), C → A one option (1 unit); distinct routes
    assert r.to_dict("records") == [{"donor": "B", "receiver": "A", "units": 3, "option_count": 2},
                                    {"donor": "C", "receiver": "A", "units": 1, "option_count": 1}]
    assert plan.routes(_sample_plan().moves).units.dtype.kind == "i"


# ---------------------------------------------------------------- scores

def test_score_window_edges_and_positive_sales():
    # std: from launch to the decision; 7/14/28: the N days before the decision (the day N days before is
    # inside, the decision day outside)
    rows = (_pair("A", "O1", (1, 0, 2, 1, 1)) + _pair("B", "O1", (1, 0, 2, 1, 1))
            + _pair("C", "O1", (1, 0, 2, 1, 1)))
    sales = [("A", "O1", 7, 5), ("A", "O1", 8, 1),          # day 7 is inside, day 8 outside the 7
             ("B", "O1", 8, 4), ("B", "O1", 14, 1),
             ("C", "O1", 29, 9), ("C", "O1", 3, -4)]        # a return is negative: not counted; day 29 is outside the 28
    g = _world(rows, sales)

    def score(window):
        return rule.scores(g, window).set_index("store_id").score.to_dict()

    assert score((7,)) == {"A": 3.0, "B": 1.5, "C": 1.5}     # A: 5; B and C: 0 (average rank of the tie)
    assert score((14,)) == {"A": 3.0, "B": 2.0, "C": 1.0}    # A: 6, B: 5, C: 0
    assert score((28,)) == {"A": 3.0, "B": 2.0, "C": 1.0}    # C's sale on day 29 is not in the 28
    assert score(("std",)) == {"A": 2.0, "B": 1.0, "C": 3.0}  # A: 6, B: 5, C: 9 (the return is ignored)


def test_score_std_starts_at_launch_and_stores_without_sales_last():
    rows = (_pair("A", "O1", (1, 0, 2, 1, 1)) + _pair("B", "O1", (1, 0, 2, 1, 1))
            + _pair("C", "O1", (1, 0, 2, 1, 1)) + _pair("D", "O1", (1, 0, 2, 1, 1)))
    g = _world(rows, [("A", "O1", 100, 3), ("B", "O1", 10, 1)], launch="2024-09-20")
    p = rule.scores(g, ("std",)).set_index("store_id").score
    assert p["B"] == 4.0                                    # the only one selling after the launch
    assert p["A"] == p["C"] == p["D"] == 2.0                # A's sale is before the launch: shares the bottom with the non-sellers
    # four windows: score = the mean of the ranks
    g2 = _world(rows, [("A", "O1", 3, 5), ("B", "O1", 20, 5), ("C", "O1", 40, 1)])
    t = rule.scores(g2)
    assert list(t.columns) == ["store_id", "option_id", "score"] and len(t) == 4
    assert t.set_index("store_id").score.to_dict() == {"A": 3.75, "B": 2.75, "C": 1.875, "D": 1.625}


def test_score_std_options_without_launch_error():
    g = _world(_pair("A", "O1", (1, 0, 2, 1, 1)) + _pair("B", "O1", (1, 2, 2, 1, 1)), _sales(A=1))
    g = source.DecisionInput(**{**g.__dict__, "options": g.options.drop(columns=["launch_date"])})
    with pytest.raises(KeyError, match="launch_date"):
        rule.scores(g)
    assert rule.scores(g, (7, 28)).score.notna().all()                 # windows without std do not read the launch


def test_info_windows_json_compatible():
    g = _world(_pair("A", "O1", (1, 0, 2, 1, 1)) + _pair("B", "O1", (1, 2, 2, 1, 1)), _sales(A=1))
    p = rule.rule_plan(g, ("std", np.int64(7), 28))
    assert p.info["windows"] == ["std", 7, 28]
    assert [type(w) for w in p.info["windows"]] == [str, int, int]
    json.dumps(p.info["windows"])


def test_score_invalid_window():
    g = _world(_pair("A", "O1", (1, 0, 2, 1, 1)))
    for bad in ((), (0,), (-7,), ("all",)):
        with pytest.raises(ValueError):
            rule.scores(g, bad)


def test_score_world_without_sales():
    g = _world(_pair("A", "O1", (1, 0, 2, 1, 1)) + _pair("B", "O1", (1, 0, 2, 1, 1)))
    assert rule.scores(g).score.tolist() == [1.5, 1.5]


def test_rule_28_scores_only_28():
    # A: much in the last weeks, more in its old sales (ahead in std and 7/14); B: sold towards day 28 (ahead
    # only in 28); C a full set; D is a donor. With the full rule A, with 28 alone B is the receiver.
    rows = (_pair("A", "O1", (1, 0, 2, 1, 1)) + _pair("B", "O1", (1, 0, 2, 1, 1))
            + _pair("C", "O1", (1, 2, 2, 1, 1)) + _pair("D", "O1", (0, 2, 0, 0, 0)))
    sales = [("A", "O1", 3, 10), ("A", "O1", 60, 20), ("B", "O1", 20, 15), ("C", "O1", 6, 1)]
    g = _world(rows, sales)
    full = rule.scores(g).set_index("store_id").score.to_dict()
    only_28 = rule.scores(g, (28,)).set_index("store_id").score.to_dict()
    assert only_28 == {"A": 3.0, "B": 4.0, "C": 2.0, "D": 1.0}
    assert full == {"A": 3.75, "B": 2.5, "C": 2.5, "D": 1.25}
    p_full = rule.rule_plan(g)
    p_28 = rule.rule_plan(g, (28,), arm="rule_28")
    assert _moves(p_full) == [("A", "D", 2, 2)] and p_full.arm == "rule"
    assert _moves(p_28) == [("B", "D", 2, 2)] and p_28.arm == "rule_28"
    assert p_full.identity != p_28.identity


# ---------------------------------------------------------------- rule_plan

def test_receiver_highest_scoring_eligible():
    # E sells most but has a closure decided (not eligible); F is a full set. A is second and eligible: A receives
    rows = (_pair("A", "O1", (1, 0, 2, 1, 1)) + _pair("B", "O1", (1, 0, 2, 1, 1))
            + _pair("D", "O1", (0, 2, 0, 0, 0)) + _pair("E", "O1", (1, 0, 2, 1, 1))
            + _pair("F", "O1", (1, 2, 2, 1, 1)))
    g = _world(rows, _sales(E=500, F=400, A=100, B=50, D=1),
               stores={"A": True, "B": True, "D": True, "E": False, "F": True})
    p = rule.rule_plan(g)
    assert _moves(p) == [("A", "D", 2, 2)]
    assert list(p.moves.columns) == COLUMNS
    assert p.moves.product_id.tolist() == ["O1-2"] and p.arm == "rule" and p.season == "AW24"


def test_donor_lowest_score_first():
    # both donors can give 2 units, the receiver wants 2: the lowest scoring (D1) gives, D2 is untouched
    rows = (_pair("A", "O1", (1, 0, 2, 1, 1)) + _pair("D1", "O1", (0, 2, 0, 0, 0))
            + _pair("D2", "O1", (0, 2, 0, 0, 0)))
    g = _world(rows, _sales(A=100, D2=10, D1=1))
    assert _moves(rule.rule_plan(g)) == [("A", "D1", 2, 2)]
    # reverse the scores and the donor changes too
    g = _world(rows, _sales(A=100, D1=10, D2=1))
    assert _moves(rule.rule_plan(g)) == [("A", "D2", 2, 2)]


def test_donor_tie_store_id_ascending():
    rows = (_pair("A", "O1", (1, 0, 2, 1, 1)) + _pair("D2", "O1", (0, 2, 0, 0, 0))
            + _pair("D1", "O1", (0, 2, 0, 0, 0)))
    g = _world(rows, _sales(A=100))                   # D1 and D2 without sales: equal scores
    assert _moves(rule.rule_plan(g)) == [("A", "D1", 2, 2)]


def test_receiver_tie_store_id_ascending():
    rows = (_pair("B", "O1", (1, 0, 2, 1, 1)) + _pair("A", "O1", (1, 0, 2, 1, 1))
            + _pair("D", "O1", (0, 2, 0, 0, 0)))
    g = _world(rows, _sales(A=10, B=10))
    assert set(rule.rule_plan(g).moves.receiver) == {"A"}


def test_receiver_that_cannot_be_completed_is_skipped():
    # A's broken sizes are 2 and 5; D can give 2, nobody 5: A cannot be completed, no move is written (D's
    # second size is not taken either: no partial filling) and the skip is recorded
    rows = _pair("A", "O1", (1, 0, 2, 1, 0)) + _pair("D", "O1", (0, 2, 0, 0, 0))
    g = _world(rows, _sales(A=100, D=1))
    p = rule.rule_plan(g)
    assert p.moves.empty and list(p.moves.columns) == COLUMNS
    assert p.info["skipped_receivers"] == [["O1", "A"], ["O1", "D"]]   # D is a receiver candidate too: 1, 3, 4, 5 broken, A has no 5
    assert p.info["completed_receivers"] == []


def test_skipped_receiver_does_not_use_up_donor():
    # in O1 A is skipped (no 5); a receiver in another option with the same donor is not affected
    rows = (_pair("A", "O1", (1, 0, 2, 1, 0)) + _pair("D", "O1", (0, 2, 0, 0, 0))
            + _pair("A", "O2", (1, 0, 2, 1, 1)) + _pair("D", "O2", (0, 2, 0, 0, 0)))
    g = _world(rows, _sales(A=100, D=1))
    p = rule.rule_plan(g)
    assert p.moves.option_id.tolist() == ["O2"] and _moves(p) == [("A", "D", 2, 2)]


def test_full_set_is_not_a_donor():
    # only the full-set store (F) carries size 2: it does not break its set, the receiver cannot be
    # completed, the plan is empty
    rows = _pair("A", "O1", (1, 0, 2, 1, 1)) + _pair("F", "O1", (1, 2, 2, 1, 1)) + _pair("G", "O1", (1, 0, 2, 1, 1))
    g = _world(rows, _sales(A=10, F=100, G=1))
    p = rule.rule_plan(g)
    assert p.moves.empty
    assert "F" not in set(p.moves.donor)


def test_receiver_cannot_be_donor():
    # A (the highest) takes from D → D a donor; B's fourth size is only in A (it has received, it cannot
    # give) and not in D
    rows = (_pair("A", "O1", (1, 0, 2, 1, 1)) + _pair("B", "O1", (1, 2, 2, 0, 1))
            + _pair("D", "O1", (0, 2, 0, 0, 0)))
    g = _world(rows, _sales(A=100, B=50, D=1))
    p = rule.rule_plan(g)
    assert _moves(p) == [("A", "D", 2, 2)]
    assert not set(p.moves.receiver) & set(p.moves.donor)
    assert p.info["skipped_receivers"] == [["O1", "B"]]      # B could not take from A; D is already a donor
    assert p.info["completed_receivers"] == [["O1", "A"]]


def test_target_size_ratio_units():
    # A: 1-0-1-1-1 (size 2 broken, size 3 one below the ratio): size 2 0→2, size 3 1→2; the donor's surplus stays
    rows = _pair("A", "O1", (1, 0, 1, 1, 1)) + _pair("D", "O1", (0, 5, 3, 0, 0))
    g = _world(rows, _sales(A=10, D=1))
    p = rule.rule_plan(g)
    assert _moves(p) == [("A", "D", 2, 2), ("A", "D", 3, 1)]
    # the receiver's final stock is the size ratio
    final = np.asarray([1, 0, 1, 1, 1]) + np.bincount(p.moves.size_order - 1, weights=p.moves.units,
                                                      minlength=5).astype(int)
    assert final.tolist() == list(constants.SIZE_RATIO)


def test_filled_as_far_as_supply_goes():
    # only 1 unit for broken size 2: as there is at least one the receiver is completed, raised to 1, not 2
    rows = _pair("A", "O1", (1, 0, 2, 1, 1)) + _pair("D", "O1", (0, 1, 0, 0, 0))
    g = _world(rows, _sales(A=10, D=1))
    assert _moves(rule.rule_plan(g)) == [("A", "D", 2, 1)]


def test_gathered_from_several_donors():
    # A wants 2 of size 2; three donors carry 1 each → two give, the third is untouched
    rows = (_pair("A", "O1", (1, 0, 2, 1, 1)) + _pair("D1", "O1", (0, 1, 0, 0, 0))
            + _pair("D2", "O1", (0, 1, 0, 0, 0)) + _pair("D3", "O1", (0, 1, 0, 0, 0)))
    g = _world(rows, _sales(A=10, D3=3, D2=2, D1=1))
    assert _moves(rule.rule_plan(g)) == [("A", "D1", 2, 1), ("A", "D2", 2, 1)]


def test_several_receivers():
    # A and B are receivers in the same option: A takes size 2 from D1, B size 4 from D2; A's size 4 does
    # not go to B
    rows = (_pair("A", "O1", (1, 0, 2, 1, 1)) + _pair("B", "O1", (1, 2, 2, 0, 1))
            + _pair("D1", "O1", (0, 2, 0, 0, 0)) + _pair("D2", "O1", (0, 0, 0, 1, 0)))
    g = _world(rows, _sales(A=100, B=50, D2=2, D1=1))
    p = rule.rule_plan(g)
    assert _moves(p) == [("A", "D1", 2, 2), ("B", "D2", 4, 1)]
    assert p.info["completed_receivers"] == [["O1", "A"], ["O1", "B"]]


def test_option_without_donors_empty_plan():
    # O1: a single broken pair, the other stores full sets; O2: nothing broken; O3: a broken pair in one store only
    rows = (_pair("A", "O1", (1, 0, 2, 1, 1)) + _pair("F", "O1", (1, 2, 2, 1, 1))
            + _pair("A", "O2", (1, 2, 2, 1, 1)) + _pair("F", "O2", (1, 2, 2, 1, 1))
            + _pair("A", "O3", (1, 0, 2, 1, 1)))
    g = _world(rows, _sales(A=10, F=5))
    p = rule.rule_plan(g)
    assert p.moves.empty and list(p.moves.columns) == COLUMNS
    assert p.moves.units.dtype.kind == "i"
    assert p.info["skipped_receivers"] == [["O1", "A"], ["O3", "A"]]
    assert len(p.identity) == 64
    # a world without any broken pair gives the empty plan too
    g2 = _world(_pair("F", "O2", (1, 2, 2, 1, 1)))
    assert rule.rule_plan(g2).moves.empty


def test_size_in_dc_is_not_filled_by_transfer():
    # A's and D's broken size is 2 and that size has DC stock → neither is a candidate → no receiver
    rows = (_pair("A", "O1", (1, 0, 2, 1, 1), dc=(0, 9, 0, 0, 0))
            + _pair("D", "O1", (1, 0, 0, 3, 3), dc=(0, 9, 0, 0, 0)))
    g = _world(rows, _sales(A=10, D=1))
    assert not eligibility.candidates(g).eligible.any()
    p = rule.rule_plan(g)
    assert p.moves.empty and p.info["skipped_receivers"] == []


def test_donor_pool_includes_ineligible_pair():
    # D's pair is not a candidate (its size 3 is in the DC) but it is broken and its store is eligible: it can
    # give; a closed store cannot
    rows = _pair("A", "O1", (1, 0, 2, 1, 1)) + _pair("D", "O1", (0, 2, 0, 0, 0), dc=(0, 0, 5, 0, 0)) \
        + _pair("K", "O1", (0, 2, 0, 0, 0))
    g = _world(rows, _sales(A=10, D=2, K=1), stores={"A": True, "D": True, "K": False})
    assert _moves(rule.rule_plan(g)) == [("A", "D", 2, 2)]


def test_move_order_and_types():
    rows = (_pair("B", "O2", (1, 0, 2, 1, 1)) + _pair("D", "O2", (0, 2, 0, 0, 0))
            + _pair("A", "O1", (1, 0, 2, 1, 1)) + _pair("E", "O1", (0, 2, 0, 0, 0)))
    g = _world(rows, [("B", "O2", 3, 5), ("A", "O1", 3, 5)])
    h = rule.rule_plan(g).moves
    assert h.option_id.tolist() == ["O1", "O2"]
    assert [str(t) for t in h.dtypes] == ["object", "object", "int64", "object", "object", "int64"] or \
        [t.kind for t in h.dtypes] == ["O", "O", "i", "O", "O", "i"]


# ---------------------------------------------------------------- English ids (canonical order)

# The worlds of the tie and order tests above, written over an id map `n`
_ORDER_WORLDS = {
    "donor_tie": lambda n: (_pair(n("A"), n("O1"), (1, 0, 2, 1, 1)) + _pair(n("D2"), n("O1"), (0, 2, 0, 0, 0))
                            + _pair(n("D1"), n("O1"), (0, 2, 0, 0, 0)), [(n("A"), n("O1"), 3, 100)]),
    "receiver_tie": lambda n: (_pair(n("B"), n("O1"), (1, 0, 2, 1, 1)) + _pair(n("A"), n("O1"), (1, 0, 2, 1, 1))
                               + _pair(n("D"), n("O1"), (0, 2, 0, 0, 0)),
                               [(n("A"), n("O1"), 3, 10), (n("B"), n("O1"), 3, 10)]),
    "several_receivers": lambda n: (_pair(n("A"), n("O1"), (1, 0, 2, 1, 1)) + _pair(n("B"), n("O1"), (1, 2, 2, 0, 1))
                                    + _pair(n("D1"), n("O1"), (0, 2, 0, 0, 0))
                                    + _pair(n("D2"), n("O1"), (0, 0, 0, 1, 0)),
                                    [(n(m), n("O1"), 3, a) for m, a in (("A", 100), ("B", 50), ("D2", 2), ("D1", 1))]),
    "skipped": lambda n: (_pair(n("A"), n("O1"), (1, 0, 2, 1, 0)) + _pair(n("D"), n("O1"), (0, 2, 0, 0, 0))
                          + _pair(n("A"), n("O2"), (1, 0, 2, 1, 1)) + _pair(n("D"), n("O2"), (0, 2, 0, 0, 0))
                          + _pair(n("A"), n("O3"), (1, 0, 2, 1, 1)),
                          [(n("A"), n("O1"), 3, 100), (n("D"), n("O1"), 3, 1)]),
    "two_options": lambda n: (_pair(n("B"), n("O2"), (1, 0, 2, 1, 1)) + _pair(n("D"), n("O2"), (0, 2, 0, 0, 0))
                              + _pair(n("A"), n("O1"), (1, 0, 2, 1, 1)) + _pair(n("E"), n("O1"), (0, 2, 0, 0, 0))
                              + _pair(n("D2"), n("O1"), (0, 2, 0, 0, 0)),
                              [(n("B"), n("O2"), 3, 5), (n("A"), n("O1"), 3, 5)]),
}
# Option ids whose colour codes keep the toy order canonically (WHT, ECR, BLK, as their Turkish codes
# sort) but reverse it as English text (BLK < ECR < WHT)
_OPTIONS = ("M1-WHT", "M1-ECR", "M1-BLK")


def _english_ids(stores: list, options: list) -> dict:
    """Toy id → an English-shaped id with the same canonical order and a different text order: the last
    store becomes `ONL` (canonically after every store id, as text before `S…`), the others S001, S002, …;
    the options take `_OPTIONS`."""
    rename = {m: "ONL" if i == len(stores) - 1 else f"S{i + 1:03d}" for i, m in enumerate(stores)}
    return rename | dict(zip(options, _OPTIONS))


@pytest.mark.parametrize("name", sorted(_ORDER_WORLDS))
def test_rule_plan_invariant_under_english_ids(name):
    build = _ORDER_WORLDS[name]
    rows, sales = build(lambda x: x)
    stores, options = sorted({r[0] for r in rows}), sorted({r[1] for r in rows})
    rename = _english_ids(stores, options)
    # the new ids keep the toy order canonically, but not as text
    for kind, ids in (("store_id", stores), ("option_id", options)):
        new = [rename[i] for i in ids]
        assert ordering.sort_values(new, kind) == new
        if len(ids) > 1:
            assert sorted(new) != new
    p = rule.rule_plan(_world(rows, sales))
    q = rule.rule_plan(_world(*build(rename.get)))
    m = p.moves
    expected = m.assign(option_id=m.option_id.map(rename), donor=m.donor.map(rename),
                        receiver=m.receiver.map(rename),
                        product_id=m.option_id.map(rename) + "-" + m.size_order.astype(str))
    pd.testing.assert_frame_equal(q.moves, expected)
    for k in ("completed_receivers", "skipped_receivers"):
        assert q.info[k] == [[rename[o], rename[s]] for o, s in p.info[k]], k
    assert q.info["scores"] == [{**r, "store_id": rename[r["store_id"]], "option_id": rename[r["option_id"]]}
                                for r in p.info["scores"]]


def test_decision_modules_import_lock():
    forbidden = ("perakende_veri", "retail_lab_data", "initial_allocation", "broken_sizes.referee",
                 "broken_sizes.simulation", "broken_sizes.metrics", "broken_sizes.game")
    for module in (plan, rule):
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        imported = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                imported |= {a.name for a in n.names}
            elif isinstance(n, ast.ImportFrom):
                imported.add(n.module or "")
                imported |= {f"{n.module}.{a.name}" for a in n.names}
        assert not [a for a in imported if any(a == f or a.startswith(f + ".") for f in forbidden)], module.__name__


# ---------------------------------------------------------------- real data

def _consistency(g, p):
    """Plan consistency: the moves do not exceed the donor's decision-snapshot stock, the receiver cell's
    final stock ≤ the ratio, every size of every completed receiver ≥ 1; a receiver is not a donor, the
    donors are broken pairs."""
    stock = g.cells.set_index(["store_id", "option_id", "size_order"]).stock
    h = p.moves
    assert (h.units > 0).all()
    out = h.groupby(["donor", "option_id", "size_order"]).units.sum()
    for (m, o, b), units in out.items():
        assert units <= stock.get((m, o, b), 0), (m, o, b)
    arrived = h.groupby(["receiver", "option_id", "size_order"]).units.sum()
    ratio = dict(zip(range(1, 6), constants.SIZE_RATIO))
    for (m, o, b), units in arrived.items():
        assert stock.get((m, o, b), 0) + units <= ratio[b], (m, o, b)
    for o, m in p.info["completed_receivers"]:
        final = {b: stock.get((m, o, b), 0) + arrived.get((m, o, b), 0) for b in range(1, 6)}
        assert min(final.values()) >= 1, (m, o, final)
    pairs = set(zip(h.receiver, h.option_id)) & set(zip(h.donor, h.option_id))
    assert not pairs
    broken = set(map(tuple, eligibility.candidates(g)[["store_id", "option_id"]].to_numpy()))
    assert all((d, o) in broken for d, o in set(zip(h.donor, h.option_id)))
    # the rows in plan order: (option_id, receiver, donor, size_order), the ids in canonical order (the
    # Turkish edition sorts them as text)
    keys = list(map(tuple, h[["option_id", "receiver", "donor", "size_order"]].to_numpy().tolist()))
    assert ordering.sort_tuples(keys, "option_id", "store_id", "store_id") == keys


@pytest.mark.data
def test_rule_plan_aw24_consistent(data_con):
    g = source.decision_input(data_con, "AW24")
    t0 = time.time()
    p = rule.rule_plan(g)
    assert time.time() - t0 < 30
    assert not p.moves.empty
    _consistency(g, p)
    assert len(p.info["completed_receivers"]) > 0


@pytest.mark.data
def test_rule_plan_ss25_consistent(data_con):
    g = source.decision_input(data_con, "SS25")
    p = rule.rule_plan(g, arm="rule")
    _consistency(g, p)
    assert p.season == "SS25"
