"""`repeat_order.allocation`: the allocation rules (the v4 replenishment hook).

The SMALL engine runs call the generator directly (`simule_et`, `Politikalar`), with the
English arm and rule injected through the engine's wrapper (`engine._Hook`: the policy
sees the English view). The generator's raw output speaks the generator's own names; the
few raw keys and fields the tests read are named once below, as in `engine.py`.
"""

import numpy as np
import pandas as pd
import pytest

from repeat_order import allocation, curve

# The generator's raw output (its own names): the shipment and sales frames, the order
# list; the shipment fields day / kind / destination cell / units; the order fields
# kind / option (as in `engine.ORDER_FIELDS`) and the actual delivery day (not in the
# view, so it has no English field name in the engine)
RAW_SHIPMENTS, RAW_SALES, RAW_ORDERS = "sevkiyat", "satis", "siparis"
DAY, KIND, DESTINATION_CELL, UNITS = "gun", "tip", "hedef_hucre", "adet"
ACTUAL_DAY = "gerceklesen_gun"


def _raw_order(field: str) -> str:
    """The generator's name of an open-order field (`engine.ORDER_FIELDS`)."""
    from repeat_order import engine

    return {en: tr for tr, en in engine.ORDER_FIELDS.items()}[field]


def _raw_kind(kind: str) -> str:
    """The generator's name of an order kind (`engine.ORDER_KINDS`)."""
    from repeat_order import engine

    return {en: tr for tr, en in engine.ORDER_KINDS.items()}[kind]


def test_rate_target_last_in_stock_days():
    # Two cells, 10 days. Cell 0: in stock the first 6 days, sells 2 a day, then empty.
    # Cell 1: never in stock. Flat curve (β = 1/7).
    S = np.zeros((10, 2))
    F = np.zeros((10, 2), dtype=bool)
    S[:6, 0], F[:6, 0] = 2, True
    beta = np.full(10, 1 / 7)
    target, has = allocation.rate_target(S, F, beta, beta_ahead=28 / 7)
    # level = 12 / (6/7) = 14 ⇒ 2 a day ⇒ 56 in 28 days. Although the last 7 days sell
    # nothing, the rate does not look zero (unlike today's gate).
    assert target[0] == pytest.approx(56)
    assert has.tolist() == [True, False]


def test_rate_target_window_latest_in_stock_days():
    S = np.zeros((40, 1))
    F = np.ones((40, 1), dtype=bool)
    S[:10, 0] = 10    # old high sales
    S[10:, 0] = 1     # the last 30 days 1 a day
    beta = np.full(40, 1 / 7)
    target, _ = allocation.rate_target(S, F, beta, beta_ahead=4, window=28)
    assert target[0] == pytest.approx(28)   # only the last 28 in-stock days


def test_rate_target_carried_by_the_curve():
    # Curve weight 2 in the past, 1 ahead: the rate halves
    S = np.full((7, 1), 4.0)
    F = np.ones((7, 1), dtype=bool)
    target, _ = allocation.rate_target(S, F, np.full(7, 2.0), beta_ahead=28 * 1.0)
    assert target[0] == pytest.approx(2 * 28)


def test_daily_weight():
    e = curve.Curve(shares={(1,): np.array([0.7, 0.3])}, group=("wave",), method="x", target="exit",
                    seasons=())
    b = allocation.daily_weight(e, 1, 20)
    assert b[:7].sum() == pytest.approx(0.7) and b[7:14].sum() == pytest.approx(0.3)
    assert b[14:].sum() == 0


# ---------------------------------------------------------------------------
# The v4 replenishment hook (SMALL engine runs)
# ---------------------------------------------------------------------------

N_DAYS = 870   # SMALL: AW24 launches on 777, Lumoda's AW24 RPTs arrive from 834 on


def _cx(w):
    from conftest import flat_curve

    waves = sorted(w.options["wave"].dropna().astype(int).unique())
    return {s: flat_curve("exit", waves) for s in ("AW24", "SS25")}


def _simulate(w, rpt, replenishment):
    """The generator run with the English arm and rule injected (`engine._Hook`)."""
    from perakende_veri.v4.motor import simule_et
    from perakende_veri.v4.politika import Politikalar

    from repeat_order import engine

    hooks = {engine.HOOKS["rpt"]: engine._Hook(rpt, w),
             engine.HOOKS["replenishment"]: engine._Hook(replenishment, w)}
    return simule_et(w.native, Politikalar(**hooks), gun_sayisi=N_DAYS)


def _run(rpt, rule):
    from repeat_order import engine

    w = engine.world("small")
    rep = allocation.RULES[rule](engine.lumoda("replenishment"), _cx(w))
    return _simulate(w, rpt, rep), rep


@pytest.fixture(scope="module")
def no_rpt_a():
    from repeat_order import engine, policy

    return _run(policy.NoRPT(engine.lumoda("rpt")), "a")


@pytest.fixture(scope="module")
def current_a():
    from repeat_order import engine, policy

    return _run(policy.Current(engine.lumoda("rpt")), "a")


def test_rules_v4_hook():
    assert set(allocation.RULES) == {"a", "b", "c", "d"}
    for k, rule in allocation.RULES.items():
        r = rule(lambda g: np.zeros(3, dtype=np.int64), {})
        assert isinstance(r, allocation.RPTAllocation) and r.rule == k
        assert r.hold_back == (0.30 if k == "d" else 0.0)
    with pytest.raises(ValueError):
        allocation.RPTAllocation(None, {}, rule="current")


def test_parameters_reflect_rule_and_curve():
    from conftest import flat_curve

    cx = {"AW24": flat_curve("exit", [1, 2, 3])}
    base = lambda g: None  # noqa: E731
    p = {k: allocation.RULES[k](base, cx).parameters() for k in allocation.RULES}
    assert len({str(v) for v in p.values()}) == 4
    cx2 = {"AW24": flat_curve("exit", [1, 2, 3], weeks=20)}
    assert allocation.RULES["b"](base, cx2).parameters() != p["b"]


def test_largest_remainder_equals_v4():
    from perakende_veri.v4.plan import en_buyuk_kalan as v4_largest_remainder

    rng = np.random.default_rng(0)
    for _ in range(200):
        p = rng.random(rng.integers(1, 8)) * (rng.random() > 0.1)
        n = int(rng.integers(0, 50))
        np.testing.assert_array_equal(allocation.largest_remainder(n, p), v4_largest_remainder(n, p))


@pytest.mark.parametrize("rule", ["b", "c", "d"])
def test_rules_without_rpt_have_no_effect(no_rpt_a, rule):
    """The rules touch only a game option whose RPT has arrived: in the arm without RPT,
    (b), (c), (d) produce exactly the same shipments and sales as today's rule (a)."""
    from repeat_order import engine, policy

    ref, _ = no_rpt_a
    raw, rep = _run(policy.NoRPT(engine.lumoda("rpt")), rule)
    assert len(ref[RAW_SHIPMENTS]) > 0
    pd.testing.assert_frame_equal(raw[RAW_SHIPMENTS], ref[RAW_SHIPMENTS])
    pd.testing.assert_frame_equal(raw[RAW_SALES], ref[RAW_SALES])
    assert rep.arrived == set() and rep.log_table().empty


@pytest.fixture(scope="module")
def current_c():
    from repeat_order import engine, policy

    return _run(policy.Current(engine.lumoda("rpt")), "c")


def test_rpt_arrival_read_from_the_dc(current_a, current_c):
    """The view does not carry the delivery day; the rule reads the arrival from the open
    order dropping off the list: every game RPT becomes an "arrival" on the first Monday
    after its delivery day (that day if delivered on a Monday), and (c) relaunches the
    same day. Shipments equal today's rule's before the first arrival and differ
    after."""
    from repeat_order import engine

    ref, _ = current_a
    raw, rep = current_c
    w = engine.world("small")
    opt = w.options
    game = set(np.flatnonzero((opt["line"] == "Collection").to_numpy()
                              & opt["season_code"].isin(("AW24", "SS25")).to_numpy()))
    events = rep.log_table()
    arrival = events[events["event"] == "arrival"].set_index("option")["day"]
    expected = {}
    for s in raw[RAW_ORDERS]:
        if s[_raw_order("kind")] == _raw_kind("repeat") and s[_raw_order("option")] in game:
            d = int(s[ACTUAL_DAY])
            monday = d + (-d) % 7
            if monday < N_DAYS:
                expected[int(s[_raw_order("option")])] = monday
    assert len(expected) >= 3
    assert arrival.to_dict() == expected
    relaunch = events[events["event"] == "relaunch"]
    assert set(relaunch["option"]) == set(expected) and (relaunch["units"] > 0).any()
    first = min(expected.values())
    sv, sv0 = raw[RAW_SHIPMENTS], ref[RAW_SHIPMENTS]
    pd.testing.assert_frame_equal(sv[sv[DAY] < first].reset_index(drop=True),
                                  sv0[sv0[DAY] < first].reset_index(drop=True))
    after = lambda s: s[s[DAY] >= first].reset_index(drop=True)  # noqa: E731
    assert not after(sv).equals(after(sv0))


def test_b_rule_in_stock_day_rate(current_a):
    """(b) gets past today's rule's zero-rate gate for the options whose RPT has arrived:
    after the arrival the replenishment to those options' cells differs from today's
    rule."""
    from repeat_order import engine, policy

    ref, _ = current_a
    raw, rep = _run(policy.Current(engine.lumoda("rpt")), "b")
    w = engine.world("small")
    arrived = sorted(rep.arrived)
    assert arrived
    in_cells = np.isin(np.asarray(w.cell_option), arrived)

    def repl(r):
        s = r[RAW_SHIPMENTS]
        s = s[(s[KIND] == "replenishment") & (s[DESTINATION_CELL] >= 0)]
        return s[in_cells[s[DESTINATION_CELL].to_numpy()]][UNITS].sum()

    assert repl(raw) != repl(ref)
    assert (rep.log_table()["event"] == "relaunch").sum() == 0


def test_d_rule_holds_thirty_percent_releases_next_monday(current_c):
    """(d) allocates ~70% of the arriving units at the relaunch ((c) all of them); the
    remaining 30% stays in the DC and goes out with (b) the next Monday: that week (d)
    sends more than (c)."""
    from repeat_order import engine, policy

    raw_c, rep_c = current_c
    raw_d, rep_d = _run(policy.Current(engine.lumoda("rpt")), "d")
    w = engine.world("small")
    ec, ed = rep_c.log_table(), rep_d.log_table()
    lc = ec[ec["event"] == "relaunch"].set_index("option")
    ld = ed[ed["event"] == "relaunch"].set_index("option")
    assert list(lc.index) == list(ld.index) and (lc["day"] == ld["day"]).all()
    ratio = ld["units"].sum() / lc["units"].sum()
    assert 0.6 <= ratio <= 0.8, ratio
    assert (ld["units"] <= lc["units"]).all()
    co = np.asarray(w.cell_option)

    def shipped(raw, o, day):
        sv = raw[RAW_SHIPMENTS]
        sv = sv[(sv[DAY] == day) & (sv[KIND] == "replenishment")]
        return int(sv[UNITS][co[sv[DESTINATION_CELL].to_numpy()] == o].sum())

    next_monday = [(o, int(d) + 7) for o, d in lc["day"].items() if int(d) + 7 < N_DAYS]
    assert next_monday
    more_d = sum(shipped(raw_d, o, d) - shipped(raw_c, o, d) for o, d in next_monday)
    assert more_d > 0


def test_arriving_units():
    """Arriving = min(order, DC) × (1 − hold-back): if the DC holds less than the order
    (quality rejection, online sales after delivery) the DC; with a spare in the DC the
    rejection is not deducted."""
    assert allocation.arriving_units(100, 80) == 80
    assert allocation.arriving_units(100, 130) == 100
    assert allocation.arriving_units(100, 130, 0.30) == 70
    assert allocation.arriving_units(100, -5) == 0


def test_same_object_in_two_runs(current_c):
    """The arm and rule objects reset their state at the start of a run: a second run
    with the same objects equals the first, the log does not double."""
    from repeat_order import engine, policy

    w = engine.world("small")
    arm = policy.Current(engine.lumoda("rpt"))
    rep = allocation.RULES["c"](engine.lumoda("replenishment"), _cx(w))
    results = []
    for _ in range(2):
        raw = _simulate(w, arm, rep)
        results.append((raw, rep.log_table(), arm.log_table()))
    (r1, e1, a1), (r2, e2, a2) = results
    pd.testing.assert_frame_equal(r1[RAW_SHIPMENTS], r2[RAW_SHIPMENTS])
    pd.testing.assert_frame_equal(e1, e2)
    pd.testing.assert_frame_equal(a1, a2)
    pd.testing.assert_frame_equal(r1[RAW_SHIPMENTS], current_c[0][RAW_SHIPMENTS])
