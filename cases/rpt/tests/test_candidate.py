import numpy as np
import pandas as pd
import pytest
from conftest import synthetic_daily, toy_tables
from retail_analytics.multipliers import Multipliers

from repeat_order import candidate, curve, quantity, source

NEUTRAL = Multipliers()
LAUNCH = pd.Timestamp("2025-02-10")      # the toy tables' launch


def _flat(n=10, target="markdown"):
    return curve.Curve(shares={(1,): np.full(n, 1.0 / n)}, group=("wave",), method="x", target=target,
                       seasons=())


# ------------------------------------------------------------ decision-morning state


def _tables_with_rpt():
    t = toy_tables()
    day = lambda n: LAUNCH + pd.Timedelta(days=n)  # noqa: E731
    rpt = pd.DataFrame({"order_id": ["PO2", "PO2"], "type": "repeat", "option_id": "OPT-A",
                        "product_id": ["A-S", "A-M"], "supplier_id": "SUP01", "order_date": day(3),
                        "planned_delivery": day(30), "actual_delivery": day(31), "units": [200, 100]})
    t["purchase_order"] = pd.concat([t["purchase_order"], rpt], ignore_index=True)
    return t


def test_state_from_tables_by_hand():
    """Toy tables, decision morning = the 2nd Monday (launch + 7)."""
    t = _tables_with_rpt()
    d = candidate.state_from_tables(t, LAUNCH + pd.Timedelta(days=7), ["OPT-A", "NONE"]).set_index("option_id")
    a = d.loc["OPT-A"]
    # sales (store + online, first 7 days): S1 14 + 7, ONL 7 + 2, S2 3
    assert a["sold"] == 33
    # from the DC to the stores (departed before day 7): initial allocation 103 + replenishment 12
    assert a["shipped"] == 115 and a["str"] == pytest.approx(33 / 115)
    assert a["dc_units"] == 93 + 50                  # that morning's DC snapshot
    assert a["store_units"] == 5 + 5 + 0 + 5         # that morning's store snapshot
    assert a["in_transit"] == 12                     # departed on day 6, arriving on day 8
    assert a["on_order"] == 300 and a["rpt_count"] == 1  # an RPT placed on day 3, not arrived yet
    assert a["in_stock_store_share"] == 1.0          # S1 and S2 (size M) in stock
    assert a["broken_store_share"] == 0.5            # S2's size S is empty
    assert (d.loc["NONE", list(candidate.STATE_COLUMNS)] == 0).all()


def test_state_from_tables_does_not_see_the_future():
    t = _tables_with_rpt()
    k = LAUNCH + pd.Timedelta(days=7)
    a = candidate.state_from_tables(t, k, ["OPT-A"])
    b = dict(t)
    b["sales"] = t["sales"].assign(units=np.where(t["sales"]["date"] >= k, 99, t["sales"]["units"]))
    b["stock"] = t["stock"].assign(units=np.where(t["stock"]["date"] > k, 99, t["stock"]["units"]))
    b["dc_stock"] = t["dc_stock"].assign(units=np.where(t["dc_stock"]["date"] > k, 0,
                                                        t["dc_stock"]["units"]))
    sv = t["shipment"].copy()
    sv.loc[sv["date"] >= k, "units"] = 999
    in_transit = (sv["date"] < k) & (sv["arrival_date"] >= k)
    assert in_transit.any()
    sv.loc[in_transit, "arrival_date"] = k + pd.Timedelta(days=20)   # the future arrival day is not known
    b["shipment"] = sv
    po = t["purchase_order"].copy()
    po.loc[po["type"] == "repeat", "actual_delivery"] = k + pd.Timedelta(days=1)  # a future delivery
    b["purchase_order"] = pd.concat([po, po.assign(order_id="PO9", order_date=k)], ignore_index=True)
    b["store"] = t["store"].assign(closing_date=k + pd.Timedelta(days=3))         # a future closure
    pd.testing.assert_frame_equal(a, candidate.state_from_tables(b, k, ["OPT-A"]))
    # the test is not vacuous: when yesterday's sales change, the STR changes
    c = dict(t)
    c["sales"] = t["sales"].assign(units=np.where(t["sales"]["date"] == k - pd.Timedelta(days=1), 9,
                                                  t["sales"]["units"]))
    assert candidate.state_from_tables(c, k, ["OPT-A"])["str"].iloc[0] > a["str"].iloc[0]


# ------------------------------------------------------------ decision records


@pytest.fixture(scope="module")
def synthetic():
    g, opt, _ = synthetic_daily([("O1", "SS25", LAUNCH, 12, 1), ("O2", "SS25", LAUNCH, 12, 1)],
                                n_stores=24)
    return g, opt


def _zero_state(t, ids):
    return pd.DataFrame({"option_id": list(ids), **{k: 0.0 for k in candidate.STATE_COLUMNS}})


def test_decision_records_do_not_see_the_future(synthetic):
    g, opt = synthetic
    a = candidate.decision_records(g, opt, ["SS25"], lambda t: NEUTRAL, _zero_state, weeks=(3, 5))
    assert list(a["h"]) == [3, 3, 5, 5] and set(a["option_id"]) == {"O1", "O2"}
    assert (a["decision_date"] == LAUNCH + pd.to_timedelta(7 * a["h"], unit="D")).all()
    b5 = a[a["h"] == 5]
    assert (b5["D"] > b5["x"]).all()                    # censoring starts in week 3
    t5 = LAUNCH + pd.Timedelta(days=35)
    broken = g.copy()
    after = broken["date"] >= t5
    broken.loc[after, "gross_sales"] = broken.loc[after, "gross_sales"] * 4 + 1
    broken.loc[after, "day_state"] = "out_of_stock"
    pd.testing.assert_frame_equal(a, candidate.decision_records(broken, opt, ["SS25"], lambda t: NEUTRAL,
                                                                _zero_state, weeks=(3, 5)))
    # a change in [t3, t5) affects only h = 5
    mid = g.copy()
    sel = (mid["date"] >= LAUNCH + pd.Timedelta(days=21)) & (mid["date"] < t5)
    mid.loc[sel, "gross_sales"] += 1
    c = candidate.decision_records(mid, opt, ["SS25"], lambda t: NEUTRAL, _zero_state, weeks=(3, 5))
    pd.testing.assert_frame_equal(a[a["h"] == 3], c[c["h"] == 3])
    assert (c.loc[c["h"] == 5, "x"].to_numpy() > a.loc[a["h"] == 5, "x"].to_numpy()).all()


def test_training_only_from_past_seasons():
    records = pd.DataFrame({"option_id": list("ABCDE"), "season_code": ["SS24", "AW24", "SS25", "AW24", "SS23"],
                            "rpt_count": [0, 0, 0, 1, 0], "h": 3})
    e = candidate.training_rows(records, "SS25")
    assert list(e["option_id"]) == ["A", "B", "E"]
    assert list(candidate.training_rows(records, "AW24")["option_id"]) == ["A", "E"]
    X = pd.DataFrame(np.random.default_rng(0).normal(size=(40, len(candidate.FEATURES))),
                     columns=candidate.FEATURES)
    X["label_adjusted"] = X["str"] > 0
    with pytest.raises(ValueError, match="SS25"):
        candidate.Models(X.assign(season_code=["SS24"] * 39 + ["SS25"]), "SS25")
    m = candidate.Models(X.assign(season_code="AW24"), "SS25")
    assert m.n == 40 and m.seasons == ("AW24",)


# ------------------------------------------------------------ features


def _opt_one(origin="Far East"):
    return pd.DataFrame({"option_id": ["A"], "season_code": ["SS25"], "wave": [1], "repeat_order_weeks": [2],
                         "initial_buy": [1000], "moq_per_option": [300], "selling_weeks": [10.0],
                         "list_price": [100.0], "cost_price": [40.0], "origin": [origin],
                         "launch_date": [LAUNCH], "markdown_start": [LAUNCH + pd.Timedelta(days=70)]})


def _record_one():
    return pd.DataFrame({"option_id": ["A"], "season_code": ["SS25"], "h": [2], "x": [150.0], "D": [200.0],
                         "sold": [600.0], "shipped": [1000.0], "str": [0.6], "dc_units": [50.0],
                         "store_units": [30.0], "in_transit": [10.0], "on_order": [10.0],
                         "in_stock_store_share": [0.9], "broken_store_share": [0.3], "rpt_count": [0]})


def test_features_by_hand():
    """Flat curve (k_h = h/10), h = 2, D = 200 ⇒ season 1,000; L = 2 ⇒ arrival in week 4."""
    e = _flat()
    curves = {("adjusted", "markdown"): e, ("adjusted", "exit"): e, ("raw", "markdown"): e}
    unc = quantity.Uncertainty(mu={2: 0.0}, sigma={2: 1e-6}, n={2: 9}, seasons=("AW24",))
    r = candidate.features(_record_one(), _opt_one(), curves, unc, {"A": 30.0}).iloc[0]
    assert r["rate_q1"] == pytest.approx(0.1)          # 200 / 2 / 1,000
    assert r["d_q1"] == pytest.approx(1.0)             # 200 / 0.2 / 1,000
    assert r["frr_q1"] == pytest.approx(0.75)          # 150 / 0.2 / 1,000
    assert r["ip"] == 100 and r["cover"] == pytest.approx(1.0)
    assert r["weeks_to_markdown"] == 8 and r["L"] == 2 and r["far_east"] == 1.0
    assert r["remaining_fp"] == pytest.approx(0.6)
    # demand before arrival 200 ⇒ 0 stock at arrival; 600 after arrival
    assert r["extra_q1"] == pytest.approx(0.6) and r["moq_ratio"] == pytest.approx(0.5)
    assert r["q_nv"] == 600 and r["q_label"] == 600 and r["p_md"] == 30.0
    assert set(candidate.FEATURES) <= set(r.index)
    assert candidate.features(_record_one(), _opt_one("Nearshore"), curves, unc,
                              {"A": 30.0})["far_east"].iloc[0] == 0.0


def test_banu_rule_by_hand():
    k = pd.concat([_record_one()] * 5, ignore_index=True)
    k["h"] = [2, 3, 3, 3, 7]
    k["str"] = [0.9, 0.55, 0.54, 0.9, 0.9]
    o = _opt_one().assign(repeat_order_weeks=2)
    rows = candidate.features(k, o, {key: _flat() for key in (("adjusted", "markdown"), ("adjusted", "exit"),
                                                              ("raw", "markdown"))},
                              quantity.Uncertainty({2: 0.0}, {2: 0.1}, {2: 9}, ()), {"A": 30.0})
    rows.loc[3, "rpt_count"] = 1
    # h = 2 early, 3 triggers, 54% below the threshold, already has an RPT, h = 7 late
    assert candidate.banu_rule(rows).tolist() == [False, True, False, False, False]
    # in time: launch + 3 weeks + L ≥ markdown ⇒ none (70 days; L = 7 ⇒ 21 + 49 = 70)
    assert not candidate.banu_rule(rows.assign(L=7)).any()


# ------------------------------------------------------------ label


def test_weekly_by_hand():
    opt = pd.DataFrame({"option_id": ["A"], "launch_date": [LAUNCH],
                        "markdown_start": [LAUNCH + pd.Timedelta(days=17)],
                        "exit_date": [LAUNCH + pd.Timedelta(days=28)]})
    days = [0, 8, 16, 17, 27, 28, -1]
    demand = pd.DataFrame({"date": [LAUNCH + pd.Timedelta(days=d) for d in days], "option_id": "A",
                           "store_id": "S1", "demand": [5, 3, 2, 4, 1, 9, 7]})
    w = candidate.weekly(demand, opt).set_index("h")
    assert w["full_price"].tolist() == [5, 3, 2, 0] and w["total"].tolist() == [5, 3, 6, 1]


def test_label_by_hand():
    """A single option, weekly demand by hand: arrival h+L=4, IP 100, Q = 300."""
    weekly = pd.DataFrame({"option_id": "A", "h": range(8), "full_price": [50] * 6 + [0, 0],
                           "total": [50] * 6 + [80, 80]})
    rows = pd.DataFrame({"option_id": ["A"], "h": [2], "L": [2], "ip": [100.0], "q_label": [300],
                         "moq": [300], "p": [100.0], "c": [40.0], "p_md": [60.0]})
    r = candidate.label_rows(rows, weekly, "x").iloc[0]
    # 100 of demand in the 2 weeks before arrival ⇒ the stock runs out; full price after
    # arrival 2×50 = 100 < 150
    assert r["full_price_x"] == 100 and not r["label_x"]
    # markdown period demand 160, 200 left of the RPT ⇒ 160 at markdown
    assert r["profit_x"] == pytest.approx(100 * 100 + 60 * 160 - 40 * 300)
    # an option without weekly demand: negative, profit 0 rather than −c·Q (not in the
    # order table)
    none = candidate.label_rows(rows.assign(option_id="B"), weekly, "x").iloc[0]
    assert not none["label_x"] and none["profit_x"] == 0.0


def test_label_adjusted_with_r4():
    """Label (ii): Simple, decision date = the game's first launch morning (R4); rows
    after the game starts do not change the label; a game season row is rejected."""
    past_launch, game_launch = pd.Timestamp("2024-02-12"), pd.Timestamp("2024-08-19")
    g, opt, _ = synthetic_daily([("P1", "SS24", past_launch, 14, 1), ("P2", "SS24", past_launch, 14, 1),
                                 ("G1", "AW24", game_launch, 8, 1)], n_stores=20)
    rows = pd.DataFrame({"option_id": ["P1", "P2"], "season_code": "SS24", "h": [3, 4], "L": [2, 3],
                         "ip": [50.0, 80.0], "q_label": [60, 60], "moq": [60, 60], "p": 100.0,
                         "c": 40.0, "p_md": 60.0})
    a = candidate.label_adjusted(rows, g, opt, "AW24", lambda t: NEUTRAL)
    by_hand = candidate.label(rows, curve.past_demand(g, opt, "AW24", NEUTRAL), opt, "adjusted")
    pd.testing.assert_frame_equal(a, by_hand)
    assert a["label_adjusted"].any()
    broken = g.copy()
    after = broken["date"] >= game_launch
    broken.loc[after, "gross_sales"] = broken.loc[after, "gross_sales"] * 9 + 4
    broken.loc[after, "day_state"] = "out_of_stock"
    pd.testing.assert_frame_equal(a, candidate.label_adjusted(rows, broken.drop(columns="true_demand"), opt,
                                                              "AW24", lambda t: NEUTRAL))
    with pytest.raises(ValueError, match="AW24"):
        candidate.label_adjusted(rows.assign(season_code=["SS24", "AW24"]), g, opt, "AW24", lambda t: NEUTRAL)


def test_agreement_and_evaluate_by_hand():
    rows = pd.DataFrame({"option_id": ["A", "A", "B", "C"], "h": [2, 3, 2, 2],
                         "label_true": [True, True, False, False], "label_adjusted": [True, False, False, True],
                         "profit_true": [100.0, 50.0, -30.0, -10.0]})
    u = candidate.agreement(rows)
    assert (u["both"], u["only_true"], u["only_adjusted"], u["neither"]) == (1, 1, 1, 1)
    assert u["agreement"] == 0.5
    d = candidate.evaluate(np.array([True, False, True, False]), rows, "true")
    assert (d["tp"], d["fp"], d["fn"], d["tn"]) == (1, 1, 1, 1)
    assert d["false_alarm_try"] == 30.0 and d["miss_try"] == 50.0
    assert d["first_alarm_options"] == 2 and d["first_alarm_profit_try"] == 100.0 - 30.0


def test_models_learn_separable_data():
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(300, len(candidate.FEATURES))), columns=candidate.FEATURES)
    X["label_adjusted"] = X["d_q1"] + 0.2 * rng.normal(size=300) > 0.3
    m = candidate.Models(X.assign(season_code="SS24"), "AW24")
    for model in ("logistic", "lgbm"):
        right = (m.probability(X, model) >= 0.5) == X["label_adjusted"]
        assert right.mean() > 0.85
    assert m.coefficients().index[0] == "d_q1"


# ------------------------------------------------------------ real data


@pytest.mark.data
def test_banu_rule_reproduces_the_published_rpts(data):
    """The decision-morning state from the published tables: Banu's rule (STR ≥ 55%,
    h 3–6, in time, no RPT yet) reproduces the RPT orders v4 published exactly."""
    t, opt = data["t"], data["opt"]
    col = opt[(opt["line"] == "Collection") & opt["season_code"].isin(source.FULL_SEASONS)]
    parts = []
    for launch, o in col.groupby("launch_date"):
        for h in range(2, 8):
            k = pd.Timestamp(launch) + pd.Timedelta(days=7 * h)
            d = candidate.state_from_tables(t, k, o["option_id"])
            parts.append(d.assign(h=h, decision_date=k, x=0.0, D=0.0))
    records = pd.concat(parts, ignore_index=True)
    flat = curve.Curve(shares={(d,): np.full(30, 1 / 30) for d in (1, 2, 3)}, group=("wave",), method="x",
                       target="x", seasons=())
    e = {key: flat for key in (("adjusted", "markdown"), ("adjusted", "exit"), ("raw", "markdown"))}
    rows = candidate.features(records.merge(col[["option_id", "season_code"]], on="option_id"), opt, e,
                              quantity.Uncertainty({2: 0.0}, {2: 0.1}, {2: 1}, ()),
                              dict.fromkeys(col["option_id"], 0.0))
    predicted = rows.loc[candidate.banu_rule(rows), ["option_id", "decision_date"]]
    po = t["purchase_order"]
    rpt = po[(po["type"] == source.REPEAT) & po["option_id"].isin(col["option_id"])]
    actual = rpt[["option_id", "order_date"]].drop_duplicates()
    assert len(actual) > 400
    a = set(map(tuple, predicted.astype({"decision_date": "datetime64[ns]"}).to_numpy().tolist()))
    b = set(map(tuple, actual.astype({"order_date": "datetime64[ns]"}).to_numpy().tolist()))
    assert a == b


@pytest.mark.data
def test_models_more_precise_than_banus_rule():
    """On the SS25 validation rows (the world of the no_rpt arm, with what the arm sees
    at its decision date; `game.validation_rows`) LightGBM's precision is higher than
    Banu's rule's, with the true label (i) (Task 6 pre-run, in the published world:
    0.741 / 0.680). Path 0's preparation and the no_rpt run from the cache (~35 min
    otherwise)."""
    from repeat_order import engine, game

    if not engine.DATA_PATH.exists():
        pytest.skip("no v4 data")
    H = game.preparation(0)
    s = game.validation_rows(H, game.run_arm(H, "no_rpt", "a"))
    s = s[s["season_code"] == "SS25"]
    assert len(s) > 500 and (s["rpt_count"] == 0).all()
    lgbm = candidate.evaluate(s["p_lgbm"].to_numpy() >= candidate.THRESHOLD, s, "true")
    banu = candidate.evaluate(s["banu"].to_numpy(bool), s, "true")
    assert lgbm["precision"] > banu["precision"]
    assert lgbm["recall"] > banu["recall"]
