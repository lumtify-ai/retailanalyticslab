"""`sku_rationalisation.model`: comparing the two worlds (if I carry / if I cut), spreading the cut option's
demand over the rest and building `Inputs` from the decision-moment data. The toy inputs are written by hand;
`build_inputs` runs in the toy v4 world (`toy.py`).

Ported from the Turkish `tests/test_model.py`. The toy's subcategories are the glossary's English names; its
made-up price segments are `entry`, `mid` and `premium`."""

import dataclasses

import numpy as np
import pandas as pd
import pytest
from toy import T, connect, tables

from sku_rationalisation import model, rule, simulation, source
from sku_rationalisation.constants import DEMAND_RATIO_MIN

COST = 100.0
MARGIN = 80.0


def _candidates(rows) -> pd.DataFrame:
    """rows: (option_id, subcategory, price_segment, plan_units[, cost])."""
    r_ = [(o, a, s, a, (r[0] if r else COST), 2.5 * (r[0] if r else COST), q) for o, a, s, q, *r in rows]
    return pd.DataFrame(r_, columns=["option_id", "subcategory", "price_segment", "category",
                                     "cost_price", "list_price", "plan_units"])


def _history(rows) -> pd.DataFrame:
    """rows: (option_id, subcategory, price_segment, plan_units | None, sales_units_t, closed[, revenue])."""
    r_ = []
    for o, a, s, q, n, k, *c in rows:
        revenue = c[0] if c else n * (COST + MARGIN)
        r_.append((o, "SS23", a, s, COST, 2.5 * COST, q, n, revenue, 120, k))
    g = pd.DataFrame(r_, columns=["option_id", "season_code", "subcategory", "price_segment", "cost_price",
                                  "list_price", "plan_units", "sales_units_t", "revenue_t", "days_t", "closed"])
    return g.astype({"plan_units": "Int64", "sales_units_t": "int64"})


def _share(shares: dict[str, float]) -> pd.DataFrame:
    return pd.DataFrame({"subcategory": list(shares), "share": list(shares.values()),
                         "event_count": 500, "source": "subcategory"})


def _margin(groups, value: float = MARGIN) -> pd.Series:
    idx = pd.MultiIndex.from_tuples(groups, names=["subcategory", "price_segment"])
    return pd.Series(value, index=idx, name="margin")


def _inputs(candidates, demand=None, share=0.30, history=None) -> model.Inputs:
    groups = sorted(set(zip(candidates["subcategory"], candidates["price_segment"])))
    subs = sorted({a for a, _ in groups})
    if history is None:     # a past that sells ~fully in every subcategory (ratio 1)
        history = _history([(f"H{a}{i}", a, "mid", 100, 100, True) for a in subs
                            for i in range(DEMAND_RATIO_MIN)])
    return model.Inputs(candidates=candidates, history=history, share=_share({a: share for a in subs}),
                        demand=None if demand is None else pd.Series(demand, dtype="float64"),
                        margin=_margin(groups))


# ---------------------------------------------------------------------------
# value
# ---------------------------------------------------------------------------


def test_cuts_if_net_is_negative():
    """An option most of whose planned units will not sell (Z: 1,000 bought, demand 100) is cut; one whose
    demand exceeds its plan (G) is carried. The values by hand: carry = sold × (cost + margin) − cost × plan;
    cut = share × sold × margin (R14: the demand the plan cannot meet moves in both worlds)."""
    a = _candidates([("Z", "Jumper", "mid", 1000), ("G", "Jumper", "mid", 500)])
    d = model.value(_inputs(a, demand={"Z": 100.0, "G": 800.0}, share=0.30)).set_index("option_id")
    assert list(model.value(_inputs(a, demand={"Z": 100.0, "G": 800.0})).columns) == [
        "option_id", "expected_carry", "expected_cut", "net", "cut"]
    assert d.loc["Z", "expected_carry"] == pytest.approx(100 * (COST + MARGIN) - COST * 1000)     # −82,000
    assert d.loc["Z", "expected_cut"] == pytest.approx(0.30 * 100 * MARGIN)                       # 2,400
    assert d.loc["G", "expected_carry"] == pytest.approx(500 * (COST + MARGIN) - COST * 500)      # 40,000
    assert d.loc["G", "expected_cut"] == pytest.approx(0.30 * 500 * MARGIN)                       # min(800, 500)
    assert d["net"].to_dict() == pytest.approx((d["expected_carry"] - d["expected_cut"]).to_dict())
    assert d["cut"].to_dict() == {"Z": True, "G": False}
    assert d["cut"].dtype == bool


def test_without_demand_from_the_past_ratio():
    """`demand=None`: expected demand is plan × the subcategory's mean realised ÷ plan, expected sales plan ×
    mean min(ratio, 1). The Jumper past sold a quarter of its plan → the Jumper option is cut; the Shirt beat
    its plan (ratio 1.5; sales clipped to the plan) → carried. Open-season rows and rows with an unknown plan
    (before the window) do not count: if they did, Jumper's ratio would rise to 1."""
    n = DEMAND_RATIO_MIN
    g = _history([(f"K{i}", "Jumper", "mid", 400, 100, True) for i in range(n)]
                 + [(f"G{i}", "Shirt", "entry", 100, 150, True) for i in range(n)]
                 + [(f"KA{i}", "Jumper", "mid", 100, 100, False) for i in range(3 * n)]     # open season
                 + [(f"KN{i}", "Jumper", "mid", None, 5000, True) for i in range(3 * n)])  # like AW22: plan NA
    a = _candidates([("Z", "Jumper", "mid", 1000), ("G", "Shirt", "entry", 200)])
    b = model.expected(_inputs(a, history=g)).set_index("option_id")
    assert b.loc["Z", "expected_demand"] == pytest.approx(250.0)
    assert b.loc["Z", "expected_sales"] == pytest.approx(250.0)
    assert b.loc["G", "expected_demand"] == pytest.approx(300.0)
    assert b.loc["G", "expected_sales"] == pytest.approx(200.0)
    d = model.value(_inputs(a, history=g)).set_index("option_id")
    assert d["cut"].to_dict() == {"Z": True, "G": False}


def test_subcategory_with_few_rows_falls_back_to_the_chain_ratio():
    """A subcategory with fewer closed rows than `DEMAND_RATIO_MIN` takes the ratio of all the chain's closed
    rows; the distribution is the rows themselves (mean min(ratio, 1) ≠ min(mean ratio, 1))."""
    n = DEMAND_RATIO_MIN
    g = _history([(f"K{i}", "Jumper", "mid", 100, (50 if i % 2 else 150), True) for i in range(n)]
                 + [(f"M{i}", "Coat", "premium", 100, 20, True) for i in range(n - 1)])
    o = model.ratio_table(g, ["Jumper", "Coat", "Scarf"]).set_index("subcategory")
    assert o.loc["Jumper", "source"] == "subcategory" and o.loc["Jumper", "n"] == n
    assert o.loc["Jumper", "demand_ratio"] == pytest.approx(1.0)
    assert o.loc["Jumper", "sales_ratio"] == pytest.approx(0.75)        # (0.5 + 1) ÷ 2
    chain = np.r_[np.where(np.arange(n) % 2, 0.5, 1.5), np.full(n - 1, 0.2)]
    for sub in ("Coat", "Scarf"):                                        # few rows and no rows at all
        assert o.loc[sub, "source"] == "chain" and o.loc[sub, "n"] == 2 * n - 1
        assert o.loc[sub, "demand_ratio"] == pytest.approx(chain.mean())
        assert o.loc[sub, "sales_ratio"] == pytest.approx(np.minimum(chain, 1).mean())


def test_cutting_is_cheap_at_a_high_share():
    """The same option at shares 0.40 and 0.20: at 0.40 more of the demand moves to the group's other options,
    the gain from cutting (`expected_cut`) is twice as large, the net smaller; carrying's value does not depend
    on the share."""
    a = _candidates([("Z", "T-shirt", "entry", 600), ("Y", "T-shirt", "entry", 600)])
    demand = {"Z": 300.0, "Y": 900.0}
    d40 = model.value(_inputs(a, demand=demand, share=0.40)).set_index("option_id")
    d20 = model.value(_inputs(a, demand=demand, share=0.20)).set_index("option_id")
    assert d40.loc["Z", "expected_cut"] > d20.loc["Z", "expected_cut"]
    assert d40.loc["Z", "expected_cut"] == pytest.approx(2 * d20.loc["Z", "expected_cut"])
    assert d40.loc["Z", "expected_carry"] == pytest.approx(d20.loc["Z", "expected_carry"])
    assert d40.loc["Z", "net"] < d20.loc["Z", "net"]


def test_share_is_read_by_subcategory():
    """The share is looked up by `subcategory` (Ruling R11: the `transfer_share` output as it is); a missing
    subcategory and a missing demand raise."""
    a = _candidates([("Z", "T-shirt", "entry", 600), ("M", "Coat", "premium", 100)])
    g = dataclasses.replace(_inputs(a, demand={"Z": 300.0, "M": 100.0}),
                            share=_share({"T-shirt": 0.40, "Coat": 0.10}).assign(source=["subcategory", "chain"]))
    b = model.expected(g).set_index("option_id")
    assert b.loc["Z", "share"] == 0.40 and b.loc["M", "share"] == 0.10
    with pytest.raises(ValueError, match="Coat"):
        model.value(dataclasses.replace(g, share=_share({"T-shirt": 0.4})))
    with pytest.raises(ValueError, match="M"):
        model.value(dataclasses.replace(g, demand=pd.Series({"Z": 300.0})))
    with pytest.raises(ValueError, match="margin"):
        model.value(dataclasses.replace(g, margin=_margin([("T-shirt", "entry")])))
    for bad in (np.nan, -0.1, 1.2):                    # a NaN share would make net NaN and cut silently False
        with pytest.raises(ValueError, match="Coat"):
            model.value(dataclasses.replace(g, share=_share({"T-shirt": 0.4, "Coat": bad})))


def test_zero_planned_units_rejected():
    """A candidate with 0 planned units: cutting and carrying change nothing; the model and the rule raise."""
    a = _candidates([("Z", "Jumper", "mid", 0), ("G", "Jumper", "mid", 500)])
    with pytest.raises(ValueError, match="0 planned units"):
        model.value(_inputs(a, demand={"Z": 10.0, "G": 600.0}))
    with pytest.raises(ValueError, match="0 planned units"):
        model.value(_inputs(a))
    with pytest.raises(ValueError, match="0 planned units"):
        rule.cut(a)


# ---------------------------------------------------------------------------
# multipliers
# ---------------------------------------------------------------------------


def test_multipliers_spread_the_cut_demand():
    """0 for the cut option; the rest of the same (subcategory, price segment) group get extra units of Σ share
    × cut demand, by plan share; a group with no cut is not in the map; in a group cut whole the demand has
    nowhere to go (only 0)."""
    a = _candidates([("Z", "Jumper", "mid", 1000), ("G1", "Jumper", "mid", 500), ("G2", "Jumper", "mid", 1500),
                     ("M1", "Coat", "premium", 300), ("M2", "Coat", "premium", 300),
                     ("T1", "T-shirt", "entry", 900), ("T2", "T-shirt", "entry", 900)])
    demand = {"Z": 100.0, "G1": 900.0, "G2": 2000.0, "M1": 400.0, "M2": 500.0, "T1": 50.0, "T2": 60.0}
    g = _inputs(a, demand=demand, share=0.30)
    d = model.value(g)
    assert set(d.loc[d["cut"], "option_id"]) == {"Z", "T1", "T2"}
    c = model.multipliers(g, d)
    assert set(c) == {"Z", "G1", "G2", "T1", "T2"}
    assert c["Z"] == c["T1"] == c["T2"] == 0.0
    plan = a.set_index("option_id")["plan_units"]
    extra = sum((c[o] - 1) * plan[o] for o in ("G1", "G2"))
    s_z = model.expected(g).set_index("option_id").loc["Z", "expected_sales"]
    assert s_z == min(demand["Z"], plan["Z"])
    assert extra == pytest.approx(0.30 * s_z)                               # Σ (c − 1) × q_kept = Σ p × S
    assert c["G1"] == pytest.approx(c["G2"]) and c["G1"] > 1                # by plan share: the same ratio
    assert all(isinstance(k, str) and isinstance(v, float) for k, v in c.items())


def test_multipliers_without_demand_use_the_estimated_demand():
    """`demand=None`: the demand spread is the same estimate as `expected` (plan × mean ratio)."""
    n = DEMAND_RATIO_MIN
    h = _history([(f"K{i}", "Jumper", "mid", 400, 100, True) for i in range(n)])
    a = _candidates([("Z", "Jumper", "mid", 1000, 300.0), ("G", "Jumper", "mid", 500, 10.0)])
    g = _inputs(a, history=h, share=0.20)
    d = model.value(g)
    assert d.set_index("option_id")["cut"].to_dict() == {"Z": True, "G": False}
    c = model.multipliers(g, d)
    assert (c["G"] - 1) * 500 == pytest.approx(0.20 * 1000 * 0.25)          # p × S, S = plan × mean min(R, 1)


def test_oracle_point_does_not_cut_a_best_seller():
    """R14: if the point demand (oracle) is far above the plan (D ≫ q) the demand beyond the plan moves in both
    worlds; a best seller is not cut (the old `p × D` count would cut at D > q ÷ p), one far below its plan
    (D ≪ q) is cut. The multiplier spreads the cut option's `p × min(D, q)`."""
    a = _candidates([("Y", "Jumper", "mid", 100), ("F", "Jumper", "mid", 1000), ("K", "Jumper", "mid", 400)])
    demand = {"Y": 10_000.0, "F": 50.0, "K": 400.0}
    g = _inputs(a, demand=demand, share=0.40)
    d = model.value(g).set_index("option_id")
    assert d["cut"].to_dict() == {"Y": False, "F": True, "K": False}
    assert d.loc["Y", "expected_cut"] == pytest.approx(0.40 * 100 * MARGIN)
    assert d.loc["Y", "net"] == pytest.approx(100 * MARGIN * (1 - 0.40))
    c = model.multipliers(g, d.reset_index())
    assert c["F"] == 0.0
    assert (c["Y"] - 1) * 100 + (c["K"] - 1) * 400 == pytest.approx(0.40 * 50)


def test_arm_that_cuts_nothing_is_lumoda():
    """Review Focus: if the model cuts no option the multiplier map is empty and the simulation key is Lumoda's
    (`multipliers=None`): the arm builds the same world as Lumoda, the gap is 0."""
    a = _candidates([("A", "Jumper", "mid", 500), ("B", "Jumper", "mid", 400), ("C", "Coat", "premium", 300)])
    g = _inputs(a, demand={"A": 600.0, "B": 450.0, "C": 280.0})
    d = model.value(g)
    assert not d["cut"].any()
    c = model.multipliers(g, d)
    assert c == {}
    arm = simulation.prepare("model", path=0, multipliers=c, parameters={}, scale="small")
    lumoda = simulation.prepare("model", path=0, multipliers=None, parameters={}, scale="small")
    assert arm.key == lumoda.key and arm.multipliers is None and arm.cut == ()


def test_multipliers_must_match_value():
    a = _candidates([("A", "Jumper", "mid", 500), ("B", "Jumper", "mid", 400)])
    g = _inputs(a, demand={"A": 600.0, "B": 450.0})
    d = model.value(g)
    with pytest.raises(ValueError):
        model.multipliers(g, d.iloc[:1])


# ---------------------------------------------------------------------------
# margin and build_inputs
# ---------------------------------------------------------------------------


def test_margin_table_from_history_and_chain():
    """If the group's rows with a known plan (seen since launch) are enough, margin = Σ(revenue − sales × cost)
    ÷ Σ sales; if not, the chain's price realisation × the mean list price of the group's candidates − the mean
    cost. Rows with an unknown plan (only the tail of a season before the window is visible) do not count; an
    open season counts as it stands so far."""
    g = _history([("K1", "Jumper", "mid", 100, 100, True, 100 * 200.0),
                  ("K2", "Jumper", "mid", 100, 300, False, 300 * 160.0),
                  ("K3", "Jumper", "mid", 100, 100, True, 100 * 200.0),
                  ("KN", "Jumper", "mid", None, 1000, True, 1000 * 50.0)])     # does not count
    a = _candidates([("C1", "Jumper", "mid", 100), ("C2", "Coat", "premium", 100, 400.0),
                     ("C3", "Coat", "premium", 100, 200.0)])
    m = model.margin_table(g, a).set_index(["subcategory", "price_segment"])
    assert m.loc[("Jumper", "mid"), "margin"] == pytest.approx((20000 + 48000 + 20000) / 500 - COST)
    assert m.loc[("Jumper", "mid"), "source"] == "history" and m.loc[("Jumper", "mid"), "n"] == 3
    rho = (20000 + 48000 + 20000) / (500 * 2.5 * COST)                       # the chain's price realisation
    assert m.loc[("Coat", "premium"), "margin"] == pytest.approx(rho * 2.5 * 300.0 - 300.0)
    assert m.loc[("Coat", "premium"), "source"] == "chain" and m.loc[("Coat", "premium"), "n"] == 0


@pytest.fixture(scope="module")
def con():
    c = connect(tables())
    yield c
    c.close()


def test_history_price_columns(con):
    """`source.history` carries the subcategory, price segment, cost and list price for the margin and
    ratio."""
    g = source.history(con, T).set_index("option_id")
    assert (g.loc["A1", "subcategory"], g.loc["A1", "price_segment"], g.loc["A1", "cost_price"],
            g.loc["A1", "list_price"]) == ("Jumper", "mid", 100.0, 250.0)
    assert g.loc["B2", "cost_price"] == 70.0


def test_build_inputs_toy(con):
    share = _share({"Jumper": 0.25, "Coat": 0.20})
    g = model.build_inputs(con, "AW24", share=share)
    assert list(g.candidates["option_id"]) == ["C1", "C2", "C3"]
    pd.testing.assert_frame_equal(g.history, source.history(con, T))
    assert g.share is share and g.demand is None
    assert set(g.margin.index) == {("Coat", "premium"), ("Coat", "mid"), ("Jumper", "mid")}
    assert g.margin.index.names == ["subcategory", "price_segment"] and (g.margin > 0).all()
    d = model.value(g)
    assert list(d["option_id"]) == ["C1", "C2", "C3"]
    demand = pd.Series({"C1": 10.0, "C2": 70.0, "C3": 30.0})
    assert model.build_inputs(con, "AW24", share=share, demand=demand).demand is demand
    with pytest.raises(ValueError):
        model.build_inputs(con, "SS23", share=share)
