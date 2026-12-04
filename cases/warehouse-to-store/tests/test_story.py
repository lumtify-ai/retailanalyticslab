"""`warehouse_to_store.story`: the scene of article 1 (spec §6, Ruling R31).

Toy data: four physical stores (A1, A2 Istanbul = Ali; V1, V2 Anatolia = Veli), the
game's 2nd Monday (2025-09-08, index 1). The base scene `X-S` (option X, Women's Alpha):
four stores request (14 units), the DC gives only 2 units to V1 (the proportional cut);
in the four weeks before and after, V1 sells slower than A1–A2 while in stock (R32); the
`rule` beats Lumoda on X (a report column).
Each test breaks one thing of the base scene.
"""

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from warehouse_to_store import story as st

P0 = pd.Timestamp("2025-09-08")          # the game's 2nd Monday
P1 = pd.Timestamp("2025-09-15")

STORES = pd.DataFrame({
    "store_id": ["A1", "A2", "V1", "V2"],
    "name": ["Istanbul 1", "Istanbul 2", "Ankara 1", "Konya 1"],
    "city": ["Istanbul", "Istanbul", "Ankara", "Konya"],
    "region": ["Marmara", "Marmara", "Central Anatolia", "Central Anatolia"],
    "istanbul": [True, True, False, False],
})


# store → (in-stock days in the next 28 days, sales per in-stock day, in-stock days in the
# previous 28 days, sales)
BASE = {"A1": (10, 2, 20, 2), "A2": (4, 1, 20, 2), "V1": (10, 0.5, 20, 1), "V2": (5, 1, 20, 1)}


def _rates(**changed) -> dict:
    return {**BASE, **changed}


def _request(p, sku, option, size_set, requests: dict) -> pd.DataFrame:
    return pd.DataFrame({"date": p, "store_id": list(requests), "product_id": sku, "option_id": option,
                         "size_set": size_set, "request": list(requests.values())})


def _shipment(p, sku, shipped: dict) -> pd.DataFrame:
    return pd.DataFrame({"date": p, "store_id": list(shipped), "product_id": sku, "units": list(shipped.values())})


def _daily(sku, store, start, in_stock_days, sales_per_day, n=28, empty_sales=0):
    """`n` days: the first `in_stock_days` days in stock, `sales_per_day` sold on each; then
    empty."""
    t = pd.date_range(start, periods=n, freq="D")
    s = np.arange(n) < in_stock_days
    units = np.where(s, sales_per_day, empty_sales)
    return (pd.DataFrame({"date": t, "store_id": store, "product_id": sku, "units": units}),
            pd.DataFrame({"date": t, "store_id": store, "product_id": sku, "in_stock": s}))


def _data(sku="X-S", option="X", size_set="Women's Alpha", p=P0, requests=None, shipped=None,
          rates=None, metric=None):
    """One scene: requests, shipments, daily sales / in-stock, rule metric."""
    requests = requests or {"A1": 5, "A2": 3, "V1": 4, "V2": 2}
    shipped = shipped if shipped is not None else {"V1": 2}
    # store → (in-stock days in the next 28 days, sales per in-stock day, in-stock days in the
    # previous 28 days, sales)
    rates = rates or BASE
    sal, sto = [], []
    for m, (sd, sa, bsd, bsa) in rates.items():
        a, b = _daily(sku, m, p, sd, sa)
        c, d = _daily(sku, m, p - pd.Timedelta(28, unit="D"), bsd, bsa)
        sal += [a, c]
        sto += [b, d]
    sales = pd.concat(sal, ignore_index=True)
    sales["units"] = sales["units"].astype(float)
    metric = metric or (70.0, 60.0, 30.0, 40.0)
    return {
        "requests": _request(p, sku, option, size_set, requests),
        "shipments": _shipment(p, sku, shipped),
        "sales": sales,
        "in_stock": pd.concat(sto, ignore_index=True),
        "rule_metrics": pd.DataFrame({"option_id": [option], "availability_rule": [metric[0]],
                                      "availability_lumoda": [metric[1]], "lost_sales_rate_rule": [metric[2]],
                                      "lost_sales_rate_lumoda": [metric[3]]}),
    }


def _merge(*data) -> dict:
    return {a: pd.concat([v[a] for v in data], ignore_index=True) for a in data[0]}


def _f(v) -> pd.DataFrame:
    t = st.store_table(v["requests"], v["shipments"], v["sales"], v["in_stock"], STORES)
    return st.features(t, v["rule_metrics"])


def _flag(v) -> pd.Series:
    f = _f(v)
    return st.flags(f).iloc[0]


def _choose(v, force=None) -> st.Story:
    return st.choose(v["requests"], v["shipments"], v["sales"], v["in_stock"], STORES, v["rule_metrics"], force=force)


# ---------------------------------------------------------------- criteria


def test_base_scene_meets_every_criterion():
    b = _flag(_data())
    assert list(b.index) == list(st.CRITERIA) == ["cut", "two_regions", "before_too", "after_too", "sized"]
    assert b.all()


def test_feature_numbers():
    f = _f(_data()).iloc[0]
    assert (f["request_total"], f["shipped_total"]) == (14, 2)
    assert (f["n_ali_not_shipped"], f["n_veli_shipped"]) == (2, 1)
    assert f["monday_index"] == 1
    # Ali not shipped: A1 10 days × 2 + A2 4 days × 1 = 24 / 14 days; Veli shipped: V1 10 × 0.5 = 5 / 10
    assert (f["sd_ali"], f["sales_ali"], f["sd_veli"], f["sales_veli"]) == (14, 24, 10, 5)
    assert f["rate_ali"] == pytest.approx(24 / 14) and f["rate_veli"] == pytest.approx(0.5)
    # before: Ali 2 × 20 days × 2 = 80 / 40; Veli V1 20 / 20
    assert (f["before_sd_ali"], f["before_sales_ali"], f["before_sd_veli"], f["before_sales_veli"]) == (40, 80, 20, 20)
    assert f["before_rate_ali"] == pytest.approx(2.0) and f["before_rate_veli"] == pytest.approx(1.0)


def test_cut_request_must_exceed_the_dc():
    v = _data(shipped={"A1": 5, "A2": 3, "V1": 4, "V2": 2})
    assert not _flag(v)["cut"]


def test_two_regions_needs_ali_not_shipped_and_veli_shipped():
    assert not _flag(_data(shipped={"A1": 1}))["two_regions"]                    # the goods went to Ali
    assert not _flag(_data(requests={"V1": 4, "V2": 2}))["two_regions"]          # Ali did not request
    assert not _flag(_data(shipped={}))["two_regions"]                           # nothing went


def test_before_too_the_history_at_the_decision():
    b = _flag(_data(rates=_rates(V1=(10, 0.5, 20, 3))))                        # V1 fast before
    assert not b["before_too"] and b["after_too"]
    b = _flag(_data(rates=_rates(A1=(10, 2, 0, 2), A2=(4, 1, 0, 2))))           # Ali out of stock before
    assert not b["before_too"]


def test_after_too_in_stock_day_rate():
    b = _flag(_data(rates=_rates(V1=(10, 3, 20, 1))))                          # V1 fast after
    assert not b["after_too"] and b["before_too"]
    assert not _flag(_data(rates=_rates(A1=(0, 2, 20, 2), A2=(0, 1, 20, 2))))["after_too"]   # undefined


def test_rate_ignores_sales_on_empty_days():
    """A sale on an out-of-stock day (an arrival day) does not enter the in-stock-day rate."""
    v = _data()
    v["sales"].loc[(v["sales"]["store_id"] == "V1") & (v["sales"]["units"] == 0), "units"] = 9.0
    f = _f(v).iloc[0]
    assert f["sales_veli"] == 5 and f["sd_veli"] == 10


def test_rule_better_is_a_report_column_not_on_the_ladder():
    assert "rule_better" not in st.CRITERIA and "rule_better" not in st.RELAXABLE

    def rb(metric):
        return bool(st.rule_better(_f(_data(metric=metric))).iloc[0])

    assert rb((50.0, 60.0, 30.0, 40.0))                                         # only the loss better
    assert rb((70.0, 60.0, 50.0, 40.0))                                         # only availability better
    assert not rb((50.0, 60.0, 50.0, 40.0))
    v = _data(metric=(50.0, 60.0, 50.0, 40.0))
    assert _flag(v).all()                                                       # rule worse, scene meets all
    v["rule_metrics"]["option_id"] = "OTHER"
    assert not st.rule_better(_f(v)).iloc[0]                                    # no metric


def test_sized():
    assert not _flag(_data(sku="Y-STD", option="Y", size_set="One Size"))["sized"]


def test_funnel():
    v = _merge(_data(), _data(sku="X-M", shipped={"A1": 5, "A2": 3, "V1": 4, "V2": 2}))
    h = dict(st.funnel(st.flags(_f(v))))
    assert h == {"pool": 2, "cut": 1, "two_regions": 1, "before_too": 1, "after_too": 1, "sized": 1}


def test_evidence_poisson_z():
    k = st.evidence(_f(_data())).iloc[0]
    # after: (24/14 − 0.5) / √(24/14² + 5/10²); before: (2 − 1) / √(80/40² + 20/20²)
    za = (24 / 14 - 0.5) / np.sqrt(24 / 14**2 + 5 / 10**2)
    zb = 1.0 / np.sqrt(80 / 40**2 + 20 / 20**2)
    assert k["z_after"] == pytest.approx(za) and k["z_before"] == pytest.approx(zb)
    assert k["evidence"] == pytest.approx(min(za, zb)) and k["scale"]
    k = st.evidence(_f(_data(rates=_rates(V1=(10, 0, 20, 1))))).iloc[0]          # V1 never sold: s ≥ 1 counts
    assert k["z_after"] == pytest.approx((24 / 14) / np.sqrt(24 / 14**2 + 1 / 10**2))


# ---------------------------------------------------------------- ladder


def _two(x: dict, z: dict) -> dict:
    """Two scenes; the rule metric at the base value for both options."""
    v = _merge(_data(**x), _data(**z))
    v["rule_metrics"] = pd.concat([_data(option=x.get("option", "X"))["rule_metrics"],
                                   _data(option=z.get("option", "Z"))["rule_metrics"]])
    return v


def test_ladder_full_match_first_place_evidence():
    """Two scenes meeting every criterion: the one with the larger evidence (the smaller z of
    the two windows) first."""
    v = _two({}, {"sku": "Z-S", "option": "Z", "rates": _rates(V1=(10, 1.5, 20, 1))})
    h = _choose(v)
    assert (h.option_id, h.sku, h.relaxed) == ("X", "X-S", [])
    assert h.alternative == "Z:Z-S"


def test_ladder_scale_preference():
    """A scene whose total request is below a carton stays behind, even with strong evidence."""
    strong = _rates(V1=(10, 0.1, 20, 0.5))
    small = {"sku": "Z-S", "option": "Z", "rates": strong, "requests": {"A1": 2, "A2": 1, "V1": 2, "V2": 1},
             "shipped": {"V1": 1}}
    assert _choose(_two({}, small)).sku == "X-S"
    large = {**small, "requests": {"A1": 2, "A2": 2, "V1": 2, "V2": 1}}           # 7 = one carton
    assert _choose(_two({}, large)).sku == "Z-S"


def test_relaxing_order_sized_first():
    """No scene meets all: one fails only `sized`, the other only `after_too` → `sized` is
    relaxed first."""
    v = _two({"sku": "Y-STD", "option": "Y", "size_set": "One Size"},
             {"sku": "X-S", "option": "X", "rates": _rates(V1=(10, 3, 20, 1))})
    h = _choose(v)
    assert (h.sku, h.relaxed) == ("Y-STD", ["sized"])
    assert h.alternative == "X:X-S"


def test_relaxing_order_after_before_before():
    """One fails only `before_too`, the other only `after_too` → `after_too` is relaxed
    (the information at the decision is relaxed last)."""
    v = _two({"sku": "X-S", "option": "X", "rates": _rates(V1=(10, 0.5, 20, 3))},
             {"sku": "Z-S", "option": "Z", "rates": _rates(V1=(10, 3, 20, 1))})
    h = _choose(v)
    assert (h.sku, h.relaxed) == ("Z-S", ["after_too"])


def test_never_relaxed_not_relaxed_error_if_not_found():
    v = _data(shipped={"A1": 5, "A2": 3, "V1": 4, "V2": 2})       # no cut
    with pytest.raises(LookupError, match="funnel"):
        _choose(v)


def test_force():
    v = _two({}, {"sku": "Z-S", "option": "Z", "rates": _rates(V1=(10, 3, 20, 1))})
    h = _choose(v, force=("Z", "Z-S"))
    assert (h.option_id, h.sku, h.relaxed) == ("Z", "Z-S", ["after_too"])
    assert h.alternative == "X:X-S"
    with pytest.raises(LookupError):
        _choose(v, force=("Q", "Q-S"))                               # not in the pool
    with pytest.raises(ValueError):
        _choose(v, force=("X", "Z-S"))                               # the SKU is another option's


def test_force_chooses_even_if_a_never_relaxed_fails():
    v = _two({}, {"sku": "Z-S", "option": "Z", "shipped": {"A1": 5, "A2": 3, "V1": 4, "V2": 2}})
    h = _choose(v, force=("Z", "Z-S"))
    assert "cut" in h.relaxed and "two_regions" in h.relaxed


def test_story_stores():
    h = _choose(_data())
    assert h.monday == date(2025, 9, 8) and h.monday_index == 1
    assert h.ali_stores == ["A1", "A2"] and h.veli_stores == ["V1", "V2"]
    assert h.shipped == ["V1"] and h.not_shipped == ["A1", "A2", "V2"]
    assert h.alternative is None


def test_forced_sku_best_monday():
    """If the same SKU was requested on two Mondays, forcing takes the Monday failing the
    fewest criteria (on 2025-09-08 the DC met all, no cut; 09-15 meets every criterion)."""
    v = _data(p=P1)
    full = {"A1": 5, "A2": 3, "V1": 4, "V2": 2}
    v["requests"] = pd.concat([_request(P0, "X-S", "X", "Women's Alpha", full), v["requests"]], ignore_index=True)
    v["shipments"] = pd.concat([_shipment(P0, "X-S", full), v["shipments"]], ignore_index=True)
    h = _choose(v, force=("X", "X-S"))
    assert h.monday == date(2025, 9, 15) and h.monday_index == 2 and h.relaxed == []


def test_parse_choice():
    assert st.parse_choice("MDL1-BLK:MDL1-BLK-S") == ("MDL1-BLK", "MDL1-BLK-S")
    for bad in ("MDL1-BLK", "a:", ":b", "a:b:c"):
        with pytest.raises(ValueError):
            st.parse_choice(bad)


def test_canonical_order_of_skus_and_stores():
    """Ids sort in the Turkish edition's order, not as English text: a black SKU (BLK,
    Turkish SYH) sorts after a burgundy one (BUR, Turkish BRD), and ties of the ladder break
    the same way."""
    v = _two({"sku": "MDL1-BLK-S", "option": "MDL1-BLK"}, {"sku": "MDL1-BUR-S", "option": "MDL1-BUR"})
    f = _f(v)
    assert list(f["product_id"]) == ["MDL1-BUR-S", "MDL1-BLK-S"]
    h = _choose(v)                                       # equal evidence: the canonical first wins
    assert h.sku == "MDL1-BUR-S"


# ---------------------------------------------------------------- censoring example


def test_censoring_example_largest_gap():
    s1, t1 = _daily("X-S", "A1", P0, 7, 4)          # 7 in-stock days × 4: calendar 1.0, in stock 4.0
    s2, t2 = _daily("X-S", "V1", P0, 28, 2)         # always in stock: gap 0
    s3, t3 = _daily("X-S", "A2", P0, 3, 9)          # a large gap but few in-stock days
    sales, in_stock = pd.concat([s1, s2, s3]), pd.concat([t1, t2, t3])
    assert st.censoring_example(sales, in_stock) == ("A1", "X-S")
    h = st.cell_rates(sales, in_stock).set_index("store_id")
    assert h.loc["A1", "rate_calendar"] == pytest.approx(1.0) and h.loc["A1", "rate_in_stock"] == pytest.approx(4.0)
    assert (h.loc["A1", "calendar_days"], h.loc["A1", "in_stock_days"]) == (28, 7)
    with pytest.raises(LookupError):
        st.censoring_example(s2, t2)                  # a cell without any empty day


# ---------------------------------------------------------------- input


def test_check_input():
    game = {"runs": {"lumoda_unconstrained": {"key": "a"}, "demo_rule_a100_unconstrained": {"key": "b"}}}
    good = {"lumoda": {"name": "lumoda_unconstrained", "key": "a"},
            "rule": {"name": "demo_rule_a100_unconstrained", "key": "b"}}
    st.check_input({"runs": good}, game)
    with pytest.raises(RuntimeError, match="stale"):
        st.check_input({"runs": {**good, "rule": {"name": "demo_rule_a100_unconstrained", "key": "x"}}}, game)
    with pytest.raises(RuntimeError, match="R31"):
        st.check_input({"runs": {**good, "rule": {"name": "rule_ref", "key": "b"}}}, game)
    with pytest.raises(RuntimeError):
        st.check_input({"runs": {"lumoda": good["lumoda"]}}, game)
    with pytest.raises(RuntimeError, match="grid"):
        st.check_input({"runs": good}, {"runs": {"lumoda_unconstrained": {"key": "a"}}})


def test_read_input_missing_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="story-input"):
        st.read_input(tmp_path / "none", tmp_path / "game.json")


def test_summary_json_writable():
    v = _data()
    t = st.store_table(v["requests"], v["shipments"], v["sales"], v["in_stock"], STORES)
    f = st.features(t, v["rule_metrics"])
    h = st.choose(v["requests"], v["shipments"], v["sales"], v["in_stock"], STORES, v["rule_metrics"], table=t, f=f)
    products = pd.DataFrame({"product_id": ["X-S"], "option_id": ["X"], "model_name": ["Dress"], "colour": ["Black"],
                             "subcategory": ["Dress"], "line": ["Collection"], "size": ["S"],
                             "launch_date": [pd.Timestamp("2025-08-25")]})
    o = st.summary(h, t, f, STORES, products)
    json.dumps(o, default=st._json_value)
    assert o["option_id"] == "X" and o["monday_number"] == 2 and o["days_since_launch"] == 14
    assert [m["store_id"] for m in o["stores"]] == ["A1", "A2", "V1", "V2"]
    a1 = o["stores"][0]
    assert (a1["request"], a1["shipped"], a1["person"], a1["after"]["in_stock_days"]) == (5, 0, "Ali", 10)
    assert o["groups"]["ali_not_shipped"]["rate"] == pytest.approx(24 / 14)
    assert o["rule_metrics"]["availability_rule"] == 70.0 and o["rule_better"]
    assert o["criteria"] == {c: True for c in st.CRITERIA} and o["evidence"]["scale"]
    assert o["evidence"]["evidence"] == pytest.approx(min(o["evidence"]["z_before"], o["evidence"]["z_after"]))
