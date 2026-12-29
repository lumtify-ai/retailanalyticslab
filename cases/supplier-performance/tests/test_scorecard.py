"""The scorecard and the like-for-like price: examples by hand and a known effect found again."""

import numpy as np
import pandas as pd
import pytest

from supplier_performance import scorecard as K

SUP = pd.DataFrame({"supplier_id": ["SUP1", "SUP2", "SUP3", "SUP4"], "specialism": ["knits", "wovens", "knits", "denim"],
                    "origin": ["Domestic", "Far East", "Domestic", "Nearshore"], "repeat_order_weeks": [5, 13, 5, 8]})


def test_scorecard_by_hand():
    d = pd.DataFrame({"supplier_id": ["SUP1", "SUP1", "SUP2"], "units": [100, 300, 200], "defective": [10, 0, 4], "sample_size": [34, 38, 36],
                      "deviation": [-1, 2, 9]})
    k = K.scorecard(d, SUP)
    assert k.loc["SUP1", "defect_rate"] == pytest.approx(10 / 400)         # by the units ordered, not by the sample
    assert k.loc["SUP1", "wrong_rate"] == pytest.approx((10 / 34) / 2)
    assert (k.loc["SUP1", "late_share"], k.loc["SUP1", "past_launch"], k.loc["SUP2", "overrun_days"]) == (0.5, 0.0, 2.0)
    assert np.isnan(k.loc["SUP3", "deliveries"])


def _models(n=600, seed=1):
    r = np.random.default_rng(seed)
    sub = r.choice(["T-shirt", "Jumper", "Shirt"], n)
    sup = r.choice(["SUP1", "SUP2", "SUP3"], n)
    base = pd.Series(sub).map({"T-shirt": 120, "Jumper": 340, "Shirt": 260}).to_numpy()
    effect = pd.Series(sup).map({"SUP1": 1.1, "SUP2": 0.9, "SUP3": 1.0}).to_numpy()
    spec = np.where(((sup != "SUP2") & (sub != "Shirt")) | ((sup == "SUP2") & (sub == "Shirt")), 0.93, 1.0)
    return pd.DataFrame({"model": np.arange(n), "supplier_id": sup, "subcategory": sub, "fabric": r.choice(["cotton", "wool"], n),
                         "price_segment": r.choice(["mid", "entry"], n), "cost": base * effect * spec * np.exp(r.normal(0, 0.05, n)), "units": 100})


def test_like_for_like_price_finds_what_is_known():
    f = K.LikeForLikePrice(_models(), SUP)
    e = f.index / f.index[:3].mean()
    assert e[:3] == pytest.approx([1.1, 0.9, 1.0], abs=0.02)
    assert f.specialist_discount == pytest.approx(0.93, abs=0.02)
    assert f.index[3] == pytest.approx(1.0)                                # no model at all: the average
    x = f.multiplier(["Shirt"])[0]
    assert x[1] / x[0] == pytest.approx(0.9 * 0.93 / 1.1, abs=0.02)


def test_few_models_are_pulled_to_the_average():
    m = _models()
    one = m[m["supplier_id"] == "SUP1"].iloc[:1]
    one = one.assign(cost=one["cost"] * 1.5)                               # a single model, dear by chance
    f = K.LikeForLikePrice(pd.concat([m[m["supplier_id"] != "SUP1"], one]), SUP)
    assert 1.0 < f.index[0] < 1.6 and f.error[0] > f.error[1]


def test_the_raw_average_measures_the_product_mix():
    m = _models()
    t2 = m["supplier_id"] == "SUP2"
    few = m[t2 & (m["subcategory"] != "Jumper")].iloc[:8]                  # the cheapest supplier makes almost only the dear product
    m = pd.concat([m[~t2 | (m["subcategory"] == "Jumper")], few])
    h, e = K.raw_price(m, SUP), K.LikeForLikePrice(m, SUP).index
    assert h[1] == np.nanmax(h) and e[1] == e[:3].min()


def test_no_product_in_common_cannot_be_compared():
    m = _models()
    m = m[(m["supplier_id"] != "SUP2") | (m["subcategory"] == "Jumper")]   # the specialist discount cannot be told from SUP2's effect
    assert K.LikeForLikePrice(m, SUP).index[1] == pytest.approx(1.0, abs=0.02)


def test_bridges():
    m = pd.DataFrame({"supplier_id": ["SUP1", "SUP2", "SUP2", "SUP3", "SUP4"], "subcategory": ["Jumper", "Jumper", "Scarf", "Scarf", "Jeans"]})
    assert K.bridges(m) == [("SUP1", "SUP2", "SUP3"), ("SUP4",)]


def test_the_design_columns_come_in_the_turkish_order_whatever_the_row_order():
    """The columns of the price model's design matrix follow `ordering`, not the alphabet and not the order of the rows."""
    m = _models()
    f, g = K.LikeForLikePrice(m, SUP), K.LikeForLikePrice(m.iloc[::-1].reset_index(drop=True), SUP)
    assert f.columns == g.columns == [("subcategory", "Shirt"), ("subcategory", "Jumper"), ("subcategory", "T-shirt"), ("fabric", "cotton"),
                                      ("fabric", "wool"), ("price_segment", "entry"), ("price_segment", "mid")]
