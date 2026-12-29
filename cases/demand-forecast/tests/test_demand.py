"""Rebuilding: a known demand, an empty shelf, a full shelf."""

import numpy as np
import pandas as pd

from demand_forecast.demand import rebuild


def example(shelf, seed=0, O=40, M=12, H=20):
    """A multiplicative truth: rate(product, week) × store × size; sales = Poisson(truth × days on the shelf / 7)."""
    r = np.random.default_rng(seed)
    st, sz = r.uniform(0.5, 2, M), np.array([0.2, 0.35, 0.3, 0.15])
    s = []
    for o in range(O):
        level, curve = r.uniform(20, 60), np.exp(-np.arange(H) / 12)
        for h in range(H):
            for m in range(M):
                for b in range(4):
                    days = shelf(r, o, h, m, b)
                    truth = level * curve[h] * st[m] * sz[b]
                    s.append((f"O{o}", f"M{m}", f"B{b}", h, days, r.poisson(truth * days / 7), truth))
    d = pd.DataFrame(s, columns=["option_id", "store", "size", "age", "days", "sales", "truth"])
    return d.assign(season="S", subcategory="A", category="U", returns=0.0, launch=pd.Timestamp("2024-01-01"), markdown=pd.Timestamp("2024-01-01") + pd.Timedelta(days=7 * H))


def test_on_a_full_shelf_demand_is_sales():
    d = example(lambda *_: 7)
    r = rebuild(d)
    assert np.allclose(r["demand"], r["sales"], rtol=1e-6)


def test_on_an_emptying_shelf_it_finds_the_known_demand():
    # In half of the products the sizes run out at random after the middle of the period
    d = example(lambda r, o, h, m, b: 7 if o % 2 or h < 6 else int(r.random() < 0.5) * 7)
    r, g = rebuild(d).set_index("option_id"), d.groupby("option_id")["truth"].sum()
    assert r["sales"].sum() < 0.9 * g.sum()
    assert abs(r["demand"].sum() / g.sum() - 1) < 0.02
    assert (r["demand"] / g - 1).abs().max() < 0.10


def test_in_a_week_sold_out_in_the_whole_chain_the_common_curve_is_used():
    d = example(lambda r, o, h, m, b: 0 if o == 0 and h >= 10 else 7)
    r, g = rebuild(d).set_index("option_id"), d.groupby("option_id")["truth"].sum()
    assert r.loc["O0", "sales"] < 0.8 * g["O0"]
    assert abs(r.loc["O0", "demand"] / g["O0"] - 1) < 0.05


def test_no_demand_is_written_for_a_closed_store():
    d = example(lambda r, o, h, m, b: 0 if m == 0 and h >= 10 else 7)
    is_open = lambda st, h: ~((st == "M0") & (h >= np.datetime64("2024-03-11")))
    r = rebuild(d, is_open)
    assert np.allclose(r["demand"], r["sales"], rtol=1e-6)
    assert rebuild(d)["demand"].sum() > r["demand"].sum()


def test_the_rows_come_out_in_the_order_of_the_ids_whatever_order_they_came_in():
    """Options come out in the order of their ids, not of their first row: the sums further on run in that order."""
    d = example(lambda r, o, h, m, b: 7 if h < 12 else int(r.random() < 0.6) * 7, O=12)
    a, b = rebuild(d), rebuild(d.sample(frac=1.0, random_state=3))
    assert list(a["option_id"]) == list(b["option_id"]) == sorted(d["option_id"].unique())
    assert np.allclose(a["demand"], b["demand"], rtol=1e-9)
