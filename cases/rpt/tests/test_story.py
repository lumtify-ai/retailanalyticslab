import pandas as pd
import pytest
from conftest import toy_tables

from repeat_order import source, story


def test_done_week():
    panel = pd.DataFrame({
        "option_id": ["A"] * 5 + ["B"] * 5,
        "h": list(range(5)) * 2,
        "dc_stock": [400, 300, 100, 5, 0, 400, 300, 200, 100, 50],
        "store_stock": [0, 500, 300, 150, 100, 0, 500, 400, 300, 200],
    })
    opt = pd.DataFrame({"option_id": ["A", "B"], "initial_buy": [1000, 1000]})
    b = story.done_week(panel, opt)
    # A: at h=3 the DC holds 5 ≤ 20 and 155 ≤ 200 → 3; B is never done
    assert b["A"] == 3
    assert "B" not in b.index


# ---------------------------------------------------------------------------
# Store table (toy: can be followed by hand)
# ---------------------------------------------------------------------------


def test_store_table_toy(toy):
    t, opt = toy
    cw = source.cell_week(t, opt, ("SS25",))
    m = story.store_table(t, cw, "OPT-A", 2).set_index("store_id")
    assert set(m.index) == {"S1", "S2"}      # ONL is not a physical store
    # S1 in stock every day: two weeks, 14 days; sales (2 + 1) × 14
    assert m.loc["S1", "sales"] == 42
    assert m.loc["S1", "in_stock_days_mean"] == 14 and m.loc["S1", "out_of_stock_days_mean"] == 0
    assert m.loc["S1", "open_days"] == 14
    # S2: size S in stock the first 3 days, size M 14 days; the size mean (3 + 14) / 2
    assert m.loc["S2", "sales"] == 3
    assert m.loc["S2", "in_stock_days_mean"] == pytest.approx(8.5)
    assert m.loc["S2", "out_of_stock_days_mean"] == pytest.approx(5.5)
    # the 2nd Monday snapshot: S2's size S 0, size M 5
    assert m.loc["S2", "stock"] == 5 and m.loc["S2", "in_stock_sizes"] == 1 and m.loc["S2", "sizes"] == 2
    assert m.loc["S1", "in_stock_sizes"] == 2
    assert m.loc["S1", "name"] == "One"
    # sorted by sales
    assert list(story.store_table(t, cw, "OPT-A", 2)["store_id"]) == ["S1", "S2"]


def test_store_table_no_true_demand(toy):
    """v4 has no lost-sales table: no true-demand columns in store_table."""
    t, opt = toy
    cw = source.cell_week(t, opt, ("SS25",))
    m = story.store_table(t, cw, "OPT-A", 2)
    assert not {"lost_sales", "true_demand", "demand"} & set(m.columns)


# ---------------------------------------------------------------------------
# RPT orders and their fate: small tables computed by hand
# ---------------------------------------------------------------------------


def rpt_tables():
    """Two options with an RPT on the toy: OPT-A (exit 2025-03-10) and OPT-Q (the same period).

    OPT-A: RPT order of 200 (S 120 + M 80), quality rejection 10 → entered 190; arrives
    2025-02-24. From arrival to exit 70 leave the DC for the stores. On the exit morning
    the DC holds 150 (S 120, M 30). After the exit day 130 leave the DC with the outlet
    transfer; 40 units return from the stores to the DC (recall); the last Monday the DC
    holds 60.
    FIFO: the RPT in the DC at exit 150 (= min(190, 150)), 40 went to stores; no goods
    there before (P = 0), the outlet transfer takes 130 from the RPT → 20 left in the DC.

    OPT-Q (a synthetic second option, one SKU): RPT 100, DC at exit 300 → the whole RPT
    is in the DC; 200 there before; outlet transfer 250 → only 50 leave from the RPT,
    50 left in the DC; 0 to stores.
    """
    t = toy_tables()
    day = lambda n: pd.Timestamp("2025-02-10") + pd.Timedelta(days=n)  # noqa: E731
    exit_ = day(28)
    q = t["product"].iloc[[0]].assign(product_id="Q-S", option_id="OPT-Q", model_code="MDLQ")
    t["product"] = pd.concat([t["product"], q], ignore_index=True)
    po = pd.DataFrame({
        "order_id": ["PO2", "PO2", "PO3"], "type": "repeat", "option_id": ["OPT-A", "OPT-A", "OPT-Q"],
        "product_id": ["A-S", "A-M", "Q-S"], "supplier_id": "SUP01",
        "order_date": day(-1), "planned_delivery": day(14), "actual_delivery": day(14),
        "units": [120, 80, 100]})
    t["purchase_order"] = pd.concat([t["purchase_order"], po], ignore_index=True)
    t["quality_control"] = pd.concat([t["quality_control"], pd.DataFrame({
        "order_id": ["PO2", "PO3"], "delivery_date": [day(14), day(14)], "sample_size": [20, 20],
        "defective": [10, 0]})], ignore_index=True)
    dc = t["dc_stock"]
    t["dc_stock"] = pd.concat([dc, pd.DataFrame([
        (exit_, "A-S", 120), (exit_, "A-M", 30), (exit_, "Q-S", 300),
        (day(35), "A-S", 40), (day(35), "A-M", 20), (day(35), "Q-S", 350),
    ], columns=["date", "product_id", "units"])], ignore_index=True)
    extra = pd.DataFrame({
        "date": [day(16), day(16), exit_, exit_, exit_, exit_, exit_, exit_],
        "arrival_date": [day(17), day(17), day(29), day(29), day(29), day(29), day(29), day(29)],
        "source": ["DC", "DC", "DC", "DC", "DC", "S1", "S2", "DC"],
        "destination": ["S1", "S2", "S1", "S2", "S1", "DC", "DC", "S1"],
        "product_id": ["A-S", "A-M", "A-S", "A-M", "Q-S", "A-S", "A-M", "Q-S"],
        "units": [50, 20, 100, 30, 150, 25, 15, 100],
        "type": ["replenishment", "replenishment", "outlet_transfer", "outlet_transfer", "outlet_transfer",
                 "recall", "recall", "outlet_transfer"],
        "pack_id": None})
    t["shipment"] = pd.concat([t["shipment"], extra], ignore_index=True)
    opt = source.options(t)
    return t, opt


def test_rpt_orders_toy():
    t, opt = rpt_tables()
    r = story.rpt_orders(t, opt).set_index("option_id")
    assert r.loc["OPT-A", "units"] == 200 and r.loc["OPT-A", "rejected"] == 10 and r.loc["OPT-A", "entered"] == 190
    assert r.loc["OPT-Q", "entered"] == 100
    # launch 2025-02-10, ordered 1 day before (−1/7 week), arrival on day 14 (2 weeks)
    assert r.loc["OPT-A", "arrival_h"] == pytest.approx(2.0)
    assert r.loc["OPT-A", "after_markdown"] == False  # noqa: E712  (markdown on day 17)
    assert r.loc["OPT-A", "days_before_markdown"] == 3


def test_rpt_fate_toy_fifo():
    t, opt = rpt_tables()
    fa = story.rpt_fate(t, opt, "SS25").set_index("option_id")
    a = fa.loc["OPT-A"]
    assert a["rpt"] == 200 and a["rpt_in"] == 190
    assert a["dc_at_exit"] == 150 and a["rpt_dc_at_exit"] == 150
    assert a["rpt_to_exit"] == 40
    # arrival (day 14) → exit (day 28): 70 to the stores, online net 14 (1 of S every day)
    assert a["arrival_to_exit_out"] == 70 and a["online_arrival_to_exit"] == 14
    assert a["rpt_to_stores_low"] == 26 and a["rpt_to_stores_high"] == 40
    assert a["out_after_exit"] == 130 and a["rpt_to_outlet"] == 130
    assert a["recall"] == 40 and a["dc_last"] == 60
    assert a["rpt_dc_left"] == 20
    q = fa.loc["OPT-Q"]
    assert q["rpt_in"] == 100 and q["dc_at_exit"] == 300 and q["rpt_dc_at_exit"] == 100
    assert q["rpt_to_exit"] == 0 and q["rpt_to_stores_low"] == 0 and q["rpt_to_stores_high"] == 0
    assert q["out_after_exit"] == 250 and q["rpt_to_outlet"] == 50 and q["rpt_dc_left"] == 50
    # the buckets split the units entered exactly; the remainder cannot exceed the DC
    # stock at the end of the window
    assert (fa["rpt_to_exit"] + fa["rpt_to_outlet"] + fa["rpt_dc_left"] == fa["rpt_in"]).all()
    assert (fa["rpt_dc_left"] <= fa["dc_last"]).all()
    assert (fa["rpt_to_stores_low"] <= fa["rpt_to_stores_high"]).all()


def test_rpt_fate_responds_to_v4_flows():
    """The fate is built from the v4 flows: if the outlet transfer after exit and the DC
    at exit change, the buckets change (so the test is not empty)."""
    t, opt = rpt_tables()
    base = story.rpt_fate(t, opt, "SS25").set_index("option_id")
    # without the outlet transfer: the RPT would stay in the DC at exit (150) and none
    # would flow to the outlet
    t2 = dict(t)
    t2["shipment"] = t["shipment"][t["shipment"]["type"] != "outlet_transfer"].reset_index(drop=True)
    fa = story.rpt_fate(t2, opt, "SS25").set_index("option_id")
    assert base.loc["OPT-A", "rpt_to_outlet"] == 130 and fa.loc["OPT-A", "rpt_to_outlet"] == 0
    assert fa.loc["OPT-A", "rpt_dc_left"] == 150
    # with a smaller DC at exit the RPT that left before exit grows (the FIFO lower bound)
    t3 = dict(t)
    d = t["dc_stock"].copy()
    d.loc[(d["date"] == pd.Timestamp("2025-03-10")) & (d["product_id"] == "A-S"), "units"] = 60
    t3["dc_stock"] = d
    fa3 = story.rpt_fate(t3, opt, "SS25").set_index("option_id")
    assert fa3.loc["OPT-A", "dc_at_exit"] == 90 and fa3.loc["OPT-A", "rpt_to_exit"] == 100
    assert fa3.loc["OPT-A", "rpt_dc_left"] == 0       # no goods there before, 130 > 90
    assert fa3.loc["OPT-A", "rpt_to_outlet"] == 90


def test_rpt_to_outlet_only_outlet_transfer():
    """Not every unit leaving the DC after exit goes to the outlet: a manual transfer or
    another type does not enter `rpt_to_outlet` (only `type == 'outlet_transfer'`)."""
    t, opt = rpt_tables()
    exit_ = pd.Timestamp("2025-03-10")
    extra = pd.DataFrame({"date": [exit_], "arrival_date": [exit_ + pd.Timedelta(days=1)], "source": ["DC"],
                          "destination": ["S1"], "product_id": ["A-S"], "units": [15], "type": ["manual_transfer"],
                          "pack_id": None})
    t2 = dict(t)
    t2["shipment"] = pd.concat([t["shipment"], extra], ignore_index=True)
    fa = story.rpt_fate(t2, opt, "SS25").set_index("option_id")
    a = fa.loc["OPT-A"]
    assert a["out_after_exit"] == 130 and a["rpt_to_outlet"] == 130 and a["rpt_dc_left"] == 20


def test_rpt_to_stores_low_with_more_online_returns_does_not_exceed_high():
    """If the online net sales from arrival to exit are negative (more returns than
    sales) the lower bound of what went to stores does not exceed what left before exit:
    online's negative contribution does not count."""
    t, opt = rpt_tables()
    ret = pd.DataFrame({"date": [pd.Timestamp("2025-03-02")], "store_id": ["ONL"], "product_id": ["A-S"],
                        "units": [-20], "revenue": [-5000.0], "discount_amount": [0.0], "promotion_id": [None]})
    t2 = dict(t)
    t2["sales"] = pd.concat([t["sales"], ret[[c for c in ret.columns if c in t["sales"].columns]]],
                            ignore_index=True)
    a = story.rpt_fate(t2, opt, "SS25").set_index("option_id").loc["OPT-A"]
    assert a["online_arrival_to_exit"] == 14 - 20
    assert a["rpt_to_stores_low"] == 40 and a["rpt_to_stores_high"] == 40 and a["rpt_to_exit"] == 40


@pytest.mark.data
def test_rpt_fate_consistent(data):
    t, opt = data["t"], data["opt"]
    r = story.rpt_orders(t, opt)
    assert (r["units"] > 0).all()
    game = r[r["season_code"].isin(("AW24", "SS25"))]
    assert (game["entered"] <= game["units"]).all() and (game["entered"] > 0).all()
    total = 0
    for season in ("AW24", "SS25"):
        fa = story.rpt_fate(t, opt, season)
        total += len(fa)
        given = r.loc[r["season_code"] == season]
        assert fa["rpt"].sum() == given["units"].sum()
        assert fa["rpt_in"].sum() == given["entered"].sum()
        # the buckets split the units entered exactly and are never negative
        buckets = fa[["rpt_to_exit", "rpt_to_outlet", "rpt_dc_left"]]
        assert (buckets >= 0).all().all()
        assert (buckets.sum(axis=1) == fa["rpt_in"]).all()
        # bounds tied to the v4 flows (not an empty check): the RPT left in the DC cannot
        # exceed the DC stock at the end of the window, the RPT flowing to the outlet
        # cannot exceed what left the DC after exit, the to-stores lower bound cannot
        # exceed the upper bound; the RPT that left before exit cannot exceed what went
        # from the DC to the stores plus what sold online in the same period (the FIFO
        # lower bound is consistent with the real flow)
        assert (fa["rpt_dc_left"] <= fa["dc_last"]).all()
        assert (fa["rpt_to_outlet"] <= fa["out_after_exit"]).all()
        assert (fa["rpt_to_stores_low"] <= fa["rpt_to_stores_high"]).all()
        assert (fa["rpt_to_exit"] <= fa["arrival_to_exit_out"] + fa["online_arrival_to_exit"]).all()
        assert (fa["rpt_dc_at_exit"] <= fa["dc_at_exit"]).all()
        # on the exit morning there are goods in the DC, and goods leave the DC with the
        # outlet transfer after exit
        assert (fa["dc_at_exit"] > 0).any() and (fa["out_after_exit"] > 0).any()
        # part of the RPT is in the DC at exit, part left before exit: both buckets filled
        assert fa["rpt_dc_at_exit"].sum() > 0 and fa["rpt_to_exit"].sum() > 0
    assert total > 0
    # Lumoda's rule: at most one RPT per option, Collection only
    assert r.groupby("option_id").size().max() == 1
    assert set(opt.set_index("option_id").loc[r["option_id"], "line"]) == {"Collection"}
    # placed 3–6 weeks after launch
    assert r["order_h"].between(3, 6).all()
