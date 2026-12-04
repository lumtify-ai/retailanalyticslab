import numpy as np
import pandas as pd
import pytest

from repeat_order import engine, metrics


def test_true_daily_by_hand():
    d = pd.Timestamp("2025-02-10")
    sales = pd.DataFrame({"date": [d, d, d], "store_id": ["S1", "S1", "S2"],
                          "product_id": ["A-S", "A-S", "B-S"], "units": [3, -1, 2]})
    substitute = pd.DataFrame({"date": [d], "store_id": ["S1"], "product_id": ["A-S"], "units": [1]})
    unmet = pd.DataFrame({"date": [d, d], "store_id": ["S1", "S3"], "product_id": ["A-S", "A-S"],
                          "demand": [6, 4], "own_sales": [2, 0], "unmet_demand": [4, 4]})
    product = pd.DataFrame({"product_id": ["A-S", "B-S"], "option_id": ["A", "B"]})
    g = metrics.true_daily(sales, unmet, substitute, product).set_index(["store_id", "product_id"])
    assert g.loc[("S1", "A-S"), "demand"] == 3 - 1 + 4      # = the referee's demand (6)
    assert g.loc[("S3", "A-S"), "demand"] == 4
    assert g.loc[("S2", "B-S"), "demand"] == 2
    assert len(metrics.true_daily(sales, unmet, substitute, product, options=["B"])) == 1


# ---------------------------------------------------------------------------
# A small run built by hand
# ---------------------------------------------------------------------------

LAUNCH = pd.Timestamp("2025-02-10")     # Monday
MD = pd.Timestamp("2025-03-10")         # markdown start (4 weeks)
EXIT = pd.Timestamp("2025-04-07")       # exit
LAST = pd.Timestamp("2025-04-30")       # the window's last day (calendar)


def _d(n):
    return LAUNCH + pd.Timedelta(days=n)


def _run(rpt: bool) -> engine.Run:
    """Two SS25 Collection options (A: a single SKU A-S; B: B-S, B-M), an AW24 and an
    SS25 Outlet option (not measured). With `rpt` a 100-unit RPT for A (8 defective);
    A's sales and truth follow it."""
    product = pd.DataFrame({
        "product_id": ["A-S", "B-S", "B-M", "C-S", "D-S"],
        "option_id": ["A", "B", "B", "C", "D"],
        "season_code": ["SS25", "SS25", "SS25", "AW24", "SS25"],
        "line": ["Collection", "Collection", "Collection", "Collection", "Outlet"],
        "wave": [1, 1, 1, 1, 1], "cost_price": [40.0, 10.0, 10.0, 5.0, 5.0],
        "list_price": [100.0, 30.0, 30.0, 10.0, 10.0], "supplier_id": ["SUP1", "SUP2", "SUP2", "SUP1", "SUP1"],
        "launch_date": LAUNCH, "exit_date": EXIT,
    })
    season = pd.DataFrame({"season_code": ["SS25", "AW24"], "wave": [1, 1], "launch_date": [LAUNCH, LAUNCH],
                           "markdown_start": [MD, MD], "exit_date": [EXIT, EXIT]})
    sup = pd.DataFrame({"supplier_id": ["SUP1", "SUP2"], "origin": ["Domestic", "Far East"],
                        "moq_per_option": [100, 300]})
    po = [("PO1", "initial", "A", "A-S", _d(-30), _d(-7), 200),
          ("PO2", "initial", "B", "B-S", _d(-30), _d(-7), 50), ("PO2", "initial", "B", "B-M", _d(-30), _d(-7), 30),
          ("PO3", "initial", "C", "C-S", _d(-30), _d(-7), 999)]
    qc = [("PO1", _d(-7), 32, 10), ("PO2", _d(-7), 32, 0), ("PO3", _d(-7), 32, 0)]
    if rpt:
        po.append(("PO4", "repeat", "A", "A-S", _d(14), _d(35), 100))
        qc.append(("PO4", _d(35), 32, 8))
    purchase_order = pd.DataFrame(po, columns=["order_id", "type", "option_id", "product_id", "order_date",
                                               "actual_delivery", "units"])
    quality = pd.DataFrame(qc, columns=["order_id", "delivery_date", "sample_size", "defective"])
    # A: 150 at full price (+60 with the RPT), 20 at markdown (+10), one return; B: 40 + 5
    a_fp, a_md = (210, 30) if rpt else (150, 20)
    sales = pd.DataFrame([
        (_d(3), "S1", "A-S", a_fp, a_fp * 100.0), (_d(40), "S1", "A-S", a_md, a_md * 70.0),
        (_d(41), "S1", "A-S", -1, -70.0),
        (_d(5), "S1", "B-S", 40, 1200.0), (_d(50), "ONL", "B-M", 5, 105.0),
        (_d(5), "S1", "C-S", 7, 70.0), (_d(5), "S1", "D-S", 3, 30.0),
    ], columns=["date", "store_id", "product_id", "units", "revenue"])
    # Truth: A's full-price demand is 260; without the RPT 110 is unmet (70 permanent, 40
    # substituted), with the RPT 50 (30 permanent, 20 substituted); at markdown 5 of A is
    # unmet (in both arms); B 3 permanent
    a_u_fp, a_p_fp = (50, 30) if rpt else (110, 70)
    truth = pd.DataFrame([
        (_d(10), "S1", "A-S", 260, 260 - a_u_fp, a_u_fp, a_u_fp - a_p_fp, a_p_fp),
        (_d(45), "S1", "A-S", a_md + 5, a_md, 5, 0, 5),
        (_d(10), "S1", "B-S", 43, 40, 3, 0, 3),
        (_d(10), "S1", "C-S", 50, 7, 43, 0, 43),
    ], columns=["date", "store_id", "product_id", "demand", "own_sales", "unmet_demand",
                "substituted", "permanent_loss"])
    # End of the window: A 30 in the DC (5 without the RPT), B 10 in the DC; A 2 in the
    # store on the last Monday
    dc = pd.DataFrame([(LAST, "A-S", 30 if rpt else 5), (LAST, "B-S", 10), (LAST - pd.Timedelta(days=1), "A-S", 99)],
                      columns=["date", "product_id", "units"])
    last_mon = pd.Timestamp("2025-04-28")
    stock = pd.DataFrame([(last_mon, "S1", "A-S", 2, 0), (_d(7), "S1", "A-S", 9, 7), (_d(14), "S1", "A-S", 0, 3),
                          (_d(7), "S1", "B-S", 5, 7), (_d(42), "S1", "A-S", 1, 7)],
                         columns=["date", "store_id", "product_id", "units", "in_stock_days"])
    shipment = pd.DataFrame([(_d(-1), "DC", "S1", "A-S", 120, "initial_allocation"),
                             (_d(36), "DC", "S1", "A-S", 50 if rpt else 0, "replenishment"),
                             (_d(60), "S1", "DC", "A-S", 4, "recall"),
                             (_d(-1), "DC", "S1", "B-S", 40, "initial_allocation")],
                            columns=["date", "source", "destination", "product_id", "units", "type"])
    calendar = pd.DataFrame({"date": pd.date_range("2025-01-01", LAST)})
    t = {"product": product, "season": season, "supplier": sup, "purchase_order": purchase_order,
         "quality_control": quality, "sales": sales, "dc_stock": dc, "stock": stock,
         "shipment": shipment, "calendar": calendar}
    return engine.Run(tables=t, truth=truth, meta={})


def test_summary_by_hand():
    o = metrics.summary(_run(rpt=True), "SS25").set_index("option_id")
    assert list(o.index) == ["A", "B"]                         # SS25 Collection only
    a, b = o.loc["A"], o.loc["B"]
    assert (a["initial_buy"], a["initial_in"], a["rpt"], a["rpt_in"]) == (200, 190, 100, 92)
    assert a["rpt_order_date"] == _d(14) and a["origin"] == "Domestic" and a["moq"] == 100
    assert (a["sales_fp"], a["sales_md"], a["returns"]) == (210, 30, 1)
    assert a["revenue"] == pytest.approx(210 * 100 + 30 * 70 - 70)
    assert a["cost"] == pytest.approx(40 * (190 + 92))
    assert a["profit"] == pytest.approx(a["revenue"] - a["cost"])
    assert (a["demand"], a["unmet_demand"], a["unmet_demand_fp"]) == (295, 55, 50)
    assert (a["permanent_loss"], a["substituted"]) == (35, 20)
    assert a["left_at_end"] == 30 + 2                          # DC on the last day + shelf on the last Monday
    assert a["rpt_wasted"] == 32                               # min(rpt_in 92, left 32)
    assert a["to_stores"] == 170
    assert a["in_stock_share_fp"] == pytest.approx((7 + 3) / 14)   # (launch, markdown] snapshots
    assert (b["initial_buy"], b["rpt"], b["rpt_wasted"], b["sales_fp"], b["sales_md"]) == (80, 0, 0, 40, 5)
    assert b["origin"] == "Far East" and b["left_at_end"] == 10
    assert pd.isna(b["rpt_order_date"])


def test_summary_against_base():
    base = metrics.summary(_run(rpt=False), "SS25")
    o = metrics.summary(_run(rpt=True), "SS25", base=base).set_index("option_id")
    a, b = o.loc["A"], o.loc["B"]
    assert a["recovered"] == (110 + 5) - (50 + 5)
    assert (a["recovered_permanent"], a["recovered_substituted"], a["recovered_fp"]) == (40, 20, 60)
    assert a["d_sales_fp"] == 60 and a["d_sales_md"] == 10
    assert a["d_profit"] == pytest.approx((60 * 100 + 10 * 70) - 40 * 92)
    assert not a["false_alarm"]                                # 60 ≥ MOQ/2 = 50
    assert b["recovered"] == 0 and b["d_profit"] == 0 and not b["false_alarm"]

    sz = metrics.season_summary(o.reset_index())
    assert sz["option_count"] == 2 and sz["rpt_options"] == 1 and sz["rpt"] == 100
    assert sz["recovered"] == 60 and sz["recovered_permanent"] == 40 and sz["recovered_substituted"] == 20
    assert sz["false_alarm"] == 0 and sz["rpt_wasted"] == 32
    assert sz["d_profit"] == pytest.approx(a["d_profit"])
    assert sz["profit"] == pytest.approx(o["profit"].sum())
    assert sz["rpt_extra_fp"] == 60 and sz["rpt_str"] == pytest.approx(70 / 92)


def test_false_alarm_and_missed():
    """If the RPT's extra full-price sales are below MOQ/2 it is a false alarm; an option
    where the oracle raised the profit and the arm gave no RPT is a missed
    opportunity."""
    base = metrics.summary(_run(rpt=False), "SS25")
    arm = metrics.summary(_run(rpt=True), "SS25", base=base)
    arm2 = metrics.summary(_run(rpt=True), "SS25", base=base.assign(sales_fp=base["sales_fp"] + 20))
    assert bool(arm2.set_index("option_id").loc["A", "false_alarm"])  # extra 40 < MOQ/2 = 50
    assert metrics.season_summary(arm2)["false_alarm"] == 1
    no_rpt = metrics.summary(_run(rpt=False), "SS25", base=base)
    sz = metrics.season_summary(no_rpt, oracle=arm)
    assert sz["missed"] == 1 and sz["missed_try"] == pytest.approx(arm.set_index("option_id").loc["A", "d_profit"])


def test_lazy_and_in_memory_agree(tmp_path):
    """`RunRecord` (reads from disk, filtered) and the in-memory `Run` give the same
    summary."""
    k = _run(rpt=True)
    d = tmp_path / "k"
    d.mkdir()
    for name, df in k.tables.items():
        df.to_parquet(d / f"table_{name}.parquet", index=False)
    k.truth.to_parquet(d / "truth.parquet", index=False)
    rec = engine.RunRecord(folder=d, meta={"tables": sorted(k.tables), "logs": []})
    pd.testing.assert_frame_equal(metrics.summary(rec, "SS25"), metrics.summary(k, "SS25"), check_dtype=False)
    assert np.isfinite(metrics.summary(rec, "SS25")["profit"]).all()
