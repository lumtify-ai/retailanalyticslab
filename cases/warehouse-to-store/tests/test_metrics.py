"""`warehouse_to_store.metrics` (the minimum, Ruling R22): availability, picking cost,
store stock at the end of the window. With hand-built tables; its link with a run is in
`tests/test_game.py`."""

from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from warehouse_to_store import metrics
from warehouse_to_store.constants import CARTON_TRY, LOOSE_TRY_PER_UNIT

START, END = date(2024, 9, 2), date(2024, 9, 15)


def _truth():
    return pd.DataFrame({
        "date": pd.to_datetime(["2024-09-01", "2024-09-02", "2024-09-02", "2024-09-03", "2024-09-10",
                                "2024-09-15", "2024-09-15", "2024-09-16"]),
        "store_id": ["S1", "S1", "S2", "S1", "S2", "ONL", "S1", "S1"],
        "product_id": ["A", "A", "A", "B", "B", "A", "A", "A"],
        "demand": [3, 2, 1, 4, 1, 5, 2, 1],
        "own_sales": [0, 2, 0, 1, 0, 0, 2, 0],
    })


def test_availability_physical_window_demand_days():
    # physical cell-days with demand in the window: 09-02 S1, 09-02 S2, 09-03 S1, 09-10 S2, 09-15 S1 = 5;
    # with own sales: 09-02 S1, 09-03 S1, 09-15 S1 = 3 (ONL and outside the window do not count)
    assert metrics.availability(_truth(), START, END) == pytest.approx(60.0)


def test_availability_zero_demand_row_not_counted():
    g = _truth()
    g.loc[1, "demand"] = 0           # the truth table has no row without demand; if it had, outside the denominator
    g.loc[1, "own_sales"] = 0
    assert metrics.availability(g, START, END) == pytest.approx(50.0)


def test_availability_empty_window():
    assert metrics.availability(_truth(), date(2025, 1, 1), date(2025, 1, 7)) == 0.0


def test_picking_cost():
    week = pd.DataFrame({"day": [1, 8], "loose_units": [100.0, 50.0], "carton_count": [3.0, 7.0]})
    assert metrics.picking_cost(week) == 150 * LOOSE_TRY_PER_UNIT + 10 * CARTON_TRY


def test_picking_cost_empty_week():
    assert metrics.picking_cost(pd.DataFrame(columns=["day", "date"])) == 0.0


def test_store_stock_end_last_snapshot_physical():
    stock = pd.DataFrame({
        "date": pd.to_datetime(["2024-09-02", "2024-09-09", "2024-09-09", "2024-09-09", "2024-09-16"]),
        "store_id": ["S1", "S1", "S2", "ONL", "S1"],
        "units": [10, 4, 6, 100, 99],
    })
    # END 09-15 (Sunday): the last snapshot 09-09; ONL does not count; 09-16 after the window
    assert metrics.store_stock_end(stock, END) == 10.0
    assert metrics.store_stock_end(stock, date(2024, 9, 16)) == 99.0
    with pytest.raises(ValueError):
        metrics.store_stock_end(stock, date(2024, 9, 1))


def test_basic_metrics_read_from_run():
    tables = {
        "truth": _truth(),
        "stock": pd.DataFrame({"date": pd.to_datetime(["2024-09-09"]), "store_id": ["S1"],
                               "product_id": ["A"], "units": [7]}),
    }
    log = pd.DataFrame({
        "day": [1, 1, 1, 1, 1], "date": pd.to_datetime(["2024-09-02"] * 5),
        "item": ["monday", "loose_units", "carton_count", "shipped_units", "carton_units"],
        "cell": [-1] * 5, "store_id": [""] * 5, "product_id": [""] * 5, "value": [1.0, 20.0, 2.0, 34.0, 14.0],
    })
    run_ = SimpleNamespace(table=lambda name, columns=None, products=None: tables[name][list(columns)],
                           logs={"replenishment": log})
    o = metrics.basic_metrics(run_, START, END)
    assert o == {
        "availability": pytest.approx(60.0),
        "picking_cost_try": 20 * LOOSE_TRY_PER_UNIT + 2 * CARTON_TRY,
        "store_stock_end": 7.0,
        "loose_units": 20.0, "carton_count": 2.0, "carton_units": 14.0, "shipped_units": 34.0,
    }


# ---------------------------------------------------------------------------
# compute: a hand-built small world and run (Task 10)
# ---------------------------------------------------------------------------
#
# World: stores S1, S2, S3 (physical) and ONL; option A (Women's Alpha, 5 sizes,
# Collection), option B (One Size, a single size, Basic). Cells: S1/S2/S3 × A's 5 sizes,
# S1 × B, ONL × A-M. Window 2025-09-01 … 09-14 (two Mondays).
#
# Flow (the arm's cells S1 A-S and S2 A-M):
#   S1 A-S  09-01 snapshot 3; arm shipment departs 09-01, arrives 09-02 with 4; sales 09-03 2,
#           09-05 3, 09-09 1 → FIFO: the opening 3 (2 on 09-03, 1 on 09-05), the arm batch 2
#           on 09-05 (3 days), 1 on 09-09 (7 days); 1 unit still standing
#   S2 A-M  09-01 snapshot 1; arm shipment departs 09-08, arrives 09-09 with 2; on 09-10 1 unit
#           transferred to S1 (it consumes the opening batch) → the arm batch's 2 still standing
#   S1 A-L  1 unit with the initial allocation on 09-04 (not the arm's)

START2, END2 = date(2025, 9, 1), date(2025, 9, 14)
T0 = pd.Timestamp("2025-08-25")          # the world's day 0


def _world():
    stores = pd.DataFrame({
        "store_id": ["S1", "S2", "S3", "ONL"], "type": ["High Street", "Mall", "Mall", "Online"],
        "opening_date": pd.to_datetime(["2015-01-01"] * 4), "closing_date": pd.to_datetime([None] * 4),
    })
    options = pd.DataFrame({
        "option_id": ["A", "B"], "line": ["Collection", "Basic"], "category": ["Tops", "Accessories"],
        "size_set": ["Women's Alpha", "One Size"], "launch_day": [0, 0], "exit_day": [1000, 1000],
    })
    sizes = ["XS", "S", "M", "L", "XL"]
    products = pd.DataFrame({"product_id": [f"A-{b}" for b in sizes] + ["B-STD"],
                             "size_order": [1, 2, 3, 4, 5, 1]})
    hm, ho, hs, onl = [], [], [], []
    for m in (0, 1, 2):
        for s in range(5):
            hm.append(m), ho.append(0), hs.append(s), onl.append(False)
    hm.append(0), ho.append(1), hs.append(5), onl.append(False)          # S1 × B-STD
    hm.append(3), ho.append(0), hs.append(2), onl.append(True)           # ONL × A-M
    return SimpleNamespace(
        stores=stores, options=options, products=products,
        calendar=pd.DataFrame({"date": pd.date_range(T0, periods=60)}),
        cell_store=np.array(hm), cell_option=np.array(ho), cell_sku=np.array(hs),
        cell_online=np.array(onl), cell_outlet_transfer=np.zeros(len(hm), dtype=bool),
        sku_option=np.array([0, 0, 0, 0, 0, 1]),
        sku_size_share=np.array([0.1, 0.22, 0.32, 0.24, 0.12, 1.0]),
    )


def _df(rows, columns, dates=("date",)):
    df = pd.DataFrame(rows, columns=columns)
    for s in dates:
        df[s] = pd.to_datetime(df[s])
    return df


def _tables():
    G = ["date", "store_id", "product_id", "demand", "own_sales", "unmet_demand", "substituted", "permanent_loss"]
    truth = _df([
        ("2025-08-31", "S1", "A-S", 2, 2, 0, 0, 0),          # outside the window
        ("2025-09-02", "ONL", "A-M", 5, 5, 0, 0, 0),         # online
        ("2025-09-03", "S1", "A-S", 3, 2, 1, 1, 0),
        ("2025-09-05", "S1", "A-S", 3, 3, 0, 0, 0),
        ("2025-09-05", "S1", "A-M", 2, 0, 2, 0, 2),          # A-M at the DC that day 0
        ("2025-09-09", "S1", "A-S", 1, 1, 0, 0, 0),
        ("2025-09-10", "S2", "A-L", 1, 0, 1, 1, 0),
    ], G)
    stock = _df([
        ("2025-09-01", "S1", "A-S", 3), ("2025-09-01", "S1", "B-STD", 5),
        ("2025-09-01", "S2", "A-XS", 1), ("2025-09-01", "S2", "A-S", 1), ("2025-09-01", "S2", "A-M", 1),
        ("2025-09-01", "S2", "A-L", 1), ("2025-09-01", "ONL", "A-M", 10),
        ("2025-09-08", "S1", "A-S", 2), ("2025-09-08", "S1", "A-L", 1), ("2025-09-08", "S1", "A-M", 0),
        ("2025-09-08", "S1", "B-STD", 5),
        ("2025-09-08", "S2", "A-XS", 1), ("2025-09-08", "S2", "A-S", 1), ("2025-09-08", "S2", "A-M", 1),
        ("2025-09-08", "S2", "A-L", 1), ("2025-09-08", "ONL", "A-M", 9),
        ("2025-09-15", "S1", "A-S", 99),                     # after the window
    ], ["date", "store_id", "product_id", "units"])
    sales = _df([
        ("2025-08-26", "S1", "A-S", 2), ("2025-08-27", "S1", "A-M", 2),     # before the window (size share)
        ("2025-09-02", "ONL", "A-M", 5),
        ("2025-09-03", "S1", "A-S", 2), ("2025-09-05", "S1", "A-S", 3), ("2025-09-09", "S1", "A-S", 1),
        ("2025-09-15", "S1", "A-S", 4),
    ], ["date", "store_id", "product_id", "units"])
    shipment = _df([
        ("2025-09-01", "2025-09-02", "DC", "S1", "A-S", 4, "replenishment"),
        ("2025-09-03", "2025-09-04", "DC", "S1", "A-L", 1, "initial_allocation"),
        ("2025-09-08", "2025-09-09", "DC", "S2", "A-M", 2, "replenishment"),
        ("2025-09-10", "2025-09-11", "S2", "S1", "A-M", 1, "manual_transfer"),
        ("2025-09-15", "2025-09-16", "DC", "S1", "A-S", 9, "replenishment"),
    ], ["date", "arrival_date", "source", "destination", "product_id", "units", "type"], ("date", "arrival_date"))
    dc = [(d, u, 0 if (u == "A-M" and d == pd.Timestamp("2025-09-05")) else 50)
          for d in pd.date_range("2025-09-01", "2025-09-14")
          for u in ["A-XS", "A-S", "A-M", "A-L", "A-XL", "B-STD"]]
    dc_stock = _df(dc, ["date", "product_id", "units"])
    return {"truth": truth, "stock": stock, "sales": sales, "shipment": shipment, "dc_stock": dc_stock}


def _arm_log():
    items = []
    for date_, d, summary in [
        ("2025-09-01", 7, {"request_units": 10, "off_mask_units": 2, "shipped_units": 4, "unmet_request_units": 4,
                           "loose_units": 4, "carton_count": 0, "carton_units": 0, "cap": 4, "rec_closed_units": 70,
                           "rec_loose_units": 20, "ledger_closed_units": 70, "ledger_loose_units": 16}),
        ("2025-09-08", 14, {"request_units": 5, "off_mask_units": 0, "shipped_units": 2, "unmet_request_units": 3,
                            "loose_units": 2, "carton_count": 0, "carton_units": 0, "cap": 4, "rec_closed_units": 63,
                            "rec_loose_units": 30, "ledger_closed_units": 63, "ledger_loose_units": 28}),
    ]:
        items.append((d, date_, "monday", -1, "", "", 1.0))
        items += [(d, date_, k, -1, "", "", float(v)) for k, v in summary.items()]
    items += [(7, "2025-09-01", "request", 1, "S1", "A-S", 4.0), (14, "2025-09-08", "request", 7, "S2", "A-M", 2.0)]
    return _df(items, ["day", "date", "item", "cell", "store_id", "product_id", "value"])


def _run(log=None, tables=None):
    t = tables or _tables()
    return SimpleNamespace(
        table=lambda name, columns=None, products=None: t[name][list(columns)] if columns is not None else t[name],
        logs={"replenishment": _arm_log() if log is None else log})


def test_compute_customer():
    o = metrics.compute(_run(), _world(), START2, END2)
    # physical window: 5 cell-days with demand, own sales on 3; demand 10, own 6, unmet 4
    assert o["availability"] == pytest.approx(60.0)
    assert o["demand_units"] == 10 and o["sales_units"] == 6
    assert o["lost_sales_rate"] == pytest.approx(40.0)
    assert o["substitution_share"] == pytest.approx(50.0)            # 2 / 4
    assert o["permanent_loss_rate"] == pytest.approx(20.0)           # 2 / 10
    assert o["dc_empty_loss_share_pct"] == pytest.approx(50.0)       # A-M 09-05: 2 / 4


def test_compute_picking_and_fill():
    o = metrics.compute(_run(), _world(), START2, END2)
    assert o["shipped_units"] == 6 and o["loose_units"] == 6 and o["carton_count"] == 0
    assert o["picking_cost_try"] == 6 * LOOSE_TRY_PER_UNIT
    assert o["loose_fill_mean"] == pytest.approx(75.0) and o["loose_fill_peak"] == pytest.approx(100.0)
    assert o["cap_bound_weeks_pct"] == pytest.approx(50.0)
    assert o["cut_share_pct"] == pytest.approx(100 * 7 / 13)   # (4 + 3) / ((10 − 2) + 5)


def test_compute_broken_pairs_with_denominators():
    o = metrics.compute(_run(), _world(), START2, END2)
    # last snapshot 09-08: S1×A in stock but core M = 0 → broken; S2×A in stock, core complete;
    # S3×A empty; S1×B one size (outside the universe); ONL outside
    assert (o["in_stock_pairs"], o["empty_pairs"], o["broken_pairs"]) == (2, 1, 1)
    assert o["broken_pair_share_pct"] == pytest.approx(50.0)
    assert o["store_stock_end"] == 12                         # S1 2+1+5, S2 4


def test_compute_size_deviation():
    o = metrics.compute(_run(), _world(), START2, END2)
    # S1: share (past sales S 2, M 2) .5/.5, stock S 2, L 1 → TVD .5; S2: no history → the chain
    # curve (.1 .22 .32 .24 .12), stock 1/1/1/1/0 → TVD .19; mean 34.5
    assert o["size_deviation"] == pytest.approx(34.5)


def test_compute_fifo_and_str():
    o = metrics.compute(_run(), _world(), START2, END2)
    assert o["shipped_sold"] == 3 and o["shipped_unsold"] == 3
    assert o["days_to_sale"] == pytest.approx(13 / 3)
    # STR: physical sales in the window 6 / (physical stock on 09-01 12 + physical arrivals 8)
    assert o["str"] == pytest.approx(30.0)
    assert all(isinstance(v, float) for v in o.values())


def test_fifo_match_pieces():
    inflow = pd.DataFrame({"cell": [5, 5, 9], "day": [0, 2, 1], "units": [3, 4, 2], "kind": ["b", "arm", "arm"]})
    outflow = pd.DataFrame({"cell": [5, 5, 5, 9], "day": [3, 5, 9, 4], "units": [2, 3, 1, 5],
                            "kind": ["sale"] * 4})
    p = metrics.fifo_match(inflow, outflow)
    arm5 = p[(p["cell"] == 5) & (p["in_kind"] == "arm")]
    assert list(zip(arm5["out_day"], arm5["units"])) == [(5, 2), (9, 1), (-1, 1)]
    # cell 9: 2 in, 5 out → the excess outflow is not matched
    assert p.loc[p["cell"] == 9, "units"].sum() == 2 and (p.loc[p["cell"] == 9, "out_day"] == 4).all()


def test_compute_lumoda_log_from_shipments():
    """A run without an arm log (equivalence): shipments from `shipment`, all loose units; the
    request from the raw log."""
    log = pd.DataFrame({"day": [7, 7, 14], "index": [1, 3, 7], "value": [5, 1, 3]})
    o = metrics.compute(_run(log), _world(), START2, END2, cap_ref=4)
    assert o["shipped_units"] == 6 and o["loose_units"] == 6 and o["carton_count"] == 0
    assert o["cut_share_pct"] == pytest.approx(100 * 3 / 9)
    assert o["loose_fill_mean"] == pytest.approx(75.0)      # cap ∞ → the cap_ref denominator
    assert o["cap_bound_weeks_pct"] == 0.0
    assert metrics.compute(_run(log), _world(), START2, END2)["loose_fill_mean"] == 0.0


def test_line_breakdown():
    lk = metrics.line_breakdown(_run(), _world(), START2, END2).set_index("line")
    assert lk.loc["Collection", "demand_units"] == 10 and lk.loc["Basic", "demand_units"] == 0
    assert lk.loc["Collection", "availability"] == pytest.approx(60.0)
    assert lk.loc["Basic", "store_stock_end"] == 5 and lk.loc["Collection", "store_stock_end"] == 7
    assert lk.loc["Collection", "shipped_units"] == 6


def test_line_breakdown_canonical_line_order():
    # the lines come in the Turkish edition's order (Basic, Collection, NOS, Outlet)
    lk = metrics.line_breakdown(_run(), _world(), START2, END2)
    assert list(lk["line"]) == ["Basic", "Collection"]


def test_check():
    metrics.check(_run())
    broken = _arm_log()
    broken.loc[(broken["item"] == "ledger_loose_units") & (broken["day"] == 7), "value"] = 17.0
    with pytest.raises(AssertionError):
        metrics.check(_run(broken))
    t = _tables()
    t["truth"].loc[2, "own_sales"] = 4                    # demand 3
    with pytest.raises(AssertionError):
        metrics.check(_run(tables=t))


def test_fifo_negative_duration_counted():
    """If the flows disagree with the snapshot (a sale before the batch's arrival) the unit is
    counted, its duration clipped to 0."""
    t = _tables()
    # S1 A-S: the 09-01 snapshot 0 and the arm batch (4 units) arrives on 09-06. The sales before
    # it (2 on 09-03, 3 on 09-05) are matched to this batch in FIFO but fall before it: the batch's
    # 4 units have a negative duration (the excess 1 sale is matched to no batch)
    t["stock"].loc[(t["stock"]["date"] == "2025-09-01") & (t["stock"]["product_id"] == "A-S"), "units"] = 0
    t["shipment"].loc[0, "arrival_date"] = pd.Timestamp("2025-09-06")
    o = metrics.compute(_run(tables=t), _world(), START2, END2)
    assert o["fifo_negative_units"] == 4
    assert o["days_to_sale"] == 0.0
    assert metrics.compute(_run(), _world(), START2, END2)["fifo_negative_units"] == 0


def test_check_missing_ledger_item_is_an_error():
    missing = _arm_log()
    missing = missing[~missing["item"].isin(["rec_closed_units", "ledger_loose_units"])]
    with pytest.raises(AssertionError, match="item missing"):
        metrics.check(_run(missing))
    # an arm that keeps a ledger by its meta (not the unconstrained Lumoda): an error even
    # without shipped_units
    plain = _arm_log()
    plain = plain[plain["item"].isin(["monday", "request_units", "off_mask_units", "request"])]
    run_ = _run(plain)
    run_.meta = {"policies": {"replenishment": {"parameters": {"arm": "rule", "settings": {"unconstrained": True}}}}}
    with pytest.raises(AssertionError, match="item missing"):
        metrics.check(run_)
    run_.meta = {"policies": {"replenishment": {"parameters": {"arm": "lumoda", "settings": {"unconstrained": True}}}}}
    metrics.check(run_)          # the unconstrained Lumoda keeps no ledger
