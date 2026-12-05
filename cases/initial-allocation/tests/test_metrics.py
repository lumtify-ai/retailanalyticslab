"""`initial_allocation.metrics`: the metrics of a small hand-built run (toy world,
`conftest`), the window of the early primary demand and (data) the oracle's independence
assumption.

Toy run (`_run`): game options A (2, SS25 Collection w1, 5 sizes, launch 02-10), B (3, w2,
launch 03-17, no initial allocation arrival), X (5, accessory). A's initial allocation: 2 packs
to S1 (arrival 02-10), 1 pack to S2 (02-11). The daily table (`_daily`, the form of the
shared `stock.daily_store`) is given by hand: rebuilding it is the shared package's job and
tested there.
"""

import numpy as np
import pandas as pd
import pytest

from initial_allocation import metrics, source

T = pd.Timestamp


def _df(rows, columns, dates=("date",)):
    df = pd.DataFrame(rows, columns=columns)
    for c in dates:
        if c in df:
            df[c] = pd.to_datetime(df[c])
    return df


class _Run:
    """The `table(name, columns, products)` interface of `Run` / `RunRecord`, with tables in
    memory."""

    def __init__(self, tables, logs=None):
        self.tables = tables
        self.logs = logs or {}
        self.meta = {"n_days": None, "scale": "small"}

    def table(self, name, columns=None, products=None):
        df = self.tables[name]
        if products is not None and "product_id" in df:
            df = df[df["product_id"].astype(str).isin(set(map(str, products)))]
        if columns is not None:
            df = df[list(columns)]
        return df.reset_index(drop=True)


@pytest.fixture
def w(world):
    world.products["cost_price"] = 100.0
    return world


A = [f"OPT-A-{b}" for b in range(1, 6)]
PACK = [1, 2, 2, 1, 1]


def _shipment():
    s = [("2025-02-08", "2025-02-10", "DC", "S1", u, 2 * n, "initial_allocation", "PK01") for u, n in zip(A, PACK)]
    s += [("2025-02-08", "2025-02-11", "DC", "S2", u, n, "initial_allocation", "PK01") for u, n in zip(A, PACK)]
    s += [("2025-03-03", "2025-03-04", "DC", "S1", "OPT-A-3", 5, "replenishment", None),
          ("2025-04-01", "2025-04-02", "S1", "S2", "OPT-A-2", 1, "manual_transfer", None),
          ("2025-05-05", "2025-05-06", "S1", "DC", "OPT-A-1", 2, "recall", None),     # in season: not leftover
          ("2025-08-25", "2025-08-26", "S1", "SO", "OPT-A-1", 10, "outlet_transfer", None),
          ("2025-08-25", "2025-08-26", "DC", "SO", "OPT-A-2", 20, "outlet_transfer", None),
          ("2025-08-27", "2025-08-28", "S1", "DC", "OPT-A-1", 3, "recall", None),
          ("2025-11-17", "2025-11-18", "SO", "DC", "OPT-A-1", 15, "recall", None),   # end of the outlet window
          ("2023-08-28", "2023-08-29", "S1", "SO", "OPT-GA-1", 9, "outlet_transfer", None)]    # another season
    return _df(s, ["date", "arrival_date", "source", "destination", "product_id", "units", "type", "pack_id"],
               ("date", "arrival_date"))


def _truth():
    g = [("2025-02-10", "S1", "OPT-A-1", 2, 2, 0, 0, 0),     # in stock
         ("2025-02-11", "S1", "OPT-A-1", 1, 0, 1, 1, 0),     # out of stock (size empty, the other sizes in stock)
         ("2025-02-12", "S2", "OPT-A-2", 1, 1, 0, 0, 0),
         ("2025-03-20", "S1", "OPT-A-3", 4, 1, 3, 2, 1),     # after the first 4 weeks
         ("2025-03-20", "S3", "OPT-B-1", 2, 0, 2, 0, 2),     # B: no arrival, counted from the launch
         ("2025-02-10", "ONL", "OPT-A-1", 5, 0, 5, 0, 5),    # online: out
         ("2025-02-09", "S1", "OPT-A-1", 1, 0, 1, 0, 1),     # before the first arrival: out
         ("2025-08-25", "S1", "OPT-A-1", 1, 0, 1, 0, 1),     # the exit day: out
         ("2025-02-10", "S1", "OPT-GA-1", 1, 0, 1, 0, 1)]    # another season
    return _df(g, metrics.TRUTH_COLUMNS_USED)


def _sales():
    s = [("2025-02-10", "S1", "OPT-A-1", 2, 600.0, 0.0, None),       # full price
         ("2025-02-12", "S2", "OPT-A-2", 6, 1260.0, 540.0, None),     # transaction discount: full price, not markdown
         ("2025-03-20", "S1", "OPT-A-3", 1, 240.0, 60.0, "K1"),       # promotion
         ("2025-07-01", "S2", "OPT-A-2", 2, 420.0, 180.0, None),      # a markdown week
         ("2025-07-02", "ONL", "OPT-A-1", 1, 210.0, 90.0, None),      # online markdown
         ("2025-07-08", "S2", "OPT-A-2", -1, -210.0, -90.0, None),    # return
         ("2025-02-12", "ONL", "OPT-A-1", 4, 1200.0, 0.0, None),
         ("2025-08-26", "SO", "OPT-A-1", 3, 630.0, 270.0, None)]      # after the exit: out
    return _df(s, metrics.SALES_COLUMNS)


def _price():
    f = [(h, "OPT-A", lane, o) for lane in ("mainline", "online")
         for h, o in (("2025-06-23", 0.0), ("2025-06-30", 0.3), ("2025-07-07", 0.3))]
    return _df(f, ["week_start", "option_id", "price_lane", "markdown_rate"], ("week_start",))


def _dc():
    morning = [("2025-02-09", u, a) for u, a in zip(A, [1, 2, 10, 12, 3])]     # the morning after the last initial shipment
    last = [("2025-12-31", "OPT-A-1", 3 + 15 + 4), ("2025-12-31", "OPT-A-2", 0)]  # 4: added after the exit
    return _df(morning + last, ["date", "product_id", "units"])


def _initial_log(s1=2):
    """The arm's log (the `policy.InitialAllocationArm.log_table` form): A's decision on day 5
    (02-08)."""
    return pd.DataFrame({"day": 5, "arg0": 2, "index": [0, 1, 2, 3], "value": [s1, 1, 0, 0], "arm": True,
                         "U": 3, "total": 3, "t": 0.0, "level": -1, "at_cap": 0, "fallback": False})


def _daily_table():
    """(store, day, size shelves, states): on 02-10 at S1 size 1 runs out during the day; on 02-12
    core size 2 is empty (broken). At S2 sizes 2 and 3 run out on 02-12, broken on 02-13, an
    empty pair on 02-14 (not in stock)."""
    s, b, t = "in_stock", "out_of_stock", "sold_out"
    days = [("S1", "2025-02-10", [2, 4, 4, 2, 2], [t, s, s, s, s]),
            ("S1", "2025-02-11", [0, 4, 4, 2, 2], [b, s, s, s, s]),
            ("S1", "2025-02-12", [0, 0, 4, 2, 2], [b, b, s, s, s]),
            ("S2", "2025-02-11", [1, 2, 2, 1, 1], [s] * 5),
            ("S2", "2025-02-12", [1, 2, 2, 1, 1], [s, t, t, s, s]),
            ("S2", "2025-02-13", [1, 0, 0, 1, 1], [s, b, b, s, s]),
            ("S2", "2025-02-14", [0, 0, 0, 0, 0], [b] * 5)]
    rows = [(day, m, u, shelf, d) for m, day, shelves, states in days
            for u, shelf, d in zip(A, shelves, states)]
    df = _df(rows, ["date", "store_id", "product_id", "stock_before_sales", "day_state"])
    df["day_state"] = pd.Categorical(df["day_state"], categories=["in_stock", "sold_out", "out_of_stock"])
    return df


def _run(w, log=None):
    return _Run({
        "shipment": _shipment(), "truth": _truth(), "sales": _sales(), "price": _price(), "dc_stock": _dc(),
        "purchase_order": _df([("PO1", "initial", "OPT-A", "OPT-A-1", "2025-01-20", 100),
                               ("PO1", "initial", "OPT-A", "OPT-A-2", "2025-01-20", 100),
                               ("PO2", "repeat", "OPT-A", "OPT-A-3", "2025-04-01", 50),
                               ("PO3", "repeat", "OPT-A", "OPT-A-3", None, 40),
                               ("PO4", "initial", "OPT-GA", "OPT-GA-1", "2023-01-20", 999)],
                              metrics.ORDER_COLUMNS, ("actual_delivery",)),
        "quality_control": pd.DataFrame({"order_id": ["PO1", "PO2", "PO4"], "defective": [20, 5, 7]}),
        "pack": w.packs,
    }, {"initial_allocation": _initial_log() if log is None else log})


def test_metrics_toy(w, monkeypatch):
    """A hand-built run: customer, money, goods flow, accuracy and size metrics against values
    computed by hand."""
    h = source.build_map(w)
    monkeypatch.setattr(metrics, "_daily", lambda run, k, start, end: _daily_table())
    o = metrics.compute(_run(w), w, h, "SS25")

    # customer: 5 cell-days with demand (A 4, B 1), 3 in stock; first 4 weeks 2 of A's 3, 0 of B's 1
    assert o["availability"] == pytest.approx(100 * 3 / 5)
    assert o["availability_first4"] == pytest.approx(100 * 2 / 4)
    assert (o["demand_units"], o["sales_units"]) == (10.0, 4.0)
    assert o["lost_sales_rate"] == pytest.approx(60.0)
    assert o["substitution_share"] == pytest.approx(50.0) and o["permanent_loss_rate"] == pytest.approx(30.0)

    # goods flow: received 250 − defective 25; leftover = store (10 flow + 3 recall) + DC (20 flow + 4 extra);
    # the in-season recall of 2 neither enters the leftover nor is deducted from the DC extra
    assert (o["total_goods"], o["rpt_units"]) == (225.0, 50.0)
    assert (o["leftover_store_units"], o["leftover_dc_units"], o["leftover_dc_extra_units"]) == (13.0, 24.0, 4.0)
    assert o["season_end_leftover_pct"] == pytest.approx(100 * 37 / 225)
    assert (o["initial_allocation_units"], o["replenishment_units"], o["manual_transfer_units"]) == (21.0, 5.0, 1.0)
    # left in the DC by size: DC ÷ (DC + initial allocation) = 1/4, 2/8, 10/16, 12/15, 3/6
    for b, v in zip(range(1, 6), [25.0, 25.0, 62.5, 80.0, 50.0]):
        assert o[f"left_in_dc_size_{b}"] == pytest.approx(v), b
    # relative to the initial buy: (delivered initial order − initial allocation) ÷ initial order; A-1 100 − 3, A-2 100 − 6
    assert [o[f"left_from_buy_size_{b}"] for b in range(1, 6)] == pytest.approx([97.0, 94.0, 0.0, 0.0, 0.0])

    # money: full price 2 + 6 + 4 (online) ÷ 250 ordered; markdown 180 + 90; profit = revenue − 100 × units
    assert o["full_price_str"] == pytest.approx(100 * 12 / 250)
    assert (o["markdown_try"], o["markdown_try_physical"], o["markdown_try_online"]) == (270.0, 180.0, 90.0)
    assert (o["gross_profit_try"], o["gross_profit_try_physical"], o["gross_profit_try_online"]) == (
        2220.0, 1310.0, 910.0)
    assert o["online_sales"] == 5.0

    # accuracy: A truth S1 7, S2 1 / share 14, 7 → 0.2083; B demand at S3, no share (equal) → 0.75; weight the initial buy
    assert o["share_wape"] == pytest.approx((2100 * 5 / 24 + 1400 * 0.75) / 3500)
    assert (o["initial_cells"], o["sitting_cells"], o["fast_sellout_cells"]) == (2.0, 1.0, 1.0)
    assert (o["clipped_units"], o["cap_binding"], o["cap_left_units"]) == (0.0, 0.0, 0.0)

    # size: in-stock pair-days 6 (S2 02-14 empty), broken 2; 1 of the 6 unmet units while the size was empty
    assert o["in_stock_pair_days"] == 6.0
    assert o["broken_pair_share_pct"] == pytest.approx(100 * 2 / 6)
    assert o["size_loss_share"] == pytest.approx(100 / 6)
    # first sold out: S1 size 1; S2 sizes 2 and 3 on the same day (half each)
    assert [o[f"first_sold_out_size_{b}"] for b in range(1, 6)] == pytest.approx([50.0, 25.0, 25.0, 0.0, 0.0])
    assert o["sold_out_cell_pct"] == 100.0
    assert all(isinstance(v, float) for v in o.values())


def test_metrics_conservation(w, monkeypatch):
    """If the arm's log differs from what the engine shipped (the engine clipped) or fewer than
    ⌊U(1−t)⌋ packs were allocated without the cap binding, the measurement stops; in Lumoda's
    log (no arm column) the clipping is only counted."""
    h = source.build_map(w)
    monkeypatch.setattr(metrics, "_daily", lambda run, k, start, end: _daily_table())
    with pytest.raises(RuntimeError, match="clipped"):
        metrics.compute(_run(w, _initial_log(s1=3)), w, h, "SS25")
    short = _initial_log().assign(total=4, U=4)
    with pytest.raises(RuntimeError, match="fewer"):
        metrics.compute(_run(w, short), w, h, "SS25")
    two_decisions = pd.concat([_initial_log(), _initial_log().assign(day=6, value=0)], ignore_index=True)
    with pytest.raises(RuntimeError, match="more than one"):
        metrics.compute(_run(w, two_decisions), w, h, "SS25")
    lumoda = _initial_log(s1=3)[["day", "arg0", "index", "value"]]
    lumoda = lumoda[lumoda["value"] > 0]
    o = metrics.compute(_run(w, lumoda), w, h, "SS25")
    assert o["clipped_units"] == 7.0                   # 1 pack (7 units) clipped at S1
    broken = _run(w)
    broken.tables["truth"].loc[0, "own_sales"] = 3
    with pytest.raises(RuntimeError, match="own sales"):
        metrics.compute(broken, w, h, "SS25")


def test_early_primary_demand_window(w):
    """42 days from the launch, cut at the early cutoff (markdown start − 29, included);
    physical stores; the total per (option, store). With the markdown start brought forward
    the cutoff shortens X's window."""
    h = source.build_map(w)
    g = _df([("2025-02-10", "S1", "OPT-A-1", 2, 2, 0, 0, 0), ("2025-03-23", "S1", "OPT-A-2", 3, 0, 3, 0, 3),
             ("2025-03-24", "S1", "OPT-A-2", 9, 0, 9, 0, 9),     # launch + 42: out
             ("2025-02-11", "S2", "OPT-A-1", 1, 1, 0, 0, 0), ("2025-02-11", "ONL", "OPT-A-1", 5, 5, 0, 0, 0),
             ("2025-02-11", "SO", "OPT-A-1", 5, 5, 0, 0, 0),     # outlet store: out
             ("2025-05-22", "S1", "OPT-X-1", 4, 4, 0, 0, 0), ("2025-05-23", "S1", "OPT-X-1", 6, 6, 0, 0, 0)],
            metrics.TRUTH_COLUMNS_USED)
    run = _Run({"truth": g})
    e = metrics.early_primary_demand(run, w, h, "SS25")
    assert e.to_dict("records") == [{"option_id": "OPT-A", "store_id": "S1", "demand": 5},
                                    {"option_id": "OPT-A", "store_id": "S2", "demand": 1},
                                    {"option_id": "OPT-X", "store_id": "S1", "demand": 10}]
    w.seasons.loc[w.seasons["season_code"] == "SS25", "markdown_start"] = T("2025-06-20")   # cutoff 05-22
    e = metrics.early_primary_demand(run, w, h, "SS25")
    assert e.loc[e["option_id"] == "OPT-X", "demand"].tolist() == [4]
    days = metrics.early_cell_days(run, w, h, "SS25")
    assert list(days.columns) == ["date", "store_id", "product_id", "demand"] and len(days) == 4


def test_early_primary_demand_canonical_order(w):
    """The (option_id, store_id) rows come in the Turkish edition's order: the online store
    `ONL` sorts after every store id (the Turkish `M…` ids sort before `ONL`, the English
    `S…` ids after it as text)."""
    from initial_allocation import ordering

    h = source.build_map(w)
    g = _df([("2025-02-10", "S2", "OPT-A-1", 2, 2, 0, 0, 0), ("2025-02-10", "S1", "OPT-A-1", 1, 1, 0, 0, 0),
             ("2025-02-10", "S4", "OPT-A-1", 3, 3, 0, 0, 0)], metrics.TRUTH_COLUMNS_USED)
    e = metrics.early_primary_demand(_Run({"truth": g}), w, h, "SS25")
    assert e["store_id"].tolist() == ["S1", "S2", "S4"]
    t = pd.DataFrame({"option_id": ["OPT-A", "OPT-A", "OPT-A"], "store_id": ["ONL", "S9", "S1"]})
    s = ordering.sort_frame(t, [("option_id", "option_id"), ("store_id", "store_id")])
    assert s["store_id"].tolist() == ["S1", "S9", "ONL"]


def test_availability_option_without_arrival_from_launch(w):
    """A scope option without an initial allocation arrival does not drop: its window starts at
    the launch (Task 7 note)."""
    h = source.build_map(w)
    opt = source.game_options(w, "SS25")
    g = _truth()
    assert metrics.availability(g, _shipment(), w, h, opt) == pytest.approx(60.0)
    only_b = metrics.availability(g[g["product_id"] == "OPT-B-1"], _shipment(), w, h, opt)
    assert only_b == 0.0
    assert metrics.availability(g, _shipment(), w, h, opt, horizon=28) == pytest.approx(50.0)
    b = metrics.starts(_shipment(), metrics.Scope(w, h, opt))
    assert b[2] == np.datetime64("2025-02-10") and b[3] == np.datetime64("2025-03-17")


@pytest.mark.data
def test_early_primary_demand_same_across_arms():
    """The oracle's assumption (spec §0/11, §9): the primary demand in the early window does not
    depend on the policy. FULL, path 0: the physical cell-days of the early window and their
    demand are the same in the `lumoda` and `share_equal` runs. Otherwise the oracle "could not
    be measured" (spec §10). `share_equal` runs if it is not in the cache (~3 min, peak ~8 GB)."""
    from initial_allocation import calibration, game

    if not source.DATABASE.exists():
        pytest.skip("no published v4")
    setup = game.Setup(progress=False)
    cal = calibration.read()
    G = game.Inputs(0, setup, cal)
    equal, _ = game.run_one(game.all_run_specs()["share_equal"], G, cal, None)
    a = metrics.early_cell_days(G.lumoda, G.w, G.cmap)
    b = metrics.early_cell_days(equal, G.w, G.cmap)
    print(f"\nearly window: {len(a):,} cell-days, Σ demand {int(a['demand'].sum()):,}")
    assert len(a) > 100_000
    pd.testing.assert_frame_equal(a, b)
    assert equal.meta["types"] == {"initial_allocation": "initial_allocation.policy.EqualArm"}
