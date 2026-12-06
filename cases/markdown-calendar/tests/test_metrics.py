"""`markdown_calendar.metrics`: every metric, conservation, accuracy, quartile and side effect on a toy run
computed by hand.

The toy world (the `DAY_ZERO` day axis): three options — A and B SS25 Collection (test), X Basic; one SKU
each; stores S1 (Mall), ONL (Online), OUT (Outlet; outlet-transfer cells). Launch L = 980, markdown
I = 1092, exit C = 1148 (all Mondays); the free decision window max(I − 56, L + 42) = 1036. A is 20% in the
1078 week on the mainline/online lane, 30% from the 1085 week; B is never marked down. The consistency with
real runs in the SMALL world is in `test_simulation.py`.

Ported from the Turkish `tests/test_olcutler.py`: the same tests and numbers.
"""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from initial_allocation import engine

from markdown_calendar import metrics
from markdown_calendar.policy import LOG_COLUMNS

DAY0 = pd.Timestamp("2022-07-04")
L, I, C = 980, 1092, 1148


def date(d):
    return DAY0 + pd.Timedelta(days=int(d))


def toy_world():
    options = pd.DataFrame({
        "option_id": ["A", "B", "X"], "line": ["Collection", "Collection", "Basic"],
        "season_code": ["SS25", "SS25", "CONTINUITY"], "seasonal": [True, True, False],
        "launch_day": [L, L, 0], "markdown_day": [I, I, 10**6], "exit_day": [C, C, 10**6],
        "category": ["Tops", "Bottoms", "Tops"]})
    products = pd.DataFrame({"product_id": ["A-M", "B-M", "X-M"], "list_price": [100.0, 200.0, 50.0],
                             "cost_price": [40.0, 80.0, 20.0]})
    stores = pd.DataFrame({"store_id": ["S1", "ONL", "OUT"], "type": ["Mall", "Online", "Outlet"]})
    cs = np.repeat([0, 1, 2], 3)          # cell = (store, SKU)
    ck = np.tile([0, 1, 2], 3)
    return SimpleNamespace(options=options, products=products, stores=stores,
                           sku_option=np.array([0, 1, 2]), cell_store=cs, cell_sku=ck,
                           cell_option=ck.copy(), cell_outlet_transfer=(cs == 2) & (ck < 2))


def _sales(rows):
    df = pd.DataFrame(rows, columns=["day", "store_id", "product_id", "units", "revenue", "discount_amount",
                                     "promotion_id"])
    df.insert(0, "date", [date(d) for d in df.pop("day")])
    df["promotion_id"] = pd.Categorical(df["promotion_id"], categories=["KMP1"])
    df["units"] = df["units"].astype(np.int32)
    return df


SALES = [   # day, store, product, units, revenue, discount, promotion
    (1000, "S1", "A-M", 3, 300.0, 0.0, None),          # full price
    (1010, "ONL", "A-M", 1, 90.0, 10.0, "KMP1"),       # promotion
    (1012, "S1", "A-M", 2, 196.0, 4.0, None),          # transaction discount (counts as full price)
    (1080, "S1", "A-M", 2, 160.0, 40.0, None),         # markdown 20%
    (1086, "ONL", "A-M", 1, 70.0, 30.0, None),         # markdown 30%, online
    (1090, "S1", "A-M", -1, -70.0, -30.0, None),       # return
    (1150, "OUT", "A-M", 2, 100.0, 100.0, None),       # outlet window
    (1240, "OUT", "A-M", 1, 50.0, 50.0, None),         # after the outlet window: outside
    (1000, "S1", "B-M", 5, 1000.0, 0.0, None),
    (1100, "S1", "B-M", 1, 200.0, 0.0, None),          # after the markdown, full price
    (1149, "S1", "B-M", -1, -200.0, 0.0, None),        # a return after the exit: the outlet window
    (1000, "S1", "X-M", 4, 200.0, 0.0, None),          # out of scope (Basic)
]


def _price(extra=()):
    """The weekly mainline/online panel; `extra` (week, option, lane, rate) rows replace the same key."""
    rows = []
    for o in ("A", "B"):
        for h in range(1071, 1148, 7):
            r = (0.2 if h == 1078 else 0.3 if h >= 1085 else 0.0) if o == "A" else 0.0
            rows += [(date(h), o, lane, r) for lane in ("mainline", "online")]
    rows += [(date(1148), "A", "outlet", 0.5)]
    new = {(e[0], e[1], e[2]): e for e in extra}
    rows = [new.pop((a[0], a[1], a[2]), a) for a in rows] + list(new.values())
    df = pd.DataFrame(rows, columns=["week_start", "option_id", "price_lane", "markdown_rate"])
    df["price_lane"] = pd.Categorical(df["price_lane"], categories=["mainline", "outlet", "online"])
    return df


def _orders(rpt_units=5):
    df = pd.DataFrame([
        ("PO1", "initial", "A", "A-M", 960, 975, 20), ("PO2", "repeat", "A", "A-M", 1001, 1050, rpt_units),
        ("PO3", "repeat", "A", "A-M", 1220, None, 7), ("PO4", "initial", "B", "B-M", 960, 975, 10),
        ("PO5", "initial", "X", "X-M", 0, 0, 100)],
        columns=["order_id", "type", "option_id", "product_id", "order_day", "delivery_day", "units"])
    df["order_date"] = [date(d) for d in df.pop("order_day")]
    df["actual_delivery"] = [pd.NaT if d is None or pd.isna(d) else date(d) for d in df.pop("delivery_day")]
    return df


def _stock():
    return pd.DataFrame({"date": [date(1134), date(1141), date(1141)], "store_id": ["S1"] * 3,
                         "product_id": ["A-M", "A-M", "B-M"], "units": np.array([9, 4, 2], np.int32)})


def _dc():
    return pd.DataFrame({"date": [date(d) for d in (1141, 1141, 1268, 1268, 1300)],
                         "product_id": ["A-M", "B-M", "A-M", "B-M", "A-M"],
                         "units": np.array([3, 0, 2, 1, 5], np.int32)})


def _truth():
    return pd.DataFrame({
        "date": [date(d) for d in (1000, 1040, 1100, 1050, 1045)],
        "store_id": ["S1", "S1", "S1", "ONL", "S1"], "product_id": ["A-M", "A-M", "A-M", "A-M", "B-M"],
        "demand": [5, 2, 3, 1, 1], "own_sales": [3, 2, 0, 0, 1], "unmet_demand": [2, 0, 3, 1, 0],
        "substituted": [1, 0, 1, 0, 0], "permanent_loss": [1, 0, 2, 1, 0]})


def _shipment(manual_a=3, initial_a=12):
    df = pd.DataFrame([
        (975, 977, "DC", "S1", "A-M", initial_a, "initial_allocation", "P1"),
        (975, 977, "DC", "S1", "B-M", 8, "initial_allocation", "P1"),
        (1100, 1102, "S1", "S1", "A-M", manual_a, "manual_transfer", None),
        (1100, 1102, "S1", "S1", "X-M", 2, "manual_transfer", None)],
        columns=["day", "arrival", "source", "destination", "product_id", "units", "type", "pack_id"])
    df.insert(0, "date", [date(d) for d in df.pop("day")])
    df.insert(1, "arrival_date", [date(d) for d in df.pop("arrival")])
    df = df[df["units"] > 0].reset_index(drop=True)
    df["type"] = pd.Categorical(df["type"], categories=["initial_allocation", "replenishment", "manual_transfer"])
    return df


def _log(rows=None):
    if rows is None:
        rows = [(d, o, 0.0, np.nan) for d in range(1036, 1078, 7) for o in (0, 1)]
        rows += [(1078, 0, 0.2, 6.0), (1085, 0, 0.3, 1.0), (1078, 1, 0.0, 2.0), (1085, 1, 0.0, np.nan)]
    df = pd.DataFrame(rows, columns=["day", "option", "rate", "forecast_sales"])
    df["sellable"] = 10.0
    df["expected_left"] = np.nan
    return df[list(LOG_COLUMNS)].astype({"day": np.int64, "option": np.int64})


def toy_run(*, sales=SALES, price=None, orders=None, shipment=None, log=None, window="free", floor=0.0):
    tables = {"sales": _sales(sales), "price": _price() if price is None else price,
              "purchase_order": _orders() if orders is None else orders, "stock": _stock(), "dc_stock": _dc(),
              "shipment": _shipment() if shipment is None else shipment,
              "quality_control": pd.DataFrame({"order_id": ["PO1", "PO2"], "defective": [1, 0]})}
    meta = {"scale": "toy", "tables": sorted(tables),
            "policies": {"markdown": {"parameters": {"window": window, "floor": floor, "test_options": [0, 1]}}}}
    return engine.Run(tables=tables, truth=_truth(), meta=meta,
                      logs={"markdown": _log() if log is None else log})


@pytest.fixture
def w():
    return toy_world()


def test_metrics_toy(w):
    """Every metric by hand (module note): A season revenue 746, outlet 100; B 1200 and −200 (a return after the exit)."""
    r = metrics.compute(toy_run(), w, "SS25")
    expected = {
        "option_count": 2,
        "season_revenue": 746 + 1200, "outlet_revenue": 100 - 200, "total_revenue": 1846,
        "gross_profit": 1846 - (40 * 10 + 80 * 5),         # net units A 10, B 5
        "contribution": 1846 - (40 * 25 + 80 * 10),        # supply: A initial 20 + RPT 5 (no undelivered RPT), B 10
        "markdown_try": 70, "markdown_try_online": 30, "promotion_try": 10, "transaction_discount_try": 4,
        "outlet_discount_try": 100, "supply_units": 35, "supply_cost": 1800,
        "full_price_str": 100 * (5 + 6) / 35, "end_str": 100 * (9 + 6) / 35,
        "exit_left_units": 9, "exit_left_store_units": 6, "exit_left_dc_units": 3,
        "exit_left_list_value": 7 * 100 + 2 * 200, "exit_left_cost": 7 * 40 + 2 * 80,
        "dead_stock_units": 3, "dead_stock_cost": 2 * 40 + 1 * 80,
        "marked_down_options": 1, "first_markdown_week_median": -2.0, "mean_deepest": 30.0,
        "exempt_markdown_start_str": 100 * 5 / 10,
        "availability": 100 * 2 / 3, "lost_sales_rate": 100 * 3 / 6,
    }
    assert set(r) == set(expected)
    for a, v in expected.items():
        assert r[a] == pytest.approx(v), a
    s = metrics.markdown_start_str(toy_run(), w, "SS25")
    assert s.to_dict() == pytest.approx({"A": 100 * 9 / 25, "B": 50.0})


def test_metrics_empty_behaviour(w):
    """With no option marked down the median and the mean depth are NaN, the exempt STR everyone; with a zero
    denominator the rate is 0."""
    f = _price()
    f["markdown_rate"] = np.where(f["price_lane"].astype(str) == "outlet", f["markdown_rate"], 0.0)
    r = metrics.compute(toy_run(price=f), w, "SS25")
    assert r["marked_down_options"] == 0 and np.isnan(r["first_markdown_week_median"]) and np.isnan(r["mean_deepest"])
    assert r["exempt_markdown_start_str"] == pytest.approx(100 * (9 + 5) / 35)
    assert r["markdown_try"] == 0 and r["transaction_discount_try"] == 4 + 40 + 30   # a discount in a zero-rate week is transaction
    assert metrics._rate(1, 0) == 0.0


def test_quartile_grouping(w, monkeypatch):
    """The quartiles in the order of Lumoda's STR (ties by option_id); the summed metrics are the sum of the
    quartiles."""
    t = metrics.option_table(toy_run(), w, "SS25")
    eight = pd.concat([t.assign(option_id=[f"{a}{i}" for a in t["option_id"]]) for i in range(4)],
                      ignore_index=True)
    monkeypatch.setattr(metrics, "option_table", lambda *a: eight)
    lumoda = pd.Series({o: float(v) for o, v in zip(eight["option_id"], [5, 1, 3, 3, 8, 2, 0, 7])})
    c = metrics.quartiles(None, w, "SS25", lumoda)
    assert c["quartile"].tolist() == [1, 2, 3, 4] and c["option_count"].tolist() == [2, 2, 2, 2]
    # order: A3 (0), B0 (1) | B2 (2), A1 (3) | B1 (3), A0 (5) | B3 (7), A2 (8)
    assert c["str_low"].tolist() == [0, 2, 3, 7] and c["str_high"].tolist() == [1, 3, 5, 8]
    total = metrics.summarise(eight)
    for a in ("total_revenue", "markdown_try", "contribution", "dead_stock_units"):
        assert c[a].sum() == pytest.approx(total[a]), a
    with pytest.raises(ValueError, match="lumoda_str"):
        metrics.quartiles(None, w, "SS25", lumoda.iloc[:-1])


def test_accuracy_toy(w):
    """The log row (1078, A) forecast 6 ↔ realised 3 in [1078, C); (1085, A) 1 ↔ 1; (1078, B) 2 ↔ 1; NaN left out."""
    r = metrics.accuracy(toy_run(), w)
    assert r == pytest.approx({"wape": 100 * 4 / 5, "bias": 100 * 4 / 5, "wape_first": 100 * 4 / 4,
                               "rows": 3.0})
    k = toy_run()
    k.logs["markdown"] = pd.DataFrame({"day": [1], "index": [0], "column": [0], "value": [0.3]})
    with pytest.raises(ValueError, match="not an arm's log"):
        metrics.accuracy(k, w)


def test_conservation_sound(w):
    r = metrics.conservation(toy_run(), toy_run(), "free", w)
    assert r == {"rpt_identical": True, "initial_allocation_identical": True, "supply_identical": True,
                 "ladder": True, "no_shallowing": True, "window": True, "calendar_floor": True}


def _broken_log(change):
    k = _log()
    for (day, o), rate in change.items():
        k.loc[(k["day"] == day) & (k["option"] == o), "rate"] = rate
    return k


@pytest.mark.parametrize("broken,key", [
    ({"orders": _orders(rpt_units=6)}, "rpt_identical"),
    ({"shipment": _shipment(initial_a=11)}, "initial_allocation_identical"),
    ({"log": _broken_log({(1078, 0): 0.25})}, "ladder"),
    ({"price": _price(extra=[(date(1141), "B", "mainline", 0.25)])}, "ladder"),
    ({"log": _broken_log({(1078, 0): 0.3, (1085, 0): 0.2})}, "no_shallowing"),
    # before the window (the last day of the 1029 week is 1035 < 1036); 1071 is 20% too: no shallowing
    ({"price": _price(extra=[(date(1029), "A", "mainline", 0.2), (date(1071), "A", "mainline", 0.2)])}, "window"),
])
def test_conservation_broken_log(w, broken, key):
    """Each breakage drops only its own contract (the RPT units the supply too)."""
    r = metrics.conservation(toy_run(**broken), toy_run(), "free", w)
    dropped = {a for a, v in r.items() if not v}
    assert dropped == ({key, "supply_identical"} if key == "rpt_identical" else {key})


def test_conservation_calendar_floor(w):
    """In the calendar mode the window is the markdown day and the floor 30% from the markdown day (log and
    applied price)."""
    f = _price()
    f.loc[f["week_start"] < date(I), "markdown_rate"] = 0.0
    log = _log([(1092, 0, 0.3, np.nan), (1092, 1, 0.3, np.nan)])
    f.loc[(f["option_id"] == "B") & (f["week_start"] >= date(I)) & (f["price_lane"] != "outlet"),
          "markdown_rate"] = 0.3
    good = toy_run(price=f, log=log, window="calendar", floor=0.3)
    assert all(metrics.conservation(good, toy_run(), "calendar", w).values())
    bad = toy_run(price=f, log=_log([(1092, 0, 0.3, np.nan), (1092, 1, 0.2, np.nan)]),
                  window="calendar", floor=0.3)
    r = metrics.conservation(bad, toy_run(), "calendar", w)
    assert {a for a, v in r.items() if not v} == {"calendar_floor"}
    # a free arm's markdown before the window is a window breach in the calendar mode
    r = metrics.conservation(toy_run(window="calendar", floor=0.3), toy_run(), "calendar", w)
    assert not r["window"]
    with pytest.raises(ValueError, match="the arm's window"):
        metrics.conservation(toy_run(), toy_run(), "calendar", w)
    with pytest.raises(ValueError, match="arm_kind"):
        metrics.conservation(toy_run(), toy_run(), "lumoda", w)


def test_side_effects_toy(w):
    """The non-test X's revenue 200 ↔ Lumoda 150 (Basic +50); manual transfer A 3 ↔ 0; substitute sales
    received = positive sales − own sales ([L, C + 84)): A 11 − 5, B 6 − 1."""
    lum = toy_run(sales=[s if s[2] != "X-M" else (*s[:4], 150.0, *s[5:]) for s in SALES],
                  shipment=_shipment(manual_a=0))
    r = metrics.side_effects(toy_run(), lum, w, "SS25")
    assert r["revenue_gap_non_test"] == pytest.approx(50.0) and r["revenue_non_test_lumoda"] == pytest.approx(150.0)
    assert r["revenue_gap_basic"] == pytest.approx(50.0) and r["revenue_gap_collection"] == 0.0
    assert r["substitute_received"] == r["substitute_received_lumoda"] == 11.0 and r["substitute_received_gap"] == 0.0
    assert r["substituted"] == 2.0 and r["substituted_gap"] == 0.0
    assert r["manual_transfer_gap"] == 3.0 and r["manual_transfer_gap_test"] == 3.0


# --------------------------------------------------------------------------- the daily rate (a Thursday markdown)

IT = 1095          # a Thursday (1095 % 7 == 3); its week W = 1092
SALES_THURSDAY = [  # day, store, product, units, revenue, discount, promotion
    (1000, "S1", "A-M", 3, 300.0, 0.0, None),          # full price
    (1093, "S1", "A-M", 2, 196.0, 4.0, None),          # W Tuesday: transaction discount
    (1094, "ONL", "A-M", 1, 100.0, 0.0, None),         # W Wednesday, online
    (1095, "S1", "A-M", 1, 70.0, 30.0, None),          # the markdown day (Thursday)
    (1100, "S1", "B-M", 1, 140.0, 60.0, None),
]


def _thursday_world():
    w = toy_world()
    w.options = w.options.assign(markdown_day=[IT, IT, 10**6])
    return w


def _thursday_price():
    """The weekly panel (the rate of the week's last day): in both options the W week 30% (the Thursday floor)."""
    rows = [(date(h), o, lane, 0.3 if h >= 1092 else 0.0)
            for o in ("A", "B") for h in range(1071, 1148, 7) for lane in ("mainline", "online")]
    rows.append((date(1148), "A", "outlet", 0.5))
    df = pd.DataFrame(rows, columns=["week_start", "option_id", "price_lane", "markdown_rate"])
    df["price_lane"] = pd.Categorical(df["price_lane"], categories=["mainline", "outlet", "online"])
    return df


def _lumoda_log(a_monday: float):
    """The long form of Lumoda's recorder (day, index, column, value; no zero rows): on the W Monday A
    `a_monday`, from the markdown day both options 30% (mainline, no outlet transfer, online)."""
    s = [(1092, 0, h, a_monday) for h in (0, 2)] if a_monday > 0 else []
    s += [(d, o, h, 0.3) for d in (IT, 1099, 1106) for o in (0, 1) for h in (0, 2)]
    return pd.DataFrame(s, columns=["day", "index", "column", "value"]).astype({"value": float})


def test_daily_rate_calendar_arm_thursday():
    """The calendar window at I (a Thursday): no log row on the W Monday, the [W, I) rate is the previous week's
    (0); even though the weekly panel says 30%, the Monday–Wednesday sales are full price, the transaction
    discount is transaction TRY."""
    w = _thursday_world()
    log = _log([(d, o, 0.3, np.nan) for d in (1099, 1106) for o in (0, 1)])
    k = toy_run(sales=SALES_THURSDAY, price=_thursday_price(), log=log, window="calendar", floor=0.3)
    t = metrics.option_table(k, w, "SS25").set_index("option_id")
    assert t.loc["A", "full_price_units"] == 3 + 2 + 1 and t.loc["B", "full_price_units"] == 0
    assert t["markdown_try"].sum() == pytest.approx(30 + 60) and t["transaction_discount_try"].sum() == pytest.approx(4)
    assert t["markdown_try_online"].sum() == 0
    assert t["first_md_day"].tolist() == [IT, IT] and t["markdown_day"].tolist() == [IT, IT]
    r = metrics.summarise(t.reset_index())
    assert r["full_price_str"] == pytest.approx(100 * 6 / 35)
    assert r["first_markdown_week_median"] == 0.0                   # the behaviour measures stay weekly


@pytest.mark.parametrize("form", ["lumoda", "arm"])
def test_daily_rate_monday_markdown_thursday(form):
    """On the W Monday A went down to 20% (Lumoda's recorder or the free arm's W row): A's sales in [W, I) are
    markdown, the first markdown day W; B's W rate 0 (no row in Lumoda, a 0% row in the arm), its first day I."""
    w = _thursday_world()
    log = (_lumoda_log(0.2) if form == "lumoda" else
           _log([(1085, 0, 0.0, np.nan), (1085, 1, 0.0, np.nan), (1092, 0, 0.2, np.nan), (1092, 1, 0.0, np.nan),
                 (1099, 0, 0.3, np.nan), (1099, 1, 0.3, np.nan)]))
    k = toy_run(sales=SALES_THURSDAY, price=_thursday_price(), log=log)
    t = metrics.option_table(k, w, "SS25").set_index("option_id")
    assert t.loc["A", "full_price_units"] == 3
    assert t["markdown_try"].sum() == pytest.approx(4 + 0 + 30 + 60) and t["transaction_discount_try"].sum() == 0
    assert t["first_md_day"].tolist() == [1092, IT]
    f = metrics._Price(_thursday_price(), metrics.Scope(w, "SS25"), k)
    g = np.array([1092, 1094, 1095, 1098, 1099])
    assert f.row_rate(np.zeros(5, np.int64), np.zeros(5, np.int64), g).tolist() == [0.2, 0.2, 0.3, 0.3, 0.3]
    assert f.row_rate(np.ones(5, np.int64), np.full(5, 2), g).tolist() == [0.0, 0.0, 0.3, 0.3, 0.3]


def test_daily_rate_needs_the_log_and_checks_the_lane():
    """With a markdown day that is not a Monday the daily rate needs the log; an unknown lane is not silently
    written as online."""
    w = _thursday_world()
    k = toy_run(sales=SALES_THURSDAY, price=_thursday_price())
    k.logs.pop("markdown")
    with pytest.raises(ValueError, match="neither an arm's nor Lumoda's"):
        metrics.option_table(k, w, "SS25")
    f = _price()
    f["price_lane"] = f["price_lane"].astype(str).replace({"online": "web"})
    with pytest.raises(ValueError, match="unknown lane"):
        metrics.option_table(toy_run(price=f), toy_world(), "SS25")


def test_analysis_early_marked_down_daily():
    """DATA's "rate before the markdown day" count from the daily rate: the 30% weekly panel in W would count
    both A and B; with the daily rate only A, marked down on the W Monday."""
    import analysis
    w = _thursday_world()
    k = toy_run(sales=SALES_THURSDAY, price=_thursday_price(), log=_lumoda_log(0.2))
    assert analysis.metrics_block(k, w, "SS25")["steps"] == {"early_marked_down": 1, "marked_down_before_lumoda": 0}
    k = toy_run(sales=SALES_THURSDAY, price=_thursday_price(), log=_lumoda_log(0.0))
    assert analysis.metrics_block(k, w, "SS25")["steps"] == {"early_marked_down": 0, "marked_down_before_lumoda": 0}


def test_daily_rate_arm_log_only_in_its_own_test_options():
    """An option with no row in the arm's log counts the [W, I) rate as "the previous week"; this holds only in
    the arm's own test options. If the measured option is not one of the arm's declared test options, an error
    (no silent wrong rate)."""
    w = _thursday_world()
    log = _log([(d, 0, 0.3, np.nan) for d in (1099, 1106)])
    k = toy_run(sales=SALES_THURSDAY, price=_thursday_price(), log=log, window="calendar", floor=0.3)
    k.meta["policies"]["markdown"]["parameters"]["test_options"] = [0]      # B is not the arm's
    with pytest.raises(ValueError, match="not the arm's test options"):
        metrics.option_table(k, w, "SS25")
    k.meta["policies"]["markdown"]["parameters"].pop("test_options")        # without a declaration the log's options
    with pytest.raises(ValueError, match="not the arm's test options"):
        metrics.option_table(k, w, "SS25")
    k.meta["policies"]["markdown"]["parameters"]["test_options"] = [0, 1]
    assert metrics.option_table(k, w, "SS25")["full_price_units"].sum() == 6
