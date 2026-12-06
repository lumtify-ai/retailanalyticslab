"""`markdown_calendar.source`: the connection, reading tables (hidden-table rejection, the `end` cut),
the test options and the decision window.

The toy tests use `conftest`'s 6 stores + ONL fixture; the `data` tests need the English published v4
data and the world (`initial_allocation.engine.world`, only in this test file).
"""

import numpy as np
import pandas as pd
import pytest
from conftest import (DAY_ZERO, ORDER_DATES, PROMOTION_WEEK, SALES_END, SEASON_PERIOD, day_index,
                      toy_options)

from markdown_calendar import constants, source


def _day(date) -> int:
    return day_index(date)


# ------------------------------------------------------------------ reading tables


@pytest.mark.parametrize("name", ["hidden_store", "hidden_demand", "hidden_supplier"])
def test_hidden_table_rejected(con, name):
    with pytest.raises(ValueError, match="hidden"):
        source.published_tables(con, (name,))
    with pytest.raises(ValueError, match="hidden"):
        source.published_tables(con, ("store", name))


@pytest.mark.parametrize("name", ["store; drop table sales", "Store", "sales where 1=1", "",
                                  "sales\n"])
def test_invalid_table_name_rejected(con, name):
    with pytest.raises(ValueError, match="invalid"):
        source.published_tables(con, (name,))


def test_tables_in_name_order(con, tables):
    t = source.published_tables(con, ("price", "store"))
    assert list(t) == ["price", "store"]
    assert len(t["price"]) == len(tables["price"]) and len(t["store"]) == 7


def test_no_cut_without_end(con, tables):
    t = source.published_tables(con, ("sales", "purchase_order"))
    assert len(t["sales"]) == len(tables["sales"])
    assert t["sales"]["date"].max() == SALES_END


def test_end_cuts_the_observed_tables(con):
    end = pd.Timestamp("2025-01-13")
    t = source.published_tables(
        con, ("sales", "stock", "dc_stock", "price", "purchase_order"), end=end)
    for name, column in (("sales", "date"), ("stock", "date"), ("dc_stock", "date"),
                         ("price", "week_start"), ("purchase_order", "order_date")):
        assert len(t[name]) > 0
        assert t[name][column].max() < end, name
    # the cut drops only what comes after: everything before is whole
    whole = source.published_tables(con, ("sales",))["sales"]
    assert len(t["sales"]) == int((whole["date"] < end).sum())
    assert PROMOTION_WEEK not in set(t["sales"]["date"])    # the end day is excluded


def test_end_hides_an_orders_future_delivery(con):
    """The actual delivery of an order placed before the end but delivered after it cannot be known at
    decision time: it is blanked; the planned delivery (an open plan) stays."""
    end = pd.Timestamp("2025-02-01")
    s = source.published_tables(con, ("purchase_order",), end=end)["purchase_order"]
    assert list(s["order_date"]) == [pd.Timestamp(ORDER_DATES[0])]
    assert s["actual_delivery"].isna().all()
    assert s["planned_delivery"].notna().all()
    whole = source.published_tables(con, ("purchase_order",))["purchase_order"]
    assert whole["actual_delivery"].notna().all()


def test_end_does_not_touch_forward_looking_tables_like_the_calendar(con, tables):
    """The promotion calendar, the season calendar and the calendar are open information (decisions read
    them forward)."""
    t = source.published_tables(con, ("promotion", "season", "calendar", "store", "product"),
                                end=pd.Timestamp("2024-09-01"))
    for name in t:
        assert len(t[name]) == len(tables[name]), name


def test_end_cuts_a_store_event_by_its_decision_date(con):
    """If the decision was taken before the end the row is known even though the event date is after it."""
    t = source.published_tables(con, ("store_event",), end="2025-01-01")["store_event"]
    assert list(t["store_id"]) == ["S6"]                 # event_date 2025-02-03 > end, decision 2024-12-02
    t = source.published_tables(con, ("store_event",), end="2024-12-02")["store_event"]
    assert len(t) == 0                                    # the end day is excluded
    assert len(source.published_tables(con, ("store_event",))["store_event"]) == 2


def test_an_unclassified_table_with_end_raises(con):
    con.execute("create table new_table as select 1 as x")
    with pytest.raises(ValueError, match="no defined cut"):
        source.published_tables(con, ("store", "new_table"), end="2025-01-01")
    # without end no problem
    assert len(source.published_tables(con, ("new_table",))["new_table"]) == 1


def test_every_real_table_classified():
    """Every table of the published v4 must be in the cut or the open list (needs no data: a fixed list)."""
    real = {"dc_stock", "price", "quality_control", "promotion", "store", "store_event",
            "store_plan", "mfp_plan", "pack", "range_plan", "sales", "shipment", "season",
            "purchase_order", "stock", "calendar", "supplier", "product"}
    assert real == set(source.PERIOD_COLUMNS) | source.OPEN_TABLES
    assert not set(source.PERIOD_COLUMNS) & source.OPEN_TABLES


def test_end_accepts_a_date_string(con):
    a = source.published_tables(con, ("price",), end="2025-01-06")["price"]
    b = source.published_tables(con, ("price",), end=pd.Timestamp("2025-01-06"))["price"]
    assert len(a) == len(b) > 0


# ------------------------------------------------------------------ test options


def test_season_options_toy(options):
    idx = source.season_options(options, constants.TEST_SEASONS)
    assert idx.dtype.kind == "i" and list(idx) == sorted(idx)
    assert len(idx) == 12
    assert set(options.iloc[idx]["season_code"]) == {"AW24", "SS25"}
    assert (options.iloc[idx]["line"] == "Collection").all()
    assert "Basic" not in set(options.iloc[idx]["line"])


def test_season_options_one_season(options):
    for season in ("AW24", "SS25"):
        idx = source.season_options(options, (season,))
        assert len(idx) == 6
        assert set(options.iloc[idx]["season_code"]) == {season}
    assert len(source.season_options(options, ("SS25",))) == len(source.season_options(options, "SS25"))
    assert len(source.season_options(options, ())) == 0


def test_season_options_positional_index(options):
    """The index is the row position in `options` (the option index in the world); not a label."""
    shuffled = options.iloc[::-1].reset_index(drop=True)
    idx = source.season_options(shuffled, ("SS25",))
    assert set(shuffled.iloc[idx]["option_id"]) == {f"SS25-{h}" for h in "abcdef"}


def test_calibration_seasons_not_in_the_toy(options):
    assert source.season_options(options, constants.CALIBRATION_SEASONS).size == 0


# ------------------------------------------------------------------ decision window


def _window(options, season, arm):
    idx = source.season_options(options, (season,))
    return options.iloc[idx].reset_index(drop=True), source.decision_window(options, idx, arm)


def test_decision_window_toy_free(options):
    """SS25: markdown 2025-06-30; −56 days = 2025-05-05 (a Monday). Waves 1 and 2: 05-05; wave 3:
    launch 04-21 + 42 = 06-02 is later."""
    o, p = _window(options, "SS25", "free")
    assert p.dtype.kind == "i" and len(p) == 6
    by = dict(zip(o["option_id"], p))
    for letter in "abcd":
        assert by[f"SS25-{letter}"] == _day("2025-05-05"), letter
    for letter in "ef":
        assert by[f"SS25-{letter}"] == _day("2025-04-21") + constants.RPT_LAST_DAY == _day("2025-06-02")


def test_decision_window_toy_calendar(options):
    for season in ("AW24", "SS25"):
        o, p = _window(options, season, "calendar")
        assert (p == o["markdown_day"].to_numpy()).all()
        assert (p == _day(SEASON_PERIOD[season][0])).all()
    # the calendar arm is not rounded to a Monday: AW24's markdown is a Thursday
    assert pd.Timestamp(SEASON_PERIOD["AW24"][0]).weekday() == 3


def test_decision_window_aw24_up_to_monday(options):
    """AW24: markdown 2025-01-02 (a Thursday); −56 days 2024-11-07 (a Thursday) -> the first Monday
    2024-11-11. Wave 3: launch 10-28 + 42 = 12-09 is later."""
    o, p = _window(options, "AW24", "free")
    by = dict(zip(o["option_id"], p))
    for letter in "abcd":
        assert by[f"AW24-{letter}"] == _day("2024-11-11")
    for letter in "ef":
        assert by[f"AW24-{letter}"] == _day("2024-12-09")
    assert (p % 7 == 0).all()                       # day 0 a Monday: Monday <=> day % 7 == 0


def test_free_window_is_a_monday_and_never_earlier():
    """A computed day that is a Monday stays as it is, otherwise it is rounded forward (not back); tested
    by shifting the markdown day to every weekday."""
    o = toy_options()
    idx = source.season_options(o, constants.TEST_SEASONS)
    for shift in range(7):
        k = o.copy()
        k["markdown_day"] = k["markdown_day"] + shift
        p = source.decision_window(k, idx, "free")
        h = np.maximum(k["markdown_day"].to_numpy()[idx] - constants.EARLY_DAYS,
                       k["launch_day"].to_numpy()[idx] + constants.RPT_LAST_DAY)
        assert (p % 7 == 0).all()
        assert ((p - h) >= 0).all() and ((p - h) < 7).all()
        assert ((p == h) == (h % 7 == 0)).all()


def test_decision_window_invalid_input(options):
    idx = source.season_options(options, ("SS25",))
    with pytest.raises(ValueError, match="arm kind"):
        source.decision_window(options, idx, "reactive")
    non_seasonal = np.flatnonzero(~options["seasonal"].to_numpy())
    assert len(non_seasonal) == 1
    for arm in ("free", "calendar"):
        with pytest.raises(ValueError, match="seasonal"):
            source.decision_window(options, non_seasonal, arm)


def test_decision_window_empty_index(options):
    p = source.decision_window(options, np.array([], dtype=int), "free")
    assert p.shape == (0,)


def test_learning_end_is_the_earliest_decision_monday(options):
    """`LEARNING_END[season]` is the test season's earliest free decision day (spec §3.1)."""
    for season, date in constants.LEARNING_END.items():
        _, p = _window(options, season, "free")
        assert p.min() == _day(date)
        assert pd.Timestamp(date).weekday() == 0


def test_day_zero_is_a_monday():
    assert DAY_ZERO.weekday() == 0 and constants.DAY_ZERO == str(DAY_ZERO.date())


# ------------------------------------------------------------------ real data


@pytest.fixture(scope="module")
def world_options():
    from initial_allocation import engine            # the measurement side: a test only, not decision code
    return engine.world("full").options


@pytest.mark.data
def test_season_options_data(world_options):
    idx = source.season_options(world_options, constants.TEST_SEASONS)
    assert len(idx) == 420
    for season in constants.TEST_SEASONS:
        assert len(source.season_options(world_options, (season,))) == 210
    assert (world_options.iloc[idx]["seasonal"]).all()
    assert (world_options.iloc[idx]["line"] == constants.LINE).all()
    assert len(source.season_options(world_options, constants.CALIBRATION_SEASONS)) > 0


@pytest.mark.data
def test_decision_window(world_options):
    o = world_options
    ss = source.season_options(o, ("SS25",))
    p = source.decision_window(o, ss, "free")
    d = o.iloc[ss]["wave"].to_numpy()
    assert (p[d == 1] == _day("2025-05-05")).all()          # SS25 wave 1
    assert (p[d == 2] == _day("2025-05-05")).all()
    assert (p[d == 3] == o.iloc[ss]["launch_day"].to_numpy()[d == 3] + constants.RPT_LAST_DAY).all()
    assert (p[d == 3] == _day("2025-06-02")).all()
    assert (p % 7 == 0).all() and p.min() == _day(constants.LEARNING_END["SS25"])
    aw = source.season_options(o, ("AW24",))
    assert (source.decision_window(o, aw, "calendar") == _day("2025-01-02")).all()   # AW24 calendar
    assert source.decision_window(o, aw, "free").min() == _day(constants.LEARNING_END["AW24"])
    assert (source.decision_window(o, ss, "free") <= source.decision_window(o, ss, "calendar")).all()


@pytest.mark.data
def test_published_tables_data_end():
    con = source.connect()
    try:
        t = source.published_tables(con, ("price", "quality_control"), end="2024-11-11")
        assert t["price"]["week_start"].max() < pd.Timestamp("2024-11-11")
        assert t["quality_control"]["delivery_date"].max() < pd.Timestamp("2024-11-11")
        with pytest.raises(ValueError, match="hidden"):
            source.published_tables(con, ("hidden_store",))
    finally:
        con.close()


@pytest.mark.data
def test_real_data_tables_classified():
    """Every table of the real v4 is in `PERIOD_COLUMNS` or `OPEN_TABLES`."""
    con = source.connect()
    try:
        names = {t for (t,) in con.execute("show tables").fetchall()}
    finally:
        con.close()
    assert names == set(source.PERIOD_COLUMNS) | source.OPEN_TABLES
