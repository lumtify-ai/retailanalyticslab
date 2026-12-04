"""features.add: observable features on cell-day keys."""

import numpy as np
import pandas as pd
import pytest
from conftest import add, toy_connect, toy_tables

from retail_analytics import features, stock

S = "MDL0001-BLK-S"     # base scenario, Basic / Tops / season_code AW24 wave 1, list 250
OUT = "MDL0010-BLK-M"    # Outlet line: exit_date 2025-01-12, Accessories
CON = "MDL0011-BLK-M"    # continuity (season_code CONTINUITY), launched 2020-01-01
PANEL = 250.0


def _add_product(t, product_id: str, **values) -> None:
    new = t["product"].iloc[[0]].copy()
    new["product_id"] = product_id
    new["option_id"] = product_id.rsplit("-", 1)[0]
    for k, v in values.items():
        new[k] = pd.to_datetime(v) if k.endswith("_date") else v
    t["product"] = pd.concat([t["product"], new], ignore_index=True)


def _keys(rows: list[tuple[str, str, str]]) -> pd.DataFrame:
    """Daily-table keys from (date, store, product) tuples (R9 types)."""
    df = pd.DataFrame(rows, columns=["date", "store_id", "product_id"])
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    df["store_id"] = df["store_id"].astype("category")
    df["product_id"] = df["product_id"].astype("category")
    return df


@pytest.fixture
def ft_con():
    t = toy_tables()
    add(t, "store", [("S003", "Ankara 1", "Ankara", "Central Anatolia", 39.9, 32.8,
                      "High Street", 300, 1, 4000, "2015-01-01", None)])
    _add_product(t, OUT, line="Outlet", category="Accessories", subcategory="Bag",
                 season_code="AW24", wave=2, exit_date="2025-01-12", list_price=100.0,
                 size_order=3)
    _add_product(t, CON, line="NOS", season_code="CONTINUITY", launch_date="2020-01-01")
    add(t, "season", [
        ("AW24", 1, "2024-08-19", "2025-01-02", "2025-02-24"),   # 01-02 .. 01-08
        ("AW24", 2, "2024-09-23", "2025-01-10", "2025-02-24"),   # 01-10 .. 01-16
        ("CONTINUITY", 1, "2020-01-01", "2025-01-02", "2025-02-24"),  # ignored for continuity
    ])
    add(t, "calendar", [("2025-01-01", 1, 1, 2025, "AW24", "AW24", True, False),
                        ("2025-01-08", 2, 1, 2025, "AW24", "AW24", False, True)])
    add(t, "promotion", [
        # all products, all regions; 01-06 .. 01-10
        ("CAT_A", "category", "2025-01-06", "2025-01-10", "", "", "", 0.20),
        # Tops / Marmara,Aegean; 01-13 .. 01-15
        ("CAT_B", "category", "2025-01-13", "2025-01-15", "Tops,Accessories", "",
         "Marmara,Aegean", 0.40),
        # 01-13 .. 01-15, everywhere; smaller than B
        ("CAT_C", "category", "2025-01-13", "2025-01-15", "", "Basic,NOS", "", 0.25),
        # Black Friday: scope Outerwear only, but the day flag ignores the scope
        ("BF", "black_friday", "2025-01-20", "2025-01-21", "Outerwear", "", "", 0.30),
        # a tie on 01-23: second item and category promotion at the same rate
        ("CAT_D", "category", "2025-01-23", "2025-01-23", "", "", "", 0.25),
        ("SI_D", "second_item", "2025-01-23", "2025-01-23", "", "", "", 0.25),
    ])
    add(t, "price", [
        ("2025-01-06", "MDL0001-BLK", "mainline", 0.30),
        ("2025-01-13", "MDL0001-BLK", "mainline", 0.10),
        ("2025-01-06", "MDL0010-BLK", "mainline", 0.10),
        ("2025-01-06", "MDL0010-BLK", "outlet", 0.50),
        ("2025-01-06", "MDL0010-BLK", "online", 0.20),
    ])
    con = toy_connect(t)
    yield con
    con.close()


def test_discount_rate_is_the_larger_of_markdown_and_promotion(ft_con):
    g = _keys([("2025-01-08", "S001", S),    # markdown .30 > promotion .20
               ("2025-01-14", "S001", S),    # markdown .10 < CAT_B .40 (CAT_C .25 too)
               ("2025-01-22", "S001", S)])   # no panel row, no promotion
    s = features.add(ft_con, g)
    a, b, c = (s.iloc[i] for i in range(3))
    assert a["markdown_rate"] == pytest.approx(0.30)
    assert a["promotion_rate"] == pytest.approx(0.20)
    assert a["discount_rate"] == pytest.approx(0.30)
    assert a["promotion_id"] == "CAT_A"
    assert b["markdown_rate"] == pytest.approx(0.10)
    assert b["promotion_rate"] == pytest.approx(0.40)
    assert b["discount_rate"] == pytest.approx(0.40)
    assert b["promotion_id"] == "CAT_B"
    assert (c["markdown_rate"], c["promotion_rate"], c["discount_rate"]) == (0.0, 0.0, 0.0)
    assert pd.isna(c["promotion_id"])


def test_promotion_tie_breaks_in_canonical_order(ft_con):
    # Two promotions at 0.25 on 01-23. The Turkish edition breaks the tie by id as
    # text: IKI (second item) before KAT (category). In English SI sorts after CAT, so
    # the canonical order keeps the second-item promotion first.
    s = features.add(ft_con, _keys([("2025-01-23", "S001", S)]))
    assert s["promotion_rate"].iloc[0] == pytest.approx(0.25)
    assert s["promotion_id"].iloc[0] == "SI_D"
    # the promotion categories follow the canonical order too: BF, SI, CAT
    assert list(s["promotion_id"].cat.categories) == [
        "BF", "SI_D", "CAT_A", "CAT_B", "CAT_C", "CAT_D"]


def test_region_scoped_promotion_skips_online(ft_con):
    # CAT_B Marmara,Aegean (Tops): S001 Marmara covered, S003 Central Anatolia not,
    # ONL (region Marmara, but online) not; CAT_C has no region and covers all three.
    g = _keys([("2025-01-14", "S001", S), ("2025-01-14", "S003", S), ("2025-01-14", "ONL", S)])
    s = features.add(ft_con, g)
    assert s["promotion_rate"].tolist() == pytest.approx([0.40, 0.25, 0.25])
    assert s["promotion_id"].tolist() == ["CAT_B", "CAT_C", "CAT_C"]


def test_outlet_lane_after_exit(ft_con):
    # OUT: exit_date 01-12. Week Monday 01-06: mainline .10, outlet .50, online .20
    g = _keys([("2025-01-11", "S002", OUT),   # before exit: mainline
               ("2025-01-12", "S002", OUT),   # exit day: outlet
               ("2025-01-12", "S001", OUT),   # not an outlet store: mainline
               ("2025-01-12", "ONL", OUT)])   # online lane
    s = features.add(ft_con, g, ["markdown_rate"])
    assert s["markdown_rate"].tolist() == pytest.approx([0.10, 0.50, 0.10, 0.20])


def test_transit_days_most_frequent_value():
    t = toy_tables()
    add(t, "store", [("S003", "Ankara 1", "Ankara", "Central Anatolia", 39.9, 32.8,
                      "High Street", 300, 1, 4000, "2015-01-01", None)])
    # S001: 4 rows of 1 day in the base scenario; 5 rows of 2 days -> 2
    add(t, "shipment", [(f"2025-01-0{i}", f"2025-01-0{i + 2}", "DC", "S001", S, 1,
                         "replenishment", None) for i in range(1, 6)])
    # S003: 2 days x2, 4 days x2 (a tie: the smaller), no arrival and a store departure
    # do not count
    add(t, "shipment", [
        ("2025-01-01", "2025-01-03", "DC", "S003", S, 1, "replenishment", None),
        ("2025-01-02", "2025-01-04", "DC", "S003", S, 1, "replenishment", None),
        ("2025-01-01", "2025-01-05", "DC", "S003", S, 1, "replenishment", None),
        ("2025-01-02", "2025-01-06", "DC", "S003", S, 1, "replenishment", None),
        ("2025-01-03", None, "DC", "S003", S, 1, "replenishment", None),
        ("2025-01-03", "2025-01-13", "S001", "S003", S, 1, "manual_transfer", None),
    ])
    con = toy_connect(t)
    transit = features.transit_days(con)
    assert transit["S001"] == 2
    assert transit["S003"] == 2
    assert transit["S002"] == 1          # base scenario: first allocation and replenishment 1 day
    assert "ONL" not in transit and "DC" not in transit
    assert all(isinstance(v, int) for v in transit.values())
    con.close()


def test_continuity_age_minus_one(ft_con):
    g = _keys([("2025-01-08", "S001", CON), ("2025-01-08", "S001", S)])
    s = features.add(ft_con, g)
    assert s["age_days"].tolist() == [-1, 65]      # 2024-11-04 -> 2025-01-08
    # for continuity markdown_start_week stays False even with a season row
    assert s["markdown_start_week"].tolist() == [False, True]


def test_calendar_and_season_flags(ft_con):
    g = _keys([("2025-01-01", "S001", S),     # holiday; before the markdown window
               ("2025-01-02", "S001", S),     # the markdown_start day
               ("2025-01-08", "S001", S),     # the window's last day (+6)
               ("2025-01-09", "S001", S),     # the window is over (+7)
               ("2025-01-12", "S001", OUT),   # AW24 wave 2: 01-10 .. 01-16
               ("2025-01-20", "S001", S)])    # Black Friday scope Outerwear; Tops flagged too
    s = features.add(ft_con, g)
    assert s["holiday"].tolist() == [True, False, False, False, False, False]
    assert s["markdown_start_week"].tolist() == [False, True, True, False, True, False]
    assert s["black_friday"].tolist() == [False, False, False, False, False, True]
    assert s["weekday"].tolist() == [2, 3, 2, 3, 6, 0]   # 0 = Monday


def test_product_and_store_features(ft_con):
    g = _keys([("2025-01-08", "S002", S), ("2025-01-08", "ONL", S), ("2025-01-08", "S001", OUT)])
    s = features.add(ft_con, g)
    assert s["store_type"].tolist() == ["Outlet", "Online", "Mall"]
    assert s["city"].tolist() == ["Izmir", "Istanbul", "Istanbul"]
    assert s["area_sqm"].tolist() == [600, 0, 400]
    assert s["channel"].tolist() == ["store", "online", "store"]
    assert s["line"].tolist() == ["Basic", "Basic", "Outlet"]
    assert s["category"].tolist() == ["Tops", "Tops", "Accessories"]
    assert s["subcategory"].tolist() == ["Shirt", "Shirt", "Bag"]
    assert s["price_segment"].tolist() == ["mid"] * 3
    assert s["size_order"].tolist() == [2, 2, 3]
    assert s["list_price"].tolist() == pytest.approx([250.0, 250.0, 100.0])
    assert s["cost_price"].tolist() == pytest.approx([100.0, 100.0, 100.0])


def test_categories_in_canonical_order(ft_con):
    # The categories are every value of the dimension table, in the Turkish edition's
    # order (AVM, Cadde, Online, Outlet), not English text order (High Street first).
    s = features.add(ft_con, _keys([("2025-01-08", "S001", S)]))
    assert list(s["store_type"].cat.categories) == ["Mall", "High Street", "Online", "Outlet"]
    assert list(s["line"].cat.categories) == ["Basic", "NOS", "Outlet"]
    assert list(s["category"].cat.categories) == ["Accessories", "Tops"]
    assert list(s["channel"].cat.categories) == features.CHANNELS == ["store", "online"]


def test_types_order_and_input_kept(ft_con):
    g = _keys([("2025-01-14", "S001", S), ("2025-01-08", "ONL", OUT), ("2025-01-08", "S002", S)])
    before = g.copy()
    s = features.add(ft_con, g)
    pd.testing.assert_frame_equal(g, before)               # the input does not change
    assert list(s.columns) == list(g.columns) + features.FEATURES
    pd.testing.assert_frame_equal(s[list(g.columns)], g)   # same order and keys
    assert s["holiday"].dtype == bool and s["black_friday"].dtype == bool
    assert s["markdown_start_week"].dtype == bool
    assert s["discount_rate"].dtype == np.float32 and s["markdown_rate"].dtype == np.float32
    assert s["promotion_rate"].dtype == np.float32
    for column in ("line", "category", "subcategory", "price_segment", "store_type",
                   "city", "channel", "promotion_id"):
        assert isinstance(s[column].dtype, pd.CategoricalDtype), column
    assert s["weekday"].dtype == np.int8 and s["age_days"].dtype == np.int16


def test_plain_text_keys_work_too(ft_con):
    g = _keys([("2025-01-14", "S001", S)])
    g["store_id"] = g["store_id"].astype(str)
    g["product_id"] = g["product_id"].astype(str)
    s = features.add(ft_con, g)
    assert s["discount_rate"].iloc[0] == pytest.approx(0.40)


def test_column_subset(ft_con):
    g = _keys([("2025-01-14", "S001", S), ("2025-01-12", "S002", OUT)])
    full = features.add(ft_con, g)
    # discount_rate depends on markdown and promotion: only it is requested, the result
    # is the same
    sub = features.add(ft_con, g, ["discount_rate", "weekday"])
    assert list(sub.columns) == list(g.columns) + ["weekday", "discount_rate"]
    pd.testing.assert_series_equal(sub["discount_rate"], full["discount_rate"])
    pd.testing.assert_series_equal(sub["weekday"], full["weekday"])
    with pytest.raises(ValueError, match="unknown"):
        features.add(ft_con, g, ["no_such_column"])


def test_unknown_key_error(ft_con):
    g = _keys([("2025-01-14", "S999", S)])
    with pytest.raises(ValueError, match="S999"):
        features.add(ft_con, g)


def test_empty_input(ft_con):
    g = _keys([("2025-01-14", "S001", S)]).iloc[:0]
    s = features.add(ft_con, g)
    assert len(s) == 0 and list(s.columns) == list(g.columns) + features.FEATURES


# --------------------------------------------------------------- real data

@pytest.mark.data
def test_real_v4_features_one_month(v4_con):
    from datetime import date
    g = stock.daily_store(v4_con, date(2025, 3, 1), date(2025, 3, 31))
    keys = g[["date", "store_id", "product_id"]]
    s = features.add(v4_con, keys)
    assert len(s) == len(g)
    assert not s["discount_rate"].isna().any() and not s["list_price"].isna().any()
    assert not s["store_type"].isna().any() and not s["line"].isna().any()
    assert 0.0 <= float(s["discount_rate"].min()) and float(s["discount_rate"].max()) <= 0.70 + 1e-6
    assert (s["discount_rate"] > 0).mean() > 0.05
    assert (s["weekday"].between(0, 6)).all()
    transit = features.transit_days(v4_con)
    assert len(transit) >= 80 and min(transit.values()) >= 0
