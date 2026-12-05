"""`store_clustering.features`: mix, size, season, assortment adjustment, scale; standardising; identity.

Some toy tests use the 12-store fixture of `conftest`, some the small tables built here by hand (`_mini`:
two stores, numbers computable by hand). The `data` test needs the published English v4 data.
"""

import time
import tracemalloc

import numpy as np
import pandas as pd
import pytest
from conftest import DECISION, fill, toy_connect

from store_clustering import constants, ordering, source
from store_clustering import features as ft

CLUSTERED = [f"S0{i}" for i in range(1, 9)]          # the clustered stores of the fixture (S09 new)
SHARE_BLOCKS = {"mix", "size", "season", "mix_in_stock", "size_in_stock", "season_in_stock"}

_PRODUCT = [   # product_id, option_id, line, season_code, wave, launch, exit, category, subcategory, segment, fit, size_set, size, order
    ("C-BLZ-S", "O-BLZ", "Collection", "AW24", 1, "2024-09-02", None,
     "Tops", "Blouse", "entry", "slim", "Women's Alpha", "S", 2),
    ("C-BLZ-L", "O-BLZ", "Collection", "AW24", 1, "2024-09-02", None,
     "Tops", "Blouse", "entry", "slim", "Women's Alpha", "L", 4),
    ("C-JEN-38", "O-JEN", "Collection", "AW24", 1, "2024-09-02", None,
     "Bottoms", "Jeans", "premium", "regular", "Women's Numeric", "38", 3),
    ("C-JEN-40", "O-JEN", "Collection", "AW24", 1, "2024-09-02", None,
     "Bottoms", "Jeans", "premium", "regular", "Women's Numeric", "40", 4),
    ("C-KZK-M", "O-KZK", "Collection", "AW24", 1, "2024-09-02", None,
     "Tops", "Jumper", "mid", "oversized", "Women's Alpha", "M", 3),
    ("B-TSH-M", "O-TSH", "Basic", "CONTINUITY", 0, "2022-07-04", None,
     "Tops", "T-shirt", "mid", "relaxed", "Women's Alpha", "M", 3),
    ("N-CNT", "O-CNT", "NOS", "CONTINUITY", 0, "2022-07-04", None,
     "Accessories", "Bag", "mid", "regular", "One Size", "OS", 1),
    ("X-OUT", "O-OUT", "Outlet", "AW24", 1, "2024-09-02", None,
     "Tops", "T-shirt", "entry", "slim", "Women's Alpha", "M", 3),
]
JANUARY = pd.date_range("2025-01-06", periods=4, freq="7D")       # the window's last four weeks


def _mini(tables, sales, stock=()):
    """The fixture's store table + the given sales / stock rows and `_PRODUCT`."""
    t = {"store": tables["store"],
         "sales": fill("sales", [(pd.Timestamp(d), m, u, a, 100.0 * a, 0.0, None)
                                 for d, m, u, a in sales]),
         "stock": fill("stock", [(pd.Timestamp(d), m, u, 10, g) for d, m, u, g in stock])}
    return t, fill("product", _PRODUCT)


def _ft(t, product, family, stores=("S01", "S02")):
    return ft.feature_table(t, list(stores), product, DECISION, family)


def _fixture(tables, family):
    return ft.feature_table(tables, CLUSTERED, tables["product"], DECISION, family)


def _sub_block_shares(Z):
    """Block → {sub-block: that sub-block's share of the block's total variance}."""
    v = Z.var(ddof=0)
    sub = pd.Series([ft.sub_block(c) for c in Z.columns], index=Z.columns)
    block = pd.Series([c.split("/", 1)[0] for c in Z.columns], index=Z.columns)
    share = {}
    for b in block.unique():
        vb = v[block == b]
        share[b] = (vb.groupby(sub[block == b]).sum() / vb.sum()).to_dict()
    return share


def _share_groups(X):
    """The column groups whose shares must sum to one: the prefix without the last part."""
    groups: dict[str, list[str]] = {}
    for c in X.columns:
        if c.split("/", 1)[0] in SHARE_BLOCKS:
            groups.setdefault(c.rsplit("/", 1)[0], []).append(c)
    return groups


# ------------------------------------------------------------------ window and families


def test_window_completed_weeks():
    assert ft.window(DECISION) == (pd.Timestamp("2023-02-06"), pd.Timestamp("2025-02-03"))
    # if the decision day is a Monday that week is not completed: the window ends on the Sunday before
    assert ft.window(pd.Timestamp("2025-02-10")) == (pd.Timestamp("2023-02-13"), pd.Timestamp("2025-02-10"))
    assert ft.window(DECISION, weeks=1) == (pd.Timestamp("2025-01-27"), pd.Timestamp("2025-02-03"))
    assert constants.FEATURE_WEEKS == 104


def test_families():
    assert ft.FAMILIES == {"S1": ("mix",), "S2": ("mix", "size", "season"),
                           "S4": ("mix_in_stock", "size_in_stock", "season_in_stock"),
                           "S5": ("mix", "size", "season", "scale")}
    assert set(b for v in ft.FAMILIES.values() for b in v) == set(ft.BLOCKS)


def test_unknown_family_and_store_without_sales(tables):
    with pytest.raises(ValueError, match="family"):
        _fixture(tables, "S3")
    with pytest.raises(ValueError, match="NONE"):           # a store without sales in the window
        ft.feature_table(tables, ["S01", "NONE"], tables["product"], DECISION, "S1")
    with pytest.raises(ValueError):
        ft.feature_table(tables, [], tables["product"], DECISION, "S1")
    without_stock = {name: df for name, df in tables.items() if name != "stock"}
    with pytest.raises(KeyError, match="stock"):
        ft.feature_table(without_stock, CLUSTERED, tables["product"], DECISION, "S4")
    assert not ft.feature_table(without_stock, CLUSTERED, tables["product"], DECISION, "S5").empty


# ------------------------------------------------------------------ shares


@pytest.mark.parametrize("family", list(ft.FAMILIES))
def test_shares_sum_to_one(tables, family):
    X = _fixture(tables, family)
    assert list(X.index) == CLUSTERED and X.index.name == "store_id"
    assert not X.isna().any().any()
    assert {c.split("/", 1)[0] for c in X.columns} == set(ft.FAMILIES[family])
    groups = _share_groups(X)
    assert groups                                                    # a share block exists
    for name, cols in groups.items():
        np.testing.assert_allclose(X[cols].sum(axis=1), 1.0, rtol=0, atol=1e-12, err_msg=name)
        assert (X[cols] >= 0).all().all()


def test_mix_line_groups_separate(tables):
    X = _fixture(tables, "S1")
    assert {c.split("/")[1] for c in X.columns} == {"Collection", "Basic+NOS"}
    assert {c.split("/")[2] for c in X.columns} == {"subcategory", "price_segment", "fit"}
    # the Basic+NOS group a week in the young profile 3 Trousers + 1 Bag, in the family profile 4 + 1: the Bag
    # share in the young store 1/4, in the family store 1/5 (returns are not netted off)
    c = "mix/Basic+NOS/subcategory/Bag"
    assert X.loc["S01", c] == pytest.approx(1 / 4) and X.loc["S05", c] == pytest.approx(1 / 5)


def test_columns_in_the_turkish_order(tables):
    """The columns stand in the Turkish order of their names (karisim/<grup>/alt_kategori < fiyat_segmenti <
    kalip; Çanta after Pantolon): the canonical feature key."""
    X = _fixture(tables, "S5")
    blocks = [c.split("/", 1)[0] for c in X.columns]
    assert list(dict.fromkeys(blocks)) == list(ft.FAMILIES["S5"])           # the blocks in family order
    for b in ft.FAMILIES["S5"]:                                             # within a block the Turkish order
        cols = [c for c in X.columns if c.split("/", 1)[0] == b]
        assert cols == sorted(cols, key=ordering.feature_key)
    basic = [c for c in X.columns if c.startswith("mix/Basic+NOS/")]
    assert basic == ["mix/Basic+NOS/subcategory/Trousers", "mix/Basic+NOS/subcategory/Bag",
                     "mix/Basic+NOS/price_segment/entry", "mix/Basic+NOS/price_segment/mid",
                     "mix/Basic+NOS/fit/regular", "mix/Basic+NOS/fit/relaxed"]
    assert [c.split("/", 1)[0] for c in X.columns][:1] == ["mix"]


def test_returns_excluded(tables):
    t, product = _mini(tables, [
        ("2025-01-06", "S01", "C-BLZ-S", 5), ("2025-01-07", "S01", "C-BLZ-S", -3),   # a return is not netted off
        ("2025-01-06", "S01", "C-JEN-38", 5),
        ("2025-01-06", "S02", "C-BLZ-S", 1), ("2025-01-06", "S02", "C-JEN-38", 3),
        ("2025-01-06", "S01", "B-TSH-M", 2), ("2025-01-06", "S02", "B-TSH-M", 2),
    ])
    X = _ft(t, product, "mix")
    assert X.loc["S01", "mix/Collection/subcategory/Blouse"] == pytest.approx(0.5)
    assert X.loc["S02", "mix/Collection/subcategory/Jeans"] == pytest.approx(0.75)


def test_duplicate_once_outlet_line_out(tables):
    sales = [("2025-01-06", "S01", "C-BLZ-S", 5), ("2025-01-06", "S01", "C-JEN-38", 5),
             ("2025-01-06", "S01", "C-JEN-38", 5),                                   # a duplicated row
             ("2025-01-06", "S01", "X-OUT", 100),                                    # the Outlet line
             ("2025-01-06", "S02", "C-BLZ-S", 1), ("2025-01-06", "S02", "C-JEN-38", 3),
             ("2025-01-06", "S01", "B-TSH-M", 2), ("2025-01-06", "S02", "B-TSH-M", 2)]
    t, product = _mini(tables, sales)
    X = _ft(t, product, "mix")
    assert X.loc["S01", "mix/Collection/subcategory/Jeans"] == pytest.approx(0.5)
    assert not [c for c in X.columns if "Outlet" in c]
    assert X.loc["S01", "mix/Collection/price_segment/entry"] == pytest.approx(0.5)


def test_size_within_set(tables):
    """The size curve is the order share within each size set; the sets' curves are averaged with equal
    weights (the store's women's / men's or alpha / numeric mix does not shift the curve). A single-size set
    (One Size) carries no curve."""
    t, product = _mini(tables, [
        ("2025-01-06", "S01", "C-BLZ-S", 10), ("2025-01-06", "S01", "C-BLZ-L", 10),   # Women's Alpha 2 / 4
        ("2025-01-06", "S01", "C-JEN-38", 30),                                        # Women's Numeric 3
        ("2025-01-06", "S01", "N-CNT", 50),                                           # One Size: out
        ("2025-01-06", "S02", "C-BLZ-S", 5),
    ])
    X = _ft(t, product, "size")
    assert list(X.columns) == ["size/2", "size/3", "size/4"]
    np.testing.assert_allclose(X.loc["S01"].to_numpy(), [0.25, 0.5, 0.25])
    np.testing.assert_allclose(X.loc["S02"].to_numpy(), [1.0, 0.0, 0.0])            # Women's Alpha only


def test_season_per_selling_day(tables):
    """The season share is built from sales per selling day per month: selling on more days in a month
    (opening, refurbishment, the window's edge) does not enlarge that month's share."""
    sales = []
    for month in pd.date_range("2024-02-01", "2025-01-01", freq="MS"):
        days = 4 if month.month == 3 else 2
        for m in ("S01", "S02"):
            sales += [(month + pd.Timedelta(days=g), m, "C-BLZ-S", 1) for g in range(days)]
    sales.append(("2024-07-01", "S02", "C-BLZ-L", 1))               # S02 2 units on 1 July
    t, product = _mini(tables, sales)
    X = _ft(t, product, "season")
    assert list(X.columns) == [f"season/{a:02d}" for a in range(1, 13)]
    np.testing.assert_allclose(X.loc["S01"].to_numpy(), np.full(12, 1 / 12))
    assert X.loc["S02", "season/07"] == pytest.approx(1.5 / 12.5)
    assert X.attrs["filled"] == {"season": 0}


def test_season_missing_month_neutral(tables):
    """A month without a selling day for the store (before it opened) is filled neutrally: at the store's
    level in its observed months, the stores' median rate for that month."""
    sales = []
    for month in pd.date_range("2024-02-01", "2025-01-01", freq="MS"):
        for m in ("S01", "S02", "S03"):
            if m == "S02" and month.month == 5:
                continue                                          # S02 sold nothing in May
            sales += [(month, m, "C-BLZ-S", 2 if m == "S02" else 1)]
    t, product = _mini(tables, sales)
    X = _ft(t, product, "season", ("S01", "S02", "S03"))
    np.testing.assert_allclose(X.loc["S02"].to_numpy(), np.full(12, 1 / 12))
    assert X.attrs["filled"] == {"season": 1}


# ------------------------------------------------------------------ assortment adjustment


def _assortment_sales_stock():
    sales, stock = [], []
    for j, d in enumerate(JANUARY):
        photo = d + pd.Timedelta(days=7)
        for m in ("S01", "S02"):
            sales += [(d, m, "C-BLZ-S", 10), (d, m, "B-TSH-M", 1)]
            stock += [(photo, m, "C-BLZ-S", 7), (photo, m, "B-TSH-M", 7)]
        sales.append((d, "S01", "C-JEN-38", 10))
        stock.append((photo, "S01", "C-JEN-38", 7))
        if j == 0:                                     # S02 carries Jeans only the first week, sells fast
            sales.append((d, "S02", "C-JEN-38", 20))
            stock.append((photo, "S02", "C-JEN-38", 7))
    return sales, stock


def test_assortment_adjustment_toy(tables):
    """A store with a narrow assortment that sells fast is low in the raw share, high in the adjusted one."""
    t, product = _mini(tables, *_assortment_sales_stock())
    raw = _ft(t, product, "mix")
    adj = _ft(t, product, "mix_in_stock")
    c = "subcategory/Jeans"
    assert raw.loc["S01", f"mix/Collection/{c}"] == pytest.approx(0.5)
    assert raw.loc["S02", f"mix/Collection/{c}"] == pytest.approx(20 / 60)         # raw: low
    assert adj.loc["S01", f"mix_in_stock/Collection/{c}"] == pytest.approx(0.5)
    assert adj.loc["S02", f"mix_in_stock/Collection/{c}"] == pytest.approx(2 / 3)    # adjusted: high
    assert adj.attrs["filled"] == {"mix_in_stock": 0}


def test_assortment_option_day_the_most_of_the_skus(tables):
    """Option-day = the largest in-stock day count of the option's SKUs in a week (not the sum of SKU-days)."""
    sales, stock = _assortment_sales_stock()
    stock = stock + [(d + pd.Timedelta(days=7), "S01", "C-JEN-40", 7) for d in JANUARY]   # the same option, a second SKU
    t, product = _mini(tables, sales, stock)
    adj = _ft(t, product, "mix_in_stock")
    assert adj.loc["S01", "mix_in_stock/Collection/subcategory/Jeans"] == pytest.approx(0.5)


def test_ghost_stock_excluded_and_neutral_filling(tables):
    """A cell with a single photo in the window, with units and never sold is ghost stock (not assortment):
    that category counts as unobserved in that store and is filled neutrally. A cell with two photos and no
    sales is real stock: rate 0."""
    sales, stock = [], []
    for d in JANUARY:
        photo = d + pd.Timedelta(days=7)
        for m in ("S01", "S02"):
            sales += [(d, m, "C-BLZ-S", 10), (d, m, "C-JEN-38", 10), (d, m, "B-TSH-M", 1)]
            stock += [(photo, m, "C-BLZ-S", 7), (photo, m, "C-JEN-38", 7), (photo, m, "B-TSH-M", 7)]
        sales.append((d, "S01", "C-KZK-M", 5))
        stock.append((photo, "S01", "C-KZK-M", 7))
    ghost = stock + [(JANUARY[1] + pd.Timedelta(days=7), "S02", "C-KZK-M", 7)]          # a single photo
    t, product = _mini(tables, sales, ghost)
    adj = _ft(t, product, "mix_in_stock")
    cols = [c for c in adj.columns if "/subcategory/" in c]
    np.testing.assert_allclose(adj.loc["S02", cols].to_numpy(), adj.loc["S01", cols].to_numpy())
    assert adj.attrs["filled"]["mix_in_stock"] == 3         # Jumper: subcategory, segment, fit

    real = stock + [(JANUARY[k] + pd.Timedelta(days=7), "S02", "C-KZK-M", 7) for k in (1, 2)]
    t, product = _mini(tables, sales, real)
    adj = _ft(t, product, "mix_in_stock")
    assert adj.loc["S02", "mix_in_stock/Collection/subcategory/Jumper"] == 0.0


# ------------------------------------------------------------------ scale, connection, leak


def test_scale(tables):
    X = _fixture(tables, "S5")
    o = [c for c in X.columns if c.startswith("scale/")]
    # the Turkish order (log_gunluk_ciro < log_kapasite < log_metrekare)
    assert o == ["scale/log_daily_revenue", "scale/log_capacity", "scale/log_area_sqm"]
    m = tables["store"].set_index("store_id")
    s = tables["sales"]
    s = s[(s["date"] >= pd.Timestamp("2023-02-06")) & (s["date"] < pd.Timestamp("2025-02-03"))]
    for mid in ("S01", "S06"):
        sm = s[s["store_id"] == mid]
        days = sm.loc[sm["units"] > 0, "date"].dt.normalize().nunique()
        assert X.loc[mid, "scale/log_daily_revenue"] == pytest.approx(np.log(sm["revenue"].sum() / days))
        assert X.loc[mid, "scale/log_area_sqm"] == pytest.approx(np.log(m.loc[mid, "area_sqm"]))
        assert X.loc[mid, "scale/log_capacity"] == pytest.approx(np.log(m.loc[mid, "capacity"]))


def test_connection_same_as_tables(tables):
    con = toy_connect(tables)
    try:
        for family in ft.FAMILIES:
            pd.testing.assert_frame_equal(
                ft.feature_table(con, CLUSTERED, tables["product"], DECISION, family), _fixture(tables, family))
        assert {r[0] for r in con.execute("select table_name from duckdb_tables() union all "
                                          "select view_name from duckdb_views() where not internal"
                                          ).fetchall()} == set(tables)       # no temporary object left
    finally:
        con.close()


def test_features_do_not_see_after_decision(tables):
    """Corrupting the sales and stock rows after the decision day does not change the features."""
    base = {a: _fixture(tables, a) for a in ft.FAMILIES}
    corrupt = dict(tables)
    s = tables["sales"].copy()
    after = s["date"] >= DECISION
    assert after.any()
    s.loc[after, "units"] *= 100
    s.loc[after, "revenue"] *= 100
    corrupt["sales"] = pd.concat([s, fill("sales", [
        ("2025-03-03", "S01", "SKU-BAS-36", 500, 5000.0, 0.0, None),
        ("2025-02-07", "S02", "SKU-NOS-STD", 50, 500.0, 0.0, None)])], ignore_index=True)
    k = tables["stock"].copy()
    after = k["date"] > DECISION
    assert after.any()
    k.loc[after, "in_stock_days"] = 0
    k.loc[after, "units"] = 999
    corrupt["stock"] = pd.concat([k, fill("stock", [("2025-02-10", "S01", "SKU-NOS-STD", 5, 7)])],
                                 ignore_index=True)
    for family, X in base.items():
        pd.testing.assert_frame_equal(_fixture(corrupt, family), X)


def test_feature_window_edges(tables):
    """Sales before the window's start, the photo on `start` (describing the week before the window) and the
    days of the decision week before the decision day (2025-02-03 … 06; the week not completed) are not read."""
    base = {a: _fixture(tables, a) for a in ft.FAMILIES}
    start, end = ft.window(DECISION)
    assert (start, end) == (pd.Timestamp("2023-02-06"), pd.Timestamp("2025-02-03"))
    corrupt = dict(tables)
    s = tables["sales"].copy()
    decision_week = (s["date"] >= end) & (s["date"] < DECISION)
    assert decision_week.any()                                     # the fixture has 2025-02-03 rows
    s.loc[decision_week, "units"] *= 100
    s.loc[decision_week, "revenue"] *= 100
    extra = [(d, "S01", "SKU-BAS-36", 40, 400.0, 0.0, None)
             for d in ("2025-02-04", "2025-02-05", "2025-02-06", "2023-02-05", "2023-01-30")]
    corrupt["sales"] = pd.concat([s, fill("sales", extra)], ignore_index=True)
    corrupt["stock"] = pd.concat([tables["stock"], fill("stock", [
        (start, m, sku, 10, 7) for m in CLUSTERED for sku in ("SKU-BAS-36", "SKU-NOS-STD")]
        + [(start, "S02", "SKU-AW24", 3, 7)])], ignore_index=True)    # the start photo: out
    for family, X in base.items():
        pd.testing.assert_frame_equal(_fixture(corrupt, family), X)
        assert _fixture(corrupt, family).attrs == X.attrs


def test_dropped_sales_counted(tables):
    """The sales of a cell with 0 in-stock days do not enter the rate; per sub-block `attrs["dropped_sales"]`."""
    # a store selling Jumper without ever stocking it: the sales drop, the category is filled neutrally
    sales, stock = _assortment_sales_stock()
    sales = sales + [(JANUARY[0], "S02", "C-KZK-M", 6), (JANUARY[0], "S01", "C-KZK-M", 5)]
    stock = stock + [(JANUARY[k] + pd.Timedelta(days=7), "S01", "C-KZK-M", 7) for k in (0, 1)]
    t, product = _mini(tables, sales, stock)
    assert "dropped_sales" not in _ft(t, product, "mix").attrs
    adj = _ft(t, product, "mix_in_stock")
    d = adj.attrs["dropped_sales"]
    assert d["mix_in_stock/Collection/subcategory"] == 6
    assert d["mix_in_stock/Collection/fit"] == d["mix_in_stock/Collection/price_segment"] == 6
    assert d["mix_in_stock/Basic+NOS/subcategory"] == 0
    assert adj.attrs["filled"]["mix_in_stock"] == 3


# ------------------------------------------------------------------ standardising


def test_standard_family_weight_equal(tables):
    X = _fixture(tables, "S5")
    X["size/9"] = 0.25                                        # a constant column: carries no information, drops
    Z = ft.standardise(X, ft.FAMILIES["S5"])
    assert list(Z.index) == list(X.index)
    assert "size/9" not in Z.columns
    assert set(Z.columns) < set(X.columns)
    for block in ft.FAMILIES["S5"]:
        cols = [c for c in Z.columns if c.split("/", 1)[0] == block]
        assert cols, block
        v = Z[cols].var(ddof=0)
        assert v.sum() == pytest.approx(1.0), block                 # each block total variance 1
        np.testing.assert_allclose(Z[cols].mean(), 0.0, atol=1e-12)
    share = _sub_block_shares(Z)
    assert len(share["mix"]) == 6                                # 2 line groups × 3 attributes
    np.testing.assert_allclose(list(share["mix"].values()), 1 / 6)
    assert share["size"] == {"size": pytest.approx(1.0)} and share["scale"] == {"scale": pytest.approx(1.0)}
    pd.testing.assert_frame_equal(ft.standardise(X, "S5"), Z)


def test_standard_sub_blocks_equal_whatever_their_column_count():
    """In the mix the sub-blocks (group, attribute) get equal variance whatever their column count (R7); in
    the `weighting="column"` ablation the columns are equal, a sub-block's share proportional to its column
    count."""
    rng = np.random.default_rng(1)
    cols = ([f"mix/Collection/subcategory/{k}" for k in "abcd"]
            + [f"mix/Collection/fit/{k}" for k in "xy"]
            + [f"mix/Basic+NOS/price_segment/{k}" for k in "uvw"]
            + [f"season/{a:02d}" for a in (1, 2, 3, 4, 5)])
    X = pd.DataFrame(rng.random((9, len(cols))), index=[f"S{i}" for i in range(9)], columns=cols)
    Z = ft.standardise(X, ("mix", "season"))
    share = _sub_block_shares(Z)
    assert share["mix"] == pytest.approx({"mix/Collection/subcategory": 1 / 3,
                                          "mix/Collection/fit": 1 / 3,
                                          "mix/Basic+NOS/price_segment": 1 / 3})
    for b in ("mix", "season"):
        assert Z[[c for c in Z.columns if c.startswith(b + "/")]].var(ddof=0).sum() == pytest.approx(1.0)
    S = ft.standardise(X, ("mix", "season"), weighting="column")
    assert _sub_block_shares(S)["mix"] == pytest.approx({"mix/Collection/subcategory": 4 / 9,
                                                         "mix/Collection/fit": 2 / 9,
                                                         "mix/Basic+NOS/price_segment": 3 / 9})
    np.testing.assert_allclose(S[[c for c in S.columns if c.startswith("mix/")]].var(ddof=0), 1 / 9)
    pd.testing.assert_frame_equal(S.filter(like="season/"), Z.filter(like="season/"))   # a single sub-block: the same
    with pytest.raises(ValueError, match="weighting"):
        ft.standardise(X, ("mix", "season"), weighting="equal")


def test_standard_errors(tables):
    X = _fixture(tables, "S2")
    with pytest.raises(ValueError, match="scale"):
        ft.standardise(X, ft.FAMILIES["S5"])                       # the block has no column
    with pytest.raises(ValueError, match="season"):
        ft.standardise(X, ("mix", "size"))                         # a column of an unlisted block
    Y = X.copy()
    Y.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        ft.standardise(Y, "S2")


# ------------------------------------------------------------------ identity


def test_identity_independent_of_order(tables):
    X = _fixture(tables, "S2")
    k = ft.feature_identity(X)
    assert len(k) == 64 and k == ft.feature_identity(X.copy())
    rng = np.random.default_rng(0)
    shuffled = X.iloc[rng.permutation(len(X)), rng.permutation(X.shape[1])]
    assert ft.feature_identity(shuffled) == k
    assert ft.feature_identity(X + 1e-15) == k                  # last-bit noise of the summation order
    Y = X.copy()
    Y.iloc[2, 3] += 1e-6
    assert ft.feature_identity(Y) != k
    assert ft.feature_identity(X.rename(columns={X.columns[0]: "x"})) != k
    assert ft.feature_identity(X.rename(index={"S01": "S99"})) != k
    assert ft.feature_identity(_fixture(tables, "S1")) != k


# ------------------------------------------------------------------ real data


@pytest.mark.data
def test_feature_table_ss25():
    """The SS25 decision day, 67 clustered stores: S1/S2/S4/S5 without NaN; size, time, memory on record."""
    con = source.connect()
    try:
        t = source.published_tables(con, ("store", "store_event", "product"))
        sales = con.execute(
            "select distinct date::date::timestamp as date, store_id::varchar as store_id, "
            "1 as units from sales where units > 0 and date < ?", [constants.DECISION_DAY]).df()
        k = source.scope(t["store"], t["store_event"], sales, constants.DECISION_DAY)
        del sales
        ids = ordering.sort_values(k.loc[k["clusterable"], "store_id"], "store_id")
        assert len(ids) == 67
        record = []
        for family in ("S1", "S2", "S4", "S5"):
            tracemalloc.start()
            start = time.perf_counter()
            X = ft.feature_table(con, ids, t["product"], constants.DECISION_DAY, family)
            seconds = time.perf_counter() - start
            peak = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
            assert list(X.index) == ids
            assert not X.isna().any().any(), family
            assert np.isfinite(X.to_numpy()).all()
            for name, cols in _share_groups(X).items():
                np.testing.assert_allclose(X[cols].sum(axis=1), 1.0, atol=1e-12, err_msg=name)
            Z = ft.standardise(X, family)
            assert not Z.isna().any().any()
            for b, share in _sub_block_shares(Z).items():
                np.testing.assert_allclose(list(share.values()), 1 / len(share), err_msg=b)
            record.append(f"{family}: {X.shape[0]}x{X.shape[1]} (standard {Z.shape[1]}), {seconds:.1f} s, "
                          f"Python peak {peak / 2**20:.0f} MB, filled {X.attrs['filled']}, "
                          f"dropped sales {X.attrs.get('dropped_sales', {})}, "
                          f"identity {ft.feature_identity(X)[:12]}")
    finally:
        con.close()
    print("\n" + "\n".join(record))
