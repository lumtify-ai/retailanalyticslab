"""`warehouse_to_store.source`: reading from the published v4, the cell map.

The toy tests use the in-memory DuckDB of `conftest.toy_tables` (followable by hand); the
tests marked `data` use the real English v4 file."""

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from conftest import day, toy_connect, toy_tables
from retail_analytics import stock

from warehouse_to_store import constants, source

START, END = day(0), day(13)
# The toy "world": cell order (store, product) = key order
CELLS = [("S1", "A-S"), ("S1", "A-M"), ("S2", "A-S"), ("S2", "A-M"), ("ONL", "A-S"), ("ONL", "A-M")]


def _world():
    stores = pd.DataFrame({"store_id": ["S1", "S2", "S3", "ONL"]})
    products = pd.DataFrame({"product_id": ["A-S", "A-M"]})
    return SimpleNamespace(
        stores=stores, products=products,
        cell_store=np.array([stores["store_id"].tolist().index(m) for m, _ in CELLS]),
        cell_sku=np.array([products["product_id"].tolist().index(u) for _, u in CELLS]))


def _column(matrix, m, u):
    return matrix[:, CELLS.index((m, u))]


# ------------------------------------------------------------------- stores


def test_physical_stores_without_online(toy_con):
    df = source.physical_stores(toy_con)
    assert list(df.columns) == ["store_id", "name", "city", "region", "istanbul"]
    assert df["store_id"].tolist() == ["S1", "S2", "S3"]
    assert "ONL" not in set(df["store_id"])


def test_istanbul_is_ali_the_rest_veli(toy_con):
    df = source.physical_stores(toy_con).set_index("store_id")
    assert df["istanbul"].dtype == bool
    assert bool(df.loc["S1", "istanbul"]) is True      # Istanbul: Ali
    assert bool(df.loc["S2", "istanbul"]) is False     # Ankara: Veli
    # Bursa is in the Marmara region but not Istanbul: the split is by city, not by region
    assert df.loc["S3", "region"] == "Marmara" and bool(df.loc["S3", "istanbul"]) is False


# ------------------------------------------------------------ replenishment


def test_weekly_replenishment_only_physical(toy_con):
    h = source.weekly_replenishment(toy_con, START, END)
    assert list(h.columns) == ["week", "units"]
    # d0: S1 A-M 7; d7: S1 A-S 12. initial_allocation, outlet_transfer and outside the window (d14) do not count
    assert h["week"].tolist() == [day(0), day(7)]
    assert h["units"].tolist() == [7, 12]


def test_weekly_replenishment_dc_and_online_destination_do_not_count():
    t = toy_tables()
    extra = t["shipment"].iloc[[0, 0]].copy()
    extra["type"], extra["date"], extra["arrival_date"] = "replenishment", day(7), day(8)
    extra["source"], extra["destination"], extra["units"] = ["DC", "S1"], ["ONL", "DC"], [500, 400]
    t["shipment"] = pd.concat([t["shipment"], extra], ignore_index=True)
    con = toy_connect(t)
    try:
        assert source.weekly_replenishment(con, START, END)["units"].tolist() == [7, 12]
    finally:
        con.close()


def test_active_options_overlapping_the_window(toy_con):
    assert source.active_options(toy_con, START, END).to_dict("records") == [
        {"option_id": "OPT-A", "line": "Collection"}]
    # in a window starting after the exit (d28) the option is not active
    assert source.active_options(toy_con, day(28), day(40)).empty


def test_line_map(toy_con):
    assert source.line_map(toy_con) == {"OPT-A": "Collection"}


def test_store_and_option_lists_in_canonical_order():
    """The physical stores and the options come in the Turkish edition's order: the store
    ids in canonical order, the option ids by model, then colour in the Turkish colour
    code order (black, SYH in Turkish, after BUR; BLK in English, before BUR)."""
    t = toy_tables()
    t["store"] = pd.concat([t["store"].iloc[[1]], t["store"].iloc[[0]], t["store"]], ignore_index=True
                           ).drop_duplicates("store_id", ignore_index=True)
    extra = t["product"].iloc[[0, 0, 0]].copy()
    extra["product_id"] = ["MDL1-BLK-S", "MDL1-BUR-S", "MDL1-BGE-S"]
    extra["option_id"] = ["MDL1-BLK", "MDL1-BUR", "MDL1-BGE"]
    t["product"] = pd.concat([t["product"], extra], ignore_index=True)
    con = toy_connect(t)
    try:
        assert source.physical_stores(con)["store_id"].tolist() == ["S1", "S2", "S3"]
        assert source.active_options(con, START, END)["option_id"].tolist() == [
            "MDL1-BGE", "MDL1-BUR", "MDL1-BLK", "OPT-A"]
        assert list(source.line_map(con)) == ["MDL1-BGE", "MDL1-BUR", "MDL1-BLK", "OPT-A"]
    finally:
        con.close()


# ------------------------------------------------------------------ matrices


def test_cell_key_in_the_worlds_cell_order():
    a = source.cell_key(_world())
    assert a.tolist() == [f"{m}|{u}" for m, u in CELLS]


def test_sales_matrix_from_clean_sales(toy_con):
    s = source.daily_sales_matrix(toy_con, source.cell_key(_world()), START, END)
    assert s.shape == (14, len(CELLS)) and s.dtype == np.int32
    ms = _column(s, "S1", "A-S")
    assert ms[3] == 2 and ms.sum() == 28            # a duplicated sale counts once (raw: 30)
    assert _column(s, "S1", "A-M")[4] == 1           # a return is not netted from gross sales
    assert _column(s, "ONL", "A-M").tolist() == [0, 0, 0, 0, 0, 2] + [0] * 8   # ONL: a sale from the DC
    assert _column(s, "S2", "A-M").sum() == 0


def test_sales_matrix_bound_to_the_window_and_the_cell_universe(toy_con):
    a = source.cell_key(_world())
    narrow = source.daily_sales_matrix(toy_con, a, day(2), day(4))
    assert narrow.shape == (3, len(CELLS))
    assert _column(narrow, "S1", "A-S").tolist() == [2, 2, 2]
    # a sale of a cell outside the key's universe drops silently (no ONL A-S, A-M)
    few = source.daily_sales_matrix(toy_con, a[:4], START, END)
    assert few.shape == (14, 4) and few.sum() == 28 + 14 + 3


def test_in_stock_matrix_by_the_shared_definition(toy_con):
    a = source.cell_key(_world())
    st = source.daily_in_stock_matrix(toy_con, a, START, END)
    assert st.shape == (14, len(CELLS)) and st.dtype == bool
    assert _column(st, "S1", "A-S").all() and _column(st, "S2", "A-M").all()
    # S2 A-S: 3 units run out in the first three days (on the third day 1 > 0 before sales →
    # in stock), then empty
    assert _column(st, "S2", "A-S").tolist() == [True] * 3 + [False] * 11
    # ONL: before sales = the next morning's DC stock + the day's net sales; A-M's DC stock
    # runs out on d10
    assert _column(st, "ONL", "A-S").all()
    assert _column(st, "ONL", "A-M").tolist() == [True] * 9 + [False] * 5

    # exactly the shared daily table: in stock = day_state != 'out_of_stock' (store and online)
    for table in (stock.daily_store(toy_con, START, END), stock.daily_online(toy_con, START, END)):
        table = table[table["date"] <= END]
        for r in table.itertuples():
            cell = (str(r.store_id), str(r.product_id))
            h = CELLS.index(cell) if cell in CELLS else None
            if h is not None:
                assert st[(r.date - START).days, h] == (r.day_state != "out_of_stock")


def test_in_stock_matrix_ineligible_cell_day_false(toy_con):
    # S3 has no stock / assortment → False even if it is in the key list
    a = source.cell_key(SimpleNamespace(
        stores=pd.DataFrame({"store_id": ["S3", "S1"]}), products=pd.DataFrame({"product_id": ["A-S"]}),
        cell_store=np.array([0, 1]), cell_sku=np.array([0, 0])))
    st = source.daily_in_stock_matrix(toy_con, a, START, END)
    assert not st[:, 0].any() and st[:, 1].all()


# ---------------------------------------------------------------------- map


@pytest.fixture(scope="module")
def small():
    from warehouse_to_store import engine   # test: to build the world (not a decision module)

    w = engine.world("small")
    return w, source.build_cell_map(w)


def test_map_cell_arrays_are_the_worlds(small):
    w, h = small
    C, S, O = len(w.cell_store), len(w.products), len(w.options)
    for name in ("cell_store", "cell_option", "cell_sku", "cell_online"):
        assert np.array_equal(getattr(h, name), getattr(w, name)), name
    assert h.pair.shape == (C,) and h.sku_option.shape == (S,) and h.line.shape == (O,)
    assert np.array_equal(h.sku_option, w.sku_option)
    assert h.line.tolist() == w.options["line"].astype(str).tolist()
    # size split fields (need): the option's category / size set, the SKU's size order and chain share
    assert h.option_category.tolist() == w.options["category"].astype(str).tolist()
    assert h.option_size_set.tolist() == w.options["size_set"].astype(str).tolist()
    assert np.array_equal(h.sku_size, w.products["size_order"]) and h.sku_size.min() == 1
    assert np.array_equal(h.sku_size_share, w.sku_size_share)
    assert np.allclose(np.bincount(h.sku_option, weights=h.sku_size_share), 1.0)


def test_map_pair_store_option(small):
    w, h = small
    O = len(w.options)
    # pair: the index of the cell's (store, option) pair; unique, sorted and invertible
    assert np.array_equal(h.pair_store[h.pair], h.cell_store)
    assert np.array_equal(h.pair_option[h.pair], h.cell_option)
    key = h.pair_store.astype(np.int64) * O + h.pair_option
    assert (np.diff(key) > 0).all() and len(key) == len(np.unique(h.pair))
    assert np.array_equal(np.unique(h.pair), np.arange(len(h.pair_store)))
    # online pairs only the online store's cells
    assert np.array_equal(h.pair_online[h.pair], h.cell_online)


def test_map_read_only(small):
    _, h = small
    with pytest.raises(ValueError):
        h.pair[0] = 0
    with pytest.raises(AttributeError):
        h.pair = h.pair


def test_source_does_not_import_the_hidden_truth():
    """source.py imports neither perakende_veri nor the engine (the map takes the world as
    an argument)."""
    tree = ast.parse(Path(source.__file__).read_text(encoding="utf-8"))
    imported = []
    for d in ast.walk(tree):
        if isinstance(d, ast.Import):
            imported += [a.name for a in d.names]
        elif isinstance(d, ast.ImportFrom):
            imported.append(("." * d.level) + (d.module or "") + "|" + ",".join(a.name for a in d.names))
    bad = [i for i in imported if "perakende_veri" in i or "engine" in i or "referee" in i
           or "retail_lab_data" in i]
    assert not bad, bad


def test_constants_spec_values():
    assert (constants.GAME_START, constants.GAME_END) == (pd.Timestamp("2025-09-01").date(),
                                                          pd.Timestamp("2025-12-31").date())
    assert (constants.CAL_START, constants.CAL_END) == (pd.Timestamp("2024-09-02").date(),
                                                        pd.Timestamp("2024-12-31").date())
    assert constants.TRAINING_END == pd.Timestamp("2025-08-17").date()
    assert constants.LOOSE_SHARE == {"Collection": .20, "Outlet": .20, "NOS": .40, "Basic": .40}
    assert (constants.LOOSE_TRY_PER_UNIT, constants.CARTON_TRY, constants.CAP_RATIO) == (10, 20, 0.25)
    assert constants.BUY_LEVELS == (0.4, 0.7, 1.0)
    assert constants.CAP_MULTIPLES == (0.4, 0.6, 1.0, 1.6, float("inf"))
    assert constants.DEMO_CAPS == {"unconstrained": float("inf"), "loose": 1.6, "tight": 0.6}
    assert list(constants.DEMO_CAPS) == ["unconstrained", "loose", "tight"]   # the demo grid's order
    assert (constants.N_PATHS, constants.DEMAND_SEED_BASE) == (5, 20261010)


# ------------------------------------------------------------------ real v4


@pytest.mark.data
def test_game_window_scale():
    if not source.DATABASE.exists():
        pytest.skip(f"no English v4 data at {source.DATABASE} (build it in data/)")
    con = source.connect()
    try:
        h = source.weekly_replenishment(con, constants.GAME_START, constants.GAME_END)
        assert len(h) == 18 and (pd.to_datetime(h["week"]).dt.dayofweek == 0).all()
        assert 2_000_000 < h["units"].sum() < 2_200_000
        active = source.active_options(con, constants.GAME_START, constants.GAME_END)
        assert active.groupby("line").size().to_dict() == {"Collection": 210, "Basic": 80, "NOS": 40, "Outlet": 40}
        m = source.physical_stores(con)
        assert len(m) == 84 and "ONL" not in set(m["store_id"])
        assert m["istanbul"].sum() == 18
    finally:
        con.close()
