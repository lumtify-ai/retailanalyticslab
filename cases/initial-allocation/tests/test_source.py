"""`initial_allocation.source`: the cell map, the game options, the early window cutoff, the
daily matrices.

The toy tests use the hand-traceable world and tables of `conftest`; the tests marked
`data` the real English v4 file."""

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import DAY_D0, TRACKED, WORLD_START, day, toy_connect

from initial_allocation import constants, source

S1, S2, ONL = 0, 1, 5      # toy store indexes
SKU_A1 = 10                # OPT-A-1 (GA 0-4, GB 5-9, A 10-14)


def _cell(w, store: int, sku: int) -> int:
    c = np.flatnonzero((np.asarray(w.cell_store) == store) & (np.asarray(w.cell_sku) == sku))
    assert len(c) == 1
    return int(c[0])


# ---------------------------------------------------------------- map


def test_map_physical_online_outlet(world):
    h = source.build_map(world)
    C = len(world.cell_store)
    assert h.cell_store.shape == h.cell_option.shape == h.cell_sku.shape == (C,)
    assert h.cell_online.dtype == bool and h.cell_online.sum() == len(world.products)   # ONL in every SKU
    assert (h.cell_store[h.cell_online] == 5).all()
    # physical: only S1-S4; ONL and the Outlet type (SO) excluded
    assert h.store_physical.dtype == bool
    assert h.store_physical.tolist() == [True, True, True, True, False, False]
    # the outlet store's cells are only in the Outlet line
    so = h.cell_store == 4
    assert so.any() and (h.option_line[h.cell_option[so]] == "Outlet").all()
    # SKU-option mapping and size order
    assert h.sku_option.shape == h.sku_size_order.shape == (len(world.products),)
    assert (h.sku_option[h.cell_sku] == h.cell_option).all()
    assert h.sku_size_order.tolist()[:6] == [1, 2, 3, 4, 5, 1]


def test_map_option_attributes(world):
    h = source.build_map(world)
    assert h.option_line.tolist() == ["Collection"] * 4 + ["Outlet", "Collection"]
    assert h.option_season.tolist() == ["SS23", "SS24", "SS25", "SS25", "SS25", "SS25"]
    assert h.option_wave.tolist() == [1, 2, 1, 2, 1, 3] and h.option_wave.dtype.kind == "i"


def test_istanbul_ali(world):
    h = source.build_map(world)
    assert h.store_istanbul.dtype == bool
    # the split is by city: S1 and SO are Istanbul; Bursa (Marmara region) and ONL (Gebze) are not
    assert h.store_istanbul.tolist() == [True, False, False, False, True, False]
    # Ali = the physical stores in Istanbul: only S1 (the Outlet-type SO is not physical)
    assert np.flatnonzero(h.store_istanbul & h.store_physical).tolist() == [0]


def test_map_read_only_and_does_not_touch_hidden_fields(world):
    h = source.build_map(world)          # the ToyWorld raises AssertionError if a hidden field is read
    for name in h.__dataclass_fields__:
        assert not getattr(h, name).flags.writeable, name
    world.cell_store[0] = 3              # the map's copy is not affected
    assert h.cell_store[0] == 0


def test_source_module_does_not_see_the_hidden_truth_or_the_engine():
    tree = ast.parse(Path(source.__file__).read_text(encoding="utf-8"))
    modules = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            modules |= {a.name for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            modules.add(n.module or "")
    assert not any(m.split(".")[0] in ("perakende_veri", "retail_lab_data") for m in modules)
    assert not any("engine" in m.split(".") for m in modules)
    assert "retail_analytics.referee" not in modules


# ---------------------------------------------------------------- options, cutoff


def test_game_options_only_collection(world):
    o = source.game_options(world, "SS25")
    assert o.dtype.kind == "i"
    assert o.tolist() == [2, 3, 5]                  # no OPT-C (Outlet line) and no past seasons
    assert source.game_options(world, "SS24").tolist() == [1]
    assert source.game_options(world, "AW99").tolist() == []


def test_early_cutoff_29_days_before_markdown(world):
    assert source.early_cutoff(world, "SS25") == pd.Timestamp("2025-06-01")   # 2025-06-30 - 29
    assert source.early_cutoff(world, "SS24") == pd.Timestamp("2024-06-02")   # 2024-07-01 - 29
    assert source.early_cutoff(world, "SS23") == pd.Timestamp("2023-06-04")
    assert isinstance(source.early_cutoff(world, "SS25"), pd.Timestamp)
    with pytest.raises(KeyError):
        source.early_cutoff(world, "AW99")


# ---------------------------------------------------------------- daily matrices

# (cell) d0…d13; gross sales, returns excluded
SALES_S1 = [2, 2, 2, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0, 0]
IN_STOCK_S1 = [1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1]
SALES_S2 = [1, 1, 1] + [0] * 11
IN_STOCK_S2 = [1, 1, 1] + [0] * 11
SALES_ONL = [1] * 6 + [0] * 8
IN_STOCK_ONL = [1] * 6 + [0] * 8


def test_daily_matrices_values(world, tables):
    s, f = source.daily_matrices(tables, world, day(14))
    C = len(world.cell_store)
    assert s.shape == f.shape == (DAY_D0 + 14, C) and f.dtype == bool
    for m, sold, stocked in ((S1, SALES_S1, IN_STOCK_S1), (S2, SALES_S2, IN_STOCK_S2),
                             (ONL, SALES_ONL, IN_STOCK_ONL)):
        c = _cell(world, m, SKU_A1)
        assert s[DAY_D0:, c].tolist() == sold, m
        assert f[DAY_D0:, c].tolist() == [bool(x) for x in stocked], m
        assert not s[:DAY_D0, c].any() and not f[:DAY_D0, c].any()      # before the data: 0 / not in stock
    # an untracked cell: neither sales nor stock
    other = np.ones(C, dtype=bool)
    other[[_cell(world, m, SKU_A1) for m in (S1, S2, ONL)]] = False
    assert not s[:, other].any() and not f[:, other].any()


def test_daily_matrices_end_excluded(world, tables):
    end = day(5)
    s, f = source.daily_matrices(tables, world, end)
    assert s.shape[0] == f.shape[0] == (end - WORLD_START).days
    c = _cell(world, S1, SKU_A1)
    assert s[DAY_D0:, c].tolist() == SALES_S1[:5]        # d4 the last row; d5 (end) not there
    # prefix consistency: a later end gives the same days the same way
    s2, f2 = source.daily_matrices(tables, world, day(14))
    assert np.array_equal(s, s2[:len(s)]) and np.array_equal(f, f2[:len(f)])
    # breaking the data after `end` does not change the result (no leak)
    broken = {name: df.copy() for name, df in tables.items()}
    sa = broken["sales"]
    after = sa["date"] >= end
    sa.loc[after, "units"] = sa.loc[after, "units"] * 7 + 3
    s3, f3 = source.daily_matrices(broken, world, end)
    assert np.array_equal(s, s3) and np.array_equal(f, f3)


def test_daily_matrices_returns_excluded(world, tables):
    s, f = source.daily_matrices(tables, world, day(14))
    c = _cell(world, S1, SKU_A1)
    # d7: the tables have only a -1 return row; gross sales 0 (not net -1)
    ret = tables["sales"].query("units < 0")
    assert ret["date"].tolist() == [day(7)] and ret["store_id"].tolist() == ["S1"]
    assert s[DAY_D0 + 7, c] == 0
    assert (s >= 0).all()
    assert s[DAY_D0:, c].sum() == 9        # 2+2+2+1+1+1; the duplicated row does not count, the return is not netted


def test_daily_matrices_in_stock_shared_definition(world, tables):
    """in stock = the shared `stock.daily_*`'s stock before sales > 0 (= `day_state !=
    'out_of_stock'`) definition; `View.in_stock_history` has the same meaning (shelf before
    sales > 0)."""
    from retail_analytics import stock
    con = toy_connect(tables)
    try:
        m = stock.daily_store(con, day(0), day(13))
        o = stock.daily_online(con, day(0), day(13))
    finally:
        con.close()
    _, f = source.daily_matrices(tables, world, day(14))
    for table, ident, store in ((m, "S1", S1), (o, "ONL", ONL)):
        t = table[(table["product_id"] == TRACKED) & (table["store_id"] == ident)]
        assert len(t) == 14
        assert f[DAY_D0:, _cell(world, store, SKU_A1)].tolist() == (t["stock_before_sales"] > 0).tolist()


def test_daily_matrices_end_before_data_empty(world, tables):
    s, f = source.daily_matrices(tables, world, WORLD_START)
    assert s.shape == f.shape == (0, len(world.cell_store))
    s, f = source.daily_matrices(tables, world, day(0))
    assert s.shape[0] == DAY_D0 and not s.any() and not f.any()


def test_daily_matrices_end_outside_the_calendar(world, tables):
    with pytest.raises(ValueError):
        source.daily_matrices(tables, world, WORLD_START - pd.Timedelta(days=1))
    with pytest.raises(ValueError):
        source.daily_matrices(tables, world, WORLD_START + pd.Timedelta(days=22))


def test_published_tables_name_order_and_content(tables):
    con = toy_connect(tables)
    try:
        t = source.published_tables(con, ["sales", "stock"])
    finally:
        con.close()
    assert list(t) == ["sales", "stock"]
    assert len(t["sales"]) == len(tables["sales"]) and len(t["stock"]) == len(tables["stock"])


# ---------------------------------------------------------------- real data


@pytest.mark.data
def test_ss25_scale():
    from initial_allocation import engine

    w = engine.world("full")
    o = source.game_options(w, constants.GAME_SEASON)
    assert len(o) == 210
    h = source.build_map(w)
    assert np.bincount(h.option_wave[o])[1:].tolist() == [66, 75, 69]
    assert (h.option_line[o] == constants.LINE).all() and (h.option_season[o] == "SS25").all()
    assert h.store_physical.sum() == 74           # 85 stores: 10 Outlet + ONL excluded
    assert h.store_istanbul[h.store_physical].sum() > 0
    assert source.early_cutoff(w, "SS25") == pd.Timestamp("2025-06-01")


@pytest.mark.data
def test_early_cutoff_ss25_ss24():
    """From the published `season` table: cutoff = markdown_start - 29 days.

    The "2024-06-01" for SS24 in the Global Constraints is a slip: markdown 2024-07-01,
    29 days earlier 2024-06-02 (SS25: 2025-06-30 -> 2025-06-01)."""
    from types import SimpleNamespace

    con = source.connect()
    try:
        w = SimpleNamespace(seasons=con.execute("select * from season").df())
    finally:
        con.close()
    assert source.early_cutoff(w, "SS25") == pd.Timestamp("2025-06-01")
    assert source.early_cutoff(w, "SS24") == pd.Timestamp("2024-06-02")


@pytest.mark.data
def test_daily_matrices_published_data():
    """The matrices built from the published tables: the same as the shared daily table read
    directly."""
    from retail_analytics import stock

    from initial_allocation import engine

    w = engine.world("full")
    end = pd.Timestamp("2023-03-06")
    con = source.connect()
    try:
        t = source.published_tables(con, source.DAILY_TABLES)
        s, f = source.daily_matrices(t, w, end)
        direct = pd.concat([stock.daily_store(con, "2023-01-02", "2023-03-05"),
                            stock.daily_online(con, "2023-01-02", "2023-03-05")])
    finally:
        con.close()
    day0 = pd.Timestamp(w.calendar["date"].iloc[0])
    assert s.shape == f.shape == ((end - day0).days, len(w.cell_store))
    assert f.sum() == (direct["day_state"] != "out_of_stock").sum()
    assert s.sum() > 0 and (s >= 0).all()
