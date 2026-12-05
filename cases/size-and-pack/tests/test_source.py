"""`size_and_pack.source`: connection, reading tables, the scope (the same as Store clustering's),
the five-size SKUs.

The toy tests use the 8-store fixture of `conftest`; the `data` tests need the published English
v4 data (`data/output/en/lumoda-v4.duckdb`).
"""

import pandas as pd
import pytest
from conftest import DECISION, LAUNCH, NEW, PROFILE, STANDARD_PACK, toy_connect
from store_clustering import source as clustering_source

from size_and_pack import constants, source

COLUMNS = ["store_id", "name", "city", "region", "istanbul", "type", "area_sqm", "latitude",
           "history_weeks", "new"]


def _clustering_scope(t, decision=DECISION):
    return clustering_source.scope(t["store"], t["store_event"], t["sales"], decision)


def _data_or_skip():
    if not source.DATABASE.exists():
        pytest.skip(f"no English v4 DuckDB at {source.DATABASE}")


# ------------------------------------------------------------------ scope


def test_scope_toy(tables):
    k = source.scope(tables, DECISION)
    assert list(k.columns) == COLUMNS
    assert list(k["store_id"]) == list(PROFILE)                     # 8 candidates, store order
    s = k.set_index("store_id")
    assert list(s.index[s["istanbul"]]) == ["S01", "S02"]
    assert list(s.index[s["new"]]) == [NEW]
    assert s.loc[NEW, "history_weeks"] == 9                         # the weeks 2024-12-02 … 2025-01-27
    assert (s.drop(NEW)["history_weeks"] >= 26).all()
    assert s["new"].dtype == bool and s["istanbul"].dtype == bool
    assert s["area_sqm"].dtype.kind == "i" and s["latitude"].dtype.kind == "f"
    assert s.loc["S06", ["city", "region", "type"]].tolist() == ["Erzurum", "Eastern Anatolia", "Mall"]


def test_scope_same_as_clustering_toy(tables):
    """The wrapper only chooses columns and renames nothing: the values are Store clustering's."""
    k = source.scope(tables, DECISION)
    km = _clustering_scope(tables)
    pd.testing.assert_frame_equal(k, km[COLUMNS])
    assert (k["new"] == km["new"]).all() and (k["new"] == ~km["clusterable"]).all()


def test_scope_does_not_see_after_the_decision(tables):
    """Spoiling the sales after the decision day does not change the scope."""
    base = source.scope(tables, DECISION)
    spoilt = dict(tables)
    s = tables["sales"].copy()
    s.loc[s["date"] >= DECISION, "units"] = 1000
    spoilt["sales"] = s
    pd.testing.assert_frame_equal(source.scope(spoilt, DECISION), base)
    assert (tables["sales"]["date"] >= LAUNCH).any()               # the fixture really has post-decision rows


def test_scope_missing_table(tables):
    with pytest.raises(KeyError):
        source.scope({"store": tables["store"]}, DECISION)


@pytest.mark.data
def test_scope_same_as_clustering():
    """69 candidates in the real data; the same stores, order and values as Store clustering's scope."""
    _data_or_skip()
    con = source.connect()
    try:
        t = source.scope_tables(con, constants.DECISION_DAY)
    finally:
        con.close()
    k = source.scope(t, constants.DECISION_DAY)
    km = _clustering_scope(t, constants.DECISION_DAY)
    assert len(k) == 69 and len(km) == 69
    assert list(k["store_id"]) == list(km["store_id"])
    pd.testing.assert_frame_equal(k, km[COLUMNS])
    assert set(k.loc[k["new"], "store_id"]) == {"S027", "S041"}
    assert int(k["istanbul"].sum()) > 0
    assert set(k["type"]) <= {"Mall", "High Street"}


# ------------------------------------------------------------------ five-size


def test_five_size(tables):
    u = tables["product"]
    b = source.five_size(u)
    assert len(u) == 26 and len(b) == 25
    assert "OPT-NOS-STD-OS" not in set(b["product_id"])            # accessory / one size excluded
    assert set(b["size_set"]) == {"Women's Alpha", "Women's Numeric"}
    assert set(b["size_order"]) == {1, 2, 3, 4, 5} and b["size_order"].dtype == "int64"
    assert b.groupby("option_id")["size_order"].apply(lambda s: sorted(s) == [1, 2, 3, 4, 5]).all()
    assert list(b["product_id"]) == [x for x in u["product_id"] if x != "OPT-NOS-STD-OS"]   # order kept
    assert list(b.columns) == list(u.columns)


def test_five_size_one_size_set_and_accessory(tables):
    """Even a five-size set is out if it is in the accessories category; a set missing an order is out."""
    u = tables["product"].copy()
    u.loc[u["option_id"] == "OPT-BAS", "category"] = "Accessories"
    assert "OPT-BAS" not in set(source.five_size(u)["option_id"])
    u = tables["product"].copy()
    u = u[~((u["size_set"] == "Women's Numeric") & (u["size_order"] == 5))]   # the set has 4 sizes left
    assert "Women's Numeric" not in set(source.five_size(u)["size_set"])


def test_five_size_missing_column(tables):
    with pytest.raises(KeyError):
        source.five_size(tables["product"].drop(columns=["size_order"]))


@pytest.mark.data
def test_five_size_real_data():
    _data_or_skip()
    con = source.connect()
    try:
        u = source.published_tables(con, ("product",))["product"]
    finally:
        con.close()
    b = source.five_size(u)
    assert set(b["size_order"]) == {1, 2, 3, 4, 5}
    assert len(b) == len(u) - int((u["size_set"] == "One Size").sum())
    assert not (b["category"] == "Accessories").any() and not (b["size_set"] == "One Size").any()
    assert set(b["line"]) == {"Collection", "Basic", "NOS", "Outlet"}      # NOS clothing is five-size
    assert len(b) == len(u) - int((u["category"] == "Accessories").sum())  # accessories = one size


# ------------------------------------------------------------------ reading


def test_published_tables_name_order_and_content(tables):
    con = toy_connect(tables)
    t = source.published_tables(con, ("product", "store", "pack"))
    assert list(t) == ["product", "store", "pack"]
    assert len(t["store"]) == 8 and len(t["product"]) == 26
    p = t["pack"][t["pack"]["size_set"] == "Women's Alpha"].sort_values("size_order")
    assert tuple(p["units"]) == STANDARD_PACK == constants.LUMODA_PACK
    assert int(p["units"].sum()) == constants.PACK_UNITS
    con.close()


@pytest.mark.parametrize("name", ["store; drop table x", "Store", "store-1", ""])
def test_published_tables_invalid_name(tables, name):
    con = toy_connect(tables)
    with pytest.raises(ValueError):
        source.published_tables(con, (name,))
    con.close()


def test_hidden_table_refused(tables, hidden):
    con = toy_connect(tables)
    con.register("_h", hidden)
    con.execute("create table hidden_store as select * from _h")
    for name in ("hidden_store", "hidden_demand"):
        with pytest.raises(ValueError, match="hidden"):
            source.published_tables(con, ("store", name))
    con.close()


def test_connect_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        source.connect(tmp_path / "missing.duckdb")


def test_fixture_does_not_carry_the_hidden_shift(tables, hidden):
    """The hidden shift lives only in the `hidden` fixture; the published tables carry no shift or
    profile column."""
    assert list(hidden.columns) == ["store_id", "size_shift"]
    assert set(hidden["size_shift"]) == {-1.0, 0.0, 1.0}           # three shift profiles
    for name, df in tables.items():
        assert not [c for c in df.columns if "shift" in c or "profile" in c or "hidden" in c], name
