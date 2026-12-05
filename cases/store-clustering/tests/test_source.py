"""`store_clustering.source`: connection, reading tables, scope, the city → climate table.

The toy tests use the 12-store fixture of `conftest`; the `data` tests need the published English v4
data (`data/output/en/lumoda-v4.duckdb`).
"""

import pandas as pd
import pytest
from conftest import DECISION, LAUNCH, fill, toy_connect

from store_clustering import constants, source

COLUMNS = ["store_id", "name", "city", "region", "type", "area_sqm", "latitude", "istanbul",
           "metro", "history_weeks", "clusterable", "new"]


def _scope(t, **kw):
    return source.scope(t["store"], t["store_event"], t["sales"], DECISION, **kw)


def _add_store(t, store_id, opening, closing=None, type_="Mall"):
    """Adds a store to the fixture (without sales)."""
    new = fill("store", [(store_id, store_id, "Bursa", "Marmara", 40.0, 29.0, type_, 500, 1,
                          5000, opening, closing)])
    t["store"] = pd.concat([t["store"], new], ignore_index=True)


def _event(t, store_id, event, decision, date):
    t["store_event"] = pd.concat(
        [t["store_event"], fill("store_event", [(store_id, event, decision, date, None)])],
        ignore_index=True)


# ------------------------------------------------------------------ scope


def test_scope_open_on_decision_day(tables):
    k = _scope(tables)
    assert list(k.columns) == COLUMNS
    assert list(k["store_id"]) == [f"S0{i}" for i in range(1, 10)]     # S10 closed, S11/ONL out
    s = k.set_index("store_id")
    assert s.loc["S01", "istanbul"] and s.loc["S02", "istanbul"] and not s.loc["S03", "istanbul"]
    assert list(s.index[s["metro"]]) == ["S01", "S02", "S03", "S04"]
    assert s.loc["S08", ["city", "region", "type"]].tolist() == ["Bodrum", "Aegean", "Mall"]
    assert s["area_sqm"].dtype.kind == "i" and s["latitude"].dtype.kind == "f"
    assert s["clusterable"].dtype == bool and s["new"].dtype == bool
    assert set(s["region"]) == {"Marmara", "Central Anatolia", "Aegean"}


def test_scope_opening_and_closing(tables):
    """Closed on the decision day but opening by the launch: a candidate; a closure decided or closing by
    the launch: not a candidate (Initial Allocation's `candidate_mask`)."""
    t = tables
    _add_store(t, "A_LAUNCH", LAUNCH)                               # opens on the launch day: a candidate
    _add_store(t, "A_AFTER", LAUNCH + pd.Timedelta(days=1))         # after the launch: not
    _add_store(t, "C_DECIDED", "2016-01-04", "2025-06-30")          # closure decided: not
    _event(t, "C_DECIDED", "closure", "2025-01-15", "2025-06-30")
    _add_store(t, "C_LATER", "2016-01-04", "2025-06-30")            # decided after the decision day: a candidate
    _event(t, "C_LATER", "closure", "2025-03-01", "2025-06-30")
    _add_store(t, "C_LAUNCH", "2016-01-04", "2025-02-09")           # closes before the launch: not
    _add_store(t, "C_LAUNCH2", "2016-01-04", "2025-02-10")          # closes on the launch day: not
    _add_store(t, "C_AHEAD", "2016-01-04", "2025-02-11")            # closes after the launch: a candidate
    k = _scope(t).set_index("store_id")
    assert {"A_LAUNCH", "C_LATER", "C_AHEAD"} <= set(k.index)
    assert not {"A_AFTER", "C_DECIDED", "C_LAUNCH", "C_LAUNCH2"} & set(k.index)
    assert k.loc["A_LAUNCH", "history_weeks"] == 0 and k.loc["A_LAUNCH", "new"]


def test_scope_launch_default_first_monday(tables):
    assert source.launch_day(DECISION) == LAUNCH
    assert source.launch_day(pd.Timestamp("2025-02-10")) == pd.Timestamp("2025-02-17")
    t = tables
    _add_store(t, "A_LATE", pd.Timestamp("2025-02-12"))
    assert "A_LATE" not in set(_scope(t)["store_id"])
    assert "A_LATE" in set(_scope(t, launch=pd.Timestamp("2025-02-14"))["store_id"])


def test_outlet_and_online_out(tables):
    k = _scope(tables)
    assert not {"S11", "ONL"} & set(k["store_id"])
    assert set(k["type"]) == {"Mall", "High Street"}
    # both have sales: they are out of scope by type, not for lack of sales
    sales = tables["sales"]
    assert {"S11", "ONL"} <= set(sales["store_id"].astype(str))


def test_new_store_threshold(tables):
    k = _scope(tables).set_index("store_id")
    assert k.loc["S09", "history_weeks"] == 10                     # the weeks 2024-11-25 … 2025-01-27
    assert k.loc["S09", "new"] and not k.loc["S09", "clusterable"]
    old = k.drop("S09")
    assert (old["history_weeks"] >= constants.HISTORY_WEEKS_THRESHOLD).all()
    assert old["clusterable"].all() and not old["new"].any()
    assert (k["new"] == ~k["clusterable"]).all()


def test_history_weeks_definition(tables):
    """The number of weeks completed by the decision day (Monday–Sunday) with gross sales."""
    t = tables
    for name, n in (("E25", 25), ("E26", 26), ("E27", 27)):
        _add_store(t, name, "2024-01-01")
        start = pd.Timestamp("2025-01-27") - pd.Timedelta(weeks=n - 1)   # the last complete week: 01-27
        t["sales"] = pd.concat([t["sales"], fill("sales", [
            (d, name, "SKU-AW24", 1, 100.0, 0.0, None) for d in pd.date_range(start, periods=n, freq="7D")])],
            ignore_index=True)
    # several days in the same week are one week; returns and sales after the decision day do not count;
    # an interrupted week is skipped
    _add_store(t, "SPECIAL", "2024-01-01")
    t["sales"] = pd.concat([t["sales"], fill("sales", [
        ("2025-01-27", "SPECIAL", "SKU-AW24", 1, 100.0, 0.0, None),
        ("2025-01-29", "SPECIAL", "SKU-AW24", 2, 200.0, 0.0, None),    # the same week
        ("2025-01-20", "SPECIAL", "SKU-AW24", -1, -100.0, 0.0, None),  # a return only: the week does not count
        ("2025-01-06", "SPECIAL", "SKU-AW24", 1, 100.0, 0.0, None),    # the week of 01-13 empty
        ("2025-02-04", "SPECIAL", "SKU-AW24", 1, 100.0, 0.0, None),    # the decision week: not completed
        ("2025-02-10", "SPECIAL", "SKU-AW24", 1, 100.0, 0.0, None),    # after the decision
    ])], ignore_index=True)
    k = _scope(t).set_index("store_id")
    assert [k.loc[a, "history_weeks"] for a in ("E25", "E26", "E27")] == [25, 26, 27]
    assert [k.loc[a, "clusterable"] for a in ("E25", "E26", "E27")] == [False, True, True]
    assert k.loc["SPECIAL", "history_weeks"] == 2


def test_scope_does_not_see_after_decision(tables):
    """Corrupting the sales after the decision day does not change the scope."""
    t = tables
    base = _scope(t)
    corrupt = dict(t)
    s = t["sales"].copy()
    s.loc[s["date"] >= DECISION, "units"] = 1000
    corrupt["sales"] = pd.concat([s, fill("sales", [
        ("2025-03-03", "S09", "SKU-AW24", 5, 500.0, 0.0, None)])], ignore_index=True)
    pd.testing.assert_frame_equal(_scope(corrupt), base)


def test_scope_categorical_store_id(tables):
    """The real `sales` ids come as `category`."""
    t = dict(tables)
    s = t["sales"].copy()
    s["store_id"] = s["store_id"].astype("category")
    t["sales"] = s
    pd.testing.assert_frame_equal(_scope(t), _scope(tables))


def test_scope_missing_column(tables):
    with pytest.raises(KeyError):
        source.scope(tables["store"], tables["store_event"],
                     tables["sales"][["date", "store_id"]], DECISION)


# ------------------------------------------------------------------ city → climate


CLASSES = {"cold", "warm_coast", "temperate", "continental"}


def test_city_climate_table_form():
    assert set(source.CITY_CLIMATE.values()) == CLASSES          # all four classes in use
    assert source.RESORTS <= set(source.CITY_CLIMATE)
    assert source.METRO == {"Istanbul", "Ankara", "Izmir"}
    assert {source.CITY_CLIMATE[s] for s in ("Erzurum", "Kars", "Van", "Sivas")} == {"cold"}
    assert all(source.CITY_CLIMATE[s] == "warm_coast" for s in source.RESORTS)


def test_city_climate_toy_cities(tables):
    assert set(tables["store"]["city"].astype(str)) <= set(source.CITY_CLIMATE)


def test_city_climate_table_against_the_turkish_names():
    """The table is the Turkish `SEHIR_IKLIM` in English: every city is a glossary city (values.tsv city) and
    every class a glossary class (library.tsv sc_location)."""
    from retail_lab_data import glossary

    g = glossary.load()
    cities = set(g.domains["city"].values())
    assert set(source.CITY_CLIMATE) <= cities and source.RESORTS <= cities and source.METRO <= cities
    location = {r["name_en"] for r in g.rows("library.tsv") if r["kind"] == "sc_location"}
    assert set(source.CITY_CLIMATE.values()) <= location and "metro" in location


@pytest.mark.data
def test_city_climate_every_city():
    con = source.connect()
    try:
        cities = set(con.execute("select distinct city from store").df()["city"])
    finally:
        con.close()
    assert len(cities) == 26
    assert cities <= set(source.CITY_CLIMATE), cities - set(source.CITY_CLIMATE)


# ------------------------------------------------------------------ reading


def test_published_tables_name_order_and_content(tables):
    con = toy_connect(tables)
    t = source.published_tables(con, ("product", "store"))
    assert list(t) == ["product", "store"]
    assert len(t["store"]) == 12 and len(t["product"]) == 7
    con.close()


@pytest.mark.parametrize("name", ["store; drop table x", "Store", "store-1", ""])
def test_published_tables_invalid_name(tables, name):
    con = toy_connect(tables)
    with pytest.raises(ValueError):
        source.published_tables(con, (name,))
    con.close()


def test_published_tables_refuse_a_hidden_table(tables):
    con = toy_connect(tables)
    con.execute("create table hidden_store as select 'S01' as store_id, 'x' as segment")
    for name in ("hidden_store", "hidden_demand"):
        with pytest.raises(ValueError, match="hidden"):
            source.published_tables(con, ("store", name))
    con.close()


def test_connect_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        source.connect(tmp_path / "missing.duckdb")


# ------------------------------------------------------------------ real data


@pytest.mark.data
def test_scope_ss25():
    con = source.connect()
    try:
        t = source.published_tables(con, ("store", "store_event"))
        # the scope reads only (date, store_id, units); reduced so as not to hold 18 million rows in memory
        sales = con.execute(
            "select distinct date::date::timestamp as date, store_id::varchar as store_id, "
            "1 as units from sales where units > 0 and date < ?", [constants.DECISION_DAY]).df()
    finally:
        con.close()
    k = source.scope(t["store"], t["store_event"], sales, constants.DECISION_DAY)
    assert len(k) == 69
    assert int(k["clusterable"].sum()) == 67
    assert set(k.loc[k["new"], "store_id"]) == {"S027", "S041"}
    s = k.set_index("store_id")
    assert s.loc["S041", "history_weeks"] == 19 and s.loc["S027", "history_weeks"] == 0
    assert set(k["type"]) <= {"Mall", "High Street"}
    assert not {"S004", "S005", "S006", "S077", "S044"} & set(k["store_id"])    # closed / opening later
    assert int(k["istanbul"].sum()) > 0 and int(k["metro"].sum()) > int(k["istanbul"].sum())
