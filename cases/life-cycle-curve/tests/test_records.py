"""The records gate (`records.py`).

The toy tests use Markdown calendar's learning toy (`cases/markdown-calendar/tests/test_learning.py`: six
stores + outlet + ONL, five Collection seasons; SS25 learns from SS23 and SS24); the `data` test reads path
0's real v4 data (it takes minutes; paths 1–4 learn from Lumoda runs, not tested here).

Ported from the Turkish `tests/test_kayit.py`. One difference, on purpose: the Turkish test expects the
cells numbered over the stores in **sorted id** order; the English code numbers them in canonical
(Turkish) order (`ordering`), which on the toy's ids (`ONL`, `OUT1`, `S1`…) is not the English text
order, so the test expects the canonical one.
"""

import dataclasses
import importlib.util
import json
import pickle
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from markdown_calendar import game, learning

from life_cycle_curve import ordering
from life_cycle_curve import records as records_module
from life_cycle_curve.datatypes import Records
from life_cycle_curve.records import build_records, get_records


def _toy_module():
    """Markdown calendar's learning toy (the test file is loaded as it is; Markdown calendar is not touched)."""
    path = Path(game.__file__).resolve().parents[1] / "tests" / "test_learning.py"
    if not path.is_file():
        pytest.skip(f"Markdown calendar's learning toy is missing: {path}")
    spec = importlib.util.spec_from_file_location("markdown_calendar_test_learning_toy", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def toy():
    return _toy_module()


@pytest.fixture(scope="module")
def tables(toy):
    return toy.toy()


def _out_of_stock(t: dict, toy) -> dict:
    """The SS24-a option's shelf at store S1 empties 4 weeks after launch (stock 0, no sales)."""
    t = {name: d.copy() for name, d in t.items()}
    start = toy._launch("SS24", 1) + pd.Timedelta(days=28)
    pick = lambda d: (d["store_id"] == "S1") & d["product_id"].str.startswith("SS24-a-")
    s, k = t["sales"], t["stock"]
    t["sales"] = s[~(pick(s) & (s["date"] >= start))].reset_index(drop=True)
    k.loc[pick(k) & (k["date"] >= start), "units"] = 0
    t["stock"] = k
    return t


@pytest.fixture
def con(tables, toy):
    c = toy.connect(tables)
    yield c
    c.close()


@pytest.fixture
def out_of_stock_con(tables, toy):
    c = toy.connect(_out_of_stock(tables, toy))
    yield c
    c.close()


def test_another_season_is_rejected():
    with pytest.raises(ValueError, match="AW25"):
        get_records(0, "AW25")


def test_single_pass_same_daily_table(con, tmp_path, monkeypatch):
    """The daily table and the multipliers are built once; `Records` and `Learnt` carry the same seasons
    and end."""
    calls = []
    real = learning.prepare.write_daily
    monkeypatch.setattr(learning.prepare, "write_daily",
                        lambda *a, **k: calls.append(1) or real(*a, **k))
    k = build_records(con, 0, "SS25", tmp_path, "toy")
    assert len(calls) == 1
    assert k.seasons == k.learnt.seasons == ("SS23", "SS24")
    assert k.end == k.learnt.end == date(2025, 5, 5)
    assert (k.path, k.season) == (0, "SS25")
    product = con.execute("select product_id::varchar as u, season_code::varchar as s from product").df()
    season_of = dict(zip(product["u"], product["s"]))
    assert set(k.records["product_id"].map(season_of)) == {"SS23", "SS24"}
    assert set(k.raw["product_id"].map(season_of)) == {"SS23", "SS24"}
    folders = [p for p in tmp_path.iterdir() if p.name.endswith("_SS25")]
    assert folders == [records_module._key_folder(tmp_path, "SS25", k.end, "toy")]


def test_raw_table_does_not_split_stock(out_of_stock_con, tmp_path):
    k = build_records(out_of_stock_con, 0, "SS25", tmp_path, "toy")
    a = k.records.set_index(["store_id", "product_id", "week"]).sort_index()
    h = k.raw.set_index(["store_id", "product_id", "week"]).sort_index()
    s1 = [("S1", f"SS24-a-{b}") for b in "SML"]
    for m, u in s1:
        rec, raw = a.loc[(m, u)], h.loc[(m, u)]
        assert rec.index.max() == 3                       # no in-stock day after the 4th week
        assert raw.index.max() > 3 and (raw.loc[4:, "N"] == 7).all()   # out-of-stock days count in raw
        assert (raw.loc[4:, "A"] == 0).all()
        assert (rec["N"] <= 7).all() and (raw.loc[:3, "N"] == rec["N"]).all()
    # the other cells never run out of stock: both tables carry the same day count
    others = a.index.droplevel("week").difference(pd.MultiIndex.from_tuples(s1))
    other = [i for i in a.index if i[:2] in set(others)]
    assert (a.loc[other, "N"] == h.loc[other, "N"]).all()
    # the raw table divides out no character: sales units as they are (integers)
    assert np.allclose(h["A"], np.round(h["A"]))


def test_records_store_product_columns(con, tmp_path):
    k = build_records(con, 0, "SS25", tmp_path, "toy")
    stores = ordering.sort_values(con.execute("select store_id::varchar from store").df().iloc[:, 0], "store_id")
    products = ordering.sort_values(con.execute(
        "select product_id::varchar from product where line::varchar = 'Collection' "
        "and season_code::varchar in ('SS23', 'SS24')").df().iloc[:, 0], "product_id")
    for t in (k.records, k.raw):
        assert {"store_id", "product_id", "cell"} <= set(t.columns)
        expected = (t["store_id"].map({m: i for i, m in enumerate(stores)}) * len(products)
                    + t["product_id"].map({u: i for i, u in enumerate(products)}))
        assert (expected == t["cell"]).all()
    assert "OUT1" not in set(k.records["store_id"])         # the outlet does not enter the records


def test_records_fields_are_published():
    """Only published fields pass to the curve arms; if an object of the hidden truth is added this fails."""
    assert {f.name for f in dataclasses.fields(Records)} == {
        "path", "season", "end", "seasons", "learnt", "records", "raw"}
    assert Records.__dataclass_params__.frozen


def test_unreadable_cache_learns_again(con, tmp_path):
    first = build_records(con, 0, "SS25", tmp_path, "toy")
    folder = records_module._key_folder(tmp_path, "SS25", first.end, "toy")

    def same(k):
        assert k.learnt.identity() == first.learnt.identity()
        pd.testing.assert_frame_equal(k.records, first.records)
        pd.testing.assert_frame_equal(k.raw, first.raw)

    # the key does not match
    (folder / "identity.json").write_text(json.dumps({"source": "other"}), encoding="utf-8")
    same(build_records(con, 0, "SS25", tmp_path, "toy"))
    assert json.loads((folder / "identity.json").read_text(encoding="utf-8"))["source"] == "toy"
    # the multipliers file is broken
    (folder / "multipliers.pkl").write_bytes(b"broken")
    same(build_records(con, 0, "SS25", tmp_path, "toy"))
    with open(folder / "multipliers.pkl", "rb") as f:
        pickle.load(f)                                      # written again, readable
    # the daily table is broken
    (folder / "daily.parquet").write_bytes(b"broken")
    same(build_records(con, 0, "SS25", tmp_path, "toy"))


def test_second_call_builds_no_daily_table(con, tmp_path, monkeypatch):
    first = build_records(con, 0, "SS25", tmp_path, "toy")

    def forbidden(*a, **k):
        raise AssertionError("with a cache the daily table must not be built again")

    monkeypatch.setattr(learning.prepare, "write_daily", forbidden)
    monkeypatch.setattr(learning.prepare, "write_multipliers", forbidden)
    second = build_records(con, 0, "SS25", tmp_path, "toy")
    assert second.learnt.identity() == first.learnt.identity()


@pytest.fixture(scope="module")
def aw24_path0():
    """Path 0 on the real v4 data, AW24 (takes minutes; this case's own `output/learning` cache)."""
    return get_records(0, "AW24")


@pytest.mark.data
@pytest.mark.slow
def test_record_counts_aw24(aw24_path0):
    """The numbers measured in the discovery (path 0, AW24; learns from AW23, ~5 min)."""
    k = aw24_path0
    assert k.seasons == ("AW23",) and k.end == date(2024, 11, 11)
    assert k.learnt.seasons == k.seasons and k.learnt.end == k.end
    assert (k.records["cell"].nunique(), k.records["week"].nunique(), len(k.records)) == (24680, 27, 358957)
    assert (k.raw["cell"].nunique(), k.raw["week"].nunique(), len(k.raw)) == (24777, 27, 522845)
    assert set(k.records["cell"]) <= set(k.raw["cell"])     # a cell with no in-stock day only in raw
    assert k.raw["N"].sum() > k.records["N"].sum()          # raw counts the out-of-stock days too


@pytest.mark.data
@pytest.mark.slow
def test_records_store_product_on_real_data(aw24_path0):
    """The `cell` resolution holds on the real data too: the same cell is always the same (store, product)."""
    for t in (aw24_path0.records, aw24_path0.raw):
        assert t.groupby("cell")[["store_id", "product_id"]].nunique().max().max() == 1
        assert t["store_id"].notna().all() and t["product_id"].notna().all()
