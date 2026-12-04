"""Referee: the only door to the hidden truth (unmet demand).

A fake `raw` + a fake `world` check the split rules by hand; the real v4 run (marked
`data`) verifies it equals the published data.

The generator speaks Turkish, so the fake world carries Turkish ids (as the real one
does) and the referee must hand back English: ids through the glossary, hidden-truth
names from `glossary/hidden.tsv`, rows in canonical order.

FAKE WORLD (3 days x 3 cells; window = all days):

    cell 0 = M001 x MDL0001-SYH-S, cell 1 = M001 x MDL0001-BYZ-S, cell 2 = M002 x MDL0001-SYH-S
    in English: S001 x MDL0001-BLK-S (P1), S001 x MDL0001-WHT-S (P2), S002 x P1

    demand        d0 [5 0 3]   d1 [2 4 0]   d2 [0 3 0]
    sales (+)     d0: c0 3, c2 3 (1 of it a substitute from c0)   d1: c0 2, c1 3
                  d2: c0 1 (substitute; demand 0), c1 1;  d1 c0 has 1 return (negative)
    substitute    d0 c2 1, d2 c0 1
    hidden loss   d0 c0 1, d0 c2 1, d1 c1 1, d2 c1 1
"""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from retail_analytics import order, referee

COLUMNS = ["date", "store_id", "product_id", "demand", "own_sales", "unmet_demand",
           "substituted", "permanent_loss"]
P1, P2 = "MDL0001-BLK-S", "MDL0001-WHT-S"


def _df(columns, rows):
    return pd.DataFrame(rows, columns=columns).astype("int64")


@pytest.fixture
def fake(monkeypatch):
    world = SimpleNamespace(
        tohum=7,
        magazalar=pd.DataFrame({"magaza_id": ["M001", "M002"]}),
        urunler=pd.DataFrame({"urun_id": ["MDL0001-SYH-S", "MDL0001-BYZ-S"]}),
        optionlar=pd.DataFrame({"option_id": ["MDL0001-SYH", "MDL0001-BYZ"]}),
        hucre_magaza=np.array([0, 0, 1]),
        hucre_sku=np.array([0, 1, 0]),
    )
    raw = {
        "talep": np.array([[5, 0, 3], [2, 4, 0], [0, 3, 0]], dtype=np.int16),
        "satis": _df(["gun", "hucre", "adet"], [
            (0, 0, 3), (0, 2, 3), (1, 0, 2), (1, 1, 3), (1, 0, -1), (2, 0, 1), (2, 1, 1)]),
        "ikame_satis": _df(["gun", "hucre", "adet"], [(0, 2, 1), (2, 0, 1)]),
        "gizli_kayip": _df(["gun", "hucre", "adet"],
                           [(0, 0, 1), (0, 2, 1), (1, 1, 1), (2, 1, 1)]),
    }
    monkeypatch.setattr("perakende_veri.v4.tablolar.pencere", lambda: (0, 2))
    return SimpleNamespace(world=world, raw=raw)


def test_split_identity(fake):
    k = referee.unmet_demand_table(fake.world, fake.raw)
    assert (k.unmet_demand == k.substituted + k.permanent_loss).all()
    assert (k.unmet_demand > 0).all() and (k.substituted >= 0).all()
    assert (k.demand - k.own_sales == k.unmet_demand).all()


def test_expected_rows_by_hand(fake):
    k = referee.unmet_demand_table(fake.world, fake.raw)
    t0 = k["date"].min()   # fake day 0 = the calendar's first day (start of the warm-up)
    day = [t0 + pd.Timedelta(days=g) for g in (0, 0, 1, 2)]
    expected = pd.DataFrame(
        {
            "date": day,
            "store_id": ["S001", "S002", "S001", "S001"],
            "product_id": [P1, P1, P2, P2],
            "demand": [5, 3, 4, 3],
            "own_sales": [3, 2, 3, 1],
            "unmet_demand": [2, 1, 1, 2],
            "substituted": [1, 0, 0, 1],
            "permanent_loss": [1, 1, 1, 1],
        }
    )
    got = k.assign(store_id=k.store_id.astype(str), product_id=k.product_id.astype(str))
    got = got.astype({c: "int64" for c in COLUMNS[3:]})
    pd.testing.assert_frame_equal(got.reset_index(drop=True), expected)


def test_substitute_received_is_taken_off_own_sales(fake):
    """S002 x P1, day 0: demand 3, positive sales 3 but 1 of it a substitute; own sales
    2, unmet 1. Without taking the substitute off, this row would not show at all."""
    k = referee.unmet_demand_table(fake.world, fake.raw)
    s = k[(k.store_id == "S002") & (k.product_id == P1)]
    assert len(s) == 1
    assert s.iloc[0][["demand", "own_sales", "unmet_demand", "permanent_loss"]].tolist() == [
        3, 2, 1, 1]


def test_returns_and_cells_without_demand_do_not_count(fake):
    k = referee.unmet_demand_table(fake.world, fake.raw)
    day1 = k["date"].min() + pd.Timedelta(days=1)
    # d1 c0: demand 2, sales 2, the return -1 is ignored -> unmet 0, no row
    assert not ((k.date == day1) & (k.store_id == "S001") & (k.product_id == P1)).any()
    # d2 c0: demand 0 (it only received a substitute) -> no row
    assert len(k) == 4


def test_days_outside_the_window_are_dropped(fake, monkeypatch):
    monkeypatch.setattr("perakende_veri.v4.tablolar.pencere", lambda: (1, 2))
    k = referee.unmet_demand_table(fake.world, fake.raw)
    assert len(k) == 2
    assert k["permanent_loss"].sum() == 2


def test_schema(fake):
    k = referee.unmet_demand_table(fake.world, fake.raw)
    assert list(k.columns) == COLUMNS
    assert referee.REFEREE_COLUMNS == COLUMNS[3:]
    assert str(k["date"].dtype) == "datetime64[ns]"
    for s in ("store_id", "product_id"):
        assert isinstance(k[s].dtype, pd.CategoricalDtype)
    for s in COLUMNS[3:]:
        assert str(k[s].dtype) == "int32", s
    key = [(d, order.key("store_id", m), order.key("product_id", u))
           for d, m, u in zip(k["date"], k["store_id"].astype(str), k["product_id"].astype(str))]
    assert key == sorted(key)


def test_english_ids_in_canonical_order(fake):
    """Day 0 with unmet demand on both products of S001: the rows come in the Turkish
    edition's order (BYZ before SYH), i.e. WHT before BLK, which English text order
    would reverse; the id categories follow the same canonical order."""
    fake.raw["talep"] = np.array([[5, 2, 3], [2, 4, 0], [0, 3, 0]], dtype=np.int16)
    k = referee.unmet_demand_table(fake.world, fake.raw)
    d0 = k[(k["date"] == k["date"].min()) & (k["store_id"] == "S001")]
    assert list(d0["product_id"].astype(str)) == [P2, P1]
    assert list(k["product_id"].cat.categories) == [P2, P1]
    assert list(k["store_id"].cat.categories) == ["S001", "S002"]
    assert not any("SYH" in u or "BYZ" in u for u in map(str, k["product_id"].cat.categories))
    assert not any(m.startswith("M") for m in map(str, k["store_id"].cat.categories))


def test_own_sales_over_demand_is_an_error(fake):
    fake.raw["ikame_satis"] = _df(["gun", "hucre", "adet"], [(0, 2, 1)])[:0]   # no substitute off
    with pytest.raises(RuntimeError, match="own_sales"):
        referee.unmet_demand_table(fake.world, fake.raw)


def test_permanent_loss_over_unmet_is_an_error(fake):
    fake.raw["gizli_kayip"] = _df(["gun", "hucre", "adet"], [(0, 0, 3)])  # unmet 2
    with pytest.raises(RuntimeError, match="permanent_loss"):
        referee.unmet_demand_table(fake.world, fake.raw)


def test_permanent_loss_on_a_cell_without_demand_is_an_error(fake):
    fake.raw["gizli_kayip"] = _df(["gun", "hucre", "adet"], [(0, 1, 1)])  # demand 0
    with pytest.raises(RuntimeError, match="permanent_loss"):
        referee.unmet_demand_table(fake.world, fake.raw)


def test_substitute_sales_table_in_english(fake):
    s = referee.substitute_sales_table(fake.world, fake.raw)
    assert list(s.columns) == ["date", "store_id", "product_id", "units"]
    assert str(s["units"].dtype) == "int32"
    assert list(zip(s["store_id"].astype(str), s["product_id"].astype(str))) == [
        ("S002", P1), ("S001", P1)]
    assert s["units"].tolist() == [1, 1]


# ---------------------------------------------------------------- verification

def _published(con):
    return {t: con.execute(f"select * from {t}").df() for t in ("sales", "stock", "shipment")}


def test_verify_same_data_all_true(toy_con):
    d = referee.verify(_published(toy_con), toy_con)
    assert d and all(d.values()), d
    assert set(d) == {"sales_rows", "sales_units", "stock_rows", "shipment_rows", "daily_sales"}


def test_verify_catches_a_difference(toy_con):
    t = _published(toy_con)
    t["sales"].loc[t["sales"].index[0], "units"] += 1          # total and daily total
    d = referee.verify(t, toy_con)
    assert not d["sales_units"] and not d["daily_sales"] and d["sales_rows"]
    t = _published(toy_con)
    t["stock"] = t["stock"].iloc[:-1]
    t["shipment"] = t["shipment"].iloc[:-1]
    d = referee.verify(t, toy_con)
    assert not d["stock_rows"] and not d["shipment_rows"] and d["sales_units"]


def test_english_column_names_of_published_tables():
    tr = pd.DataFrame({"tarih": [pd.Timestamp("2025-01-01")], "magaza_id": ["M001"],
                       "urun_id": ["MDL0001-SYH-S"], "adet": [1]})
    assert list(referee._english("satis", tr).columns) == [
        "date", "store_id", "product_id", "units"]


_DUMMY_CON = SimpleNamespace(close=lambda: None)


def test_no_file_written_when_verification_fails(tmp_path, monkeypatch, fake):
    unmet = referee.unmet_demand_table(fake.world, fake.raw)
    monkeypatch.setattr(referee, "_run", lambda: (unmet, unmet.head(0), {}, 7))
    monkeypatch.setattr(referee.source, "connect", lambda: _DUMMY_CON)
    monkeypatch.setattr(referee, "verify",
                        lambda t, con: {"sales_rows": True, "sales_units": False})
    path = tmp_path / "referee"
    with pytest.raises(RuntimeError, match="sales_units"):
        referee.build(path)
    assert not path.exists() or not any(path.iterdir())


def test_build_read_round_trip(tmp_path, monkeypatch, fake):
    unmet = referee.unmet_demand_table(fake.world, fake.raw)
    substitute = referee.substitute_sales_table(fake.world, fake.raw)
    monkeypatch.setattr(referee, "_run", lambda: (unmet, substitute, {}, 7))
    monkeypatch.setattr(referee.source, "connect", lambda: _DUMMY_CON)
    monkeypatch.setattr(referee, "verify", lambda t, con: {"sales_rows": True})
    path = tmp_path / "referee"
    referee.build(path)
    assert sorted(p.name for p in path.iterdir()) == [
        "meta.json", "substitute_sales.parquet", "unmet_demand.parquet"]
    o = referee.read(path)
    pd.testing.assert_frame_equal(o["unmet_demand"], unmet)
    m = o["meta"]
    assert set(m) == {"seed", "seconds", "checks", "row_counts", "totals"}
    assert m["seed"] == 7 and m["checks"] == {"sales_rows": True}
    assert m["row_counts"] == {"unmet_demand": 4, "substitute_sales": 2}
    assert m["totals"] == {"demand": 15, "own_sales": 9, "unmet_demand": 6, "substituted": 2,
                           "permanent_loss": 4}
    assert m["seconds"] >= 0
    assert json.loads((path / "meta.json").read_text(encoding="utf-8"))["seed"] == 7
    # substitute_sales: windowed raw substitutes; English columns and types
    assert list(o["substitute_sales"].columns) == ["date", "store_id", "product_id", "units"]
    assert str(o["substitute_sales"]["date"].dtype) == "datetime64[ns]"
    assert str(o["substitute_sales"]["units"].dtype) == "int32"
    assert o["substitute_sales"]["units"].tolist() == [1, 1]


def test_read_missing_names_the_command(tmp_path):
    with pytest.raises(FileNotFoundError, match="python -m retail_analytics.referee"):
        referee.read(tmp_path / "missing")


@pytest.mark.data
def test_real_referee_equals_published(v4_con):   # slow: the full run, ~5 GB
    referee.build()
    m = referee.read()["meta"]
    assert all(m["checks"].values())
