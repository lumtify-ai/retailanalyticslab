"""The case's canonical keys reproduce the Turkish edition's text order exactly.

`warehouse_to_store.ordering` adds two kinds to the shared keys (`retail_analytics.order`,
proved in `cases/shared/tests/test_order.py`): `location` (a shipment's source or
destination: the DC or a store id) and `store_name` ("<city> <n>", or a fixed name
such as Online). The package holds English values only; this test reads the glossary
(tests may; the package may not) and the generator's own store table (Turkish ids and
names), and proves that sorting the Turkish text and translating gives the order the
English keys give, in Python and in SQL."""

import random

import duckdb
import numpy as np
import pandas as pd
import pytest
from perakende_veri.v4.magaza import magazalari_uret
from retail_lab_data import glossary as gl

from warehouse_to_store import ordering

G = gl.load()


def _generator_stores() -> pd.DataFrame:
    """The generator's store table (Turkish ids and names; the ids and names do not
    depend on the random stream)."""
    stores, _ = magazalari_uret(np.random.default_rng(0))
    return stores


def _shuffled(values: list, seed: int = 1) -> list:
    out = list(values)
    random.Random(seed).shuffle(out)
    return out


# ------------------------------------------------------------------ location


def _turkish_locations() -> list[str]:
    """Every location of a shipment in the Turkish edition: the store ids and the
    location words (the DC, `DEPO`) of codes.tsv."""
    words = [tr for (part, tr), _ in G.codes["location"].items() if part == "word"]
    stores = list(_generator_stores()["magaza_id"].astype(str))
    assert "ONL" in stores and len(stores) == 85
    return stores + words


def test_location_word_is_the_dc():
    words = {en for (part, _), en in G.codes["location"].items() if part == "word"}
    assert words == {ordering.DC}


def test_location_key_in_turkish_order():
    turkish = _turkish_locations()
    expected = [G.id("location", v) for v in sorted(turkish)]
    assert expected[0] == ordering.DC                     # DEPO sorts before every M…
    assert sorted(_shuffled(expected), key=lambda v: ordering.key("location", v)) == expected
    assert ordering.sort_values(_shuffled(expected), "location") == expected


def test_location_sql_sorts_as_python_key():
    english = [G.id("location", v) for v in _turkish_locations()] + ["S999", "X-UNKNOWN"]
    con = duckdb.connect()
    con.execute("create table t (v varchar)")
    con.executemany("insert into t values (?)", [(v,) for v in _shuffled(english)])
    by_sql = [r[0] for r in con.execute(
        f"select v from t order by {ordering.location_sql('v')}").fetchall()]
    assert by_sql == sorted(english, key=lambda v: ordering.key("location", v))


def test_sort_frame_with_location_kind():
    """`sort_frame` with a (column, kind) pair sorts as the Turkish frame's
    `sort_values` (stable; the other columns by value)."""
    rnd = random.Random(7)
    turkish = _turkish_locations()
    rows = [(rnd.choice(turkish), rnd.randint(0, 3), i) for i in range(400)]
    tr = pd.DataFrame(rows, columns=["destination", "h", "i"])
    en = tr.assign(destination=[G.id("location", v) for v in tr["destination"]])
    expected = tr.sort_values(["h", "destination"], kind="stable")["i"].tolist()
    got = ordering.sort_frame(en, ["h", ("destination", "location")])["i"].tolist()
    assert got == expected


# ---------------------------------------------------------------- store name


def _check_store_names(turkish: list[str]) -> None:
    expected = [G.store_name(v) for v in sorted(set(turkish))]
    assert len(set(expected)) == len(expected)
    got = sorted(_shuffled(expected), key=lambda v: ordering.key("store_name", v))
    assert got == expected


def test_store_name_key_in_turkish_order_physical_stores():
    """The physical stores' names ("<city> <n>"): the Turkish names sort by their
    Turkish city name first, then the number as text."""
    stores = _generator_stores()
    physical = stores.loc[stores["tip"] != "Online", "ad"].astype(str).tolist()
    assert len(physical) == 84
    _check_store_names(physical)


def test_store_name_key_in_turkish_order_every_city():
    """Every city of the glossary with two-digit numbers too (`İzmir 10` sorts before
    `İzmir 2` in both editions)."""
    _check_store_names([f"{c} {n}" for c in G.domains["city"] for n in range(1, 13)])


def test_store_name_key_in_turkish_order_with_online():
    stores = _generator_stores()
    _check_store_names(stores["ad"].astype(str).tolist())


def test_store_name_sort_frame_breaks_ties_like_turkish():
    """`story.store_table`'s order: sales descending, then the name ascending."""
    stores = _generator_stores()
    names = stores.loc[stores["tip"] != "Online", "ad"].astype(str).tolist()
    rnd = random.Random(3)
    tr = pd.DataFrame({"name": names, "sales": [rnd.randint(0, 4) for _ in names]})
    en = tr.assign(name=[G.store_name(v) for v in tr["name"]])
    expected = [G.store_name(v) for v in
                tr.sort_values(["sales", "name"], ascending=[False, True], kind="stable")["name"]]
    got = ordering.sort_frame(en, ["sales", ("name", "store_name")],
                              ascending=[False, True])["name"].tolist()
    assert got == expected


# ------------------------------------------------------------------ helpers


def test_rank_and_ranks():
    values = ["S002", "DC", None, "S001", float("nan"), "S002", "ONL"]
    assert ordering.ranks("location", values) == {"DC": 0, "S001": 1, "S002": 2, "ONL": 3}
    assert ordering.rank("location", pd.Series(values, dtype=object)).tolist() == [2, 0, 4, 1, 4, 2, 3]
    assert ordering.rank("location", pd.Categorical(["ONL", "DC"])).tolist() == [1, 0]


def test_sort_index_with_kinds():
    s = pd.Series([1, 2, 3, 4], index=pd.MultiIndex.from_tuples(
        [("ONL", 1), ("S001", 2), ("DC", 0), ("S001", 1)], names=["location", "h"]))
    assert ordering.sort_index(s, {"location": "location"}).tolist() == [3, 4, 2, 1]
