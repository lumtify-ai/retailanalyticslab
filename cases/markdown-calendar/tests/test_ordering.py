"""The case's canonical keys reproduce the Turkish edition's text order exactly.

`markdown_calendar.ordering` adds one kind to the shared keys (`retail_analytics.order`, proved in
`cases/shared/tests/test_order.py`): `price_lane` (the lanes of the price history: mainline, online,
outlet). The package holds English values only; this test reads the glossary (tests may; the package may
not) and proves that sorting the Turkish text and translating gives the order the English keys give, in
Python, in SQL and in the frame sorts the case makes (`sort_frame` with an option tie-break, as the
quartiles, the scene choice and the Monday list do).
"""

import random

import duckdb
import pandas as pd
import pytest
from retail_lab_data import glossary as gl

from markdown_calendar import ordering

G = gl.load()


def _turkish_order(domain: str) -> list[str]:
    return [G.lookup(domain, v) for v in sorted(G.domains[domain])]


def test_price_lane_tuple_is_the_turkish_order():
    assert list(ordering.LABELS["price_lane"]) == _turkish_order("price_lane")
    assert ordering.sort_values(G.domains["price_lane"].values(), "price_lane") == _turkish_order("price_lane")


def test_every_kind_is_known():
    assert set(ordering.KINDS) >= {"store_id", "product_id", "option_id", "category", "subcategory", "line",
                                   "price_lane"}


@pytest.mark.parametrize("kind", ["price_lane", "category", "subcategory", "option_id", "store_id"])
def test_sql_sorts_as_python_key(kind):
    if kind in G.domains:
        english = list(G.domains[kind].values())
    else:
        english = _ids(kind)
    english += ["ZZ-UNKNOWN", "A-UNKNOWN"]
    con = duckdb.connect()
    con.execute("create table t (v varchar)")
    con.executemany("insert into t values (?)", [(v,) for v in _shuffled(english)])
    by_sql = [r[0] for r in con.execute(f"select v from t order by {ordering.sql(kind, 'v')}").fetchall()]
    assert by_sql == sorted(english, key=lambda v: ordering.key(kind, v))


def test_unknown_lane_sorts_after_the_known_ones():
    assert ordering.sort_values(["zz", "outlet", "aa", "mainline"], "price_lane") == ["mainline", "outlet", "aa", "zz"]


def _shuffled(values: list, seed: int = 1) -> list:
    out = list(values)
    random.Random(seed).shuffle(out)
    return out


def _turkish_ids(kind: str) -> list[str]:
    rnd = random.Random(20261205)
    colours = list(G.domains["colour_code"])
    if kind == "store_id":
        return [f"M{i:03d}" for i in range(1, 85)] + ["ONL"]
    return sorted({f"MDL{rnd.randint(1, 728):04d}-{rnd.choice(colours)}" for _ in range(600)})


def _ids(kind: str) -> list[str]:
    return [G.id(kind, v) for v in _turkish_ids(kind)]


def test_rank_and_sort_values_follow_the_turkish_ids():
    for kind in ("option_id", "store_id"):
        expected = [G.id(kind, v) for v in sorted(_turkish_ids(kind))]
        assert ordering.sort_values(_shuffled(expected), kind) == expected
        r = ordering.rank(kind, pd.Series(_shuffled(expected)))
        assert sorted(r.tolist()) == list(range(len(expected)))


def test_sort_frame_with_option_tie_break_is_the_turkish_sort():
    """The quartile and Monday-list sorts: a numeric column with ties, then the option id."""
    rnd = random.Random(7)
    options = _turkish_ids("option_id")
    tr = pd.DataFrame({"option_id": options, "str": [rnd.choice([10.0, 20.0, 30.0]) for _ in options],
                       "sellable": [rnd.randint(0, 3) for _ in options]})
    tr = tr.sample(frac=1, random_state=3).reset_index(drop=True)
    en = tr.assign(option_id=[G.id("option_id", v) for v in tr["option_id"]])
    for by, asc in ((["str", "option_id"], True), (["sellable", "option_id"], [False, True])):
        expected = tr.sort_values(by, ascending=asc)
        got = ordering.sort_frame(en, [by[0], ("option_id", "option_id")], asc)
        assert got.index.tolist() == expected.index.tolist(), by
        assert got["option_id"].tolist() == [G.id("option_id", v) for v in expected["option_id"]]


def test_sort_frame_without_kinds_is_sort_values():
    df = pd.DataFrame({"a": [3, 1, 2], "b": ["x", "y", "z"]})
    assert ordering.sort_frame(df, ["a"]).index.tolist() == df.sort_values(["a"]).index.tolist()


def test_elasticity_tables_keep_the_turkish_category_order():
    """`learning._canonical_eps`: the shared multipliers key ε̂ by English category in English order; the learnt
    tables (and so the game record) list them as the Turkish edition does, the pool last."""
    from markdown_calendar import learning  # noqa: PLC0415

    turkish = {v: float(i) for i, v in enumerate(sorted(G.domains["category"]))}
    english = {G.lookup("category", k): v for k, v in sorted(turkish.items(), key=lambda kv: G.lookup("category", kv[0]))}
    english["*"] = -1.0
    out = learning._canonical_eps(english)
    assert list(out) == [G.lookup("category", k) for k in turkish] + ["*"]
    assert out == english
