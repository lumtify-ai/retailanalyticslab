"""The case's canonical keys reproduce the Turkish edition's text order exactly.

`broken_sizes.ordering` adds three label kinds to the shared keys (`retail_analytics.order`, proved in
`cases/shared/tests/test_order.py`, and `initial_allocation.ordering`): `reason`, `slow_class` and `arm`. The
package holds English values only; this test reads the glossary (tests may; the package may not: the case's
`bs_value` rows of `glossary/library.tsv`, or the staged `glossary_rows.tsv` while the port is being written)
and proves that sorting the Turkish text and translating gives the order the English keys give, for the label
tuples, the ids (store, option, product) and the tuple keys the program and the plan use.
"""

import csv
import random
from pathlib import Path

import duckdb
import pandas as pd
import pytest
from retail_lab_data import glossary as gl

from broken_sizes import ordering

G = gl.load()
STAGED = Path(__file__).resolve().parents[1] / "glossary_rows.tsv"


def _values() -> dict[str, str]:
    """The case's `bs_value` rows: Turkish → English."""
    rows = list(G.rows("library.tsv"))
    if STAGED.is_file():
        with STAGED.open(encoding="utf-8", newline="") as f:
            rows += list(csv.DictReader(f, delimiter="\t"))
    return {r["name_tr"]: r["name_en"] for r in rows if r["kind"] == "bs_value"}


TURKISH = {   # the Turkish labels of each kind (the code's values, `kiriklik/*.py`)
    "reason": ("acik_siparis", "depoda_var", "magaza", "uygun"),
    "slow_class": ("atil", "satan", "satmayan", "yeni"),
    "arm": ("kahin", "kural", "kural_28", "lumoda", "opt", "opt_set"),
}


@pytest.mark.parametrize("kind", sorted(TURKISH))
def test_label_tuple_is_the_turkish_order(kind):
    v = _values()
    expected = [v[t] for t in sorted(TURKISH[kind])]
    assert list(ordering.LABELS[kind]) == expected
    rnd = random.Random(5)
    shuffled = rnd.sample(expected, len(expected))
    assert ordering.sort_values(shuffled, kind) == expected


def test_every_kind_is_known():
    assert set(ordering.KINDS) >= {"store_id", "product_id", "option_id", "reason", "slow_class", "arm"}


def test_unknown_label_sorts_after_the_known_ones():
    assert ordering.sort_values(["zz", "eligible", "aa", "open_order"], "reason") == ["open_order", "eligible", "aa",
                                                                                      "zz"]


def _shuffled(values: list, seed: int = 1) -> list:
    out = list(values)
    random.Random(seed).shuffle(out)
    return out


def _turkish_ids(kind: str) -> list[str]:
    rnd = random.Random(20261205)
    colours = list(G.domains["colour_code"])
    if kind == "store_id":
        return [f"M{i:03d}" for i in range(1, 85)] + ["ONL"]
    if kind == "option_id":
        return sorted({f"MDL{rnd.randint(1, 728):04d}-{rnd.choice(colours)}" for _ in range(600)})
    sizes = ["XS", "S", "M", "L", "XL", "36", "38", "40", "STD"]
    return sorted({f"MDL{rnd.randint(1, 728):04d}-{rnd.choice(colours)}-{rnd.choice(sizes)}" for _ in range(600)})


def _ids(kind: str, values: list[str]) -> list[str]:
    return [G.id(kind, v) for v in values]


@pytest.mark.parametrize("kind", ["store_id", "option_id", "product_id"])
def test_ids_sort_as_the_turkish_ids(kind):
    tr = _turkish_ids(kind)
    expected = _ids(kind, sorted(tr))
    assert ordering.sort_values(_shuffled(expected), kind) == expected
    r = ordering.rank(kind, pd.Series(_shuffled(expected)))
    assert sorted(r.tolist()) == list(range(len(expected)))


@pytest.mark.parametrize("kind", ["store_id", "option_id"])
def test_sql_sorts_as_python_key(kind):
    english = _ids(kind, _turkish_ids(kind))
    con = duckdb.connect()
    con.execute("create table t (v varchar)")
    con.executemany("insert into t values (?)", [(v,) for v in _shuffled(english)])
    by_sql = [r[0] for r in con.execute(f"select v from t order by {ordering.sql(kind, 'v')}").fetchall()]
    assert by_sql == sorted(english, key=lambda v: ordering.key(kind, v))


def test_tuple_keys_sort_cells_and_routes_as_the_turkish_tuples():
    """The program's (store, option, size order) cells and (donor, receiver) routes: Turkish tuples sorted as text,
    translated, equal the English tuples sorted by the tuple keys."""
    rnd = random.Random(11)
    stores, options = _turkish_ids("store_id"), _turkish_ids("option_id")
    cells = {(rnd.choice(stores), rnd.choice(options), rnd.randint(1, 5)) for _ in range(800)}
    expected = [(G.id("store_id", s), G.id("option_id", o), k) for s, o, k in sorted(cells)]
    assert ordering.sort_tuples(_shuffled(expected), "store_id", "option_id", None) == expected
    routes = {(rnd.choice(stores), rnd.choice(stores)) for _ in range(500)}
    expected = [(G.id("store_id", a), G.id("store_id", b)) for a, b in sorted(routes)]
    assert ordering.sort_tuples(_shuffled(expected), "store_id", "store_id") == expected


def test_sort_frame_is_the_turkish_sort():
    """The story's candidate sort: received units descending, then option and receiver ascending."""
    rnd = random.Random(7)
    stores, options = _turkish_ids("store_id"), _turkish_ids("option_id")
    tr = pd.DataFrame({"option_id": [rnd.choice(options) for _ in range(400)],
                       "receiver": [rnd.choice(stores) for _ in range(400)],
                       "received": [rnd.randint(1, 4) for _ in range(400)]})
    expected = tr.sort_values(["received", "option_id", "receiver"], ascending=[False, True, True], kind="stable")
    en = tr.assign(option_id=_ids("option_id", tr["option_id"].tolist()),
                   receiver=_ids("store_id", tr["receiver"].tolist()))
    got = ordering.sort_frame(en, ["received", ("option_id", "option_id"), ("receiver", "store_id")],
                              ascending=[False, True, True])
    assert got.index.tolist() == expected.index.tolist()


def test_sort_frame_without_kinds_is_sort_values():
    df = pd.DataFrame({"a": [3, 1, 2], "b": ["x", "y", "z"]})
    assert ordering.sort_frame(df, ["a"]).index.tolist() == df.sort_values(["a"]).index.tolist()
