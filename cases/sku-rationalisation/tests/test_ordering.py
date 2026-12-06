"""The case's canonical keys reproduce the Turkish edition's text order exactly.

`sku_rationalisation.ordering` adds the arm label tuple and the run names to the shared keys
(`retail_analytics.order`, proved in `cases/shared/tests/test_order.py`). The package holds English values only;
this test reads the glossary (tests may; the package may not: the case's `sr_value` rows of
`glossary/library.tsv`) and proves that sorting the Turkish text and translating gives the order the English keys
give, for the arms, the run names (every name of the grid, the depth labels and the measurement's names), the ids
(store, option, product), the SQL order and the frame sort the story and the rule use.
"""

import random
import re

import duckdb
import pandas as pd
import pytest
from retail_lab_data import glossary as gl

from sku_rationalisation import game, ordering

G = gl.load()
VALUES = {r["name_tr"]: r["name_en"] for r in G.rows("library.tsv") if r["kind"] == "sr_value"}
TURKISH_ARMS = ("kahin_pay", "kahin_talep", "kural", "lumoda", "model")     # the Turkish code's arm labels


def _shuffled(values: list, seed: int = 1) -> list:
    out = list(values)
    random.Random(seed).shuffle(out)
    return out


def test_arm_tuple_is_the_turkish_order():
    expected = [VALUES[t] for t in sorted(TURKISH_ARMS)]
    assert list(ordering.LABELS["arm"]) == expected
    assert ordering.sort_values(_shuffled(expected), "arm") == expected


def test_unknown_arm_sorts_after_the_known_ones():
    assert ordering.sort_values(["zz", "rule", "aa", "oracle_share"], "arm") == ["oracle_share", "rule", "aa", "zz"]


def _turkish_run_names() -> list[str]:
    """Every run name of the Turkish grid (and the depth labels and Lumoda names the report and game list)."""
    arms = ("kural", "kural_d05", "kural_d20", "model", "kahin_talep", "kahin_pay")
    names = []
    for p in range(5):
        prefix = "" if p == 0 else f"y{p}_"
        names.append(f"{prefix}lumoda")
        names += [f"{prefix}{a}_{z}" for a in arms for z in ("AW24", "SS25")]
    return names + ["kural_d05", "kural_d20", "kural", "model", "kahin_talep", "kahin_pay", "lumoda"]


_RUN = re.compile(r"^(?:y(\d+)_)?(kural_d05|kural_d20|kural|model|kahin_talep|kahin_pay|lumoda)(?:_((?:AW|SS)\d{2}))?$")


def _english_run(name_tr: str) -> str:
    path, arm, season = _RUN.match(name_tr).groups()
    arm_en = {"kural_d05": "rule_d05", "kural_d20": "rule_d20"}.get(arm) or VALUES[arm]
    return "_".join(([f"p{path}"] if path else []) + [arm_en] + ([season] if season else []))


def test_run_names_sort_as_the_turkish_names():
    tr = _turkish_run_names()
    expected = [_english_run(n) for n in sorted(set(tr))]
    assert ordering.sort_values(_shuffled(expected), "run") == expected


def test_run_names_are_the_grid_names():
    """The English grid's names are the translated Turkish names: `p<path>_` for `y<path>_`."""
    grid = {s.name for b in game.BLOCKS for s in game.grid(b)}
    assert grid <= {_english_run(n) for n in _turkish_run_names()}
    assert len(grid) == 65


def _turkish_ids(kind: str) -> list[str]:
    rnd = random.Random(20261206)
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


@pytest.mark.parametrize("kind", ["store_id", "option_id", "arm"])
def test_sql_sorts_as_python_key(kind):
    english = list(ordering.LABELS["arm"]) + ["zz"] if kind == "arm" else _ids(kind, _turkish_ids(kind))
    con = duckdb.connect()
    con.execute("create table t (v varchar)")
    con.executemany("insert into t values (?)", [(v,) for v in _shuffled(english)])
    by_sql = [r[0] for r in con.execute(f"select v from t order by {ordering.sql(kind, 'v')}").fetchall()]
    assert by_sql == sorted(english, key=lambda v: ordering.key(kind, v))


def test_sort_frame_is_the_turkish_sort():
    """The story's candidate sort: substitution share and demand ÷ plan ascending, ties by option id."""
    rnd = random.Random(7)
    options = _turkish_ids("option_id")
    tr = pd.DataFrame({"option_id": [rnd.choice(options) for _ in range(400)],
                       "share": [rnd.randint(1, 4) / 4 for _ in range(400)],
                       "ratio": [rnd.randint(1, 3) for _ in range(400)]})
    expected = tr.sort_values(["share", "ratio", "option_id"])
    en = tr.assign(option_id=_ids("option_id", tr["option_id"].tolist()))
    got = ordering.sort_frame(en, ["share", "ratio", ("option_id", "option_id")])
    assert got.index.tolist() == expected.index.tolist()


def test_sorted_dict_and_categorical_rank():
    expected = [VALUES[t] for t in sorted(TURKISH_ARMS)]
    assert list(ordering.sorted_dict({a: 1 for a in _shuffled(expected)}, "arm")) == expected
    s = pd.Series(pd.Categorical(_shuffled(expected) + [None]))
    r = ordering.rank("arm", s)
    assert [expected[i] for i in r[:-1]] == list(s[:-1]) and r[-1] == len(expected)


def test_sort_frame_without_kinds_is_sort_values():
    df = pd.DataFrame({"a": [3, 1, 2], "b": ["x", "y", "z"]})
    assert ordering.sort_frame(df, ["a"]).index.tolist() == df.sort_values(["a"]).index.tolist()
