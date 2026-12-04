"""The canonical order reproduces the Turkish edition's order exactly.

`retail_analytics.order` holds English codes and labels only. This test reads the
glossary (tests may; the package may not) and proves, for every domain the library
sorts, that sorting the Turkish text and translating gives the canonical English
order, and that the SQL keys sort as the Python keys do."""

import random

import duckdb
import pytest
from retail_lab_data import glossary as gl

from retail_analytics import order

G = gl.load()


def _turkish_order(domain: str) -> list[str]:
    """The domain's English values, in the order their Turkish values sort as text."""
    return [G.lookup(domain, v) for v in sorted(G.domains[domain])]


@pytest.mark.parametrize("domain", sorted(order.LABELS))
def test_labels_in_turkish_order(domain):
    assert list(order.LABELS[domain]) == _turkish_order(domain)
    assert order.sort(domain, G.domains[domain].values()) == _turkish_order(domain)


def test_colour_codes_and_sizes_in_turkish_order():
    assert list(order.COLOUR_CODES) == _turkish_order("colour_code")
    assert list(order.SIZES) == _turkish_order("size")


def test_promotion_prefixes_in_turkish_order():
    prefixes = {r["code_tr"]: r["code_en"] for r in G.rows("codes.tsv")
                if r["id_kind"] == "promotion_id" and r["part"] == "prefix"}
    assert list(order.PROMOTION_PREFIXES) == [prefixes[p] for p in sorted(prefixes)]


def _sample_ids(n: int = 3000) -> dict[str, list[str]]:
    """Turkish ids of every kind the library sorts, drawn from the glossary's parts."""
    rnd = random.Random(20261204)
    colours = list(G.domains["colour_code"])
    sizes = list(G.domains["size"])
    stores = [f"M{i:03d}" for i in range(1, 85)] + ["ONL"]
    options = sorted({f"MDL{rnd.randint(1, 728):04d}-{rnd.choice(colours)}" for _ in range(n)})
    products = sorted({f"{o}-{rnd.choice(sizes)}" for o in options for _ in range(3)})
    promotions = [f"{p}{y}_{i:02d}" for p in ("KAT", "IKI") for y in range(2022, 2026)
                  for i in range(1, 11)] + [f"BF{y}" for y in range(2022, 2026)]
    return {"store_id": stores, "option_id": options, "product_id": products,
            "promotion_id": promotions}


@pytest.mark.parametrize("kind", ["store_id", "option_id", "product_id", "promotion_id"])
def test_ids_in_turkish_order(kind):
    turkish = _sample_ids()[kind]
    expected = [G.id(kind, v) for v in sorted(turkish)]
    rnd = random.Random(1)
    shuffled = expected[:]
    rnd.shuffle(shuffled)
    assert order.sort(kind, shuffled) == expected


@pytest.mark.parametrize("kind", ["store_id", "option_id", "product_id", "promotion_id",
                                  "category", "city"])
def test_sql_key_sorts_as_python_key(kind):
    values = (_sample_ids()[kind] if kind in order.ID_KINDS else list(G.domains[kind]))
    english = [G.id(kind, v) if kind in order.ID_KINDS else G.lookup(kind, v) for v in values]
    english += ["ZZ-UNKNOWN", "A-UNKNOWN"]                # values the keys do not know
    con = duckdb.connect()
    con.execute("create table t (v varchar)")
    con.executemany("insert into t values (?)", [(v,) for v in english])
    by_sql = [r[0] for r in con.execute(f"select v from t order by {order.sql(kind, 'v')}")
              .fetchall()]
    assert by_sql == order.sort(kind, english)


def test_unknown_values_sort_after_known_ones():
    assert order.sort("category", ["Zz", "Tops", "Aa"]) == ["Tops", "Aa", "Zz"]
    assert order.sort("store_id", ["ONL", "S002", "S001"]) == ["S001", "S002", "ONL"]
    assert order.sort("product_id", ["MDL0001-BLK-S", "MDL0001-WHT-S", "MDL0001-XXX-S"]) == [
        "MDL0001-WHT-S", "MDL0001-BLK-S", "MDL0001-XXX-S"]


@pytest.mark.data
def test_every_real_id_in_turkish_order(v4_con):
    """Every product, option, store and promotion id of the English data: the canonical
    order equals the Turkish ids' text order (Turkish ids rebuilt from the glossary)."""
    back = {kind: {} for kind in ("store_id", "option_id", "product_id", "promotion_id")}
    colour_tr = {v: k for k, v in G.domains["colour_code"].items()}
    size_tr = {v: k for k, v in G.domains["size"].items()}
    store_tr = lambda s: s if s == "ONL" else "M" + s[1:]  # noqa: E731
    prefix_tr = {r["code_en"]: r["code_tr"] for r in G.rows("codes.tsv")
                 if r["id_kind"] == "promotion_id"}
    for kind, sql in (("store_id", "select store_id from store"),
                      ("product_id", "select product_id from product"),
                      ("option_id", "select distinct option_id from product"),
                      ("promotion_id", "select promotion_id from promotion")):
        english = [r[0] for r in v4_con.execute(sql).fetchall()]
        for e in english:
            if kind == "store_id":
                t = store_tr(e)
            elif kind == "promotion_id":
                p = e.rstrip("0123456789_")
                t = prefix_tr[p] + e[len(p):]
            else:
                parts = e.split("-")
                t = "-".join([parts[0], colour_tr[parts[1]]]
                             + ([size_tr[parts[2]]] if len(parts) > 2 else []))
            assert G.id(kind, t) == e
            back[kind][t] = e
        assert order.sort(kind, english) == [back[kind][t] for t in sorted(back[kind])], kind
