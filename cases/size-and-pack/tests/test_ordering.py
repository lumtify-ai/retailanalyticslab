"""The case's canonical order (`size_and_pack.ordering`) reproduces the Turkish order.

For each tuple of `ordering.LABELS`: the Turkish labels sorted as text (the Turkish edition's
`sorted`, `groupby`, `value_counts().sort_index()`, `pd.crosstab`), translated into English,
give exactly the tuple. The translation comes from the glossary (`glossary/library.tsv` kind
`sp_value`; the line groups `Basic+NOS` and `Collection` are built from line labels that are the
same in both editions); the test skips, saying so, while those rows are not in the glossary. A
second check, independent of the glossary, pins the pairs the case was written with.
The kinds the case borrows (ids, size sets, cities …) are proven by the shared library's and the
Initial allocation case's `test_order.py` / `test_ordering.py`.
"""

import pytest
from retail_lab_data import glossary

from size_and_pack import ordering

G = glossary.load()

# kind → the Turkish labels of the tuple (glossary names: library.tsv sp_value, or the same text)
TURKISH = {
    "profile": ("kucuk", "orta", "buyuk"),
    "curve_source": ("magaza", "profil", "zincir"),
    "line_group": ("havuz", "Collection", "Basic+NOS"),
}
# the same in both editions (no glossary row)
SAME = {"Collection", "Basic+NOS"}
# the pairs the case was written with (glossary-independent)
PAIRS = {"kucuk": "small", "orta": "medium", "buyuk": "large", "magaza": "store", "profil": "profile",
         "zincir": "chain", "havuz": "pool"}


def _sp_values() -> dict[str, str]:
    return {r["name_tr"]: r["name_en"] for r in G.rows("library.tsv") if r["kind"] == "sp_value"}


def _english(tr: str, names: dict[str, str]) -> str:
    return tr if tr in SAME else names[tr]


def test_every_kind_is_covered():
    assert set(TURKISH) == set(ordering.LABELS)


@pytest.mark.parametrize("kind", sorted(TURKISH))
def test_tuple_is_the_turkish_order_glossary(kind):
    names = _sp_values()
    missing = [t for t in TURKISH[kind] if t not in SAME and t not in names]
    if missing:
        pytest.skip(f"glossary/library.tsv has no sp_value rows for {missing} yet (added with the port's rows)")
    assert [_english(t, names) for t in sorted(TURKISH[kind])] == list(ordering.LABELS[kind])
    assert set(_english(t, names) for t in TURKISH[kind]) == set(ordering.LABELS[kind])


@pytest.mark.parametrize("kind", sorted(TURKISH))
def test_tuple_is_the_turkish_order_pairs(kind):
    assert [_english(t, PAIRS) for t in sorted(TURKISH[kind])] == list(ordering.LABELS[kind])


def test_glossary_agrees_with_the_pairs():
    names = _sp_values()
    if not all(t in names for t in PAIRS):
        pytest.skip("glossary/library.tsv has no sp_value rows yet")
    assert {t: names[t] for t in PAIRS} == PAIRS


def test_english_text_order_differs():
    """Why the tuples exist: the English labels sorted as text are in another order."""
    for kind in ("profile", "curve_source"):
        assert sorted(ordering.LABELS[kind]) != list(ordering.LABELS[kind])


def test_helpers_use_the_tuples():
    assert ordering.sort_values(["small", "medium", "large"], "profile") == ["large", "small", "medium"]
    assert ordering.sort_values(["P2", "P1"], "profile") == ["P1", "P2"]          # unknown labels: text
    assert list(ordering.counts(["store", "chain", "store"], "curve_source").index) == ["store", "chain"]
    assert ordering.sort_values(["S010", "ONL", "S002"], "store_id") == ["S002", "S010", "ONL"]
