"""The order of labels that keeps this edition's numbers equal to the Turkish edition's.

The Turkish code lets labels sort as Turkish text in three places that reach a number: which of two equally large parts of a first
basket names its category, line or segment (the larger name wins), which store a first day with two receipts is given (the smaller
id), and the codes the tree model sees for a text column (the sorted labels). English labels sort differently (Tops is not last as
Üst Giyim is, ONL comes before S001 but after M084, Female before Male where Erkek comes before Kadın), so this edition goes through
the functions below wherever the order matters. Stores, categories, lines and segments sort through the shared library
(`retail_analytics.order`); `tests/test_ordering.py` proves the rest against the glossary.
"""

from collections.abc import Iterable

from retail_analytics import order

#: The customers' genders in the order of their Turkish labels (Erkek, Kadın).
GENDERS = ("Male", "Female")
#: The generator's archetypes in the order of their Turkish names (aile_alisverisci … trend_avcisi).
ARCHETYPES = ("family_shopper", "passer_by", "bargain_hunter", "classic_basics", "online_devotee", "premium_loyal", "trend_hunter")
#: The columns whose labels the shared library orders, and the kind each one is there.
KIND = {"store": "store_id", "category": "category", "line": "line", "segment": "price_segment"}
_OWN = {"gender": GENDERS, "archetype": ARCHETYPES}


def key(column: str, value) -> tuple:
    """The sort key of one label of `column`. A label the lists do not know sorts after the known ones, as text; so does every label
    of a column that needs no list (an age group reads the same in both editions)."""
    v = str(value)
    if column in KIND:
        return (0, order.key(KIND[column], v))
    known = _OWN.get(column, ())
    return (0, (known.index(v), v)) if v in known else (1, (0, v))


def labels(column: str, values: Iterable) -> list[str]:
    """The distinct labels of `column`, as text, in the Turkish edition's order."""
    return sorted({str(v) for v in values}, key=lambda v: key(column, v))


def sql(column: str, expression: str) -> str:
    """SQL expressions (comma separated) that sort `expression` as the Turkish edition sorts that column."""
    return order.sql(KIND[column], expression)
