"""The order of labels that keeps this edition's numbers and report lines equal to the Turkish edition's.

The Turkish code sorts origins, fabrics, subcategories and price segments as Turkish text (`sorted`, `np.unique`, a pandas group-by, the
columns of `get_dummies`). The English labels sort differently: Domestic comes before Far East, Yerli comes after Uzak Doğu. Where
that order decides a number (the columns of the price model's design matrix, the first of two equal maxima) or the order of a
report's lines, this edition sorts through the lists below, which hold the English labels in the order of their Turkish ones.
`tests/test_ordering.py` proves each list against the glossary. Supplier ids, order ids and model codes keep their order in English
(`T01` → `SUP01`); option ids sort through `retail_analytics.order`.

A label the lists do not know (test data) sorts after the known ones, by its text.
"""

from collections.abc import Iterable, Iterator

import pandas as pd
from retail_analytics import order

ORIGINS = ("Far East", "Nearshore", "Domestic")
FABRICS = ("denim", "blend", "linen", "cotton", "viscose", "wool")
KINDS: dict[str, tuple[str, ...]] = {"origin": ORIGINS, "fabric": FABRICS, "subcategory": order.LABELS["subcategory"],
                                    "price_segment": order.LABELS["price_segment"]}


def key(kind: str, value) -> tuple:
    """The sort key of one label; a kind with no list keeps the value's own order."""
    if kind not in KINDS:
        return (0, value)
    known = KINDS[kind]
    return (known.index(value), "") if value in known else (len(known), str(value))


def sort(kind: str, values: Iterable) -> list:
    """The distinct labels in the Turkish edition's order (None and NaN dropped)."""
    return sorted({v for v in values if v is not None and v == v}, key=lambda v: key(kind, v))


def groups(d: pd.DataFrame, columns: list[str]) -> Iterator[tuple]:
    """`d.groupby(columns)` in the Turkish edition's order of groups: (key, rows) with a tuple key when there are several columns.
    The rows of a group keep their order."""
    found = [(k if isinstance(k, tuple) else (k,), g) for k, g in d.groupby(columns, sort=False)]
    for k, g in sorted(found, key=lambda x: tuple(key(c, v) for c, v in zip(columns, x[0]))):
        yield (k if len(columns) > 1 else k[0]), g
