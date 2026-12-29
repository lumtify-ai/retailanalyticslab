"""The order of ids and labels that keeps this edition's numbers equal to the Turkish edition's.

The Turkish code sorts option ids, store ids, subcategories and the labels of an option (colour, fabric, fit, pattern, gender) as
Turkish text: in a pandas group-by, in `sorted`, in the codes of a categorical column. English ids and labels sort differently
(`ONL` comes after `M084` but before `S001`; Skirt comes after Shirt, Etek comes before Gömlek). Wherever that order reaches a number
(the order in which floating-point sums run, the codes the tree model sees) or the order of a report's lines, this edition goes
through the functions below. Ids and the labels of the shared library sort through `retail_analytics.order`; the lists here hold
the other labels in the order of their Turkish ones. `tests/test_ordering.py` proves each list against the glossary.

A label the lists do not know (test data) sorts after the known ones, by its text.
"""

from collections.abc import Iterable

import numpy as np
import pandas as pd
from retail_analytics import order

LABELS: dict[str, tuple[str, ...]] = {
    "colour": ("Beige", "White", "Burgundy", "Ecru", "Grey Marl", "Khaki", "Terracotta", "Navy", "Blush", "Black", "Green", "Indigo"),
    "fabric": ("denim", "blend", "linen", "cotton", "viscose", "wool"),
    "fit": ("oversized", "regular", "relaxed", "slim"),
    "pattern": ("printed", "plain", "checked", "striped", "floral"),
    "gender": ("Men", "Women", "Unisex"),
}
#: A column of the case's frames → the kind of order it takes; a column not named here keeps its own order.
KIND = {"option_id": "option_id", "product_id": "product_id", "store": "store_id", "subcategory": "subcategory", "category": "category",
        "line": "line", "segment": "price_segment", **{k: k for k in LABELS}}


def key(kind: str | None, value) -> tuple:
    """The sort key of one id or label."""
    if kind in LABELS:
        known = LABELS[kind]
        return (known.index(value), "") if value in known else (len(known), str(value))
    return (0, value) if kind is None else order.key(kind, value)


def sort(kind: str | None, values: Iterable) -> list:
    """The distinct values in the Turkish edition's order (None and NaN dropped)."""
    return sorted({v for v in values if v is not None and v == v}, key=lambda v: key(kind, v))


def ranks(column: str, values: pd.Series) -> np.ndarray:
    """The place of every value among the distinct values of its column, in the Turkish edition's order."""
    place = {v: i for i, v in enumerate(sort(KIND.get(column), pd.unique(values.to_numpy(dtype=object))))}
    return values.map(place).to_numpy()


def codes(column: str, values: pd.Series) -> np.ndarray:
    """What `values.astype("category").cat.codes` gives in the Turkish edition: the rank among the labels present."""
    return ranks(column, values).astype(np.int8)


def arrange(d: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """The rows of `d` sorted by `columns` as the Turkish edition's group-by sorts its keys (the index is kept)."""
    return d.iloc[np.lexsort([ranks(c, d[c]) for c in reversed(columns)])]


def total(d: pd.DataFrame, by: str, columns):
    """`d.groupby(by)[columns].sum()` with the groups in the Turkish edition's order. The rows of a group are added in their own order."""
    t = d.groupby(by, sort=False)[columns].sum()
    return t.loc[sort(KIND.get(by), t.index)]
