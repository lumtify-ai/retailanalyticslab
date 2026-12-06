"""Canonical order for the case: sorting ids and labels like the Turkish edition.

The Turkish case sorts ids and labels as text (`sort_values`, `sorted`, SQL `order by`). Some of its
numbers depend on that order:

    learning     the life-cycle records are built over (store, product) codes taken from the ids in
                 sorted order, and the week-to-week links are float sums in that row order; the
                 plain-regression ε̂ is a least-squares fit over rows sorted by (week, option, store,
                 lane); the life-cycle table's rows follow the sorted subcategory and category
                 labels (they enter the learnt object's content identity)
    metrics      the quartiles break STR ties by option id
    story        the largest stores break unit ties by store id; the fallback scene and the Monday
                 list break ties by option id
    analysis     the quartiles break STR ties by option id (the option table is sorted by id)
    report       the elasticity table lists the categories in sorted order

English ids and labels sort differently (colour codes inside option and product ids, `ONL` against
the `S…` store ids, category labels), so every such sort goes through the shared canonical keys
(`retail_analytics.order`), which rank English ids and labels in the Turkish order. This module adds
the price lane (a tuple in the order of the Turkish lanes, proven against the glossary) and helpers
that apply the keys to pandas objects and SQL. A value without a kind is sorted as text: its values
sort the same way in both editions (season codes, numbers). `tests/test_ordering.py` proves each key.

It is a run module (`learning` imports it), so it enters the case's code digest.
"""

from collections.abc import Iterable

import numpy as np
import pandas as pd
from retail_analytics import order

# Labels the shared keys do not know, in the order of their Turkish labels (glossary/values.tsv,
# domain in the comment); `tests/test_ordering.py` proves each tuple against the glossary.
LABELS: dict[str, tuple[str, ...]] = {
    "price_lane": ("mainline", "online", "outlet"),                                  # price_lane
}
KINDS = (*order.ID_KINDS, *order.LABELS, *LABELS)


def key(kind: str, value) -> tuple:
    """Sort key of one value of `kind` (an order.py kind or a `LABELS` kind). A label a tuple does
    not know sorts after the known ones, by its text."""
    v = str(value)
    if kind in LABELS:
        known = LABELS[kind]
        return (known.index(v), v) if v in known else (len(known), v)
    return order.key(kind, v)


def sort_values(values: Iterable, kind: str) -> list:
    """Distinct values in canonical order (`sorted(set(values))` of the Turkish code)."""
    return sorted({v for v in values if v is not None and v == v}, key=lambda v: key(kind, v))


def ranks(kind: str, values: Iterable) -> dict:
    """value → its rank in canonical order (distinct values; None and NaN dropped)."""
    return {v: i for i, v in enumerate(sort_values(values, kind))}


def rank(kind: str, values) -> np.ndarray:
    """Canonical rank of each value (int64; missing values rank last)."""
    s = pd.Series(values) if not isinstance(values, pd.Series) else values
    arr = s.astype(object).to_numpy() if isinstance(s.dtype, pd.CategoricalDtype) else s.to_numpy(object)
    r = ranks(kind, pd.unique(arr))
    last = len(r)
    return np.fromiter((r.get(v, last) for v in arr), dtype=np.int64, count=len(arr))


def sort_frame(df: pd.DataFrame, by: list, ascending=True) -> pd.DataFrame:
    """`df.sort_values(columns, ascending)` with canonical keys (the pandas default sort, quicksort
    on a single column and lexsort on several, as the Turkish `sort_values`).

    `by`: column names, or (column, kind) pairs for the columns whose values need a canonical key;
    the other columns sort by their values."""
    cols, keys = [], {}
    for b in by:
        c, kind = (b, None) if isinstance(b, str) else b
        cols.append(c)
        if kind is not None:
            keys[c] = kind
    if not keys:
        return df.sort_values(cols, ascending=ascending)

    def k(s: pd.Series) -> pd.Series:
        if s.name in keys:
            return pd.Series(rank(keys[s.name], s), index=s.index)
        return s

    return df.sort_values(cols, ascending=ascending, key=k)


def sql(kind: str, expr: str) -> str:
    """ORDER BY list (comma-separated SQL expressions) sorting `expr` canonically."""
    if kind in LABELS:
        values = "[" + ", ".join(f"'{v}'" for v in LABELS[kind]) + "]"
        return f"coalesce(list_position({values}, {expr}), {len(LABELS[kind]) + 1}), {expr}"
    return order.sql(kind, expr)
