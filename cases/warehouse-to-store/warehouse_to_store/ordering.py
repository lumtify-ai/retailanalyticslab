"""Canonical order for the case: sorting frames, indexes and keys like the Turkish edition.

The Turkish case sorts ids and labels as text (SQL `order by`, `sort_values`,
`groupby`, `sorted`). Some of its numbers depend on that order: the row order of the
LightGBM training rows (row order), the categorical codes of its features, floating-point sums
over rows, ties. English ids and labels sort differently, so every such sort here goes
through the shared canonical keys (`retail_analytics.order`), which rank English ids
and labels in the Turkish order. This module adds what the case needs on top:

    location     a shipment's source or destination: the DC first (Turkish `DEPO`
                 sorts before every store id), then store ids in canonical order
    store_name   "<city> <n>": the city in canonical order, then the text (the
                 Turkish names sort by their Turkish city name first); "Online" among
                 the cities as text

and helpers that apply the keys to pandas objects. A kind in `NONE` is sorted as text:
its values sort the same way in both editions (season codes, rule letters, numbers).
`tests/test_ordering.py` proves each key against the glossary.
"""

from collections.abc import Iterable

import numpy as np
import pandas as pd
from retail_analytics import order

DC = "DC"
_CITIES = order.LABELS["city"]
_DOTTED = ("Istanbul", "Izmir")          # İstanbul, İzmir in Turkish: after every ASCII name
KINDS = (*order.ID_KINDS, *order.LABELS, "location", "store_name")


def key(kind: str, value) -> tuple:
    """Sort key of one value of `kind` (an order.py kind, `location` or `store_name`)."""
    v = str(value)
    if kind == "location":
        return (v != DC, order.key("store_id", v))
    if kind == "store_name":
        city, _, rest = v.rpartition(" ")
        if city in _CITIES:
            return (_CITIES.index(city), v)
        # A name that is not "<city> <n>" (the online store, "Online") sorts as text among
        # the city names; the Turkish İstanbul and İzmir sort after every ASCII name
        return (sum(c < v for c in _CITIES if c not in _DOTTED) - 0.5, v)
    return order.key(kind, v)


def ranks(kind: str, values: Iterable) -> dict:
    """value → its rank in canonical order (distinct values; None and NaN dropped)."""
    distinct = {v for v in values if v is not None and v == v}
    return {v: i for i, v in enumerate(sorted(distinct, key=lambda v: key(kind, v)))}


def rank(kind: str, values) -> np.ndarray:
    """Canonical rank of each value (int64; missing values rank last)."""
    s = pd.Series(values) if not isinstance(values, pd.Series) else values
    arr = s.astype(object).to_numpy() if isinstance(s.dtype, pd.CategoricalDtype) else s.to_numpy(object)
    r = ranks(kind, pd.unique(arr))
    last = len(r)
    return np.fromiter((r.get(v, last) for v in arr), dtype=np.int64, count=len(arr))


def sort_values(values: Iterable, kind: str) -> list:
    """Distinct values in canonical order (`sorted(set(values))` of the Turkish code)."""
    return sorted({v for v in values if v is not None and v == v}, key=lambda v: key(kind, v))


def sort_frame(df: pd.DataFrame, by: list, ascending=True) -> pd.DataFrame:
    """`df.sort_values(columns, ascending, kind="stable")` with canonical keys.

    `by`: column names, or (column, kind) pairs for the columns whose values need a
    canonical key; the other columns sort by their values."""
    cols, keys = [], {}
    for b in by:
        c, kind = (b, None) if isinstance(b, str) else b
        cols.append(c)
        if kind is not None:
            keys[c] = kind
    if not keys:
        return df.sort_values(cols, ascending=ascending, kind="stable")

    def k(s: pd.Series) -> pd.Series:
        if s.name in keys:
            return pd.Series(rank(keys[s.name], s), index=s.index)
        return s

    return df.sort_values(cols, ascending=ascending, kind="stable", key=k)


def sort_index(obj, kinds: dict):
    """A Series or DataFrame with its index (or MultiIndex levels) in canonical order.

    `kinds`: level name (or position) → kind; levels not listed sort by value."""
    idx = obj.index
    names = list(idx.names) if isinstance(idx, pd.MultiIndex) else [idx.name]
    arrays = []
    for i, n in enumerate(names):
        level = idx.get_level_values(i)
        kind = kinds.get(n, kinds.get(i))
        arrays.append(rank(kind, level) if kind is not None else np.asarray(level))
    pos = np.lexsort(arrays[::-1]) if arrays else np.arange(len(idx))
    return obj.iloc[pos]


def location_sql(expr: str) -> str:
    """ORDER BY list sorting a shipment source / destination `expr` canonically."""
    return f"({expr} <> '{DC}'), {order.sql('store_id', expr)}"
