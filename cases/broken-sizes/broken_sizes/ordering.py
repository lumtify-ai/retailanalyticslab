"""Canonical order for the case: sorting frames, indexes, keys and tuples like the Turkish edition.

The Turkish case sorts ids and labels as text (`sort_values`, `groupby`, `sorted`, `pivot_table`, SQL
`order by`). Many of its numbers and every table the report prints depend on that order: the row order
of the decision input's cells (the forecast's sums run over it), the order of the program's arcs, which
names the integer program's variables (PuLP writes them to CBC sorted by name; the column order steers
CBC's search), the order in which the expert's rule tries receivers and donors (score ties by store id),
the plan's row order (the engine cuts a source's rows in turn), and the order of the lists written to
the plan cache and `game.json`. English ids and labels sort differently (colour codes inside option and
product ids, `S001 … ONL` against the Turkish ids, English labels against Turkish ones), so every such sort
here goes through the shared canonical keys (`retail_analytics.order`, extended by the Initial allocation
case's `initial_allocation.ordering`) and the tuples below, which list the English labels in the order of
their Turkish labels:

    reason        why a broken pair is not an eligible receiver: open_order, in_dc, store, eligible
                  (acik_siparis, depoda_var, magaza, uygun)
    slow_class    the slow-moving stock classes: slow, selling, non_selling, new (atil, satan, satmayan,
                  yeni)
    arm           the arms: oracle, rule, rule_28, lumoda, opt, opt_set (kahin, kural, kural_28, lumoda,
                  opt, opt_set)

A value without a kind is sorted as text: its values sort the same way in both editions (season codes,
size orders, numbers). `tuple_key` sorts tuples whose positions have kinds (the program's (store, option,
size) cells, (donor, receiver) routes). `tests/test_ordering.py` proves every tuple against the glossary
(`cases/broken-sizes/glossary_rows.tsv` until the rows are merged, then `glossary/library.tsv` kind
`bs_value`).
"""

from collections.abc import Callable, Iterable

import numpy as np
import pandas as pd
from initial_allocation import ordering as _ia

# Labels this case adds, each tuple in the order of its Turkish labels (module note)
LABELS: dict[str, tuple[str, ...]] = {
    "reason": ("open_order", "in_dc", "store", "eligible"),              # acik_siparis, depoda_var, magaza, uygun
    "slow_class": ("slow", "selling", "non_selling", "new"),             # atil, satan, satmayan, yeni
    "arm": ("oracle", "rule", "rule_28", "lumoda", "opt", "opt_set"),    # kahin, kural, kural_28, lumoda, opt, opt_set
}
KINDS = (*_ia.KINDS, *LABELS)


def key(kind: str | None, value) -> tuple:
    """Sort key of one value of `kind` (a `LABELS` kind or an `initial_allocation.ordering` kind; None: the
    value itself). A label a tuple does not know sorts after the known ones, by its text."""
    if kind is None:
        return (value,)
    v = str(value)
    if kind in LABELS:
        known = LABELS[kind]
        return (known.index(v), v) if v in known else (len(known), v)
    return _ia.key(kind, v)


def tuple_key(*kinds: str | None) -> Callable[[tuple], tuple]:
    """A sort key for tuples: position i by `kinds[i]` (None: by value). Positions beyond `kinds` by value."""
    def k(t) -> tuple:
        return tuple(key(kinds[i] if i < len(kinds) else None, v) for i, v in enumerate(t))
    return k


def sort_tuples(items: Iterable, *kinds: str | None) -> list:
    """`sorted(items)` of the Turkish code for tuples, with canonical keys per position (`tuple_key`)."""
    return sorted(items, key=tuple_key(*kinds))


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


def sort_values(values: Iterable, kind: str | None) -> list:
    """Distinct values in canonical order (`sorted(set(values))` of the Turkish code)."""
    return sorted({v for v in values if v is not None and v == v}, key=lambda v: key(kind, v))


def sort_frame(df: pd.DataFrame, by: list, ascending=True) -> pd.DataFrame:
    """`df.sort_values(columns, ascending, kind="stable")` with canonical keys.

    `by`: column names, or (column, kind) pairs for the columns whose values need a canonical key; the
    other columns sort by their values."""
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


def counts(values, kind: str) -> pd.Series:
    """`values.value_counts().sort_index()` of the Turkish code: the counts with the labels in canonical
    order."""
    c = pd.Series(values).value_counts()
    return c.loc[sort_values(c.index, kind)]


def categorical(kind: str | None, values) -> pd.Categorical:
    """`values` (as text) as a categorical whose categories are the distinct values in canonical order
    (`pd.Categorical(values)` of the Turkish code)."""
    v = np.asarray(values).astype(str)
    if kind is None:
        return pd.Categorical(v)
    return pd.Categorical(v, categories=sort_values(pd.unique(v), kind))


def sql(kind: str, expr: str) -> str:
    """ORDER BY list sorting `expr` canonically (`retail_analytics.order.sql`)."""
    from retail_analytics import order
    return order.sql(kind, expr)
