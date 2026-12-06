"""Canonical order for the case: sorting ids and labels like the Turkish edition.

The Turkish case sorts ids and labels as text (`sort_values`, `sorted`, `groupby`, SQL `order by`). Some of
its numbers depend on that order:

    source           the candidates and the history come sorted by option id, the day states and daily
                     sales by (day, store, option): the margin's and the demand ratio's float sums run in
                     that row order
    demand_transfer  the panel's stores, groups and segments, the (store, option) pairs and the option
                     codes follow the sorted ids and labels: the lost-demand sums, the placebo sample and
                     the event table's row order depend on them; the share table lists subcategories in
                     sorted order
    rule             equal planned units break by option id
    model, referee   the margin table and the multiplier map are listed by sorted labels and option ids
    metrics          the leftover's float sum runs over SKUs in sorted order; the transfer error lists
                     subcategories in sorted order
    story            the neighbours' margin sums run over options in sorted order; candidate ties break
                     by option id
    game, report     the cost table lists arms by their sorted labels; the run lists by sorted run names

English ids and labels sort differently (colour codes inside option and product ids, category labels,
arm names), so every such sort goes through the shared canonical keys (`retail_analytics.order`), which
rank English ids and labels in the Turkish order. This module adds the arms (a tuple in the order of the
Turkish arm names, proven against the glossary) and run names, and helpers that apply the keys to pandas
objects and SQL. A value without a kind is sorted as text: its values sort the same way in both editions
(season codes, numbers, dates). `tests/test_ordering.py` proves each key.

It is a decision module (`source`, `rule`, `demand_transfer`, `model` import it).
"""

import re
from collections.abc import Iterable

import numpy as np
import pandas as pd
from retail_analytics import order

# Labels the shared keys do not know, in the order of their Turkish labels (glossary/library.tsv, kind
# `sr_value`); `tests/test_ordering.py` proves each tuple against the glossary.
LABELS: dict[str, tuple[str, ...]] = {
    "arm": ("oracle_share", "oracle_demand", "rule", "lumoda", "model"),   # kahin_pay, kahin_talep, kural, …
}
KINDS = (*order.ID_KINDS, *order.LABELS, *LABELS, "run")

_RUN = re.compile(r"^(?:p(\d+)_)?(oracle_share|oracle_demand|rule|lumoda|model)(.*)$")


def key(kind: str, value) -> tuple:
    """Sort key of one value of `kind` (an order.py kind, a `LABELS` kind or `run`). A label a tuple does
    not know sorts after the known ones, by its text."""
    v = str(value)
    if kind == "run":
        return _run_key(v)
    if kind in LABELS:
        known = LABELS[kind]
        return (known.index(v), v) if v in known else (len(known), v)
    return order.key(kind, v)


def _run_key(v: str) -> tuple:
    """A run name (`lumoda`, `rule_d05_AW24`, `p2_oracle_share_SS25`, an arm label such as `rule_d20`) in
    the order of its Turkish name (`kural_d05_AW24`, `y2_kahin_pay_SS25`): the path-0 names first (no
    prefix sorts before `y`), then by path, by arm, by the rest of the name as text (the same text in both
    editions)."""
    m = _RUN.match(v)
    if m is None:
        return (2, 0, len(LABELS["arm"]), v)
    path, arm, rest = m.groups()
    return (0 if path is None else 1, int(path or 0), LABELS["arm"].index(arm), rest)


def sort_values(values: Iterable, kind: str) -> list:
    """Distinct values in canonical order (`sorted(set(values))` of the Turkish code)."""
    return sorted({v for v in values if v is not None and v == v}, key=lambda v: key(kind, v))


def ranks(kind: str, values: Iterable) -> dict:
    """value → its rank in canonical order (distinct values; None and NaN dropped)."""
    return {v: i for i, v in enumerate(sort_values(values, kind))}


def rank(kind: str, values) -> np.ndarray:
    """Canonical rank of each value (int64; missing values rank last). A categorical ranks its categories
    once and maps the codes."""
    s = pd.Series(values) if not isinstance(values, pd.Series) else values
    if isinstance(s.dtype, pd.CategoricalDtype):
        cats = s.cat.categories.astype(object)
        r = ranks(kind, cats)
        last = len(r)
        by_code = np.array([r.get(c, last) for c in cats] + [last], dtype=np.int64)
        codes = s.cat.codes.to_numpy()
        return by_code[np.where(codes < 0, len(cats), codes)]
    arr = s.to_numpy(object)
    r = ranks(kind, pd.unique(arr))
    last = len(r)
    return np.fromiter((r.get(v, last) for v in arr), dtype=np.int64, count=len(arr))


def sort_frame(df: pd.DataFrame, by: list, ascending=True, kind: str | None = None) -> pd.DataFrame:
    """`df.sort_values(columns, ascending, kind)` with canonical keys (the pandas default sort, quicksort
    on a single column and lexsort on several, as the Turkish `sort_values`).

    `by`: column names, or (column, kind) pairs for the columns whose values need a canonical key; the
    other columns sort by their values."""
    cols, keys = [], {}
    for b in by:
        c, k = (b, None) if isinstance(b, str) else b
        cols.append(c)
        if k is not None:
            keys[c] = k
    sort_kind = {} if kind is None else {"kind": kind}
    if not keys:
        return df.sort_values(cols, ascending=ascending, **sort_kind)

    def f(s: pd.Series) -> pd.Series:
        if s.name in keys:
            return pd.Series(rank(keys[s.name], s), index=s.index)
        return s

    return df.sort_values(cols, ascending=ascending, key=f, **sort_kind)


def sorted_dict(d: dict, kind: str) -> dict:
    """`dict(sorted(d.items()))` of the Turkish code with canonical keys."""
    return {k: d[k] for k in sorted(d, key=lambda k: key(kind, k))}


def sql(kind: str, expr: str) -> str:
    """ORDER BY list (comma-separated SQL expressions) sorting `expr` canonically."""
    if kind in LABELS:
        values = "[" + ", ".join(f"'{v}'" for v in LABELS[kind]) + "]"
        return f"coalesce(list_position({values}, {expr}), {len(LABELS[kind]) + 1}), {expr}"
    return order.sql(kind, expr)
