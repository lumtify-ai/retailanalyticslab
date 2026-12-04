"""Canonical order of the case's frames: every sort and every group order goes through here.

The Turkish edition sorts and groups ids as text (or, where the column came from a
DuckDB ENUM, by the ENUM's code, which is the same text order). English ids sort
differently: colour codes (`MDL0544-IND` sorts before `MDL0544-YSL` in Turkish; in
English they are `MDL0544-IND` and `MDL0544-GRN`, which sort the other way as text),
sizes inside a SKU id, and the online store (`ONL` sorts after `M084` but before
`S001`). Several numbers depend on that order:

    - the greedy solver breaks ties in `w` by (donor, receiver, option_id);
    - the MIP model's variables, constraints and therefore CBC's path follow the
      candidate rows and the group order (a plan stopped at the node limit depends
      on them);
    - floating-point sums run in row order (net gain, loss tables, recovered units);
    - the story's side roles break ties by store and option id.

The keys come from the shared library (`retail_analytics.order`): they put English
ids in the Turkish edition's order, and `cases/shared/tests/test_order.py` proves it
against the glossary. Columns that hold a store id (`store_id`, `donor`, `receiver`)
take the store key; `option_id` and `product_id` take theirs; every other column
sorts by its value.
"""

from collections.abc import Iterable, Sequence

import pandas as pd
from retail_analytics import order

# Columns of this case that hold an id, and the kind of id they hold.
KINDS = {"store_id": "store_id", "donor": "store_id", "receiver": "store_id",
         "option_id": "option_id", "product_id": "product_id"}


def _rank(s: pd.Series) -> pd.Series:
    """`sort_values` key: id columns become their rank in canonical order."""
    kind = KINDS.get(s.name)
    if kind is None:
        return s
    plain = s.astype(object)
    rank = {v: i for i, v in enumerate(order.sort(kind, plain.unique()))}
    return plain.map(rank)


def sort(df: pd.DataFrame, by: str | Sequence[str],
         ascending: bool | Sequence[bool] = True) -> pd.DataFrame:
    """`df` sorted by `by` (stable), ids in canonical order."""
    return df.sort_values(by, ascending=ascending, key=_rank, kind="mergesort")


def key(column: str, value):
    """Sort key of one value of `column` (ids canonical, anything else as is)."""
    kind = KINDS.get(column)
    return order.key(kind, value) if kind else value


def row_key(columns: Sequence[str], values) -> tuple:
    """Sort key of a tuple of values of `columns`."""
    if isinstance(columns, str):
        return (key(columns, values),)
    return tuple(key(c, v) for c, v in zip(columns, values))


def groups(df: pd.DataFrame, by: str | Sequence[str]) -> list[tuple]:
    """`(key, group)` pairs of `df.groupby(by)` in canonical key order; observed groups
    only, rows of each group in their original order."""
    pairs = list(df.groupby(by if isinstance(by, str) else list(by), sort=False,
                            observed=True))
    if isinstance(by, str):
        pairs = [(k[0] if isinstance(k, tuple) else k, g) for k, g in pairs]
    return sorted(pairs, key=lambda kv: row_key(by, kv[0]))


def sorted_ids(column: str, values: Iterable) -> list:
    """Distinct values of an id column in canonical order."""
    return sorted(set(values), key=lambda v: key(column, v))
