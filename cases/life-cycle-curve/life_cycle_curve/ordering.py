"""Canonical order for the case: sorting ids and labels like the Turkish edition.

The Turkish case sorts ids and labels as text (`sorted`, `groupby(sort=True)`, SQL `order by`). Some of
its numbers and outputs depend on that order:

    records    the cells are numbered over the stores in sorted id order (`hucre` = store rank × product
               count + product rank; the products come in Markdown calendar's canonical order)
    curve      the curve table's rows follow the sorted subcategory and category labels (they enter the
               learnt object's content identity, so the run key); E2b's and the ablations' coefficient
               dicts are filled in label order and written to `game.json`
    referee    the oracle curve's rows follow the sorted labels
    metrics    the (subcategory, category, wave) groups are visited in sorted label order: the WAPE and
               the pooled ratios are float sums in that order; the `sub` dicts are in label order
    analysis   the subcategory breakdown is in label order
    story      the scene chart is grouped by sorted option and store ids; the candidates break ties by
               option and store id
    report     the subcategory tables list the labels in sorted order

English ids and labels sort differently, so every such sort goes through the shared canonical keys
(`retail_analytics.order`, via Markdown calendar's `ordering`), which rank English ids and labels in the
Turkish order. A value without a kind is sorted as text: its values sort the same way in both editions
(season codes, numbers). `tests/test_ordering.py` proves each use.

`LEVEL_KINDS` maps a life-cycle level (a column of the records) to its kind.
"""

from markdown_calendar.ordering import KINDS, LABELS, key, rank, ranks, sort_frame, sort_values, sql

__all__ = ["KINDS", "LABELS", "LEVEL_KINDS", "key", "level_key", "rank", "ranks", "sort_frame",
           "sort_values", "sql"]

LEVEL_KINDS = {"subcategory": "subcategory", "category": "category", "line": "line"}


def level_key(level: str, value) -> tuple:
    """The sort key of a group label of a life-cycle level (`subcategory`, `category`, `line`)."""
    return key(LEVEL_KINDS[level], value)
