"""Canonical order of the case's own labels.

The Turkish case sorts its labels as text. Ids and the shared labels (store, option,
SKU, line, category) sort through the shared keys (`retail_analytics.order`). The
labels below are the shared library's own values, which the shared keys do not know;
their English names sort differently from the Turkish ones (`kisa < uzun` but
`long < short`; `diger < hit` but `hit < other`; `magaza < online` but
`online < store`). Each tuple lists the English values in the order of their Turkish
names, so every table the report prints keeps the Turkish edition's row order.
`tests/test_ordering.py` proves each tuple against the glossary.

A value a tuple does not know sorts after the known ones, by its text.
"""

from collections.abc import Iterable

import pandas as pd
from retail_analytics import order

# Channels in the order of their Turkish names (magaza, online).
CHANNELS = ("store", "online")
# Breakdown values (`evaluate.breakdowns`) in the order of their Turkish names; `line`
# goes through the shared key.
BREAKDOWN_VALUES = {
    "day_state": ("out_of_stock", "in_stock", "sold_out"),     # bos, stoklu, tukenen
    "duration": ("short", "long"),                             # kisa, uzun
    "hit": ("other", "hit"),                                   # diger, hit
    "channel": CHANNELS,                                       # magaza, online
}


def _rank(known: tuple[str, ...], v: str) -> tuple:
    return (known.index(v), v) if v in known else (len(known), v)


def labels(values: Iterable, known: tuple[str, ...]) -> list[str]:
    """Distinct `values` (as text) in the order of `known`, unknown ones after, by text."""
    return sorted({str(v) for v in values}, key=lambda v: _rank(known, v))


def breakdown_values(breakdown: str, values: Iterable) -> list[str]:
    """The values of one breakdown in the Turkish report's order."""
    if breakdown == "line":
        return [str(v) for v in order.sort("line", (str(v) for v in values))]
    return labels(values, BREAKDOWN_VALUES.get(breakdown, ()))


def channels(values: Iterable) -> list[str]:
    """Channels in the Turkish order (store, then online)."""
    return labels(values, CHANNELS)


def lines(values: Iterable, first: tuple[str, ...]) -> list[str]:
    """The lines in `values`: those in `first` in that order, then the rest in the
    canonical line order."""
    present = {str(v) for v in values}
    head = [h for h in first if h in present]
    return head + [str(v) for v in order.sort("line", present - set(head))]


def by_year_channel(df: pd.DataFrame, year: str = "year", channel: str = "channel") -> pd.DataFrame:
    """`df` sorted by (year, channel in the Turkish order), as a pandas outer merge sorts
    the Turkish keys; a new range index."""
    rank = df[channel].astype(str).map(lambda v: _rank(CHANNELS, v)[0])
    out = df.assign(_rank=rank.to_numpy()).sort_values([year, "_rank", channel], kind="stable")
    return out.drop(columns="_rank").reset_index(drop=True)
