"""Canonical order for the case: sorting frames, indexes and keys like the Turkish edition.

A copy of the RPT case's `repeat_order/ordering.py` (it is a run module there and here,
so it is not shared). The Turkish case sorts ids and labels as text (`sort_values`,
`groupby`, `sorted`, `np.unique`, pandas categoricals). Some of its numbers depend on that
order: the row order of the learning table (LightGBM bins and bags rows by position),
floating-point sums over groups, ties in the apportioning and in the story's choice, and
the row order of every table the report prints. English ids and labels sort differently,
so every such sort here goes through the shared canonical keys (`retail_analytics.order`),
which rank English ids and labels in the Turkish order. This module adds what the case
needs on top:

    location     a shipment's source or destination: the DC first (Turkish `DEPO`
                 sorts before every store id), then store ids in canonical order
    store_name   "<city> <n>": the city in canonical order, then the text (the
                 Turkish names sort by their Turkish city name first); "Online" among
                 the cities as text

and helpers that apply the keys to pandas objects. A value without a kind is sorted as
text: its values sort the same way in both editions (season codes, numbers).
`tests/test_ordering.py` proves each key against the glossary.
"""

from collections.abc import Iterable

import numpy as np
import pandas as pd
from retail_analytics import order

DC = "DC"
_CITIES = order.LABELS["city"]
_DOTTED = ("Istanbul", "Izmir")          # İstanbul, İzmir in Turkish: after every ASCII name
# Labels the shared keys do not know, in the order of their Turkish labels (the option
# attributes and store fields the LightGBM forecaster reads as categories: a categorical's
# codes follow its sorted labels, and LightGBM bins categories by their codes). Each
# tuple lists the English values (glossary/values.tsv, domain in the comment) in the
# order of their Turkish values; `tests/test_ordering.py` proves it against the glossary.
LABELS: dict[str, tuple[str, ...]] = {
    "fit": ("oversized", "regular", "relaxed", "slim"),                              # fit
    "fabric": ("denim", "blend", "linen", "cotton", "viscose", "wool"),             # fabric
    "colour": ("Beige", "White", "Burgundy", "Ecru", "Grey Marl", "Khaki", "Terracotta",
               "Navy", "Blush", "Black", "Green", "Indigo"),                         # colour
    "pattern": ("printed", "plain", "checked", "striped", "floral"),                # pattern
    "gender": ("Men", "Women", "Unisex"),                                           # product_gender
    "region": ("Mediterranean", "Eastern Anatolia", "Aegean", "Southeastern Anatolia",
               "Black Sea", "Marmara", "Central Anatolia"),                          # region
    "size_set": ("Men's Alpha", "Men's Numeric", "Women's Alpha", "Women's Numeric", "One Size",
                 "Unisex Alpha", "Unisex Numeric"),                                  # size_set
}
KINDS = (*order.ID_KINDS, *order.LABELS, *LABELS, "location", "store_name")


def key(kind: str, value) -> tuple:
    """Sort key of one value of `kind` (an order.py kind, a `LABELS` kind, `location` or
    `store_name`). A label a tuple does not know sorts after the known ones, by its text."""
    v = str(value)
    if kind in LABELS:
        known = LABELS[kind]
        return (known.index(v), v) if v in known else (len(known), v)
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


def categorical(kind: str | None, values) -> pd.Categorical:
    """`values` (as text) as a categorical whose categories are the distinct values in
    canonical order (`pd.Categorical(values)` of the Turkish code, whose categories are its
    sorted labels). `kind` None: the categories sort as text (labels that sort the same in
    both editions, such as season types)."""
    v = np.asarray(values).astype(str)
    if kind is None:
        return pd.Categorical(v)
    return pd.Categorical(v, categories=sort_values(pd.unique(v), kind))


# ---------------------------------------------------------------------------
# Run names (the report sorts and breaks ties by run name)
# ---------------------------------------------------------------------------

# Every run name the case makes (the grid, the paths p1–p4, the calibration's simulation), in
# the order of their Turkish names (glossary/library.tsv kinds `ia_run`, `ia_arm`, `ia_block`):
# a list of runs sorted by `run_key` keeps the Turkish report's order. `tests/test_report.py`
# proves the tuple against the Turkish names of every grid, path and calibration run.
RUN_ORDER = (
    "uncertainty", "demo_lookalike_t15", "demo_lookalike_t30", "demo_equal_t15", "demo_equal_t30",
    "demo_forecast_t15", "demo_forecast_t30", "matched_lookalike", "matched_forecast",
    "cal_uncertainty_g0.5", "cal_uncertainty_g1", "cal_uncertainty_g2", "cal_lookalike_capped",
    "cal_lookalike_uncapped", "cal_forecast_capped", "cal_forecast_uncapped", "cluster_hidden", "cluster_k1", "cluster_k2", "cluster_k3",
    "cluster_ml", "lumoda", "lumoda_scheduled", "share_lookalike_capped",
    "share_lookalike_uncapped", "share_equal", "share_oracle", "share_forecast_capped",
    "share_forecast_uncapped", "fixed_lookalike", "fixed_equal", "fixed_oracle", "fixed_forecast",
    "hold_best_t00", "hold_best_t00_ros", "hold_best_t15", "hold_best_t15_ros", "hold_best_t30",
    "hold_best_t30_ros", "hold_best_t45", "hold_best_t45_ros", "hold_lumoda_t00",
    "hold_lumoda_t00_ros", "hold_lumoda_t15", "hold_lumoda_t15_ros", "hold_lumoda_t30",
    "hold_lumoda_t30_ros", "hold_lumoda_t45", "hold_lumoda_t45_ros", "p1_lookalike", "p1_equal",
    "p1_oracle", "p1_cluster_hidden", "p1_cluster_k3", "p1_cluster_ml", "p1_lumoda", "p1_forecast",
    "p2_lookalike", "p2_equal", "p2_oracle", "p2_cluster_hidden", "p2_cluster_k3", "p2_cluster_ml",
    "p2_lumoda", "p2_forecast", "p3_lookalike", "p3_equal", "p3_oracle", "p3_cluster_hidden",
    "p3_cluster_k3", "p3_cluster_ml", "p3_lumoda", "p3_forecast", "p4_lookalike", "p4_equal",
    "p4_oracle", "p4_cluster_hidden", "p4_cluster_k3", "p4_cluster_ml", "p4_lumoda", "p4_forecast",
)
_RUN_RANK = {n: i for i, n in enumerate(RUN_ORDER)}


def run_key(name: str) -> tuple:
    """Sort key of a run name: its rank in `RUN_ORDER` (the Turkish order); a name the tuple
    does not know sorts after the known ones, by its text."""
    n = str(name)
    return (_RUN_RANK.get(n, len(RUN_ORDER)), n)
