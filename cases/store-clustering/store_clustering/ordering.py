"""Canonical order for the case: sorting ids, labels and feature columns like the Turkish edition.

The Turkish case sorts ids, labels and feature column names as text (`sorted`, `sort_index`,
`sort_values`, `pd.crosstab`, `np.unique`, `groupby`). Several of its numbers depend on that
order:

    - the feature columns: k-means and Ward run on the table with its columns sorted by name
      (floating-point sums of squared distances run in column order), the null silhouette draws
      one permutation per column in that order, the size curve sums the size sets in their
      sorted order, a rate block's row sum runs over its columns in their sorted order;
    - the one-hot columns of the new-store statics (region, climate, type) and the distances
      summed over them;
    - ties: the volume grade's order of equal revenues (by store id), the nearest neighbours'
      order at equal distance (by store id), the most distinctive features at equal z (by
      column name), the report's counts at equal size (by label), the purity's cluster at equal
      counts (by label, the crosstab's row order);
    - sklearn's AMI sums over the contingency table in the sorted order of the labels;
    - the row order of every table the report prints.

English ids, labels and column names sort differently (`ONL` before `S001`, Tops before
Outerwear, `fit` before `price_segment`, `mix` after `size`, High Street before Mall), so every
such sort goes through the keys below, which rank the English values in the order of their
Turkish ones. The keys hold English values only; `tests/test_ordering.py` proves each one
against the glossary (and the case's own Turkish names in `glossary/library.tsv`, kinds
`sc_*`).

Kinds: the shared keys (`retail_analytics.order`: store, product and option ids, category,
subcategory, line, price segment, store type, city), the labels below (`LABELS`), `feature`
(a feature column name, `feature_key`). A partition's labels (cluster numbers, regions, K3
cells, locations, hidden segments …) sort with `label_sort`, which recognises the kind from the
whole set of labels. A value without a kind sorts as text: its values sort the same way in both
editions (season codes, numbers, the grades A/B/C).
"""

from collections.abc import Iterable

import numpy as np
import pandas as pd
from retail_analytics import order

# Labels the shared keys do not know, in the order of their Turkish labels. Each tuple lists the
# English values in the order of the Turkish ones; `tests/test_ordering.py` proves it.
LABELS: dict[str, tuple[str, ...]] = {
    "region": ("Mediterranean", "Eastern Anatolia", "Aegean", "Southeastern Anatolia",
               "Black Sea", "Marmara", "Central Anatolia"),                          # values.tsv region
    "fit": ("oversized", "regular", "relaxed", "slim"),                              # values.tsv fit
    "size_set": ("Men's Alpha", "Men's Numeric", "Women's Alpha", "Women's Numeric", "One Size",
                 "Unisex Alpha", "Unisex Numeric"),                                  # values.tsv size_set
    # the location rule's labels (K4) and the case's climate classes (library.tsv sc_location):
    # karasal, metropol, sicak_sahil, soguk, ılıman
    "location": ("continental", "metro", "warm_coast", "cold", "temperate"),
    # the hidden store segments (library.tsv sc_segment): anadolu_aile, metropol_genc, metropol_premium,
    # online, outlet, sicak_sahil, soguk_iklim
    "segment": ("anatolian_family", "metro_young", "metro_premium", "online", "outlet", "warm_coast",
                "cold_climate"),
    # the generator's hidden climate axis (library.tsv sc_climate): ilıman, karasal, sicak_sahil, soguk
    "climate": ("temperate", "continental", "warm_coast", "cold"),
}

# Feature column names (`features`): `<block>/...`. Blocks in the order of their Turkish names
# (beden, beden_stoklu, karisim, karisim_stoklu, mevsim, mevsim_stoklu, olcek); the mix block's
# attributes in the order of theirs (alt_kategori, fiyat_segmenti, kalip); the scale block's
# columns in the order of theirs (log_gunluk_ciro, log_kapasite, log_metrekare). The line groups
# (Basic+NOS, Collection) and the size orders and months (digits) sort the same in both editions.
BLOCK_ORDER = ("size", "size_in_stock", "mix", "mix_in_stock", "season", "season_in_stock", "scale")
MIX_BLOCKS = ("mix", "mix_in_stock")
ATTRIBUTE_ORDER = ("subcategory", "price_segment", "fit")
SCALE_ORDER = ("log_daily_revenue", "log_capacity", "log_area_sqm")
SEPARATOR = "/"

# The label kinds `label_sort` recognises, in the order it tries them (a set of labels takes the
# first kind that knows every one of them). Only `warm_coast` is in two kinds (location and
# segment); a set holding it with another label of either kind is recognised by the other label.
LABEL_KINDS = ("region", "city", "store_type", "location", "segment", "climate", "size_set")
K3_SEPARATOR = "×"

KINDS = (*order.ID_KINDS, *order.LABELS, *LABELS, "feature")


def _rank(known: tuple[str, ...], v: str) -> tuple:
    return (known.index(v), v) if v in known else (len(known), v)


def _known(kind: str) -> tuple[str, ...]:
    return LABELS[kind] if kind in LABELS else order.LABELS[kind]


def feature_key(column) -> tuple:
    """Sort key of a feature column name: the Turkish name's place among the Turkish names. A part
    the keys do not know sorts after the known ones, by its text."""
    p = str(column).split(SEPARATOR)
    block = _rank(BLOCK_ORDER, p[0])
    if p[0] in MIX_BLOCKS and len(p) == 4:
        attribute = _rank(ATTRIBUTE_ORDER, p[2])
        value = key(p[2], p[3]) if p[2] in ATTRIBUTE_ORDER else (0, p[3])
        return (block, (p[1],), attribute, value)
    if p[0] == "scale" and len(p) == 2:
        return (block, _rank(SCALE_ORDER, p[1]))
    return (block, tuple(p[1:]))


def key(kind: str, value) -> tuple:
    """Sort key of one value of `kind` (an order.py kind, a `LABELS` kind or `feature`)."""
    if kind == "feature":
        return feature_key(value)
    v = str(value)
    if kind in LABELS:
        return _rank(LABELS[kind], v)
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
    """`df.sort_values(columns, ascending, kind="stable")` with canonical keys.

    `by`: column names, or (column, kind) pairs for the columns whose values need a canonical
    key; the other columns sort by their values."""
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


def sort_index(obj, kind: str):
    """A Series or DataFrame with its (single) index in canonical order (`sort_index()`)."""
    pos = np.argsort(rank(kind, pd.Series(obj.index)), kind="stable")
    return obj.iloc[pos]


def sort_columns(df: pd.DataFrame, kind: str = "feature") -> pd.DataFrame:
    """`df` with its columns in canonical order (`sort_index(axis=1)` / `df[sorted(df.columns)]`)."""
    return df[sorted(df.columns, key=lambda c: key(kind, c))]


# ---------------------------------------------------------------------------
# A partition's labels
# ---------------------------------------------------------------------------


def _is_int(v) -> bool:
    return isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_))


def label_kind(values: Iterable) -> str | None:
    """The kind of a set of labels: "int" (cluster numbers), a `LABEL_KINDS` kind, "k3" (region ×
    grades, `rules.region_grade`) or None (text: grades A/B/C, cluster numbers as text, labels no
    key knows)."""
    vs = [v for v in values if v is not None and v == v]
    if not vs:
        return None
    if all(_is_int(v) for v in vs):
        return "int"
    if not all(isinstance(v, str) for v in vs):
        return None
    for kind in LABEL_KINDS:
        if set(vs) <= set(_known(kind)):
            return kind
    if all(K3_SEPARATOR in v and v.rsplit(K3_SEPARATOR, 1)[0] in LABELS["region"] for v in vs):
        return "k3"
    return None


def label_key(kind: str | None, value) -> tuple:
    """Sort key of one label of a set whose kind `label_kind` recognised."""
    if kind == "int":
        return (int(value),)
    if kind == "k3":
        region, _, grades = str(value).rpartition(K3_SEPARATOR)
        return (_rank(LABELS["region"], region), grades)
    if kind is None:
        return (str(value),)
    return _rank(_known(kind), str(value))


def label_sort(values: Iterable) -> list:
    """A partition's distinct labels in canonical order (the Turkish `sorted(set(labels))`)."""
    distinct = list(dict.fromkeys(v for v in values if v is not None and v == v))
    kind = label_kind(distinct)
    return sorted(distinct, key=lambda v: label_key(kind, v))


def label_ranks(values: Iterable) -> dict:
    """label → its rank among the distinct labels in canonical order."""
    return {v: i for i, v in enumerate(label_sort(values))}


def codes(values) -> np.ndarray:
    """The labels as int64 codes in canonical order (sklearn's metrics then see the contingency
    table in the Turkish order of the labels)."""
    arr = np.asarray(values, dtype=object)
    r = label_ranks(pd.unique(arr))
    return np.fromiter((r[v] for v in arr), dtype=np.int64, count=len(arr))


def crosstab(rows, columns, row_name=None, column_name=None) -> pd.DataFrame:
    """`pd.crosstab` with its rows and columns in canonical label order."""
    r = pd.Series(np.asarray(rows), name=row_name)
    c = pd.Series(np.asarray(columns), name=column_name)
    t = pd.crosstab(r, c)
    return t.reindex(index=label_sort(t.index), columns=label_sort(t.columns))
