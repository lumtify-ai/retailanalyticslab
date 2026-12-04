"""Turkish library output → English, through the glossary (tests only).

Column names: `glossary/library.tsv` (kind column), then `hidden.tsv`, then
`columns.tsv`. Values by the English column they sit in: ids through `glossary.id`,
category labels through `values.tsv`, the library's own values through
`library.tsv` (kind value). A categorical keeps its category order when its
categories are renamed, so comparing the result with the English output also checks
that the English categories are in the Turkish order (the canonical order).
"""

import numpy as np
import pandas as pd
from retail_lab_data import glossary as gl

G = gl.load()

LIBRARY: dict[str, dict[str, str]] = {}
for _r in G.rows("library.tsv"):
    LIBRARY.setdefault(_r["kind"], {})[_r["name_tr"]] = _r["name_en"]
HIDDEN = {r["name_tr"]: r["name_en"] for r in G.rows("hidden.tsv")}
PUBLISHED = {c: en for (_, c), en in G.columns.items()}

IDS = {"store_id": "store_id", "product_id": "product_id", "option_id": "option_id",
       "promotion_id": "promotion_id"}
LABELS = {"line": "line", "category": "category", "subcategory": "subcategory",
          "price_segment": "price_segment", "store_type": "store_type", "city": "city",
          "season_code": "season_code"}
LIBRARY_VALUES = {"day_state", "channel", "cause", "label", "breakdown"}


def column(name_tr: str) -> str:
    for mapping in (LIBRARY["column"], HIDDEN, PUBLISHED):
        if name_tr in mapping:
            return mapping[name_tr]
    raise KeyError(f"no English column for {name_tr!r}")


def key(name_tr: str) -> str:
    """A result-dictionary key."""
    for mapping in (LIBRARY["key"], HIDDEN, LIBRARY["column"]):
        if name_tr in mapping:
            return mapping[name_tr]
    raise KeyError(f"no English key for {name_tr!r}")


def library_value(v: str) -> str:
    return LIBRARY["value"][v]


def value_function(column_en: str):
    """The translator of the values of an English column (None: values unchanged)."""
    if column_en in IDS:
        kind = IDS[column_en]
        return lambda v: v if v == "*" else G.id(kind, v)
    if column_en in LABELS:
        domain = LABELS[column_en]
        return lambda v: G.lookup(domain, v)
    if column_en in LIBRARY_VALUES:
        return library_value
    return None


def series(s: pd.Series, f) -> pd.Series:
    if isinstance(s.dtype, pd.CategoricalDtype):
        return s.cat.rename_categories([f(v) for v in s.cat.categories])
    if s.dtype == object or pd.api.types.is_string_dtype(s.dtype):
        values = s.to_numpy(dtype=object)
        known = {v: f(v) for v in pd.unique(values) if v is not None and v == v}
        return pd.Series([known.get(v, v) if v is not None and v == v else v for v in values],
                         index=s.index, dtype=s.dtype, name=s.name)
    return s


def frame(df: pd.DataFrame) -> pd.DataFrame:
    """A Turkish library frame under English column names with English values."""
    out = {}
    for c in df.columns:
        en = column(c)
        f = value_function(en)
        out[en] = series(df[c], f) if f is not None else df[c]
    return pd.DataFrame(out, index=df.index)


def mapping(d: dict, keys=None, values=None) -> dict:
    """A dictionary with translated keys (`keys(k)`) and values (`values(v)`)."""
    keys = keys or (lambda k: k)
    values = values or (lambda v: v)
    return {keys(k): values(v) for k, v in d.items()}


def result(d):
    """A nested result dictionary (metrics, summaries) with translated keys."""
    if isinstance(d, dict):
        return {key(k): result(v) for k, v in d.items()}
    return d


def first_difference(a: np.ndarray, b: np.ndarray) -> str:
    """A short report of where two arrays differ (for assertion messages)."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return f"shapes {a.shape} != {b.shape}"
    if a.dtype.kind == "f" or b.dtype.kind == "f":
        diff = ~((a == b) | (np.isnan(a.astype(float)) & np.isnan(b.astype(float))))
    else:
        diff = a != b
    idx = np.flatnonzero(diff)
    if not len(idx):
        return "equal"
    i = idx[0]
    out = f"{len(idx)} of {len(a)} differ; first at {i}: {a[i]!r} != {b[i]!r}"
    if a.dtype.kind == "f":
        x, y = a[idx].astype(np.float64), b[idx].astype(np.float64)
        rel = np.abs(x - y) / np.maximum(np.abs(x), 1e-300)
        out += f"; max relative difference {np.nanmax(rel):.3e}"
    return out
