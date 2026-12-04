"""Turkish RPT output → English, through the glossary (tests only).

Names: the case's own names in `glossary/library.tsv` (kinds `rpt_column`, `rpt_key`,
`rpt_value`, `rpt_criterion`), then the shared library's (`column`, `key`), the hidden
truth (`hidden.tsv`) and the published columns (`columns.tsv`). Values by the column
they sit in: ids through `Glossary.id`, labels through `values.tsv`, supplier and store
names through `names.tsv` / the store-name template, the case's own values through
`library.tsv`. A categorical keeps its category order when its categories are renamed.
The formula symbols (x, D, L, Q1, W, B, p, c, ip, h …) are the same in both editions.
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
SYMBOLS = {"x", "D", "L", "Q1", "W", "B", "h", "n", "p", "c", "ip", "q"}

# English column → how its values translate
_IDS = {"store_id": "store_id", "product_id": "product_id", "option_id": "option_id",
        "promotion_id": "promotion_id", "supplier_id": "supplier_id", "order_id": "order_id",
        "model_code": "model_code"}
_VALUE_COLUMNS = {   # English column → (Turkish table, Turkish column) of its value rule
    "category": ("urun", "ust_kategori"), "subcategory": ("urun", "alt_kategori"), "line": ("urun", "line"),
    "season_code": ("urun", "sezon_kodu"), "model_name": ("urun", "model_adi"), "colour": ("urun", "renk"),
    "colour_code": ("urun", "renk_kodu"), "gender": ("urun", "cinsiyet"), "price_segment": ("urun", "fiyat_segmenti"),
    "brand": ("urun", "marka"), "size": ("urun", "beden"), "size_set": ("urun", "beden_seti"),
    "fabric": ("urun", "kumas"), "fit": ("urun", "kalip"), "pattern": ("urun", "desen"),
    "detail": ("urun", "detay"), "detail_area": ("urun", "detay_alani"),
    "country": ("tedarikci", "ulke"), "origin": ("tedarikci", "mense"), "specialism": ("tedarikci", "uzmanlik"),
    "supplier": ("tedarikci", "ad"), "supplier_name": ("tedarikci", "ad"),
    "city": ("magaza", "sehir"), "region": ("magaza", "bolge"), "type": ("magaza", "tip"),
    "store_type": ("magaza", "tip"),
}


def column(name_tr: str) -> str:
    """The English name of a Turkish column of the case."""
    if name_tr in SYMBOLS:
        return name_tr
    for mapping in (LIBRARY.get("rpt_column", {}), LIBRARY.get("column", {}), HIDDEN, PUBLISHED):
        if name_tr in mapping:
            return mapping[name_tr]
    raise KeyError(f"no English column for {name_tr!r}")


def key(name_tr: str) -> str:
    """The English name of a Turkish result-dictionary key of the case."""
    if name_tr in SYMBOLS:
        return name_tr
    for mapping in (LIBRARY.get("rpt_key", {}), LIBRARY.get("key", {}), HIDDEN, LIBRARY.get("rpt_column", {})):
        if name_tr in mapping:
            return mapping[name_tr]
    raise KeyError(f"no English key for {name_tr!r}")


def value(v: str) -> str:
    """A case value (arm, rule, method, slice …)."""
    return LIBRARY["rpt_value"][v]


def value_function(column_en: str):
    """The translator of the values of an English column (None: unchanged)."""
    if column_en in _IDS:
        kind = _IDS[column_en]
        return lambda v: G.id(kind, v)
    if column_en in ("name",):
        return G.store_name
    if column_en in _VALUE_COLUMNS:
        t, c = _VALUE_COLUMNS[column_en]
        return lambda v: G.value(t, c, v)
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


def frame(df: pd.DataFrame, columns=None, values=None) -> pd.DataFrame:
    """A Turkish case frame under English column names with English values.
    `columns`: name overrides; `values`: English column → value function overrides."""
    columns = columns or {}
    values = values or {}
    out = {}
    for c in df.columns:
        en = columns.get(c) or column(c)
        f = values.get(en, value_function(en))
        out[en] = series(df[c], f) if f is not None else df[c]
    return pd.DataFrame(out, index=df.index)


def index(idx: pd.Index, f) -> pd.Index:
    return pd.Index([f(v) for v in idx], name=idx.name)


def result(d):
    """A nested result dictionary with translated keys."""
    if isinstance(d, dict):
        return {key(k): result(v) for k, v in d.items()}
    return d


def first_difference(a, b) -> str:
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
    return f"{len(idx)} of {len(a)} differ; first at {i}: {a[i]!r} != {b[i]!r}"


def assert_frame_equal(en: pd.DataFrame, tr_translated: pd.DataFrame, what: str) -> None:
    """Exact equality: same columns, same rows in the same order, every value equal (NaN = NaN)."""
    assert list(en.columns) == list(tr_translated.columns), (
        f"{what}: columns {list(en.columns)} != {list(tr_translated.columns)}")
    assert len(en) == len(tr_translated), f"{what}: {len(en)} != {len(tr_translated)} rows"
    for c in en.columns:
        a, b = en[c], tr_translated[c]
        if isinstance(a.dtype, pd.CategoricalDtype) or isinstance(b.dtype, pd.CategoricalDtype):
            a, b = a.astype(object), b.astype(object)
        av, bv = a.to_numpy(), b.to_numpy()
        if av.dtype.kind in "fc" or bv.dtype.kind in "fc":
            ok = np.array_equal(av.astype(float), bv.astype(float), equal_nan=True)
        elif av.dtype.kind == "M" or bv.dtype.kind == "M":
            ok = pd.Series(av).equals(pd.Series(bv)) or np.array_equal(
                pd.to_datetime(pd.Series(av)).to_numpy(), pd.to_datetime(pd.Series(bv)).to_numpy())
        else:
            def norm(x):
                return ["<NA>" if (v is None or v is pd.NA or (isinstance(v, float) and v != v)) else v for v in x]
            ok = norm(av) == norm(bv)
        assert ok, f"{what}.{c}: {first_difference(av, bv)}"
