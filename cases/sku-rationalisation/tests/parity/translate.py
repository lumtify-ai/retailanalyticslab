"""Turkish SKU rationalisation output → English, through the glossary (tests only; the helper of
cases/broken-sizes/tests/parity/translate.py with this case's names).

Names: the case's own names (kinds `sr_*`, `measure`) in `glossary/library.tsv` (and, while the port is being
written, the staged rows of `cases/sku-rationalisation/glossary_rows.tsv`), then the shared library's and the
cases it builds on, the hidden truth (`hidden.tsv`), the published columns (`columns.tsv`) and the published
tables. Values by the column they sit in: ids through `Glossary.id`, labels through `values.tsv`. Run names
through `run_name` (`kural_AW24` → `rule_AW24`, `y2_kahin_talep_SS25` → `p2_oracle_demand_SS25`,
`y3_kural_d05_AW24` → `p3_rule_d05_AW24`, `y4_lumoda` → `p4_lumoda`).

JSON outputs are compared generically (`compare_json`): the two trees are walked side by side in their
insertion order (the code writes both in the same order); a Turkish key must translate to the English key at
the same place (through any kind of the library, the hidden truth, the published columns or tables), or, for a
key that is data (a run name, an option id, a date), carry the same digits; every number is equal exactly
(NaN = NaN); every string carries the same digits in the same order (ids, dates, run names), and a string without digits
is its glossary name, label or run name (an option's display name, a row's `name`, comes from each edition's
published product table and is tied to the row by its option id: there the digits are compared, as for ids).
Keys that are
identities rather than numbers (run keys, code digests, source identities, file fingerprints) or timings and
sizes of a run are skipped.
"""

import csv
import re
from pathlib import Path

import numpy as np
import pandas as pd
from retail_lab_data import glossary as gl

G = gl.load()
STAGED = Path(__file__).resolve().parents[2] / "glossary_rows.tsv"

LIBRARY: dict[str, dict[str, str]] = {}
for _r in G.rows("library.tsv"):
    LIBRARY.setdefault(_r["kind"], {})[_r["name_tr"]] = _r["name_en"]
if STAGED.is_file():
    with STAGED.open(encoding="utf-8", newline="") as _f:
        for _r in csv.DictReader(_f, delimiter="\t"):
            LIBRARY.setdefault(_r["kind"], {})[_r["name_tr"]] = _r["name_en"]
HIDDEN = {r["name_tr"]: r["name_en"] for r in G.rows("hidden.tsv")}
PUBLISHED = {c: en for (_, c), en in G.columns.items()}
TABLES = dict(G.tables)

# Kinds searched for a column name (first match wins; `names` gives every candidate for the generic JSON walk)
_COLUMN_KINDS = ("sr_column", "sr_key", "column", "ia_column", "md_column", "rpt_column")

# Turkish keys whose values are identities, timings or sizes, not numbers of the case
SKIPPED_KEYS = frozenset({
    "anahtar", "lumoda_anahtar", "lumoda_anahtari", "olcum_kodu", "karar_kodu", "kod", "surum", "kaynak_kimligi",
    "motor_sn", "kosu_sn", "tepe_bellek_gb", "surec_tepe_gb", "tepe_gb", "sn", "olcum_sn", "karar_sn", "zaman",
    "onbellekten", "kosu_mb", "bos_disk_gb", "kaynak", "sure_sn",
})
# Their English twins (spelled out: a Turkish key's every English name would also skip unrelated keys)
SKIPPED_EN = frozenset({
    "key", "lumoda_key", "measure_code", "decision_code", "code", "version", "source_identity",
    "engine_seconds", "run_seconds", "peak_memory_gb", "process_peak_gb", "peak_gb", "seconds", "measure_seconds",
    "decision_seconds", "time", "from_cache", "run_mb", "free_disk_gb", "source",
})

ARMS = {"kural": "rule", "kural_d05": "rule_d05", "kural_d20": "rule_d20", "model": "model",
        "kahin_talep": "oracle_demand", "kahin_pay": "oracle_share", "lumoda": "lumoda"}
_RUN = re.compile(r"^(?:y(\d+)_)?(kural_d05|kural_d20|kural|model|kahin_talep|kahin_pay|lumoda)"
                  r"(?:_((?:AW|SS)\d{2}))?$")


def run_name(name_tr: str) -> str:
    """The English name of a Turkish run (module note)."""
    m = _RUN.match(name_tr)
    if m is None:
        raise KeyError(f"not a run name: {name_tr!r}")
    path, arm, season = m.groups()
    return "_".join(([f"p{path}"] if path else []) + [ARMS[arm]] + ([season] if season else []))


def column(name_tr: str) -> str:
    """The English name of a Turkish column of the case."""
    for kind in _COLUMN_KINDS:
        if name_tr in LIBRARY.get(kind, {}):
            return LIBRARY[kind][name_tr]
    for mapping in (HIDDEN, PUBLISHED):
        if name_tr in mapping:
            return mapping[name_tr]
    raise KeyError(f"no English column for {name_tr!r}")


def names(name_tr: str) -> set[str]:
    """Every English name the library, the hidden truth, the published columns and tables give a Turkish name
    (a name the same in both editions included)."""
    out = {name_tr}
    for mapping in LIBRARY.values():
        if name_tr in mapping:
            out.add(mapping[name_tr])
    for mapping in (HIDDEN, PUBLISHED, TABLES):
        if name_tr in mapping:
            out.add(mapping[name_tr])
    return out


# English column → how its values translate
_IDS = {"store_id": "store_id", "product_id": "product_id", "option_id": "option_id",
        "promotion_id": "promotion_id", "supplier_id": "supplier_id", "order_id": "order_id",
        "model_code": "model_code", "pack_id": "pack_id"}
_VALUE_COLUMNS = {   # English column → (Turkish table, Turkish column) of its value rule
    "category": ("urun", "ust_kategori"), "subcategory": ("urun", "alt_kategori"), "line": ("urun", "line"),
    "season_code": ("urun", "sezon_kodu"), "model_name": ("urun", "model_adi"), "colour": ("urun", "renk"),
    "colour_code": ("urun", "renk_kodu"), "gender": ("urun", "cinsiyet"), "price_segment": ("urun", "fiyat_segmenti"),
    "brand": ("urun", "marka"), "size": ("urun", "beden"), "size_set": ("urun", "beden_seti"),
    "city": ("magaza", "sehir"), "region": ("magaza", "bolge"), "type": ("magaza", "tip"),
}


def value_function(column_en: str):
    """The translator of the values of an English column (None: unchanged)."""
    if column_en in _IDS:
        kind = _IDS[column_en]
        return lambda v: G.id(kind, v)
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
        if av.dtype.kind in "fcbiu" and bv.dtype.kind in "fcbiu":
            ok = np.array_equal(av.astype(float), bv.astype(float), equal_nan=True)
        elif av.dtype.kind == "M" or bv.dtype.kind == "M":
            ok = np.array_equal(pd.to_datetime(pd.Series(av)).to_numpy(), pd.to_datetime(pd.Series(bv)).to_numpy())
        else:
            def norm(x):
                return ["<NA>" if (v is None or v is pd.NA or (isinstance(v, float) and v != v)) else v for v in x]
            ok = norm(av) == norm(bv)
        assert ok, f"{what}.{c}: {first_difference(av, bv)}"


# ---------------------------------------------------------------------------
# Generic JSON comparison
# ---------------------------------------------------------------------------

_DIGITS = re.compile(r"\d+")


def digits(text: str) -> list[str]:
    return _DIGITS.findall(str(text))


def _number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


_HEX = re.compile(r"_?[0-9a-f]{12,}")


def _labels(v: str) -> set[str]:
    return {m[v] for m in G.domains.values() if v in m}


DUCKDB_TOLERANCE = 1e-6


def close(a: float, b: float) -> bool:
    """Equal to a millionth (of a lira, or relative 1e-12 of a large sum): the tolerance of the sums proven
    non-deterministic in the Turkish code itself (`tests/test_parity.py`)."""
    return abs(a - b) <= max(DUCKDB_TOLERANCE, 1e-12 * max(abs(a), abs(b)))


def _english_keys(kt: str) -> set[str]:
    """The English keys a Turkish key may be: its glossary names, its label, its run name."""
    out = names(kt) | _labels(kt)
    try:
        out.add(run_name(kt))
    except KeyError:
        pass
    return out


def _same_word(en: str, tr: str) -> bool:
    """A string without digits: the same, a glossary name or label, or a run name."""
    return en == tr or en in _english_keys(tr)


def compare_json(en, tr, where: str = "", problems: list | None = None,
                 skipped: frozenset = SKIPPED_KEYS, skipped_en: frozenset = SKIPPED_EN, keyed: bool = False,
                 tolerance=None) -> list:
    """The differences between an English JSON tree and the Turkish one (module note). A key that is a label
    (`values.tsv`) must be its English label; a key without digits must be a glossary name; a run folder or a
    content identity inside a string (12+ hex digits) is dropped before the digits are compared. `keyed`: the
    files were written with sorted keys (the orders of the two languages differ), so each Turkish key is matched
    to its English key by name, not by place. `tolerance(where)`: True where a number may differ by
    `DUCKDB_TOLERANCE` (`close`). Returns the list of problems (empty: equal)."""
    problems = [] if problems is None else problems
    if isinstance(tr, dict):
        if not isinstance(en, dict):
            problems.append(f"{where}: {type(en).__name__} != dict")
            return problems
        tr_keys = [k for k in tr if k not in skipped]
        en_keys = [k for k in en if k not in skipped_en]
        if len(en_keys) != len(tr_keys):
            problems.append(f"{where}: keys {en_keys} != {tr_keys}")
            return problems
        if keyed:
            matched = []
            for kt in tr_keys:
                found = [k for k in en_keys if k in _english_keys(kt)]
                if len(found) != 1:
                    problems.append(f"{where}: key {kt!r} has {len(found)} English keys among {en_keys}")
                    return problems
                matched.append(found[0])
            pairs = list(zip(matched, tr_keys))
        else:
            pairs = list(zip(en_keys, tr_keys))
        for ke, kt in pairs:
            candidates = _english_keys(kt)
            if ke not in candidates and (_labels(kt) or digits(ke) != digits(kt) or not digits(kt)):
                problems.append(f"{where}: key {ke!r} is not the English of {kt!r} ({sorted(candidates)})")
            compare_json(en[ke], tr[kt], f"{where}.{ke}", problems, skipped, skipped_en, keyed, tolerance)
    elif isinstance(tr, list):
        if not isinstance(en, list) or len(en) != len(tr):
            problems.append(f"{where}: list of {len(en) if isinstance(en, list) else en!r} != {len(tr)}")
            return problems
        for i, (a, b) in enumerate(zip(en, tr)):
            compare_json(a, b, f"{where}[{i}]", problems, skipped, skipped_en, keyed, tolerance)
    elif isinstance(tr, bool) or tr is None:
        if en is not tr and en != tr:
            problems.append(f"{where}: {en!r} != {tr!r}")
    elif _number(tr):
        nan = isinstance(tr, float) and tr != tr
        ok = _number(en) and (en == tr or (nan and isinstance(en, float) and en != en))
        if not ok and _number(en) and tolerance is not None and tolerance(where) and close(en, tr):
            ok = True
        if not ok:
            problems.append(f"{where}: {en!r} != {tr!r}")
    elif isinstance(tr, str):
        if not isinstance(en, str) or digits(_HEX.sub("", en)) != digits(_HEX.sub("", tr)):
            problems.append(f"{where}: {en!r} and {tr!r} carry different digits")
        elif not digits(tr) and not where.endswith(".name") and not _same_word(en, tr):
            problems.append(f"{where}: {en!r} is not the English of {tr!r}")
    else:
        problems.append(f"{where}: unexpected type {type(tr).__name__}")
    return problems


def count_numbers(tree) -> int:
    """The number of numeric leaves of a JSON tree (a check that a comparison saw data)."""
    if isinstance(tree, dict):
        return sum(count_numbers(v) for v in tree.values())
    if isinstance(tree, list):
        return sum(count_numbers(v) for v in tree)
    return int(_number(tree))
