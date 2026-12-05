"""Turkish life-cycle curve output → English, through the glossary (tests only; the helper of
cases/markdown-calendar/tests/parity/translate.py with this case's names).

Names: the case's own names in `glossary/library.tsv` (kinds `lc_*`, `measure`), then the
cases it builds on (`md_*`, `ia_*`, `rpt_*`) and the shared library's (`column`, `key`,
`value`), the hidden truth (`hidden.tsv`) and the published columns (`columns.tsv`). Values
by the column they sit in: ids through `Glossary.id`, labels through `values.tsv`. Run names
through `run_name` (`kal_kural_a060_AW23` → `cal_rule_a060_AW23`, `y2_E2a_opt_SS25` →
`p2_E2a_opt_SS25`, `y1_kural_AW24` → `p1_rule_AW24`); curve arm labels through `curve_arm`
(`E2a_d4_e200` → `E2a_b4_t200`, `E2b_fark` → `E2b_diff`).

JSON outputs are compared generically (`compare_json`): the two trees are walked side by
side in their insertion order (the code writes both in the same order); a Turkish key
must translate to the English key at the same place (through any kind of the library,
the hidden truth or the published columns), or, for a key that is data (a run name, an
option id, a date), carry the same digits; every number is equal exactly (NaN = NaN);
every string carries the same digits in the same order (ids, dates, run names). Keys
that are identities rather than numbers (run keys, code digests, source and learning
identities, file fingerprints) or timings of a run (a rerun never repeats its seconds)
are skipped.
"""

import re

import numpy as np
import pandas as pd
from retail_lab_data import glossary as gl

G = gl.load()

LIBRARY: dict[str, dict[str, str]] = {}
for _r in G.rows("library.tsv"):
    LIBRARY.setdefault(_r["kind"], {})[_r["name_tr"]] = _r["name_en"]
HIDDEN = {r["name_tr"]: r["name_en"] for r in G.rows("hidden.tsv")}
PUBLISHED = {c: en for (_, c), en in G.columns.items()}

# Kinds searched for a column name (first match wins; `names` gives every candidate for
# the generic JSON walk)
_COLUMN_KINDS = ("lc_column", "md_column", "md_key", "column", "ia_column", "rpt_column")

# Turkish keys whose values are identities or timings, not numbers of the case
SKIPPED_KEYS = frozenset({
    "anahtar", "lumoda_anahtar", "olcum_kodu", "kimlik", "kod", "surum", "motor_sn", "kosu_sn",
    "tepe_bellek_gb", "surec_tepe_gb", "tepe_gb", "sn", "olcum_sn", "zaman", "onbellekten", "kaynak",
    "kahin_girdisi", "ogrenilen", "egri_kimlik",
})

# Run names: a calibration prefix or a path prefix, a curve arm, a decision arm, a calibration value, a season
_RUN = re.compile(r"^(?:(kal)_|y(\d+)_)?(?:(E\d\w*?)_)?(.+?)(?:_(a\d{3}|\d{2}))?(?:_((?:AW|SS)\d{2}))?$")
_SWEEP = re.compile(r"^E2a_d(\d+)_e(\d+)$")
_ABLATIONS = {"E2b_fark": "E2b_diff", "E2b_duzey": "E2b_level"}


def curve_arm(name_tr: str) -> str:
    """A curve arm's label in English: the main arms as they are, the sweep cells and the ablations renamed."""
    m = _SWEEP.match(name_tr)
    if m:
        return f"E2a_b{m.group(1)}_t{m.group(2)}"
    return _ABLATIONS.get(name_tr, name_tr)


def run_name(name_tr: str) -> str:
    """The English name of a Turkish run (module note)."""
    m = _RUN.match(name_tr)
    cal, path, curve, arm, value, season = m.groups()
    arm_en = LIBRARY["md_value"][arm]
    parts = (["cal"] if cal else []) + ([f"p{path}"] if path else []) + ([curve_arm(curve)] if curve else [])
    parts += [arm_en]
    parts += [value] if value else []
    parts += [season] if season else []
    return "_".join(parts)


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
    """Every English name the library, the hidden truth and the published columns give a
    Turkish name (a name the same in both editions included)."""
    out = {name_tr}
    for mapping in LIBRARY.values():
        if name_tr in mapping:
            out.add(mapping[name_tr])
    for mapping in (HIDDEN, PUBLISHED):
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
    "store_type": ("magaza", "tip"),
}


def value_function(column_en: str):
    """The translator of the values of an English column (None: unchanged)."""
    if column_en in _IDS:
        kind = _IDS[column_en]
        return lambda v: G.id(kind, v)
    if column_en == "name":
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


def label(v_tr: str) -> str:
    """A Turkish category label (store type, category, line, size set, …) in English: the
    one English value `values.tsv` gives it in any domain."""
    found = {m[v_tr] for m in G.domains.values() if v_tr in m}
    if len(found) != 1:
        raise KeyError(f"no single English label for {v_tr!r}: {found}")
    return found.pop()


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


# ---------------------------------------------------------------------------
# Generic JSON comparison
# ---------------------------------------------------------------------------

_DIGITS = re.compile(r"\d+")


def digits(text: str) -> list[str]:
    return _DIGITS.findall(str(text))


def _number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


# The English twins of SKIPPED_KEYS (spelled out: a Turkish key's every English name would also skip
# unrelated keys, `kimlik` → `store` in another case's kind)
SKIPPED_EN = frozenset({
    "key", "lumoda_key", "measure_code", "identity", "code", "version", "engine_seconds", "run_seconds",
    "peak_memory_gb", "process_peak_gb", "peak_gb", "seconds", "measure_seconds", "time", "from_cache", "source",
    "oracle_input", "learnt", "curve_identity",
})

# Numbers summed by DuckDB's parallel hash aggregation (`group by` over the sales or the supply): the
# order of the additions, so the last bits, change from run to run in either edition (the same code in
# both). Compared to a millionth of a lira (or a relative 1e-12) instead of exactly; everything else is
# exact.
DUCKDB_SUMS = re.compile(r"(revenue_gap_\w+|revenue_non_test_lumoda|supply_cost"
                         r"|side_effects\.\w+\.(?:median|path_gaps\.\d+))$")
_HEX = re.compile(r"_?[0-9a-f]{12,}")

# The exposure table's float sums are DuckDB `group by` sums too (`exposure._QUERY`: Σ w·out-of-stock,
# Σ w·days over float sibling weights), so its last bit changes from run to run in either edition
# (`parity/exposure_repeat.py` measures it: five repeats of the English code on SMALL gave 56–136 differing
# exposure rows per season, E2b curves differing up to a relative 2.5e-15, and 73–77 clipped links). The arms
# that take exposure as a **continuous** variable — `E2b` and its two ablations `E2b_diff`, `E2b_level` —
# inherit the wobble: their curves, their accuracy numbers, their `curve_info` and the `opt` runs fed with
# them. Those values are compared to a relative `EXPOSURE_RTOL` (the largest gap seen against the Turkish
# SMALL run was 1.8e-13, after the accuracy numbers amplify the curve's 1e-15); the count of links the E2b
# regression clips at its bound (`clipped_links`) moves when a link sits on the bound, and is compared to
# within `CLIP_SLACK` links (the spread of the five repeats; 3 against the Turkish run). `E0`, `E1`, `E2a`
# (exposure only through its bins) and `E3` stay exact.
EXPOSURE_ARMS = re.compile(r"(?:^|[.<\[_])E2b(?:_diff|_level)?(?=[>.\]_]|$)")
EXPOSURE_RTOL = 1e-11
# the mean of the exposure table itself (`game.json` accuracy detail input), to the same relative bound
EXPOSURE_MEAN = ".input.exposure_mean"
CLIP_SLACK = 4
# dicts whose key order is not part of the output: the referee's `info` is written with `sort_keys` to its
# cache, so its order is the alphabetical order of each edition's own names
UNORDERED_EN = frozenset({"referee_info"})


def _labels(v: str) -> set[str]:
    return {m[v] for m in G.domains.values() if v in m}


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= max(1e-6, 1e-12 * max(abs(a), abs(b)))


def compare_json(en, tr, where: str = "", problems: list | None = None,
                 skipped: frozenset = SKIPPED_KEYS, skipped_en: frozenset = SKIPPED_EN) -> list:
    """The differences between an English JSON tree and the Turkish one (module note). A key that is a
    label (`values.tsv`) must be its English label; a run folder or a content identity inside a string
    (12+ hex digits) is dropped before the digits are compared. Returns the list of problems (empty: equal)."""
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
        if where.rsplit(".", 1)[-1] in UNORDERED_EN:
            # pair each Turkish key with its English name wherever it stands
            en_keys = [next((k for k in en_keys if k in names(kt)), "?" + kt) for kt in tr_keys]
            missing = [k for k in en_keys if k.startswith("?")]
            if missing:
                problems.append(f"{where}: no English key for {missing}")
                return problems
        # a side effect's direction read from gaps of DuckDB noise around zero (DUCKDB_SUMS) is noise too
        noise_sign = (".side_effects." in where and isinstance(en.get("path_gaps"), dict)
                      and any(_number(g) and abs(g) <= 1e-6 for g in en["path_gaps"].values()))
        for ke, kt in zip(en_keys, tr_keys):
            candidates = names(kt) | _labels(kt)
            if ke not in candidates and (_labels(kt) or digits(ke) != digits(kt)):
                problems.append(f"{where}: key {ke!r} is not the English of {kt!r} ({sorted(candidates)})")
            if noise_sign and ke in ("direction", "direction_count"):
                continue
            compare_json(en[ke], tr[kt], f"{where}.{ke}", problems, skipped, skipped_en)
    elif isinstance(tr, list):
        if not isinstance(en, list) or len(en) != len(tr):
            problems.append(f"{where}: list of {len(en) if isinstance(en, list) else en!r} != {len(tr)}")
            return problems
        for i, (a, b) in enumerate(zip(en, tr)):
            arm = f"<{a['arm']}>" if isinstance(a, dict) and isinstance(a.get("arm"), str) else ""
            compare_json(a, b, f"{where}[{i}]{arm}", problems, skipped, skipped_en)
    elif isinstance(tr, bool) or tr is None:
        if en is not tr and en != tr:
            problems.append(f"{where}: {en!r} != {tr!r}")
    elif _number(tr):
        nan = isinstance(tr, float) and tr != tr
        ok = _number(en) and (en == tr or (nan and isinstance(en, float) and en != en))
        if not ok and _number(en) and DUCKDB_SUMS.search(where) and _close(en, tr):
            ok = True
        if not ok and _number(en) and (EXPOSURE_ARMS.search(where) or where.endswith(EXPOSURE_MEAN)):
            if where.endswith(".clipped_links"):
                ok = abs(en - tr) <= CLIP_SLACK
            else:
                ok = abs(en - tr) <= EXPOSURE_RTOL * max(abs(en), abs(tr))
        if not ok:
            problems.append(f"{where}: {en!r} != {tr!r}")
    elif isinstance(tr, str):
        if not isinstance(en, str) or digits(_HEX.sub("", en)) != digits(_HEX.sub("", tr)):
            problems.append(f"{where}: {en!r} and {tr!r} carry different digits")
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


# ---------------------------------------------------------------------------
# Curve tables and labels
# ---------------------------------------------------------------------------

_SEASON = re.compile(r"^(?:AW|SS)\d{2}$")


def word(v):
    """A label of a curve table or a trend table in English: a level (`alt_kategori` → `subcategory`), a link
    source (`yok` → `none`, `e1_alt_kategori` → `e1_subcategory`), a category / subcategory / line label, an id;
    numbers, season codes and season types (`AW`, `SS`) as they are."""
    if not isinstance(v, str) or _SEASON.match(v) or v in ("AW", "SS"):
        return v
    if v.startswith("e1_"):
        return "e1_" + word(v[3:])
    for kind in ("md_value", "lc_value"):
        if v in LIBRARY.get(kind, {}) and v not in ("markdown", "line", "online"):
            return LIBRARY[kind][v]
    for domain in ("category", "subcategory", "line"):
        if v in G.domains[domain]:
            return G.domains[domain][v]
    return v


def curve_rows(table: dict) -> tuple[list, list]:
    """A Turkish curve table of `small.json` (`{"columns", "rows"}`) as (English columns, English rows)."""
    return [column(c) for c in table["columns"]], [[word(x) for x in r] for r in table["rows"]]


def id_value(column_en: str, v: str) -> str:
    """A trend table's text value in English by its English column (ids through the glossary, labels through
    `word`)."""
    f = value_function(column_en)
    return f(v) if f is not None else word(v)
