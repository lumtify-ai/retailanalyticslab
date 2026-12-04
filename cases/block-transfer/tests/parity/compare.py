"""Comparing this case's outputs with the Turkish case's, through the glossary (tests only).

Shared by `tests/test_parity_small.py` (both cases on the SMALL world, the required parity),
`tests/test_parity.py` (against the Turkish full run; optional under rule B) and
`tests/test_site_demos.py` (the site's demo JSONs, translated from the Turkish ones).

    numbers, ids     a report line's numbers (Turkish `1.234,5` / `%12,3` / `−%3,2`, English
                     `1,234.5` / `12.3%` / `−3.2%`; decimals kept as printed, signs kept) and its
                     store and option ids (Turkish ones through the glossary)
    report_problems  two reports line by line; solve-time numbers left out (measured, not
                     computed: a rerun does not reproduce them)
    plan_problems    two cached plans: status, objective, CBC bound, greedy counters, the moves
                     row by row (ids through the glossary), `units` and `w` bit for bit
    demo_problems    two demo JSONs: parameter names and values, result keys in order, every
                     summary value, status, gap; labels are prose and are not compared
"""

import re
from decimal import Decimal

import numpy as np
import pandas as pd
from retail_lab_data import glossary

G = glossary.load()
LIBRARY: dict[str, dict[str, str]] = {}
for _r in G.rows("library.tsv"):
    LIBRARY.setdefault(_r["kind"], {})[_r["name_tr"]] = _r["name_en"]

STATUS = {k: LIBRARY["value"][k] for k in ("sezgisel", "optimal", "limit", "hata")}
COUNTERS = {k: LIBRARY["key"][k] for k in ("pozitif", "blok", "kapasite", "secilen", "min_koli_kesilen")}
DEMO_VALUES = {k: LIBRARY["value"][k] for k in ("dusuk", "orta", "yuksek")}

# ------------------------------------------------------------------ report

_NUMBER = re.compile(r"(?<![\w.,])(\d[\d.,]*\d|\d)(?!\w)(?![.,]\d)")
_TR_STORE = re.compile(r"(?<!\w)(M\d{3}|ONL)(?!\w)")
_EN_STORE = re.compile(r"(?<!\w)(S\d{3}|ONL)(?!\w)")
_OPTION = re.compile(r"(?<!\w)(MDL\d{4}-[A-Z]{3})(?!\w)")
TIME_TR, TIME_EN = "çözüm süresi", "solve time"


def _sign(line: str, start: int, turkish: bool) -> str:
    """The sign in front of a number (Turkish puts `%` between: `−%3,2`)."""
    i = start - 1
    if turkish and i >= 0 and line[i] == "%":
        i -= 1
    return "-" if i >= 0 and line[i] in "−-" else ""


def numbers(line: str, turkish: bool) -> list[str]:
    """The numbers of a report line, with the decimals they were printed with (`59.0` is
    not `59`), signs kept."""
    out = []
    for m in _NUMBER.finditer(line):
        text = m.group(1)
        plain = text.replace(".", "").replace(",", ".") if turkish else text.replace(",", "")
        out.append(_sign(line, m.start(1), turkish) + format(Decimal(plain), "f"))
    return out


def ids(line: str, turkish: bool) -> list[str]:
    """The store and option ids of a report line, in order; Turkish ones through the glossary."""
    found = sorted([(m.start(), "store_id", m.group(1)) for m in (_TR_STORE if turkish else _EN_STORE).finditer(line)]
                   + [(m.start(), "option_id", m.group(1)) for m in _OPTION.finditer(line)])
    return [G.id(kind, v) if turkish else v for _, kind, v in found]


def _without_times(tokens: list[str], line: str) -> list[str]:
    """A solve-time line without its time numbers: the comparison line (MIP s / greedy
    ms = times) is all time; a plan line's first number is its time."""
    if " ms = " in line:
        return []
    return tokens[1:]


def report_problems(tr_text: str, en_text: str, times: bool = False) -> tuple[list[str], int]:
    """(problems, numbers compared) of an English report against the Turkish one: the same
    line count; on every line the same numbers and ids in the same order. `times=False`
    leaves the solve-time numbers out."""
    tr_lines, en_lines = tr_text.splitlines(), en_text.splitlines()
    if len(tr_lines) != len(en_lines):
        return [f"{len(en_lines)} English lines, {len(tr_lines)} Turkish lines"], 0
    problems, compared = [], 0
    for no, (t, e) in enumerate(zip(tr_lines, en_lines), start=1):
        nt, ne = numbers(t, True), numbers(e, False)
        if (TIME_TR in t) != (TIME_EN in e):
            problems.append(f"line {no}: solve-time line on one side only\n  tr: {t}\n  en: {e}")
            continue
        if TIME_TR in t and not times:
            nt, ne = _without_times(nt, t), _without_times(ne, e)
        if nt != ne:
            problems.append(f"line {no}: numbers {nt} != {ne}\n  tr: {t}\n  en: {e}")
        it, ie = ids(t, True), ids(e, False)
        if it != ie:
            problems.append(f"line {no}: ids {it} != {ie}\n  tr: {t}\n  en: {e}")
        compared += len(nt)
    return problems, compared


# ------------------------------------------------------------------- plans

def first_difference(a: np.ndarray, b: np.ndarray) -> str:
    if len(a) != len(b):
        return f"length {len(a)} != {len(b)}"
    for i, (x, y) in enumerate(zip(a, b)):
        if not (x == y or (x != x and y != y)):
            return f"row {i}: {x!r} != {y!r}"
    return "equal"


def plan_problems(tr: dict, en: dict, t: pd.DataFrame, e: pd.DataFrame) -> list[str]:
    """A Turkish cached plan (index entry `tr`, moves `t`) against the English one."""
    p = []
    if en["status"] != STATUS[tr["durum"]]:
        p.append(f"status {en['status']} != {tr['durum']}")
    if en["objective"] != tr["amac"]:
        p.append(f"objective {en['objective']!r} != {tr['amac']!r}")
    if en["bound"] != tr["sinir"]:
        p.append(f"bound {en['bound']!r} != {tr['sinir']!r}")
    if tr["sayaclar"] is not None and en["counters"] != {COUNTERS[k]: v for k, v in tr["sayaclar"].items()}:
        p.append(f"counters {en['counters']} != {tr['sayaclar']}")
    if len(e) != len(t):
        return p + [f"{len(e)} English moves, {len(t)} Turkish moves"]
    for en_col, tr_col, kind in (("donor", "verici", "store_id"), ("receiver", "alici", "store_id"),
                                 ("option_id", "option_id", "option_id")):
        a = [G.id(kind, v) for v in t[tr_col].astype(str)]
        b = list(e[en_col].astype(str))
        if a != b:
            p.append(f"{en_col}: {first_difference(np.array(a), np.array(b))}")
    if not np.array_equal(e.units.to_numpy(dtype=float), t.adet.to_numpy(dtype=float)):
        p.append("units: " + first_difference(t.adet.to_numpy(dtype=float), e.units.to_numpy(dtype=float)))
    if not np.array_equal(e.w.to_numpy(), t.w.to_numpy()):
        p.append("w: " + first_difference(t.w.to_numpy(), e.w.to_numpy()))
    return p


# ------------------------------------------------------------------- demos

def demo_value(v):
    """A dial value in English (strings through the glossary; numbers untouched)."""
    return DEMO_VALUES.get(v, v) if isinstance(v, str) else v


def demo_key(key: str) -> str:
    return "|".join(DEMO_VALUES.get(part, part) for part in key.split("|"))


def demo_problems(tr: dict, en: dict, skip_measures: set[str] = frozenset()) -> tuple[list[str], int]:
    """(problems, numbers compared) of an English demo JSON against the Turkish one."""
    p, compared = [], 0
    names = [LIBRARY["key"][q["ad"]] for q in tr["parametreler"]]
    if [q["name"] for q in en["parameters"]] != names:
        p.append(f"parameter names {[q['name'] for q in en['parameters']]} != {names}")
    values = [[demo_value(v) for v in q["degerler"]] for q in tr["parametreler"]]
    if [q["values"] for q in en["parameters"]] != values:
        p.append(f"parameter values {[q['values'] for q in en['parameters']]} != {values}")
    compared += sum(1 for q in values for v in q if not isinstance(v, str))
    keys = [demo_key(k) for k in tr["sonuclar"]]
    if list(en["results"]) != keys:
        return p + ["result keys differ (or their order)"], compared
    for key_tr, r_tr in tr["sonuclar"].items():
        r_en = en["results"][demo_key(key_tr)]
        summary_tr = {LIBRARY["measure"][k]: v for k, v in r_tr["ozet"].items()}
        if list(r_en["summary"]) != list(summary_tr):
            p.append(f"{key_tr}: measures {list(r_en['summary'])} != {list(summary_tr)}")
            continue
        for k, v in summary_tr.items():
            if k in skip_measures:
                continue
            compared += 1
            if r_en["summary"][k] != v or type(r_en["summary"][k]) is not type(v):
                p.append(f"{key_tr}.{k}: {r_en['summary'][k]!r} != {v!r}")
        if r_en["rows"] != r_tr["satirlar"]:
            p.append(f"{key_tr}: rows differ")
        if ("durum" in r_tr) != ("status" in r_en) or ("durum" in r_tr and r_en["status"] != STATUS[r_tr["durum"]]):
            p.append(f"{key_tr}: status {r_en.get('status')} != {r_tr.get('durum')}")
        if r_en.get("gap_pct") != r_tr.get("bosluk_yuzde"):
            p.append(f"{key_tr}: gap {r_en.get('gap_pct')} != {r_tr.get('bosluk_yuzde')}")
        compared += "bosluk_yuzde" in r_tr
    if "olculen" in tr:
        measured = {LIBRARY["key"][k]: v for k, v in tr["olculen"].items()}
        if en.get("measured") != measured:
            p.append(f"measured {en.get('measured')} != {measured}")
        compared += len(measured)
    return p, compared
