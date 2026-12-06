r"""Rule B parity: the Turkish SMALL-world output translated through the glossary and compared
exactly with the English one (`small_tr.py`, `small_en.py`; `tests/test_parity.py`).

    ..\..\.venv\Scripts\python tests\parity\compare.py output\parity\small_tr.json output\parity\small_en.json
    ..\..\.venv\Scripts\python tests\parity\compare.py output\parity\analysis_tr.json output\parity\analysis_en.json

TRANSLATION. The Turkish file keeps the Turkish code's keys and values under English wrapper keys.
Every name goes through the glossary, never through a list kept here:

    keys            `glossary/library.tsv` kinds `sp_key` (the case's JSON keys), `ia_key` (the
                    Initial allocation metrics this case reports), `sp_column` and the published
                    column names (`columns.tsv`) for table columns; a metric suffix `_<n>`
                    (size order) is kept, `_ilk4` becomes `_first4`
    values          arms and run names (`sp_arm`, the path prefix `sp_run_word` y → path), labels
                    (`sp_value`: curve sources, profiles, K values, methods, curve kinds, scales),
                    store / option / product / pack ids (`retail_lab_data.glossary`, `Glossary.id`;
                    a designed pack PKD<d>-PKT<n> → PK<n>_<d>, `sp_value` PKD), source names
                    (`vaka:` / `allocation:` prefixes, `sp_value`)
    dict keys that are values (run names, store ids, arm names, curve sources, profiles) are
                    translated as values (`VALUE_KEYED`)

The rows come from `glossary/library.tsv`; until the case's rows are merged into it, a missing
row is looked up in the port's working TSVs (`LUMODA_SP_NAMES`, a folder of `*.tsv` with the
library's columns).

VOLATILE. Cache keys, code digests, folder hashes, seconds and memory differ by nature (the key
hashes English names); prose (`description`, `note`, `definition`, the `not_run` texts) is
written in each language. These fields are dropped on both sides (`VOLATILE`); a folder name
keeps its run name and loses its hash (`dc_validation_<20 hex>` → `validation`).

COMPARISON. Exact: the same keys in the same order, lists in order, numbers equal by `==` and of
the same JSON type (an int stays an int, a bool stays a bool), strings equal. Every compared leaf
is counted.
"""

import csv
import json
import os
import re
import sys
from collections.abc import Iterable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]                   # the repository
LIBRARY = ROOT / "glossary" / "library.tsv"
COLUMNS = ROOT / "glossary" / "columns.tsv"
# optional folder of staged glossary rows (*.tsv), read before they are appended to library.tsv
WORKING = Path(os.environ["LUMODA_SP_NAMES"]) if os.environ.get("LUMODA_SP_NAMES") else None

VOLATILE = {"key", "measure_code", "lumoda_key", "engine_seconds", "run_seconds", "seconds", "peak_memory_gb",
            "measure_seconds", "description", "note", "definition", "code", "game_measure_code"}
# dict keys that are values (Turkish key or the wrappers' English key)
VALUE_KEYED = {"kosular", "atama", "kosulmayan", "designs", "same_arm", "new_assignment", "source", "kaynak",
               "profil", "desen_magaza", "desen_agirlik", "farkli", "yeni", "az_ornekli", "profil_egrisi",
               "profil_magaza", "profil_okunur", "tasarim_ayni", "magazalar", "kayma", "beden_setleri", "hat"}
# dict keys that are values only under a given parent (analysis.json: the design block is keyed by arm)
VALUE_KEYED_UNDER = {("analysis", "tasarim")}
# label domains a value may belong to (glossary values.tsv), tried after the case's own labels
DOMAINS = ("size_set", "city", "region", "store_type")
_HASH = re.compile(r"(.+)_[0-9a-f]{20}$")


def _rows() -> list[dict]:
    rows = []
    if LIBRARY.is_file():
        rows += list(csv.DictReader(LIBRARY.open(encoding="utf-8"), delimiter="\t"))
    if WORKING is not None and WORKING.is_dir():
        for p in sorted(WORKING.glob("*.tsv")):
            if p.name in ("vocab.tsv",):
                continue
            rows += [r for r in csv.DictReader(p.open(encoding="utf-8"), delimiter="\t") if r.get("kind")]
    return rows


class Names:
    """Turkish → English names by kind (library.tsv first, then the working TSVs)."""

    def __init__(self):
        self.kind: dict[str, dict[str, str]] = {}
        for r in _rows():
            # a name the code spells differently from its glossary form (`K`, `_window_cells`)
            m = re.search(r"in code `([^`]+)`", r.get("note") or "")
            self.kind.setdefault(r["kind"], {}).setdefault(r["name_tr"], m[1] if m else r["name_en"])
        self.columns = {}
        for r in csv.DictReader(COLUMNS.open(encoding="utf-8"), delimiter="\t"):
            if r["column_tr"]:
                self.columns.setdefault(r["column_tr"], r["column_en"])
        from retail_lab_data import glossary  # noqa: PLC0415
        self.g = glossary.load()

    def get(self, kinds: Iterable[str], name: str):
        for k in kinds:
            if name in self.kind.get(k, {}):
                return self.kind[k][name]
        return None


class Translator:
    def __init__(self, names: Names | None = None):
        self.n = names or Names()
        self.arms = self.n.kind.get("sp_arm", {})
        self.path_word = self.n.kind.get("sp_run_word", {}).get("y", "path")

    # --- values -----------------------------------------------------------------

    def run_name(self, s: str):
        m = re.fullmatch(r"y(\d+)_(.+)", s)
        if m and m[2] in self.arms:
            return f"{self.path_word}{m[1]}_{self.arms[m[2]]}"
        return self.arms.get(s)

    def value(self, s):
        if not isinstance(s, str):
            return s
        m = re.fullmatch(r"(vaka|allocation):(.*)", s)
        if m:
            prefix = self.n.get(["sp_value"], m[1]) or m[1]
            return f"{prefix}:{self.value(m[2])}"
        m = _HASH.fullmatch(s)
        if m:
            return self.value(m[1])
        r = self.run_name(s)
        if r is not None:
            return r
        v = self.n.get(["sp_value"], s)
        if v is not None:
            return v
        for d in DOMAINS:
            if s in self.n.g.domains.get(d, {}):
                return self.n.g.domains[d][s]
        if re.fullmatch(r"\S.* \d+", s):
            try:
                return self.n.g.store_name(s)
            except Exception:  # noqa: BLE001 — not a store name
                pass
        if re.fullmatch(r"M\d{3}|ONL", s):
            return self.n.g.id("store_id", s)
        if re.fullmatch(r"MDL\d{4}-[A-Z]{3}", s):
            return self.n.g.id("option_id", s)
        if re.fullmatch(r"MDL\d{4}-[A-Z]{3}-[A-Z0-9]+", s):
            return self.n.g.id("product_id", s)
        m = re.fullmatch(r"PKD(\d+)-PKT(\d+)", s)
        if m:
            return f"{self.n.g.id('pack_id', 'PKT' + m[2])}_{m[1]}"
        if re.fullmatch(r"PKT\d+", s):
            return self.n.g.id("pack_id", s)
        return s

    # --- keys -------------------------------------------------------------------

    def key(self, k: str, parent: str | None, grandparent: str | None = None) -> str:
        if parent == "analysis":                       # the analysis.json blocks
            e = self.n.get(["sp_analysis"], k)
            if e is not None:
                return e
        if parent in VALUE_KEYED or (grandparent, parent) in VALUE_KEYED_UNDER:
            v = self.value(k)
            if v != k:
                return v
        if parent == "dc_share":                       # wrapper keys "<units>_<definition>"
            a, _, d = k.partition("_")
            return f"{a}_{self.n.get(['sp_value'], d) or d}"
        e = self.n.get(["sp_key", "ia_key"], k)
        if e is not None:
            return e
        m = re.fullmatch(r"(.+)_ilk4", k)
        if m:
            b = self.n.get(["sp_key", "ia_key"], m[1])
            if b is not None:
                return f"{b}_first4"
        m = re.fullmatch(r"(.+)_(\d+)", k)
        if m:
            b = self.n.get(["sp_key", "ia_key"], m[1])
            if b is not None:
                return f"{b}_{m[2]}"
        e = self.n.columns.get(k) or self.n.get(["sc_column"], k)
        return e if e is not None else k

    def column(self, c: str) -> str:
        return self.n.get(["sp_column"], c) or self.n.columns.get(c) or self.n.get(["sp_key"], c) or c

    # --- structures -------------------------------------------------------------

    def tree(self, x, parent=None, grandparent=None):
        if isinstance(x, dict):
            if set(x) == {"index", "columns", "values"}:
                return {"index": [self.value(i) for i in x["index"]],
                        "columns": [self.column(c) for c in x["columns"]],
                        "values": self.tree(x["values"], "values")}
            return {self.key(k, parent, grandparent): self.tree(v, k, parent) for k, v in x.items()}
        if isinstance(x, list):
            return [self.tree(v, parent, grandparent) for v in x]
        return self.value(x)


def normalise(x, parent=None):
    """Drops the volatile fields (English names) and the folder hashes; `not_run` keeps its keys."""
    if isinstance(x, dict):
        if parent == "not_run":
            return sorted(x)
        return {k: normalise(v, k) for k, v in x.items() if k not in VOLATILE}
    if isinstance(x, list):
        return [normalise(v, parent) for v in x]
    if isinstance(x, str):
        m = _HASH.fullmatch(x)
        if m:
            return m[1]
        m = re.fullmatch(r"(case|initial_allocation):(.+)_[0-9a-f]{20}", x)
        if m:
            return f"{m[1]}:{m[2]}"
    return x


def _kind(v) -> str:
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, (int, float)):
        return type(v).__name__
    return type(v).__name__


def diff(a, b, where: str = "") -> tuple[list[str], int]:
    """(problems, compared leaves): `a` the translated Turkish value, `b` the English one."""
    problems: list[str] = []
    count = 0
    if isinstance(a, dict) and isinstance(b, dict):
        if list(a) != list(b):
            problems.append(f"{where}: keys {list(a)[:12]} != {list(b)[:12]}")
        for k in a:
            if k in b:
                p, c = diff(a[k], b[k], f"{where}/{k}")
                problems += p
                count += c
        return problems, count
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{where}: length {len(a)} != {len(b)}"], 0
        for i, (x, y) in enumerate(zip(a, b)):
            p, c = diff(x, y, f"{where}[{i}]")
            problems += p
            count += c
        return problems, count
    if _kind(a) != _kind(b) or a != b:
        return [f"{where}: {a!r} ({_kind(a)}) != {b!r} ({_kind(b)})"], 1
    return [], 1


def compare(tr: dict, en: dict, translator: Translator | None = None) -> tuple[list[str], dict[str, int]]:
    """Problems and the compared leaves per top-level block (`game`, `paths/<p>`, `analysis`)."""
    t = translator or Translator()
    a, b = normalise(t.tree(tr)), normalise(en)
    problems, counts = [], {}
    if list(a) != list(b):
        problems.append(f"blocks {list(a)} != {list(b)}")
    for block in a:
        if block not in b:
            continue
        if block == "paths":
            if list(a[block]) != list(b[block]):
                problems.append(f"paths: {list(a[block])} != {list(b[block])}")
            for p in a[block]:
                pr, c = diff(a[block][p], b[block].get(p), f"paths/{p}")
                problems += pr
                counts[f"paths/{p}"] = c
        else:
            pr, c = diff(a[block], b[block], block)
            problems += pr
            counts[block] = c
    return problems, counts


def main(tr_path: str, en_path: str) -> int:
    tr = json.loads(Path(tr_path).read_text(encoding="utf-8"))
    en = json.loads(Path(en_path).read_text(encoding="utf-8"))
    problems, counts = compare(tr, en)
    for k, c in counts.items():
        print(f"{k}: {c} values")
    print(f"total {sum(counts.values())} values, {len(problems)} differences")
    for p in problems[:60]:
        print("  " + p)
    return int(bool(problems))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
