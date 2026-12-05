"""Parity with the Turkish edition: every number of the English code equals the Turkish code's.

Rule B (CLAUDE.md "Source of truth"): the ported code is shown equal to the Turkish code on a small world; the
article numbers come from the Turkish full run's report. The comparisons are exact with two named
exceptions (`parity/translate.py`): DuckDB `group by` float sums, whose addition order changes from run to run
in either edition (Markdown calendar's side-effect revenue gaps: a millionth of a lira; a side effect's
direction read from such noise around zero), and the values fed by the exposure table, itself such a sum
(`parity/exposure_repeat.py` measures the wobble with one edition's code): the `E2b`, `E2b_diff`, `E2b_level`
curves, accuracy numbers and `curve_info` (relative 1e-11; `clipped_links` within 4 links) and the logs of
the `opt` runs fed with an E2b curve (their metrics still compared in `game.json`).

  fake report   the English report of `fake_report.py` against the Turkish report of `tests/sahte_rapor.py`
                (`parity/tr_fake_report.py` writes it; seconds, no data), line by line (`parity.lines`): the same
                number of lines, and on every line the same numbers in the same order and the same ids.
  SMALL world   the whole pipeline on the generator's SMALL world, run by both editions (`parity/small_tr.py`
                with a Turkish venv, `parity/small_en.py` here; about an hour and 1.4 GB each): every curve
                table of the accuracy grid in full (11 arms × 2 seasons × 5 paths), the referee's trend tables
                (per column digests), per money run the digest of every log, every JSON output (game record,
                calibration, analysis, scene: `parity.translate.compare_json`), the draft report line by line, the
                report's conservation checks (the same checks in the same order, the same outcomes) and the demo
                built from the report.

    pytest -m parity

The tests skip without their inputs, naming the missing file.
"""

import json
import math
import re
from pathlib import Path

import pytest

from parity import lines
from parity import translate as T

pytestmark = pytest.mark.parity

HERE = Path(__file__).resolve().parent
CASE = HERE.parent
PARITY = CASE / "output" / "parity"
SMALL_EN, SMALL_TR = PARITY / "small_en", PARITY / "small_tr"

# English output → Turkish output, and the floor of numbers the Turkish file must carry
_JSON = [
    ("game.json", "oyun.json", 5000),
    ("calibration.json", "kalibrasyon.json", 20),
    ("analysis.json", "analiz.json", 100),
    ("scene.json", "sahne.json", 50),
]


def _need(*paths: Path) -> None:
    missing = [str(p) for p in paths if not Path(p).exists()]
    if missing:
        pytest.skip(f"missing: {missing}")


def _json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _problems(problems: list) -> str:
    return f"{len(problems)} differences:\n" + "\n".join(problems[:20])


def _small():
    en_path, tr_path = SMALL_EN / "small.json", SMALL_TR / "small.json"
    _need(en_path, tr_path)
    return _json(en_path), _json(tr_path)


def _same(a, b) -> bool:
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return type(a) is type(b) and a == b


def _close(a, b) -> bool:
    """`_same`, or two floats within `translate.EXPOSURE_RTOL` (the exposure arms only: module note)."""
    if _same(a, b):
        return True
    return (isinstance(a, float) and isinstance(b, float)
            and abs(a - b) <= T.EXPOSURE_RTOL * max(abs(a), abs(b)))


# ---------------------------------------------------------------------------
# The fake report
# ---------------------------------------------------------------------------

def test_fake_report_equals_turkish_line_by_line():
    tr_path = PARITY / "tr_fake_report.txt"
    _need(tr_path)
    from parity import en_fake_report  # noqa: PLC0415

    en = en_fake_report.render()
    tr = tr_path.read_text(encoding="utf-8")
    problems = lines.compare(tr, en)
    assert not problems, _problems(problems)
    assert lines.count(tr, True) > 2000


# ---------------------------------------------------------------------------
# The SMALL world
# ---------------------------------------------------------------------------

def test_small_curves_equal_the_turkish_curves():
    en, tr = _small()
    keys = {f"{T.curve_arm(a)}|{s}|{p}": k for k, (a, s, p) in ((k, k.split("|")) for k in tr["curves"])}
    assert sorted(en["curves"]) == sorted(keys)
    assert len(keys) == 11 * 2 * 5
    problems, n = [], 0
    for key_en, key_tr in keys.items():
        columns, rows = T.curve_rows(tr["curves"][key_tr])
        e = en["curves"][key_en]
        if e["columns"] != columns:
            problems.append(f"{key_en}: columns {e['columns']} != {columns}")
            continue
        if len(e["rows"]) != len(rows):
            problems.append(f"{key_en}: {len(e['rows'])} != {len(rows)} rows")
            continue
        same = _close if T.EXPOSURE_ARMS.search(key_en.split("|")[0]) else _same
        for i, (a, b) in enumerate(zip(e["rows"], rows)):
            if not all(same(x, y) for x, y in zip(a, b)):
                problems.append(f"{key_en} row {i}: {a} != {b}")
                break
        n += sum(len(r) for r in rows)
    assert not problems, _problems(problems)
    assert n > 10_000, n


def test_small_trends_equal_the_turkish_trends():
    en, tr = _small()
    assert list(en["trends"]) == list(tr["trends"])
    problems = []
    for season, t in tr["trends"].items():
        e = en["trends"][season]
        if e["rows"] != t["rows"]:
            problems.append(f"{season}: {e['rows']} != {t['rows']} rows")
        columns = [T.column(c) for c in t["columns"]]
        if list(e["columns"]) != columns:
            problems.append(f"{season}: columns {list(e['columns'])} != {columns}")
            continue
        for c_tr, c_en in zip(t["columns"], columns):
            a, b = e["columns"][c_en], t["columns"][c_tr]
            if a["kind"] != b["kind"] or a["digest"] != b["digest"]:
                problems.append(f"{season}.{c_en}: digest or kind differs")
            if b["kind"] == "text":
                values = [T.id_value(c_en, v) for v in b["values"]]
                if a["values"] != values:
                    problems.append(f"{season}.{c_en}: values {a['values'][:5]} != {values[:5]}")
    assert not problems, _problems(problems)
    assert sum(t["rows"] for t in tr["trends"].values()) > 10_000


def test_small_runs_are_the_same_runs():
    en, tr = _small()
    assert sorted(en["runs"]) == sorted(T.run_name(k) for k in tr["runs"])
    assert len(tr["runs"]) == 18 + 55


def _hook(h: str) -> str:
    """A log's hook name in English (`ilk_dagitim` → `initial_allocation`; `markdown`, `rpt` unchanged)."""
    candidates = T.names(h) - {h}
    hooks = {"initial_allocation", "markdown", "rpt"}
    found = (candidates | {h}) & hooks
    assert len(found) == 1, (h, found)
    return found.pop()


def test_small_logs_equal_the_turkish_logs_digest_for_digest():
    en, tr = _small()
    problems, wobbled, n = [], [], 0
    for name_tr, hooks_tr in tr["runs"].items():
        name = T.run_name(name_tr)
        translated = {_hook(h): d for h, d in hooks_tr.items()}
        if translated != en["runs"][name]:
            shape_tr = {h: (d["rows"], d["columns"]) for h, d in translated.items()}
            shape_en = {h: (d["rows"], d["columns"]) for h, d in en["runs"][name].items()}
            if T.EXPOSURE_ARMS.search(name) and shape_tr == shape_en:
                wobbled.append(name)       # an E2b-fed run: its metrics are compared in game.json
            else:
                problems.append(f"{name}: {en['runs'][name]} != {translated}")
        n += sum(d["rows"] * d["columns"] for d in hooks_tr.values())
    assert not problems, _problems(problems)
    assert len(wobbled) <= 10 and all("_E2b_opt_" in f"_{w}" for w in wobbled), wobbled
    # a run's log may differ only where the E2b curve it was fed differs in its last bits
    differing_curves = set()
    for key_tr, table in tr["curves"].items():
        arm, season, path = key_tr.split("|")
        if arm == "E2b" and T.curve_rows(table)[1] != en["curves"][f"E2b|{season}|{path}"]["rows"]:
            differing_curves.add((season, path))
    for w in wobbled:
        m = re.match(r"^(?:p(\d)_)?E2b_opt_(\w+)$", w)
        assert (m.group(2), m.group(1) or "0") in differing_curves, (w, sorted(differing_curves))
    assert n > 100_000, n


@pytest.mark.parametrize(("en_name", "tr_name", "min_numbers"), _JSON, ids=[e for e, _, _ in _JSON])
def test_small_json_equals_the_turkish_json(en_name, tr_name, min_numbers):
    en_path, tr_path = SMALL_EN / "output" / en_name, SMALL_TR / "cikti" / tr_name
    _need(en_path, tr_path)
    en, tr = _json(en_path), _json(tr_path)
    problems = T.compare_json(en, tr, en_name)
    assert not problems, _problems(problems)
    assert T.count_numbers(tr) >= min_numbers, T.count_numbers(tr)


def test_small_report_equals_the_turkish_report_line_by_line():
    en_path, tr_path = SMALL_EN / "output" / "report-draft.txt", SMALL_TR / "cikti" / "rapor-taslak.txt"
    _need(en_path, tr_path)
    tr = tr_path.read_text(encoding="utf-8")
    problems = lines.compare(tr, en_path.read_text(encoding="utf-8"))
    assert not problems, _problems(problems)
    assert lines.count(tr, True) > 1500


def test_small_checks_are_the_same_checks_with_the_same_outcomes():
    """The report's conservation checks on the SMALL world: the same number, in the same order, each with the
    same outcome (the kinds through the glossary are text; their order and outcomes are the comparison). The
    SMALL world legitimately breaks some full-world checks; they must break in both editions alike."""
    en, tr = _small()
    assert len(en["checks"]) == len(tr["checks"]) > 3000
    assert [ok for _k, ok in en["checks"]] == [ok for _k, ok in tr["checks"]]
    sections = [re.split(r"[/·]", k)[0] for k, _ok in tr["checks"]]
    assert len(set(sections)) >= 5


def test_small_demo_equals_the_turkish_demo():
    """The demo built from the SMALL draft report: the same numbers in the same places (or, if the draft's
    tables do not carry a card, both editions fail alike)."""
    en, tr = _small()
    if "error" in tr["demo"]:
        assert "error" in en["demo"], en["demo"]
        return
    a = [v for r in tr["demo"]["sonuclar"].values() for v in r["ozet"].values()]
    b = [v for r in en["demo"]["results"].values() for v in r["summary"].values()]
    assert len(a) == len(b) == 8 * 5 and a == b
