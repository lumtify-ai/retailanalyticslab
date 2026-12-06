"""Parity with the Turkish edition: every number of the English code equals the Turkish code's.

Rule B (CLAUDE.md "Source of truth"): the ported code is shown equal to the Turkish code on a small world;
the article numbers come from the Turkish full run's report. Three comparisons, all exact, with one
exception: the side-effect revenue gaps and the analysis supply cost are DuckDB `group by` sums, whose
addition order changes from run to run in either edition (same code), so they agree to a millionth of a
lira, not to the last bit (`parity.translate.DUCKDB_SUMS`):

  fake report   the English report of `fake_report.py` against the Turkish report of `tests/sahte_rapor.py`
                (`parity/tr_fake_report.py` writes it; seconds, no data), line by line (`parity.lines`): the
                same number of lines, and on every line the same numbers in the same order and the same ids.
  SMALL world   the whole pipeline on the generator's SMALL world, run by both editions (`parity/small_tr.py`
                with a Turkish venv, `parity/small_en.py` here; about 25 minutes and 1.4 GB each): per run the
                digest of every log (the markdown log, the RPT log, the initial-allocation log: float64 bytes
                column by column, so the option indexes, the days and every rate), per path and test season
                everything that was learnt (the elasticities, salvage, returns, the transaction discount, the
                seasons, the weekday and special-day multipliers, every life-cycle link, the size shares'
                digest), every JSON output (game record, calibration, analysis, story, demo file:
                `parity.translate.compare_json`), every per-option measurement table (frame equality after
                the glossary) and the report, line by line.
  full run      the same JSON and report comparisons against the Turkish full run's `cikti/` and the Turkish
                site's demo file, when an English full run exists (optional under rule B; skipped otherwise).

    pytest -m parity          # LUMODA_TR_MD_CASE defaults to the Turkish checkout's vakalar/markdown

The tests skip without their inputs, naming the missing file.
"""

import json
import math
import os
from pathlib import Path

import pandas as pd
import pytest

from parity import lines
from parity import translate as T

pytestmark = pytest.mark.parity

HERE = Path(__file__).resolve().parent
CASE = HERE.parent
OUTPUT = CASE / "output"
PARITY = OUTPUT / "parity"
SITE = CASE.parents[1] / "site"
TR_CASE = Path(os.environ.get("LUMODA_TR_MD_CASE", r"C:\Claude\perakendeanalitigi\vakalar\markdown"))
TR_OUTPUT = Path(os.environ.get("LUMODA_TR_MD_OUTPUT", TR_CASE / "cikti"))
TR_SITE = Path(os.environ.get("LUMODA_TR_SITE", TR_CASE.parents[1] / "site"))

SMALL_EN, SMALL_TR = PARITY / "small_en", PARITY / "small_tr"

# English output → Turkish output, and the floor of numbers the Turkish file must carry
_JSON = [
    ("game.json", "oyun.json", 2000),
    ("calibration.json", "kalibrasyon.json", 20),
    ("analysis.json", "analiz.json", 100),
    ("story.json", "hikaye.json", 50),
    ("markdown-calendar.json", "indirim-takvimi.json", 20),
]


def _need(*paths: Path) -> None:
    missing = [str(p) for p in paths if not Path(p).exists()]
    if missing:
        pytest.skip(f"missing: {missing}")


def _json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _problems(problems: list) -> str:
    return f"{len(problems)} differences:\n" + "\n".join(problems[:20])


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
    assert lines.count(tr, True) > 3000


# ---------------------------------------------------------------------------
# The SMALL world
# ---------------------------------------------------------------------------

def _small():
    en_path, tr_path = SMALL_EN / "small.json", SMALL_TR / "small.json"
    _need(en_path, tr_path)
    return _json(en_path), _json(tr_path)


def test_small_runs_are_the_same_runs():
    en, tr = _small()
    assert sorted(en["runs"]) == sorted(T.run_name(k) for k in tr["kosular"])
    assert len(tr["kosular"]) == 91


def test_small_logs_equal_the_turkish_logs_digest_for_digest():
    en, tr = _small()
    problems, n = [], 0
    for name_tr, hooks_tr in tr["kosular"].items():
        name = T.run_name(name_tr)
        hooks_en = en["runs"][name]
        translated = {_hook(h): d for h, d in hooks_tr.items()}
        if translated != hooks_en:
            problems.append(f"{name}: {hooks_en} != {translated}")
        n += sum(d["rows"] * d["columns"] for d in hooks_tr.values())
    assert not problems, _problems(problems)
    assert n > 100_000, n


def _hook(h: str) -> str:
    """A log's hook name in English (`ilk_dagitim` → `initial_allocation`; `markdown`, `rpt` unchanged)."""
    candidates = T.names(h) - {h}
    hooks = {"initial_allocation", "markdown", "rpt"}
    found = (candidates | {h}) & hooks
    assert len(found) == 1, (h, found)
    return found.pop()


def _word(v):
    """A learnt label in English: a category or subcategory label, a channel, a special day, a life-cycle level
    or link source (glossary)."""
    if not isinstance(v, str):
        return v
    for kind in ("md_value", "md_key"):
        if v in T.LIBRARY.get(kind, {}) and v not in ("markdown", "line", "online"):
            return T.LIBRARY[kind][v]
    for domain in ("category", "subcategory", "line"):
        if v in T.G.domains[domain]:
            return T.G.domains[domain][v]
    for kind in ("key", "value", "ia_value", "rpt_value"):
        if v in T.LIBRARY.get(kind, {}):
            return T.LIBRARY[kind][v]
    return v


def _translate(tree):
    if isinstance(tree, dict):
        return {_word(k): _translate(v) for k, v in tree.items()}
    if isinstance(tree, list):
        return [_translate(v) for v in tree]
    return _word(tree)


def _same(a, b) -> bool:
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    if isinstance(a, dict) and isinstance(b, dict):
        return list(a) == list(b) and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


_LEARNT = {   # Turkish field → English field of `small.json`
    "eps_kampanya": "eps_promotion", "eps_markdown": "eps_markdown", "eps_saf": "eps_plain", "kalinti": "salvage",
    "iade": "returns", "islem": "transaction_discount", "sezonlar": "seasons", "hafta_gunu": "weekday",
    "ozel_gun": "special_day", "yasam": "life_cycle", "beden_payi": "size_share",
}


def test_small_learning_equals_the_turkish_learning():
    en, tr = _small()
    assert list(en["learnt"]) == list(tr["ogrenilen"])
    problems, n = [], 0
    for key, fields in tr["ogrenilen"].items():
        e = en["learnt"][key]
        assert list(e) == [_LEARNT[f] for f in fields], (key, list(e))
        for f, v in fields.items():
            t = _translate(v)
            if not _same(e[_LEARNT[f]], t):
                problems.append(f"{key}.{_LEARNT[f]}: {str(e[_LEARNT[f]])[:300]} != {str(t)[:300]}")
            n += len(json.dumps(v))
    assert not problems, _problems(problems)
    assert n > 10_000


@pytest.mark.parametrize(("en_name", "tr_name", "min_numbers"), _JSON, ids=[e for e, _, _ in _JSON])
def test_small_json_equals_the_turkish_json(en_name, tr_name, min_numbers):
    en_path, tr_path = SMALL_EN / "output" / en_name, SMALL_TR / "cikti" / tr_name
    _need(en_path, tr_path)
    en, tr = _json(en_path), _json(tr_path)
    problems = T.compare_json(en, tr, en_name)
    assert not problems, _problems(problems)
    assert T.count_numbers(tr) >= min_numbers, T.count_numbers(tr)


def test_small_report_equals_the_turkish_report_line_by_line():
    en_path, tr_path = SMALL_EN / "output" / "report.txt", SMALL_TR / "cikti" / "rapor.txt"
    _need(en_path, tr_path)
    tr = tr_path.read_text(encoding="utf-8")
    problems = lines.compare(tr, en_path.read_text(encoding="utf-8"))
    assert not problems, _problems(problems)
    assert lines.count(tr, True) > 1000


def test_small_option_tables_equal_the_turkish_ones():
    tr_dir, en_dir = SMALL_TR / "cikti" / "olcum", SMALL_EN / "output" / "measure"
    _need(tr_dir, en_dir)
    tr_files = sorted(tr_dir.glob("*.parquet"))
    assert sorted(p.name for p in en_dir.glob("*.parquet")) == sorted(
        f"{T.run_name(p.stem)}.parquet" for p in tr_files)
    cells = 0
    for p in tr_files:
        tr = T.frame(pd.read_parquet(p))
        en = pd.read_parquet(en_dir / f"{T.run_name(p.stem)}.parquet")
        T.assert_frame_equal(en, tr, p.stem)
        cells += tr.size
    assert len(tr_files) == 98 and cells > 50_000, (len(tr_files), cells)


# ---------------------------------------------------------------------------
# The full run (optional under rule B)
# ---------------------------------------------------------------------------

def test_full_report_equals_the_turkish_report_line_by_line():
    en_path, tr_path = OUTPUT / "report.txt", TR_OUTPUT / "rapor.txt"
    _need(en_path, tr_path)
    tr = tr_path.read_text(encoding="utf-8")
    problems = lines.compare(tr, en_path.read_text(encoding="utf-8"))
    assert not problems, _problems(problems)
    assert lines.count(tr, True) > 3000


@pytest.mark.parametrize(("en_name", "tr_name", "min_numbers"), _JSON[:4], ids=[e for e, _, _ in _JSON[:4]])
def test_full_json_equals_the_turkish_json(en_name, tr_name, min_numbers):
    en_path, tr_path = OUTPUT / en_name, TR_OUTPUT / tr_name
    _need(en_path, tr_path)
    problems = T.compare_json(_json(en_path), _json(tr_path), en_name)
    assert not problems, _problems(problems)
