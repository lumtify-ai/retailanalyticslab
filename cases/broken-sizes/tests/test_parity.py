"""Parity with the Turkish edition: every number of the English code equals the Turkish code's.

Rule B (CLAUDE.md "Source of truth"): the ported code is shown equal to the Turkish code on a small world; the
article numbers come from the Turkish full run's report. The comparisons, all exact, with one exception: money
summed in DuckDB without a fixed order of the additions (the measurement's revenue, gross profit and net, the
off-test revenue, the stock's list and cost values, the analysis's cost values) changes in its last bits from run
to run in either edition (the same code in both; proved by one Turkish SMALL run measured three times and by two
Turkish runs of `analiz.py`, `parity.translate.DUCKDB_SUMS`), so these agree to a millionth of a lira, not to the
last bit; every count, unit, rate and the report's printed values are exact:

  fake report   the English report of `fake_report.py` against the Turkish report of `tests/sahte_rapor.py`
                (`parity/tr_fake_report.py` writes it; seconds, no data), line by line (`parity.lines`): the same
                number of lines, and on every line the same numbers in the same order and the same ids.
  analysis      the English `analysis.py` on the published FULL v4 (`output/parity/analysis_full_en.json`,
                about 90 s and 1.5 GB) against the Turkish full run's `cikti/analiz.json`.
  SMALL world   the whole pipeline on the generator's SMALL world, run by both editions (`parity/small_tr.py`
                with a Turkish venv, `parity/small_en.py` here; about 45 minutes and 1.1 GB each): per run the
                digest of every log (the RPT, markdown and initial-allocation logs: float64 bytes column by column),
                every plan of the plan cache (frame equality after the glossary, row order included), every JSON
                output (game record, story: `parity.translate.compare_json`; the demo file through
                `site_demo.translate`) and the report, line by line.

    pytest -m parity          # LUMODA_TR_BS_CASE defaults to the Turkish checkout's vakalar/kiriklik

The tests skip without their inputs, naming the missing file.
"""

import json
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
TR_CASE = Path(os.environ.get("LUMODA_TR_BS_CASE", r"C:\Claude\perakendeanalitigi\vakalar\kiriklik"))
TR_OUTPUT = Path(os.environ.get("LUMODA_TR_BS_OUTPUT", TR_CASE / "cikti"))

SMALL_EN, SMALL_TR = PARITY / "small_en", PARITY / "small_tr"

# English output → Turkish output, and the floor of numbers the Turkish file must carry
_JSON = [
    ("game.json", "oyun.json", 5000),
    ("story.json", "hikaye.json", 50),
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
# The analysis (FULL published v4; no runs)
# ---------------------------------------------------------------------------

def test_full_analysis_equals_the_turkish_analysis():
    en_path, tr_path = PARITY / "analysis_full_en.json", TR_OUTPUT / "analiz.json"
    _need(en_path, tr_path)
    en, tr = _json(en_path), _json(tr_path)
    problems = T.compare_json(en, tr, "analysis.json")
    assert not problems, _problems(problems)
    assert T.count_numbers(tr) == T.count_numbers(en) > 10_000


def test_only_the_cost_values_need_the_tolerance():
    """Everything but the proven `cost_value` sums is equal to the last bit."""
    en_path, tr_path = PARITY / "analysis_full_en.json", TR_OUTPUT / "analiz.json"
    _need(en_path, tr_path)
    problems = [p for p in T.compare_json(_json(en_path), _json(tr_path), "analysis.json",
                                          ) if ".cost_value:" not in p]
    assert not problems, _problems(problems)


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
    assert len(tr["kosular"]) == 47


def _hook(h: str) -> str:
    """A log's hook name in English (`ilk_dagitim` → `initial_allocation`; `markdown`, `rpt` unchanged)."""
    found = (T.names(h) | {h}) & {"initial_allocation", "markdown", "rpt"}
    assert len(found) == 1, (h, found)
    return found.pop()


def test_small_logs_equal_the_turkish_logs_digest_for_digest():
    en, tr = _small()
    problems, n = [], 0
    for name_tr, hooks_tr in tr["kosular"].items():
        name = T.run_name(name_tr)
        translated = {_hook(h): d for h, d in hooks_tr.items()}
        if translated != en["runs"][name]:
            problems.append(f"{name}: {en['runs'][name]} != {translated}")
        n += sum(d["rows"] * d["columns"] for d in hooks_tr.values())
    assert not problems, _problems(problems)
    assert n > 100_000, n


def _plan_name(stem_tr: str) -> str:
    """`kural_AW24_y0_<key>` → `rule_AW24_p0` (the key is a digest of the content, so of the names)."""
    arm_season, path = stem_tr.rsplit("_", 1)[0].rsplit("_y", 1)
    return f"{T.run_name(arm_season)}_p{path}"


def test_small_plans_equal_the_turkish_plans():
    tr_dir, en_dir = SMALL_TR / "cikti" / "planlar", SMALL_EN / "output" / "plans"
    _need(tr_dir, en_dir)
    en_files = {p.stem.rsplit("_", 1)[0]: p for p in en_dir.glob("*.parquet")}
    tr_files = sorted(tr_dir.glob("*.parquet"))
    assert sorted(en_files) == sorted(_plan_name(p.stem) for p in tr_files)
    moves = 0
    for p in tr_files:
        name = _plan_name(p.stem)
        tr = T.frame(pd.read_parquet(p))
        en = pd.read_parquet(en_files[name])
        T.assert_frame_equal(en, tr, name)
        tr_info = _json(p.with_suffix(".json"))["bilgi"]
        en_info = _json(en_files[name].with_suffix(".json"))["info"]
        problems = T.compare_json(en_info, tr_info, f"{name}.info")
        assert not problems, _problems(problems)
        moves += len(tr)
    assert len(tr_files) == 42 and moves > 500, (len(tr_files), moves)


@pytest.mark.parametrize(("en_name", "tr_name", "min_numbers"), _JSON, ids=[e for e, _, _ in _JSON])
def test_small_json_equals_the_turkish_json(en_name, tr_name, min_numbers):
    en_path, tr_path = SMALL_EN / "output" / en_name, SMALL_TR / "cikti" / tr_name
    _need(en_path, tr_path)
    en, tr = _json(en_path), _json(tr_path)
    problems = T.compare_json(en, tr, en_name)
    assert not problems, _problems(problems)
    assert T.count_numbers(tr) >= min_numbers, T.count_numbers(tr)


def test_small_demo_file_is_the_turkish_one_translated():
    """The SMALL demo file the English code writes equals the Turkish one through `site_demo.translate` (names,
    keys and every number; `version` is a digest of each edition's own content)."""
    import site_demo  # noqa: PLC0415

    en_path, tr_path = SMALL_EN / "output" / "broken-size-transfer.json", SMALL_TR / "cikti" / "kiriklik-transferi.json"
    _need(en_path, tr_path)
    en, tr = _json(en_path), site_demo.translate(_json(tr_path))
    assert {k: v for k, v in en.items() if k != "version"} == {k: v for k, v in tr.items() if k != "version"}
    assert T.count_numbers(tr["results"]) == 27 * 4


def test_small_report_equals_the_turkish_report_line_by_line():
    en_path, tr_path = SMALL_EN / "output" / "report.txt", SMALL_TR / "cikti" / "rapor.txt"
    _need(en_path, tr_path)
    tr = tr_path.read_text(encoding="utf-8")
    problems = lines.compare(tr, en_path.read_text(encoding="utf-8"))
    assert not problems, _problems(problems)
    assert lines.count(tr, True) > 3000


# ---------------------------------------------------------------------------
# The full run (optional under rule B)
# ---------------------------------------------------------------------------

def test_full_report_equals_the_turkish_report_line_by_line():
    en_path, tr_path = OUTPUT / "report.txt", TR_OUTPUT / "rapor.txt"
    _need(en_path, tr_path)
    tr = tr_path.read_text(encoding="utf-8")
    problems = lines.compare(tr, en_path.read_text(encoding="utf-8"))
    assert not problems, _problems(problems)
