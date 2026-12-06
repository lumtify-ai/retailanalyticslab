"""Parity with the Turkish edition: every number of the English code equals the Turkish code's.

Rule B (CLAUDE.md "Source of truth"): the ported code is shown equal to the Turkish code on a small world; the
article numbers come from the Turkish full run's report. The comparisons, all exact, with one exception proven
in the Turkish code itself:

  DuckDB sums   money summed in DuckDB without a fixed order of the additions changes in its last bits from run
                to run in either edition (the same code in both): the measurement's revenue, cost of goods sold
                and contribution (`metrics._sales_total`, `sum(revenue)` over the parallel hash aggregation of
                the sales; numpy sums over its rows) and everything computed from them (the contribution gap, the
                cost table's gaps and medians), and the valuation of the model and the oracles (the expected
                carry and cut, the net and its summaries; through the history's `sum(revenue)` in
                `source.history`, which sets the price realisation of the margin) and the analysis's oracle
                minimum. Proof: three fresh Turkish valuations of path 0 (SMALL, every arm × season) differ from
                each other in 71–77 of 96 numbers per AW24 table (up to 9.3e-10 TRY, relative 1.5e-15), and
                three fresh Turkish measurements of the same Lumoda run differ in 9 of 36 contribution numbers,
                exactly the revenue, cost-of-sold and contribution fields (up to 6.0e-8 TRY); the cut decisions
                and every count stay identical. These fields agree to a millionth of a lira (`translate.close`,
                `TOLERANT`); everything else (every count, unit, row, cut, multiplier, digest and the report's
                printed values) is exact, and `test_only_the_duckdb_sums_need_the_tolerance` shows that nothing
                outside them differs.

  fake report   the English report of `fake_report.py` against the Turkish report of `tests/sahte_rapor.py`
                (`parity/tr_fake_report.py` writes it; seconds, no data), line by line (`parity.lines`): the same
                number of lines, and on every line the same numbers in the same order and the same ids.
  SMALL world   the whole pipeline on the generator's SMALL world, run by both editions (`parity/small_tr.py`
                with a Turkish venv, `parity/small_en.py` here; about 40 minutes each): per run the digest of every
                decision log, of every numeric column of every table and of the hidden truth (float64 bytes column
                by column), its row counts and truth totals; the transfer-share inputs and the valuation tables
                (frame equality after the glossary, row order included); every JSON output (game record, decision
                records, analysis, story parts: `parity.translate.compare_json`) and the report, line by line.
                The SMALL world holds no scene (no game season has candidates in both directions), so neither
                edition writes the story or the demo file there (`story_error`, equal in both); the story's
                measurement is compared through the story parts.

    pytest -m parity          # LUMODA_TR_SR_CASE defaults to the Turkish checkout's vakalar/rasyonalizasyon

The tests skip without their inputs, naming the missing file.
"""

import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from parity import lines
from parity import translate as T

pytestmark = pytest.mark.parity

HERE = Path(__file__).resolve().parent
CASE = HERE.parent
OUTPUT = CASE / "output"
PARITY = OUTPUT / "parity"
TR_CASE = Path(os.environ.get("LUMODA_TR_SR_CASE", r"C:\Claude\perakendeanalitigi\vakalar\rasyonalizasyon"))
TR_OUTPUT = Path(os.environ.get("LUMODA_TR_SR_OUTPUT", TR_CASE / "cikti"))

SMALL_EN, SMALL_TR = PARITY / "small_en", PARITY / "small_tr"

# The fields proven non-deterministic in the Turkish code (module note), by their English JSON path
TOLERANT = re.compile(
    r"(\.contribution\.(revenue|cost_of_sold|contribution|game_season\.(revenue|cost_of_sold|contribution)"
    r"|other\.(revenue|cost_of_sold|contribution|line\.\w+))"
    r"|\.contribution_gap"
    r"|\.cost\.\w+\.\w+\.(gaps\.\d+|median)"
    r"|\.value_summary\.(expected_carry|expected_cut|net_total|net_min|net_median|net_max|lowest_net\[\d+\]\.net)"
    r"|\.oracle_demand\.(net_min|net_min_d_below_q))$")
# The valuation table's columns that carry them
TOLERANT_COLUMNS = ("expected_carry", "expected_cut", "net")


def tolerant(where: str) -> bool:
    return TOLERANT.search(where) is not None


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
    assert lines.count(tr, True) > 1500


# ---------------------------------------------------------------------------
# The SMALL world
# ---------------------------------------------------------------------------

def _small():
    en_path, tr_path = SMALL_EN / "small.json", SMALL_TR / "small.json"
    _need(en_path, tr_path)
    return _json(en_path), _json(tr_path)


def test_small_runs_are_the_same_runs():
    en, tr = _small()
    assert sorted(en["runs"]) == sorted(T.run_name(k) for k in tr["runs"])
    assert len(tr["runs"]) == 35


def test_small_story_has_no_scene_in_either_edition():
    en, tr = _small()
    assert tr["story_error"] and en["story_error"]
    assert "hiçbir sezonda iki yönde aday yok" in tr["story_error"]
    assert "no season has candidates in both directions" in en["story_error"]


_HOOKS = {"ilk_dagitim": "initial_allocation", "markdown": "markdown", "rpt": "rpt"}


def test_small_runs_equal_the_turkish_runs_digest_for_digest():
    """Every decision log, every numeric column of every table and the hidden truth: the same bytes."""
    en, tr = _small()
    tables = dict(T.TABLES)
    problems, n = [], 0
    for name_tr, v in tr["runs"].items():
        name = T.run_name(name_tr)
        translated = {
            "logs": {_HOOKS[h]: d for h, d in v["logs"].items()},
            "tables": {tables[a]: d for a, d in v["tables"].items()},
            "truth": v["truth"],
            "row_counts": {("truth" if a == "gercek" else tables[a]): c for a, c in v["row_counts"].items()},
            "truth_totals": {T.HIDDEN[a]: c for a, c in v["truth_totals"].items()},
        }
        for part, value in translated.items():
            if value != en["runs"][name][part]:
                problems.append(f"{name}.{part}: {en['runs'][name][part]} != {value}")
        n += sum(d["rows"] * d["numeric_columns"]
                 for d in [*v["logs"].values(), *v["tables"].values(), v["truth"]])
    assert not problems, _problems(problems)
    assert n > 400_000_000, n


def _frame_close(en: pd.DataFrame, tr: pd.DataFrame, what: str) -> None:
    """`assert_frame_equal`, with the valuation's money columns compared through `translate.close`."""
    exact = [c for c in en.columns if c not in TOLERANT_COLUMNS]
    T.assert_frame_equal(en[exact], tr[[c for c in tr.columns if c not in TOLERANT_COLUMNS]], what)
    assert list(en.columns) == list(tr.columns), what
    for c in TOLERANT_COLUMNS:
        if c in en.columns:
            a, b = en[c].to_numpy(dtype=float), tr[c].to_numpy(dtype=float)
            ok = [(x == y) or T.close(x, y) or (np.isnan(x) and np.isnan(y)) for x, y in zip(a, b)]
            assert all(ok), f"{what}.{c}: {T.first_difference(a, b)}"


_VALUES = {"day_state": lambda v: T.LIBRARY["sr_value"][v], "source": lambda v: T.LIBRARY["sr_value"][v]}


def test_small_transfer_inputs_equal_the_turkish_inputs():
    """The decision moment's sales and day states and the transfer share, path by path and season by season."""
    tr_dir, en_dir = SMALL_TR / "cikti" / "girdiler", SMALL_EN / "output" / "inputs"
    _need(tr_dir, en_dir)
    kinds = {"satis": "sales", "olaylar": "events", "pay": "share"}
    en_files = {p.stem.rsplit("_", 1)[0]: p for p in en_dir.glob("*.parquet")}
    tr_files = sorted(tr_dir.glob("*.parquet"))
    rows = 0
    for p in tr_files:
        run, season, kind = p.stem.rsplit("_", 1)[0].rsplit("_", 2)
        name = f"{T.run_name(run)}_{season}_{kinds[kind]}"
        tr = T.frame(pd.read_parquet(p), values=_VALUES)
        en = pd.read_parquet(en_files[name])
        T.assert_frame_equal(en, tr, name)
        rows += len(tr)
    assert len(tr_files) == len(en_files) == 30 and rows > 2_000_000, (len(tr_files), len(en_files), rows)


def test_small_valuation_tables_equal_the_turkish_tables():
    tr_dir, en_dir = SMALL_TR / "cikti" / "kararlar", SMALL_EN / "output" / "decisions"
    _need(tr_dir, en_dir)
    tr_files = sorted(tr_dir.glob("*_degerle.parquet"))
    rows = 0
    for p in tr_files:
        name = T.run_name(p.stem.removesuffix("_degerle"))
        en_path = en_dir / f"{name}_value.parquet"
        _need(en_path)
        tr = T.frame(pd.read_parquet(p), columns={"net": "net"})    # the same word in both editions
        _frame_close(pd.read_parquet(en_path), tr, name)
        rows += len(tr)
    assert len(tr_files) == len(list(en_dir.glob("*_value.parquet"))) == 30 and rows > 500, (len(tr_files), rows)


def _decision_files():
    tr_dir = SMALL_TR / "cikti" / "kararlar"
    return sorted(tr_dir.glob("*.json")) if tr_dir.is_dir() else []


def test_small_decision_records_equal_the_turkish_records():
    tr_files = _decision_files()
    _need(SMALL_TR / "cikti" / "kararlar", SMALL_EN / "output" / "decisions")
    problems, numbers = [], 0
    for p in tr_files:
        name = T.run_name(p.stem)
        en_path = SMALL_EN / "output" / "decisions" / f"{name}.json"
        problems += T.compare_json(_json(en_path), _json(p), name, tolerance=tolerant)
        numbers += T.count_numbers(_json(p))
    assert not problems, _problems(problems)
    assert len(tr_files) == 60 and numbers > 1000, (len(tr_files), numbers)


# English output → Turkish output, keyed (written with sorted keys), the floor of numbers the Turkish file carries
_JSON = [
    ("game.json", "oyun.json", False, 3500),
    ("analysis.json", "analiz.json", True, 150),
    ("story_parts.json", "hikaye_parcalari.json", False, 300),
]


@pytest.mark.parametrize(("en_name", "tr_name", "keyed", "min_numbers"), _JSON, ids=[e for e, *_ in _JSON])
def test_small_json_equals_the_turkish_json(en_name, tr_name, keyed, min_numbers):
    en_path, tr_path = SMALL_EN / "output" / en_name, SMALL_TR / "cikti" / tr_name
    _need(en_path, tr_path)
    en, tr = _json(en_path), _json(tr_path)
    problems = T.compare_json(en, tr, en_name, keyed=keyed, tolerance=tolerant)
    assert not problems, _problems(problems)
    assert T.count_numbers(tr) >= min_numbers, T.count_numbers(tr)


def test_only_the_duckdb_sums_need_the_tolerance():
    """Compared exactly, every difference falls in a tolerant field, and every tolerant difference is tiny: the
    tolerance hides nothing else (module note)."""
    _need(SMALL_EN / "output" / "game.json", SMALL_TR / "cikti" / "oyun.json")
    problems = []
    for en_name, tr_name, keyed, _ in _JSON:
        problems += T.compare_json(_json(SMALL_EN / "output" / en_name), _json(SMALL_TR / "cikti" / tr_name),
                                   en_name, keyed=keyed)
    for p in _decision_files():
        name = T.run_name(p.stem)
        problems += T.compare_json(_json(SMALL_EN / "output" / "decisions" / f"{name}.json"), _json(p), name)
    outside = [p for p in problems if not tolerant(p.split(": ", 1)[0])]
    assert not outside, _problems(outside)
    gaps = [abs(float(a) - float(b)) for a, b in (p.split(": ", 1)[1].split(" != ") for p in problems)]
    assert problems and max(gaps) < 1e-6, (len(problems), max(gaps, default=None))


def test_small_report_equals_the_turkish_report_line_by_line():
    en_path, tr_path = SMALL_EN / "output" / "report.txt", SMALL_TR / "cikti" / "rapor.txt"
    _need(en_path, tr_path)
    tr = tr_path.read_text(encoding="utf-8")
    problems = lines.compare(tr, en_path.read_text(encoding="utf-8"))
    assert not problems, _problems(problems)
    assert lines.count(tr, True) > 1500


# ---------------------------------------------------------------------------
# The full run (optional under rule B)
# ---------------------------------------------------------------------------

def test_full_report_equals_the_turkish_report_line_by_line():
    en_path, tr_path = OUTPUT / "report.txt", TR_OUTPUT / "rapor.txt"
    _need(en_path, tr_path)
    tr = tr_path.read_text(encoding="utf-8")
    problems = lines.compare(tr, en_path.read_text(encoding="utf-8"))
    assert not problems, _problems(problems)
