r"""Parity on the SMALL world: the ported code gives the Turkish code's numbers, exactly.

Rule B (owner, 2026-12-04; CLAUDE.md "Source of truth"): this case has no English full run;
the ported code is proven equal to the Turkish code on a small world, and the articles'
numbers come from the Turkish full run's `rapor.txt` (`retail_analytics.number_check
--report-format tr`). This file is that proof. Both cases run their whole pipeline on the
generator's SMALL world (20 physical stores + online, 15% of the options, the published
seed and calendar; `parity/small_tr.py` in the Turkish case's own venv, `parity/small_en.py`
here; a few minutes each, well under 2 GB) and everything they write is compared after
translating the Turkish side through the glossary:

    world      the Turkish tables both sides generated (Turkish side: as published; English
               side: as `retail_lab_data.build_tr` writes them before relabelling), row for
               row: the two generators are the same world
    prep       `lost_sales_simple.parquet` = `kayip_basit.parquet` row for row, floats bit
               for bit; the row counts and the loss total of `timing.json` = `sure.json`'s
    plans      every plan of `parity/cells.py` (16 demo cells × greedy/MIP, valued at
               revenue, and the reference cell valued at margin × 2), found in each side's
               plan cache by its own key: status, objective and CBC bound bit for bit,
               greedy counters, the moves row by row (ids through the glossary), `units` and
               `w` bit for bit
    models     every MIP model as CBC receives it (`writeMPS(rename=1)`), byte for byte
    report     `report.txt` against `rapor.txt` line by line: the same line count, and on
               every line the same numbers (decimals as printed, signs kept) and the same
               store and option ids in the same order
    demos      both demo JSONs: parameter names and values, result keys in order, every
               summary value, status, gap, the measured point; the dead-step check
    scene      the decision date and the story scene each side chose by the same rule

Excluded: solve times (measured, not computed; the report's solve-time numbers and the demo's
`solve_time_s`), the JSONs' `version`, labels (prose). Exact equality everywhere else, no
tolerance. Skips when the Turkish venv or case is missing. Environment:

    LUMODA_TR_BT_CASE     the Turkish case (default C:\Claude\perakendeanalitigi\vakalar\blok-transfer)
    LUMODA_TR_BT_PYTHON   its venv python (default <case>\.venv\Scripts\python.exe; any Turkish
                          venv with blok_transfer, perakende_analitik, perakende_veri and PuLP
                          3.3.2 works; nothing is installed into it)
    LUMODA_PARITY_DIR     where both runs go (default output/parity); the SMALL runs go to
                          <dir>/small/tr and <dir>/small/en
    LUMODA_PARITY_REUSE=1 reuse finished runs

    ..\..\.venv\Scripts\python -m pytest -q -m parity tests/test_parity_small.py
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = ROOT.parents[1]
sys.path.insert(0, str(HERE / "parity"))
sys.path.insert(0, str(REPO / "cases" / "shared" / "tests" / "parity"))
import cells  # noqa: E402
import compare  # noqa: E402
import translate  # noqa: E402  (the shared parity's glossary translation)

pytestmark = [pytest.mark.parity]

TR_CASE = Path(os.environ.get("LUMODA_TR_BT_CASE")
               or r"C:\Claude\perakendeanalitigi\vakalar\blok-transfer")
TR_PYTHON = Path(os.environ.get("LUMODA_TR_BT_PYTHON") or TR_CASE / ".venv" / "Scripts" / "python.exe")
WORK = Path(os.environ.get("LUMODA_PARITY_DIR") or ROOT / "output" / "parity") / "small"
REUSE = os.environ.get("LUMODA_PARITY_REUSE") == "1"
LABELS = [cells.label(*c) for c in cells.cells()]


def _run(side: str) -> Path:
    """One side's SMALL run in a subprocess (the Turkish one first, never both at once)."""
    out = WORK / side
    if REUSE and (out / "done.json").exists():
        return out
    shutil.rmtree(out, ignore_errors=True)            # a cold run: no plan cache, no prep output
    python = TR_PYTHON if side == "tr" else Path(sys.executable)
    done = subprocess.run([str(python), "-W", "ignore", str(HERE / "parity" / f"small_{side}.py"), str(out)],
                          cwd=str(TR_CASE if side == "tr" else ROOT), capture_output=True, text=True,
                          encoding="utf-8", errors="replace", env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    if done.returncode != 0:
        pytest.fail(f"small_{side}.py failed:\n{done.stdout[-2000:]}\n{done.stderr[-4000:]}")
    return out


@pytest.fixture(scope="module")
def runs() -> tuple[Path, Path]:
    missing = [str(p) for p in (TR_CASE / "blok_transfer", TR_PYTHON) if not p.exists()]
    if missing:
        pytest.skip("the Turkish case or its venv is missing: " + ", ".join(missing))
    return _run("tr"), _run("en")


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


# ------------------------------------------------------------------- world

def test_world_is_the_same(runs):
    tr, en = runs
    a, b = tr / "world" / "parquet", en / "world" / "tr_parquet"
    names = sorted(p.stem for p in a.glob("*.parquet"))
    assert names == sorted(p.stem for p in b.glob("*.parquet")) and len(names) == 18
    con = duckdb.connect()
    for name in names:
        x, y = f"read_parquet('{(a / f'{name}.parquet').as_posix()}')", \
            f"read_parquet('{(b / f'{name}.parquet').as_posix()}')"
        n = con.execute(f"select (select count(*) from {x}), (select count(*) from {y})").fetchone()
        assert n[0] == n[1], name
        for p, q in ((x, y), (y, x)):
            extra = con.execute(f"select count(*) from (select * from {p} except all select * from {q})").fetchone()[0]
            assert extra == 0, f"{name}: {extra} rows on one side only"


def test_decision_date_and_scene(runs):
    tr, en = (_json(d / "index.json") for d in runs)
    assert en["_decision_date"] == tr["_decision_date"]
    option, receiver, donor = tr["_scene"].split(":")
    assert en["_scene"] == ":".join([compare.G.id("option_id", option), compare.G.id("store_id", receiver),
                                     compare.G.id("store_id", donor)])


# -------------------------------------------------------------------- prep

def test_prep_lost_sales_equal(runs):
    tr, en = runs
    t = translate.frame(pd.read_parquet(tr / "cikti" / "kayip_basit.parquet"))
    e = pd.read_parquet(en / "output" / "lost_sales_simple.parquet")
    assert list(e.columns) == list(t.columns)
    assert len(e) == len(t) > 0
    for c in e.columns:
        a, b = t[c], e[c]
        if isinstance(a.dtype, pd.CategoricalDtype):
            assert list(b.astype(object)) == list(a.astype(object)), c
        else:
            assert a.dtype == b.dtype, c
            assert np.array_equal(a.to_numpy(), b.to_numpy(), equal_nan=a.dtype.kind == "f"), \
                f"{c}: {compare.first_difference(a.to_numpy(), b.to_numpy())}"


def test_prep_row_counts_equal(runs):
    tr, en = runs
    t = _json(tr / "cikti" / "sure.json")["adimlar"]
    e = _json(en / "output" / "timing.json")["steps"]
    for step_tr, step_en in {"gunluk": "daily", "carpanlar": "multipliers", "basit": "simple"}.items():
        for k, v in t[step_tr].items():
            if k == "saniye":
                continue                      # measured, not computed
            k_en = compare.LIBRARY["key"].get(k) or translate.key(k)
            assert e[step_en][k_en] == v, (step_en, k_en)


# ------------------------------------------------------------------- plans

@pytest.mark.parametrize("label", LABELS)
def test_plan_equal(runs, label):
    tr_dir, en_dir = runs
    tr, en = _json(tr_dir / "index.json")[label], _json(en_dir / "index.json")[label]
    assert tr["found"] and en["found"], label
    name = cells.file_name(label) + ".parquet"
    problems = compare.plan_problems(tr, en, pd.read_parquet(tr_dir / "plans" / name),
                                     pd.read_parquet(en_dir / "plans" / name))
    assert not problems, f"{label}: " + "; ".join(problems)


def test_plans_are_not_trivial(runs):
    """The SMALL world exercises the solvers: plans move goods, and the MIP gives more than
    one plan status or a bound, so CBC really searched."""
    index = _json(runs[1] / "index.json")
    moves = [len(pd.read_parquet(runs[1] / "plans" / f"{cells.file_name(lb)}.parquet")) for lb in LABELS]
    assert sum(m > 0 for m in moves) >= len(LABELS) // 2
    assert any(index[lb]["bound"] is not None for lb in LABELS if "|mip|" in lb)


@pytest.mark.parametrize("label", [lb for lb in LABELS if "|mip|" in lb])
def test_mip_model_equal(runs, label):
    tr, en = runs
    name = cells.file_name(label) + ".mps"
    assert (en / "mps" / name).read_bytes() == (tr / "mps" / name).read_bytes(), \
        f"{label}: the MIP model CBC receives differs"


# ------------------------------------------------------------------ report

def test_report_equal_line_by_line(runs):
    tr, en = runs
    problems, compared = compare.report_problems((tr / "rapor.txt").read_text(encoding="utf-8"),
                                                 (en / "report.txt").read_text(encoding="utf-8"))
    assert not problems, "\n".join(problems[:20])
    assert compared > 500


# ------------------------------------------------------------------- demos

def test_demo_block_transfer_equal(runs):
    tr, en = (_json(runs[0] / "blok-transfer.json"), _json(runs[1] / "block-transfer.json"))
    problems, compared = compare.demo_problems(tr, en, skip_measures={"solve_time_s"})
    assert not problems, "\n".join(problems[:20])
    assert compared > 0
    dead = [compare.LIBRARY["key"][d.split(":")[0]] + ":" + d.split(":", 1)[1] for d in tr["olu_adimlar"]]
    assert en["dead_steps"] == dead


def test_demo_transfer_profit_equal(runs):
    tr, en = (_json(runs[0] / "transfer-getirisi.json"), _json(runs[1] / "transfer-profit.json"))
    problems, compared = compare.demo_problems(tr, en)
    assert not problems, "\n".join(problems[:20])
    assert compared > 0
