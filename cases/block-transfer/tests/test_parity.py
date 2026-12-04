"""Optional parity with the Turkish FULL run (rule B: there is no English full run).

Rule B (owner, 2026-12-04; CLAUDE.md "Source of truth"): the ported code is proven equal to
the Turkish code on the SMALL world (`test_parity_small.py`, the required parity), and the
articles' numbers come from the Turkish full run's `rapor.txt`. The English edition makes no
full run of this case, so every test here skips ("optional, rule B") unless someone runs the
full English pipeline anyway (README, "Optional: a full English run"); then this file
compares that run with the Turkish run's outputs, which it only reads
(`vakalar/blok-transfer/cikti`: `rapor.txt`, the plan cache `planlar/`, `kayip_basit.parquet`,
`sure.json`; the Turkish site's two demo JSONs):

    preparation   `output/lost_sales_simple.parquet` = `kayip_basit.parquet`, row for row,
                  every float bit for bit; the row counts of `timing.json` = `sure.json`'s
    plans         every cached plan (16 demo cells × 2 methods, valued at revenue, and the
                  reference cell valued at margin × 2): moves row for row (ids through the
                  glossary), `units` and `w` bit for bit, status, objective, bound, greedy
                  counters. The Turkish plan is found by its own cache key, computed with
                  the Turkish code (`parity/tr_job.py`), so it is the plan the Turkish report
                  and demo read
    models        every MIP model as CBC receives it (`writeMPS(rename=1)`), byte for byte
                  (needs only the data; it waits for the English plans all the same)
    report        `output/report.txt` against `rapor.txt` line by line (`parity/compare.py`)
    demos         `site/src/data/scenarios/block-transfer.json` and `transfer-profit.json`
                  against the Turkish ones. Under rule B those files are the Turkish ones
                  translated (`site_demos.py`, tested by `test_site_demos.py`), so these two
                  tests then pass by construction; after a full English run (whose
                  `scenarios.py` and `profit.py` write the site files) they check that run's
                  demos, and `test_site_demos` reports the files stale until `site_demos.py`
                  writes them again

Solve times are measured, not computed, and a rerun does not reproduce them; they are left
out (`TIMES_FROM_TURKISH_RUN = False`; README, "Parity: solve times"). Environment:

    LUMODA_TR_BT_PYTHON   the Turkish case's venv python (vakalar/blok-transfer/.venv)
    LUMODA_TR_BT_OUTPUT   the Turkish case's outputs (vakalar/blok-transfer/cikti)
    LUMODA_TR_SCENARIOS   the Turkish site's scenario directory (site/src/data/senaryolar)
    LUMODA_PARITY_DIR     where both jobs write (default output/parity)
    LUMODA_PARITY_REUSE=1 reuse finished job outputs
"""

import json
import os
import subprocess
import sys
from pathlib import Path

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

pytestmark = [pytest.mark.parity, pytest.mark.data]

TURKISH_REPO = Path(r"C:\Claude\perakendeanalitigi")
TR_CASE = TURKISH_REPO / "vakalar" / "blok-transfer"
TR_PYTHON = Path(os.environ.get("LUMODA_TR_BT_PYTHON")
                 or TR_CASE / ".venv" / "Scripts" / "python.exe")
TR_OUTPUT = Path(os.environ.get("LUMODA_TR_BT_OUTPUT") or TR_CASE / "cikti")
TR_SCENARIOS = Path(os.environ.get("LUMODA_TR_SCENARIOS")
                    or TURKISH_REPO / "site" / "src" / "data" / "senaryolar")
EN_OUTPUT = ROOT / "output"
EN_SCENARIOS = REPO / "site" / "src" / "data" / "scenarios"
OUT = Path(os.environ.get("LUMODA_PARITY_DIR") or EN_OUTPUT / "parity")
REUSE = os.environ.get("LUMODA_PARITY_REUSE") == "1"

# The owner's decision on solve times (README, "Parity: solve times"). False: times are
# left out of the comparison. True: the English report and demo print the Turkish run's
# measured times and every time must be equal too.
TIMES_FROM_TURKISH_RUN = False
LIBRARY = compare.LIBRARY


def _need(*paths: Path) -> None:
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        pytest.skip("optional, rule B (no English full run): missing " + ", ".join(missing))


# --------------------------------------------------------------------- jobs

def _run(side: str, *flags: str) -> Path:
    """Runs one side's job in a subprocess (never both at once); returns its directory."""
    out = OUT / side / ("models" if "--mps" in flags else "plans")
    if REUSE and (out / "done.json").exists():
        return out
    (out / "done.json").unlink(missing_ok=True)
    python = TR_PYTHON if side == "tr" else Path(sys.executable)
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    done = subprocess.run([str(python), str(HERE / "parity" / f"{side}_job.py"), str(out), *flags],
                          env=env, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", cwd=str(TR_CASE if side == "tr" else ROOT))
    if done.returncode != 0:
        pytest.fail(f"{side} job failed:\n{done.stderr[-4000:]}")
    return out


@pytest.fixture(scope="module")
def plans():
    _need(TR_PYTHON, TR_OUTPUT / "planlar", EN_OUTPUT / "plans")
    return _run("tr"), _run("en")


@pytest.fixture(scope="module")
def models():
    # needs only the data, but it is part of the pipeline's parity run: it waits for it
    _need(TR_PYTHON, EN_OUTPUT / "plans")
    return _run("tr", "--mps"), _run("en", "--mps")


# ------------------------------------------------------------- preparation

def test_prep_lost_sales_equal():
    tr_path, en_path = TR_OUTPUT / "kayip_basit.parquet", EN_OUTPUT / "lost_sales_simple.parquet"
    _need(tr_path, en_path)
    tr = translate.frame(pd.read_parquet(tr_path))
    en = pd.read_parquet(en_path)
    assert list(en.columns) == list(tr.columns)
    assert len(en) == len(tr)
    for c in en.columns:
        a, b = tr[c], en[c]
        if isinstance(a.dtype, pd.CategoricalDtype):
            assert list(b.astype(object)) == list(a.astype(object)), c
        else:
            assert np.array_equal(a.to_numpy(), b.to_numpy(), equal_nan=a.dtype.kind == "f"), \
                f"{c}: {compare.first_difference(a.to_numpy(), b.to_numpy())}"


def test_prep_row_counts_equal():
    tr_path, en_path = TR_OUTPUT / "sure.json", EN_OUTPUT / "timing.json"
    _need(tr_path, en_path)
    tr = json.loads(tr_path.read_text(encoding="utf-8"))["adimlar"]
    en = json.loads(en_path.read_text(encoding="utf-8"))["steps"]
    steps = {"gunluk": "daily", "carpanlar": "multipliers", "basit": "simple"}
    for step_tr, step_en in steps.items():
        for k, v in tr[step_tr].items():
            if k == "saniye":
                continue                      # measured, not computed
            k_en = LIBRARY["key"].get(k) or translate.key(k)
            assert en[step_en][k_en] == v, (step_en, k_en)


# ------------------------------------------------------------------ plans

def _index(directory: Path) -> dict:
    return json.loads((directory / "index.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("label", [cells.label(*c) for c in cells.cells()])
def test_plan_equal(plans, label):
    tr_dir, en_dir = plans
    tr, en = _index(tr_dir)[label], _index(en_dir)[label]
    assert tr["found"], f"{label}: the Turkish cache has no plan for the Turkish key (code or data changed)"
    assert en["found"], f"{label}: no English plan in output/plans (run scenarios.py and report.py)"
    name = cells.file_name(label) + ".parquet"
    problems = compare.plan_problems(tr, en, pd.read_parquet(tr_dir / "plans" / name),
                                     pd.read_parquet(en_dir / "plans" / name))
    assert not problems, f"{label}: " + "; ".join(problems)


@pytest.mark.parametrize("label", [cells.label(*c) for c in cells.cells() if c[2] == "mip"])
def test_mip_model_equal(models, label):
    tr_dir, en_dir = models
    name = cells.file_name(label) + ".mps"
    tr = (tr_dir / "mps" / name).read_bytes()
    en = (en_dir / "mps" / name).read_bytes()
    assert en == tr, f"{label}: the MIP model CBC receives differs"


# ------------------------------------------------------------------ report

def test_report_numbers_and_ids_equal():
    tr_path, en_path = TR_OUTPUT / "rapor.txt", EN_OUTPUT / "report.txt"
    _need(tr_path, en_path)
    problems, _ = compare.report_problems(tr_path.read_text(encoding="utf-8"),
                                          en_path.read_text(encoding="utf-8"),
                                          times=TIMES_FROM_TURKISH_RUN)
    assert not problems, "\n".join(problems[:20])


# ------------------------------------------------------------------- demos

def test_demo_block_transfer_equal():
    tr_path, en_path = TR_SCENARIOS / "blok-transfer.json", EN_SCENARIOS / "block-transfer.json"
    _need(tr_path, en_path)
    skip = set() if TIMES_FROM_TURKISH_RUN else {"solve_time_s"}
    problems, _ = compare.demo_problems(json.loads(tr_path.read_text(encoding="utf-8")),
                                        json.loads(en_path.read_text(encoding="utf-8")), skip)
    assert not problems, "\n".join(problems[:20])


def test_demo_transfer_profit_equal():
    tr_path, en_path = TR_SCENARIOS / "transfer-getirisi.json", EN_SCENARIOS / "transfer-profit.json"
    _need(tr_path, en_path)
    problems, _ = compare.demo_problems(json.loads(tr_path.read_text(encoding="utf-8")),
                                        json.loads(en_path.read_text(encoding="utf-8")))
    assert not problems, "\n".join(problems[:20])


# ------------------------------------------------------------- solve times

def test_solve_times(plans):
    """With the owner's decision on solve times, every published time equals the Turkish run's."""
    if not TIMES_FROM_TURKISH_RUN:
        pytest.skip("solve times: the owner's decision is pending (README, 'Parity: solve times')")
    tr_dir, en_dir = plans
    tr, en = _index(tr_dir), _index(en_dir)
    for label in (cells.label(*c) for c in cells.cells()):
        assert en[label]["seconds"] == tr[label]["sure_sn"], label
