"""Parity: the English lost-sales run gives the Turkish run's numbers.

CLAUDE.md: every number in an English article comes from a run in this repository, and
a test shows it equals the Turkish run's. The Turkish run is the Turkish case's outputs
(`vakalar/yok-satma/cikti`: `rapor.txt`, the source of every number in the five Turkish
articles, `gunluk.parquet`, `carpanlar.pkl`, `kayip_naif/basit/ml.parquet`, `sure.json`).
This file compares this case's `output/` with them after translating the Turkish side
through the glossary. Nothing here reruns the Turkish pipeline; the Turkish side is only
read (the multipliers pickle is dumped to plain files by `parity/tr_dump_multipliers.py`
in the Turkish case venv, because only the Turkish code can unpickle it).

    daily         `daily.parquet` = `gunluk.parquet`, row group by row group: ids, day
                  states and their category order, every count
    multipliers   `multipliers.pkl` = `carpanlar.pkl`: weekday, special days, both
                  elasticities, the life-cycle and size-share tables, bit for bit
    loss tables   `lost_sales_{naive,simple,ml}.parquet` = `kayip_{naif,basit,ml}.parquet`,
                  row for row in batches, every float bit for bit; the categorical
                  columns' categories (their order too) and codes over the whole file
    timing        the row counts and Σ lost_sales of `timing.json` = `sure.json`'s
                  (seconds and memory are measured, not computed)
    report        `report.txt` against `rapor.txt` line by line: the same number of lines;
                  on each line the same numbers in the same order (Turkish 1.234,5 /
                  %12,3 / −%3,2; English 1,234.5 / 12.3% / −3.2%; signs kept) and the same
                  store, option, order and DC ids (Turkish ids through the glossary)
    toy report    both cases on their toy worlds (`parity/toy_tr.py`, `parity/toy_en.py`;
                  seconds): the two reports line by line, as above. Needs no full run, so
                  it checks the report's line structure before the pipeline

Exact equality everywhere, no tolerance. The tests skip with a message naming what is
missing. Environment:

    LUMODA_TR_LS_CASE     the Turkish case (default C:\\Claude\\perakendeanalitigi\\vakalar\\yok-satma)
    LUMODA_TR_LS_OUTPUT   its outputs (default <case>/cikti)
    LUMODA_TR_LS_PYTHON   its venv python (default <case>/.venv/Scripts/python.exe)
    LUMODA_PARITY_DIR     where the dumps and toy runs go (default output/parity)
    LUMODA_PARITY_REUSE=1 reuse finished dumps and toy runs
"""

import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
from retail_lab_data import glossary

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = ROOT.parents[1]
sys.path.insert(0, str(REPO / "cases" / "shared" / "tests" / "parity"))
import translate as T  # noqa: E402  (the shared parity's glossary translation)

from parity import lines  # noqa: E402

pytestmark = [pytest.mark.parity]

TR_CASE = Path(os.environ.get("LUMODA_TR_LS_CASE")
               or r"C:\Claude\perakendeanalitigi\vakalar\yok-satma")
TR_OUTPUT = Path(os.environ.get("LUMODA_TR_LS_OUTPUT") or TR_CASE / "cikti")
TR_PYTHON = Path(os.environ.get("LUMODA_TR_LS_PYTHON") or TR_CASE / ".venv" / "Scripts" / "python.exe")
EN_OUTPUT = ROOT / "output"
WORK = Path(os.environ.get("LUMODA_PARITY_DIR") or EN_OUTPUT / "parity")
REUSE = os.environ.get("LUMODA_PARITY_REUSE") == "1"
BATCH = 1_000_000

G = glossary.load()
LIBRARY: dict[str, dict[str, str]] = {}
for _r in G.rows("library.tsv"):
    LIBRARY.setdefault(_r["kind"], {})[_r["name_tr"]] = _r["name_en"]
ESTIMATORS = {tr: LIBRARY["ls_key"][tr] for tr in ("naif", "basit", "ml")}


def _need(*paths: Path) -> None:
    missing = [str(p) for p in paths if not Path(p).exists()]
    if missing:
        pytest.skip("missing: " + ", ".join(missing))


def _run_tr(script: str, *args: str, out: Path) -> Path:
    """Runs a helper in the Turkish case venv (from the Turkish case directory)."""
    if REUSE and (out / "done.json").exists():
        return out
    (out / "done.json").unlink(missing_ok=True)
    done = subprocess.run([str(TR_PYTHON), "-W", "ignore", str(HERE / "parity" / script), *args],
                          cwd=str(TR_CASE), capture_output=True, text=True, encoding="utf-8",
                          errors="replace", env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    if done.returncode != 0:
        pytest.fail(f"{script} failed:\n{done.stderr[-4000:]}")
    return out


# --------------------------------------------------------------- comparison

def _same_column(t: pd.Series, e: pd.Series, what: str) -> None:
    """A translated Turkish column == the English column: values bit for bit, NaN = NaN;
    categoricals by value (their categories are checked over the whole file)."""
    if isinstance(t.dtype, pd.CategoricalDtype) or isinstance(e.dtype, pd.CategoricalDtype):
        a, b = t.astype(object).to_numpy(), e.astype(object).to_numpy()
        same = len(a) == len(b) and all((x == y) or (x != x and y != y) for x, y in zip(a, b))
        assert same, f"{what}: " + T.first_difference(a, b)
        return
    assert t.dtype == e.dtype, f"{what}: {t.dtype} != {e.dtype}"
    a, b = t.to_numpy(), e.to_numpy()
    if a.dtype.kind == "f":
        same = np.array_equal(a, b, equal_nan=True)
    else:
        same = bool((pd.Series(a) == pd.Series(b)).where(pd.Series(a).notna(), pd.Series(b).isna()).all())
    assert same, f"{what}: " + T.first_difference(a, b)


def assert_same_frame(tr_df: pd.DataFrame, en_df: pd.DataFrame, what: str) -> None:
    t = T.frame(tr_df)
    assert list(t.columns) == list(en_df.columns), what
    assert len(t) == len(en_df), f"{what}: {len(en_df)} != {len(t)} rows"
    for c in t.columns:
        _same_column(t[c].reset_index(drop=True), en_df[c].reset_index(drop=True), f"{what}.{c}")


def assert_same_parquet(tr_path: Path, en_path: Path, what: str) -> None:
    """Two parquet files equal after translation: row for row in batches; every
    categorical column's categories (in order) and codes over the whole file."""
    a, b = pq.ParquetFile(tr_path), pq.ParquetFile(en_path)
    assert a.metadata.num_rows == b.metadata.num_rows, what
    for i, (x, y) in enumerate(zip(a.iter_batches(batch_size=BATCH), b.iter_batches(batch_size=BATCH))):
        assert_same_frame(x.to_pandas(), y.to_pandas(), f"{what} batch {i}")
    tr_columns = a.schema_arrow.names
    for c_tr in tr_columns:
        tc = pd.read_parquet(tr_path, columns=[c_tr])
        if not isinstance(tc[c_tr].dtype, pd.CategoricalDtype):
            continue
        t = T.frame(tc).iloc[:, 0]
        e = pd.read_parquet(en_path, columns=[t.name])[t.name]
        assert list(t.cat.categories) == list(e.cat.categories), f"{what}.{t.name}: categories"
        assert np.array_equal(t.cat.codes.to_numpy(), e.cat.codes.to_numpy()), f"{what}.{t.name}: codes"
        del tc, t, e


# --------------------------------------------------------------- the run's tables

def test_daily_equal_row_group_by_row_group():
    tr_path, en_path = TR_OUTPUT / "gunluk.parquet", EN_OUTPUT / "daily.parquet"
    _need(tr_path, en_path)
    a, b = pq.ParquetFile(tr_path), pq.ParquetFile(en_path)
    assert a.metadata.num_rows == b.metadata.num_rows == 69_380_499
    assert a.num_row_groups == b.num_row_groups
    for g in range(a.num_row_groups):
        t = T.frame(a.read_row_group(g).to_pandas())
        e = b.read_row_group(g).to_pandas()
        assert list(t.columns) == list(e.columns)
        for c in t.columns:
            if isinstance(t[c].dtype, pd.CategoricalDtype):
                assert list(t[c].cat.categories) == list(e[c].cat.categories), f"row group {g}.{c}"
                assert np.array_equal(t[c].cat.codes.to_numpy(), e[c].cat.codes.to_numpy()), \
                    f"row group {g}.{c}: " + T.first_difference(t[c].cat.codes.to_numpy(),
                                                                 e[c].cat.codes.to_numpy())
            else:
                _same_column(t[c], e[c], f"row group {g}.{c}")


@pytest.mark.parametrize("tr_name", list(ESTIMATORS))
def test_loss_table_equal(tr_name):
    en_name = ESTIMATORS[tr_name]
    tr_path, en_path = TR_OUTPUT / f"kayip_{tr_name}.parquet", EN_OUTPUT / f"lost_sales_{en_name}.parquet"
    _need(tr_path, en_path)
    assert_same_parquet(tr_path, en_path, f"lost_sales_{en_name}")


def test_multipliers_equal():
    tr_path, en_path = TR_OUTPUT / "carpanlar.pkl", EN_OUTPUT / "multipliers.pkl"
    _need(tr_path, en_path, TR_PYTHON)
    dump = _run_tr("tr_dump_multipliers.py", str(tr_path), str(WORK / "tr_multipliers"),
                   out=WORK / "tr_multipliers")
    t = json.loads((dump / "multipliers.json").read_text(encoding="utf-8"))
    with open(en_path, "rb") as f:
        e = pickle.load(f)
    assert {(T.library_value(k), g): v for k, g, v in t["hafta_gunu"]} == e.weekday
    assert {T.library_value(k): v for k, v in t["ozel_gun"].items()} == e.special_day
    category = lambda k: k if k == "*" else G.lookup("category", k)  # noqa: E731
    assert {category(k): v for k, v in t["esneklik_kampanya"].items()} == e.promotion_elasticity
    assert {category(k): v for k, v in t["esneklik_markdown"].items()} == e.markdown_elasticity
    assert_same_frame(pd.read_parquet(dump / "yasam.parquet"), e.life_cycle.reset_index(drop=True),
                      "life_cycle")
    assert_same_frame(pd.read_parquet(dump / "beden_payi.parquet"), e.size_share.reset_index(drop=True),
                      "size_share")


def test_timing_row_counts_equal():
    tr_path, en_path = TR_OUTPUT / "sure.json", EN_OUTPUT / "timing.json"
    _need(tr_path, en_path)
    tr = json.loads(tr_path.read_text(encoding="utf-8"))["adimlar"]
    en = json.loads(en_path.read_text(encoding="utf-8"))["steps"]
    measured = {"saniye", "tepe_gb", "surec_tepe_gb"}         # measured, not computed
    assert set(en) == {LIBRARY["ls_key"][s] for s in tr}
    for step_tr, values in tr.items():
        step_en = LIBRARY["ls_key"][step_tr]
        for k, v in values.items():
            if k not in measured:
                assert en[step_en][LIBRARY["ls_key"][k]] == v, (step_en, k)


# ------------------------------------------------------------------ report

def test_number_parser():
    assert lines.numbers("satış 1.091 (%59,0); −%3,2 ve −12.503 TL; 13,5; 2025-05-12; MDL0548", True) == \
        ["1091", "59.0", "-3.2", "-12503", "13.5", "2025", "-5", "-12"]
    assert lines.numbers("sales 1,091 (59.0%); −3.2% and −12,503 TRY; 13.5; 2025-05-12; MDL0548", False) == \
        ["1091", "59.0", "-3.2", "-12503", "13.5", "2025", "-5", "-12"]
    assert lines.ids("sipariş SP02361 (surekli, MDL0047-IND-M) DEPO → M022", True) == \
        ["PO02361", "MDL0047-IND", "DC", "S022"]
    assert lines.ids("order PO02361 (continuous, MDL0047-IND-M) DC → S022 at the DC", False) == \
        ["PO02361", "MDL0047-IND", "DC", "S022"]


def test_report_numbers_and_ids_equal():
    tr_path, en_path = TR_OUTPUT / "rapor.txt", EN_OUTPUT / "report.txt"
    _need(tr_path, en_path)
    problems = lines.compare(tr_path.read_text(encoding="utf-8"), en_path.read_text(encoding="utf-8"))
    assert not problems, f"{len(problems)} problems:\n" + "\n".join(problems[:20])


def test_toy_report_numbers_and_ids_equal():
    """Both cases on their toy worlds: the same report, line by line (no full run needed)."""
    _need(TR_PYTHON, TR_CASE / "rapor.py")
    tr = _run_tr("toy_tr.py", str(WORK / "toy_tr"), out=WORK / "toy_tr")
    en = WORK / "toy_en"
    if not (REUSE and (en / "done.json").exists()):
        (en / "done.json").unlink(missing_ok=True)
        done = subprocess.run([sys.executable, str(HERE / "parity" / "toy_en.py"), str(en)],
                              cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8",
                              errors="replace", env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        assert done.returncode == 0, done.stderr[-4000:]
    for tr_name, en_name in (("rapor_default.txt", "report_default.txt"),
                             ("rapor_arama.txt", "report_search.txt")):
        problems = lines.compare((tr / tr_name).read_text(encoding="utf-8"),
                                 (en / en_name).read_text(encoding="utf-8"))
        assert not problems, f"{en_name}: {len(problems)} problems:\n" + "\n".join(problems[:20])
