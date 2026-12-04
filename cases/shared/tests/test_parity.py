"""Parity: the English library on the English data gives the Turkish library's numbers.

CLAUDE.md: every number in an English article must equal the Turkish run's. This file
runs the Turkish shared library (`vakalar/ortak`, its own venv, on the Turkish
dataset) and this library (on the English dataset) through the same plan
(`parity/plan.py`), translates the Turkish output through the glossary
(`parity/translate.py`) and asserts equality:

    - counts and integers: exact;
    - floats: exact (bit for bit), every one; no tolerance is used anywhere;
    - row order: exact. Rows are compared position by position without sorting, and
      categorical columns compare their category order too, which proves the
      canonical order (`retail_analytics.order`) reproduces the Turkish order. Only
      the evaluation breakdowns and the hit labels, whose row order is presentation
      (one row per label, sorted by the label's text; a SQL group-by without order),
      are compared by key.

Coverage: the daily table (stock and day states) in full, 2023–2025, every row; the
clean views; then a fixed subset of seven stores and online (`parity/plan.py` says why
these) for features, neighbour rates, multipliers (learnt and decision-date), the
day profile, the Naive / Simple / ML lost-sales tables with the cause tree, the
lost-sales summaries, the ML estimator with a sampled training set, Simple at a
decision date, the referee (a full generator rerun on both sides) and the evaluation.

Slow (≈ 1 h, several GB; the two referee reruns need ~5 GB each and run one after the
other). Skips with a message when the Turkish venv, the Turkish data or the English
data is missing. Environment:

    LUMODA_TR_SHARED_PYTHON  the Turkish venv's python (vakalar/ortak/.venv)
    LUMODA_TR_V4_DB          the Turkish dataset (lumoda-v4.duckdb, release veri-v4)
    LUMODA_V4_DB             the English dataset (default data/output/en/lumoda-v4.duckdb)
    LUMODA_PARITY_DIR        where both sides write (default output/parity)
    LUMODA_PARITY_REUSE=1    reuse finished job outputs instead of rerunning them
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from retail_analytics import source

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "parity"))
import plan  # noqa: E402
import translate as tr  # noqa: E402

pytestmark = [pytest.mark.parity, pytest.mark.data]

TURKISH_REPO = Path(r"C:\Claude\perakendeanalitigi")
TR_PYTHON = Path(os.environ.get("LUMODA_TR_SHARED_PYTHON")
                 or TURKISH_REPO / "vakalar" / "ortak" / ".venv" / "Scripts" / "python.exe")
TR_DB = Path(os.environ.get("LUMODA_TR_V4_DB")
             or TURKISH_REPO / "veri" / "cikti" / "lumoda-v4.duckdb")
OUT = Path(os.environ.get("LUMODA_PARITY_DIR") or HERE.parent / "output" / "parity")
REUSE = os.environ.get("LUMODA_PARITY_REUSE") == "1"


def _missing() -> str | None:
    if not TR_PYTHON.exists():
        return f"no Turkish shared-library venv at {TR_PYTHON} (set LUMODA_TR_SHARED_PYTHON)"
    if not TR_DB.exists():
        return f"no Turkish dataset at {TR_DB} (set LUMODA_TR_V4_DB)"
    if not source.DEFAULT_PATH.exists():
        return f"no English dataset at {source.DEFAULT_PATH} ({source.BUILD})"
    return None


def _run(side: str, job: str, **inputs: Path) -> Path:
    """Runs one job on one side in a subprocess; returns its output directory."""
    out = OUT / side / job
    if REUSE and (out / "done.json").exists():
        return out
    (out / "done.json").unlink(missing_ok=True)
    python = TR_PYTHON if side == "tr" else Path(sys.executable)
    script = HERE / "parity" / f"{side}_job.py"
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PERAKENDE_V4_DB=str(TR_DB))
    args = [str(python), str(script), job, str(out)]
    for name, path in inputs.items():
        args += [f"--{name}", str(path)]
    done = subprocess.run(args, env=env, capture_output=True, text=True, encoding="utf-8",
                          errors="replace")
    if done.returncode != 0:
        pytest.fail(f"{side} {job} failed:\n{done.stderr[-4000:]}")
    return out


def _both(job: str, **inputs) -> tuple[Path, Path]:
    """The Turkish job, then the English one (never side by side: memory)."""
    return (_run("tr", job, **{k: v[0] for k, v in inputs.items()}),
            _run("en", job, **{k: v[1] for k, v in inputs.items()}))


@pytest.fixture(scope="session")
def daily():
    reason = _missing()
    if reason:
        pytest.skip(reason)
    return _both("daily")


@pytest.fixture(scope="session")
def subset(daily):
    return _both("subset", input=daily)


@pytest.fixture(scope="session")
def mults(subset):
    return _both("multipliers", input=subset)


@pytest.fixture(scope="session")
def estimators(subset, mults):
    return _both("estimators", input=subset, multipliers=mults)


@pytest.fixture(scope="session")
def referee(daily):
    return _both("referee")


@pytest.fixture(scope="session")
def evaluation(subset, estimators, referee):
    return _both("evaluate", input=subset, estimators=estimators, referee=referee)


# ------------------------------------------------------------------ helpers

def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def assert_same(tr_df: pd.DataFrame, en_df: pd.DataFrame, what: str) -> None:
    """Translated Turkish frame == English frame: same columns, dtypes, categories (and
    their order), rows in the same order, every value bit for bit."""
    t = tr.frame(tr_df)
    assert list(t.columns) == list(en_df.columns), what
    for c in t.columns:
        a, b = t[c], en_df[c]
        if isinstance(a.dtype, pd.CategoricalDtype) or isinstance(b.dtype, pd.CategoricalDtype):
            assert list(a.cat.categories) == list(b.cat.categories), f"{what}.{c}: categories"
            assert np.array_equal(a.cat.codes.to_numpy(), b.cat.codes.to_numpy()), \
                f"{what}.{c}: " + tr.first_difference(a.cat.codes.to_numpy(), b.cat.codes.to_numpy())
            continue
        assert a.dtype == b.dtype, f"{what}.{c}: {a.dtype} != {b.dtype}"
        av, bv = a.to_numpy(), b.to_numpy()
        if av.dtype.kind == "f":
            same = np.array_equal(av, bv, equal_nan=True)
        else:
            same = len(av) == len(bv) and bool((pd.Series(av) == pd.Series(bv))
                                               .where(pd.Series(av).notna(), pd.Series(bv).isna())
                                               .all())
        assert same, f"{what}.{c}: " + tr.first_difference(av, bv)


def _parquet(d: tuple[Path, Path], name_tr: str, name_en: str | None = None):
    return pd.read_parquet(d[0] / name_tr), pd.read_parquet(d[1] / (name_en or name_tr))


# --------------------------------------------------------------- clean views, stock

def test_clean_views_and_counts(daily):
    t, e = _json(daily[0] / "counts.json"), _json(daily[1] / "counts.json")
    assert t == e
    assert e["sales"] - e["clean_sales"] > 0          # the duplicated rows were dropped


def test_transit_days(daily):
    t, e = _json(daily[0] / "transit.json"), _json(daily[1] / "transit.json")
    assert tr.mapping(t, keys=lambda k: tr.G.id("store_id", k)) == e


def test_daily_table_every_row(daily):
    """The whole daily table, 2023–2025: stock before sales, gross and net sales, day
    state, ids and their category order, row by row (row group by row group)."""
    a, b = pq.ParquetFile(daily[0] / "daily.parquet"), pq.ParquetFile(daily[1] / "daily.parquet")
    assert a.metadata.num_rows == b.metadata.num_rows
    assert a.num_row_groups == b.num_row_groups
    for g in range(a.num_row_groups):
        assert_same(a.read_row_group(g).to_pandas(), b.read_row_group(g).to_pandas(),
                    f"daily row group {g}")


def test_hit_labels(daily):
    t, e = _parquet(daily, "hit.parquet")
    tmap = {tr.G.id("option_id", o): tr.library_value(v)
            for o, v in zip(t["option_id"], t["label"])}
    assert tmap == dict(zip(e["option_id"], e["label"]))


# --------------------------------------------------------------- features

def test_subset(subset):
    a, b = pq.ParquetFile(subset[0] / "subset.parquet"), pq.ParquetFile(subset[1] / "subset.parquet")
    assert a.metadata.num_rows == b.metadata.num_rows > 0
    for g in range(a.num_row_groups):
        assert_same(a.read_row_group(g).to_pandas(), b.read_row_group(g).to_pandas(),
                    f"subset row group {g}")


def test_features(subset):
    t, e = _parquet(subset, "features.parquet")
    assert len(e) > 0
    assert_same(t, e, "features")


def test_neighbour_rates(subset):
    t, e = _parquet(subset, "neighbours.parquet")
    assert_same(t, e, "neighbour_rates")


# --------------------------------------------------------------- multipliers

def _assert_multipliers(m, name: str) -> None:
    t, e = _json(m[0] / f"{name}.json"), _json(m[1] / f"{name}.json")
    assert {(tr.library_value(k), g): v for k, g, v in t["hafta_gunu"]} == \
        {(k, g): v for k, g, v in e["weekday"]}
    assert tr.mapping(t["ozel_gun"], keys=tr.library_value) == e["special_day"]
    category = lambda k: k if k == "*" else tr.G.lookup("category", k)  # noqa: E731
    assert tr.mapping(t["esneklik_kampanya"], keys=category) == e["promotion_elasticity"]
    assert tr.mapping(t["esneklik_markdown"], keys=category) == e["markdown_elasticity"]
    assert_same(*_parquet(m, f"{name}_yasam.parquet", f"{name}_life_cycle.parquet"),
                f"{name}.life_cycle")
    assert_same(*_parquet(m, f"{name}_beden_payi.parquet", f"{name}_size_share.parquet"),
                f"{name}.size_share")


def test_multipliers_learnt(mults):
    assert _json(mults[0] / "learn_rows.json") == _json(mults[1] / "learn_rows.json")
    _assert_multipliers(mults, "multipliers")


def test_multipliers_at_decision_date(mults):
    assert_same(*_parquet(mults, "closed_seasons.parquet"), "closed_seasons")
    _assert_multipliers(mults, "multipliers_closed")


def test_day_profile(mults):
    assert_same(*_parquet(mults, "day_profile.parquet"), "day_profile")


# --------------------------------------------------------------- estimators, lost sales

@pytest.mark.parametrize("name", ["naive", "simple", "ml"])
def test_lost_sales_table(estimators, name):
    """Estimated demand, lost sales (Poisson excess), plain loss, cause and
    opportunity for every out-of-stock and sold-out row of the subset."""
    t, e = _parquet(estimators, f"lost_{name}.parquet")
    assert len(e) > 0
    assert_same(t, e, f"lost_{name}")


def test_prepare_summaries(estimators):
    t, e = _json(estimators[0] / "lost_summaries.json"), _json(estimators[1] / "lost_summaries.json")
    assert {k: tr.result(v) for k, v in t.items()} == e


@pytest.mark.parametrize("level", list(plan.SUMMARY_LEVELS_EN))
def test_lost_sales_summary(estimators, level):
    assert_same(*_parquet(estimators, f"summary_{level}.parquet"), f"summary {level}")


def test_ml_with_sampled_training_rows(estimators):
    """ML trained on a 300k random draw (by row position) from more in-stock rows: the
    draw and the LightGBM categorical codes follow the canonical order."""
    t, e = _json(estimators[0] / "ml_sample.json"), _json(estimators[1] / "ml_sample.json")
    assert t["training_rows"] == e["training_rows"] == plan.ML_SAMPLE
    assert [tr.column(c) for c in t["columns"]] == e["columns"]
    assert_same(*_parquet(estimators, "ml_sample.parquet"), "ml_sample")


def test_simple_at_decision_date(estimators):
    assert_same(*_parquet(estimators, "simple_decision.parquet"), "simple_decision")


# --------------------------------------------------------------- referee, evaluation

def test_referee(referee):
    """The referee reruns the generator on both sides; the English one relabels its
    output. Every row of unmet demand and substitute sales, in order."""
    t, e = _json(referee[0] / "meta.json"), _json(referee[1] / "meta.json")
    assert all(t["dogrulama"].values()) and all(e["checks"].values())
    assert tr.result(t["dogrulama"]) == e["checks"]
    assert tr.mapping(t["toplamlar"], keys=tr.key) == e["totals"]
    assert {tr.HIDDEN[k]: v for k, v in t["satir_sayilari"].items()} == e["row_counts"]
    assert t["tohum"] == e["seed"]
    for name_tr, name_en in (("karsilanmayan", "unmet_demand"),
                             ("ikame_alinan", "substitute_sales")):
        a = pd.read_parquet(referee[0] / f"{name_tr}.parquet")
        b = pd.read_parquet(referee[1] / f"{name_en}.parquet")
        for c in ("magaza_id", "urun_id"):          # ids as text: file category order aside
            a[c] = a[c].astype(str)
        for c in ("store_id", "product_id"):
            b[c] = b[c].astype(str)
        assert_same(a, b, f"referee {name_en}")


def test_evaluation(evaluation):
    t, e = _json(evaluation[0] / "evaluate.json"), _json(evaluation[1] / "evaluate.json")
    # the outer keys (estimator, then the job's own measure names) are the plan's
    assert {k: {m: tr.result(r) for m, r in v.items()} for k, v in t.items()} == e
    for name in ("simple", "ml"):
        assert_same(*_parquet(evaluation, f"matched_{name}.parquet"), f"matched_{name}")


@pytest.mark.parametrize("name", ["simple", "ml"])
def test_evaluation_breakdowns(evaluation, name):
    t, e = _parquet(evaluation, f"breakdowns_{name}.parquet")
    value = [tr.G.lookup("line", v) if k == "line" else tr.library_value(v)
             for k, v in zip(t["kirilim"], t["deger"])]
    head = pd.DataFrame({"breakdown": t["kirilim"].map(tr.library_value), "value": value})
    t = pd.concat([head, tr.frame(t.drop(columns=["kirilim", "deger"]))], axis=1)
    key = ["breakdown", "value"]
    t = t.sort_values(key, ignore_index=True)
    e = e.sort_values(key, ignore_index=True)
    pd.testing.assert_frame_equal(t, e, check_exact=True)
