"""`prep` smoke test: every step runs in the toy v4 world and five files come out.

The toy world is the shared library's test fixture, written to a temporary DuckDB file
(`conftest.write_toy_db`, with three online sales at the end of 2024 so that ML trains a
real model).
"""

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest
from conftest import write_toy_db
from retail_analytics import cause_tree, stock

from stockout import prep

pytestmark = pytest.mark.filterwarnings("ignore:Mean of empty slice:RuntimeWarning")

DAILY_COLUMNS = ["date", "store_id", "product_id", "option_id", "stock_before_sales",
                 "gross_sales", "net_sales", "day_state"]
LOSS_COLUMNS = DAILY_COLUMNS + ["estimated_demand", "lost_sales", "lost_sales_plain", "cause",
                                "opportunity"]
FILES = ["daily.parquet", "multipliers.pkl", "lost_sales_naive.parquet",
         "lost_sales_simple.parquet", "lost_sales_ml.parquet"]


@pytest.fixture(scope="module")
def toy_db(tmp_path_factory) -> Path:
    """The toy v4 tables as real tables in a DuckDB file."""
    return write_toy_db(tmp_path_factory.mktemp("data") / "lumoda-v4.duckdb")


@pytest.fixture(scope="module")
def output(toy_db, tmp_path_factory) -> Path:
    directory = tmp_path_factory.mktemp("output")
    prep.main(["--output", str(directory), "--db", str(toy_db)])
    return directory


def test_five_files_and_timing(output):
    for name in FILES:
        assert (output / name).exists(), name
    timing = json.loads((output / "timing.json").read_text(encoding="utf-8"))
    assert set(timing["steps"]) == set(prep.STEPS)
    for step in timing["steps"].values():
        assert step["elapsed_s"] >= 0 and step["peak_gb"] > 0


def test_daily_stores_and_online(output):
    g = pd.read_parquet(output / "daily.parquet")
    assert list(g.columns) == DAILY_COLUMNS
    assert {"S001", "S002", "ONL"} <= set(g["store_id"].astype(str))
    assert set(g["day_state"].astype(str)) <= {"in_stock", "sold_out", "out_of_stock"}
    assert g["date"].min() >= pd.Timestamp("2023-01-01")
    assert g["date"].max() <= pd.Timestamp("2025-12-31")


def test_loss_tables_only_stock_out_days(output):
    g = pd.read_parquet(output / "daily.parquet")
    stocked_out = int((g["day_state"] != "in_stock").sum())
    assert stocked_out > 0
    for name in ("naive", "simple", "ml"):
        k = pd.read_parquet(output / f"lost_sales_{name}.parquet")
        assert set(LOSS_COLUMNS) <= set(k.columns), name
        assert len(k) == stocked_out, name
        assert set(k["day_state"].astype(str)) <= {"sold_out", "out_of_stock"}, name
        assert (k["lost_sales"] >= 0).all() and k["lost_sales"].notna().all(), name
        assert k["cause"].notna().all(), name
        assert (k["estimated_demand"] > 0).any(), name   # in ML: a model was trained (not a constant 0)


def test_parquet_types(output):
    g = pd.read_parquet(output / "daily.parquet")
    assert g["date"].dtype == "datetime64[ns]"
    for c in ("store_id", "product_id", "option_id", "day_state"):
        assert isinstance(g[c].dtype, pd.CategoricalDtype), c
    assert list(g["day_state"].cat.categories) == stock.STATES
    for c in ("stock_before_sales", "gross_sales", "net_sales"):
        assert g[c].dtype == "int32", c
    # a filtered read keeps the whole category universe too
    f = pd.read_parquet(output / "daily.parquet", columns=["store_id", "day_state"],
                        filters=[("day_state", "in", ["out_of_stock"])])
    assert list(f["day_state"].cat.categories) == stock.STATES
    assert list(f["store_id"].cat.categories) == list(g["store_id"].cat.categories)
    for name in ("naive", "simple", "ml"):
        k = pd.read_parquet(output / f"lost_sales_{name}.parquet")
        assert k["date"].dtype == "datetime64[ns]" and k["opportunity"].dtype == "datetime64[ns]"
        for c in ("store_id", "product_id", "day_state", "cause"):
            assert isinstance(k[c].dtype, pd.CategoricalDtype), (name, c)
        assert list(k["day_state"].cat.categories) == stock.STATES
        assert list(k["cause"].cat.categories) == list(cause_tree.BRANCHES)


def _times(directory: Path) -> dict[str, int | None]:
    return {name: (directory / name).stat().st_mtime_ns if (directory / name).exists() else None
            for name in FILES}


@pytest.fixture
def own_output(toy_db, tmp_path) -> Path:
    """Its own output directory for tests that change state (the module output stays intact)."""
    directory = tmp_path / "output"
    prep.main(["--output", str(directory), "--db", str(toy_db)])
    return directory


def test_rebuilt_daily_invalidates_dependants(own_output, toy_db):
    before = _times(own_output)
    prep.main(["--output", str(own_output), "--db", str(toy_db), "--step", "daily"])
    after = _times(own_output)
    assert after["daily.parquet"] != before["daily.parquet"]
    for name in FILES[1:]:
        assert after[name] is None, name                 # dependants deleted
    timing = json.loads((own_output / "timing.json").read_text(encoding="utf-8"))
    assert set(timing["steps"]) == {"daily"}
    prep.main(["--output", str(own_output), "--db", str(toy_db)])   # rebuilds them
    last = _times(own_output)
    assert last["daily.parquet"] == after["daily.parquet"]
    assert all(last[name] is not None for name in FILES)


def test_deleted_daily_reruns_dependants(own_output, toy_db):
    before = _times(own_output)
    (own_output / "daily.parquet").unlink()
    prep.main(["--output", str(own_output), "--db", str(toy_db)])
    after = _times(own_output)
    assert all(after[name] is not None and after[name] != before[name] for name in FILES)


def test_multipliers_invalidate_only_simple(own_output, toy_db):
    before = _times(own_output)
    prep.main(["--output", str(own_output), "--db", str(toy_db), "--step", "multipliers"])
    after = _times(own_output)
    assert after["multipliers.pkl"] != before["multipliers.pkl"]
    assert after["lost_sales_simple.parquet"] is None
    for name in ("daily.parquet", "lost_sales_naive.parquet", "lost_sales_ml.parquet"):
        assert after[name] == before[name], name
    (own_output / "multipliers.pkl").unlink()
    with pytest.raises(FileNotFoundError, match="multipliers"):   # simple's input missing: a clear error
        prep.main(["--output", str(own_output), "--db", str(toy_db), "--step", "simple"])


def test_another_db_invalidates_everything(own_output, toy_db, tmp_path):
    before = _times(own_output)
    copy = tmp_path / "copy.duckdb"
    shutil.copyfile(toy_db, copy)
    prep.main(["--output", str(own_output), "--db", str(copy)])
    after = _times(own_output)
    assert all(after[name] is not None and after[name] != before[name] for name in FILES)
    trace = json.loads((own_output / "source.json").read_text(encoding="utf-8"))
    assert trace["path"] == str(copy.resolve())


def test_existing_step_skipped_asked_step_rerun(output, toy_db):
    def mtime(name):
        return (output / name).stat().st_mtime_ns

    before = {name: mtime(name) for name in FILES}
    prep.main(["--output", str(output), "--db", str(toy_db)])
    assert {name: mtime(name) for name in FILES} == before
    prep.main(["--output", str(output), "--db", str(toy_db), "--step", "naive"])
    assert mtime("lost_sales_naive.parquet") != before["lost_sales_naive.parquet"]
    assert mtime("daily.parquet") == before["daily.parquet"]
    prep.main(["--output", str(output), "--db", str(toy_db), "--rebuild"])
    assert all(mtime(name) != before[name] for name in FILES)
