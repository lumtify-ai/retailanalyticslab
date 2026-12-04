"""The `prep` step: order, cache, source fingerprint, stale-output check.

The heavy steps (the shared library's `write_daily`/`write_multipliers`/
`write_lost_sales`) are replaced with fakes: what is tested here is the case's flow
rule (which step runs when, with which argument, when an output is invalid). The
shared steps themselves are tested in `cases/shared/tests`; the end-to-end run on the
real data is in the README.
"""

import json
from datetime import date
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from block_transfer import prep

DECISION = date(2025, 11, 3)


@pytest.fixture
def db(tmp_path) -> Path:
    """A small DuckDB file (a real file is enough for the fingerprint)."""
    path = tmp_path / "lumoda-v4.duckdb"
    con = duckdb.connect(str(path))
    con.execute("create table t as select 1 as x")
    con.close()
    return path


@pytest.fixture
def fake(monkeypatch):
    """Replaces the three shared steps and `decision_date` with fakes; records the calls."""
    calls: list[tuple] = []
    state = {"decision": DECISION}

    def write_daily(con, path, span):
        calls.append(("daily", span))
        path.write_bytes(b"daily")
        return 7

    def write_multipliers(con, daily, path, learn_end):
        calls.append(("multipliers", learn_end))
        assert daily.exists()
        path.write_bytes(b"multipliers")
        return 5

    def write_lost_sales(con, name, daily, multipliers, path, target_range=None, with_causes=True):
        calls.append(("lost_sales", name, target_range, with_causes))
        assert daily.exists() and multipliers.exists()
        pd.DataFrame({"date": pd.to_datetime(["2025-11-04", "2025-11-05"]),
                      "store_id": ["A", "B"], "lost_sales": [1.5, 2.5]}).to_parquet(path, index=False)
        return {"pool_rows": 9, "target_rows": 2, "tail_rows": 0, "total_lost_sales": 4.0}

    monkeypatch.setattr(prep, "write_daily", write_daily)
    monkeypatch.setattr(prep, "write_multipliers", write_multipliers)
    monkeypatch.setattr(prep, "write_lost_sales", write_lost_sales)
    monkeypatch.setattr(prep, "decision_date", lambda con, *a, **k: state["decision"])
    return calls, state


def _names(calls):
    return [c[0] for c in calls]


def test_window_decision_and_eight_weeks():
    assert prep.window(date(2025, 11, 3), 8) == (date(2025, 11, 3), date(2025, 12, 29))
    assert prep.window(date(2025, 11, 3), 1) == (date(2025, 11, 3), date(2025, 11, 10))


def test_steps_in_order_and_cached(tmp_path, db, fake):
    calls, _ = fake
    output = tmp_path / "output"
    argv = ["--output", str(output), "--db", str(db)]
    prep.main(argv)
    assert _names(calls) == ["daily", "multipliers", "lost_sales"]
    # the case's values go to the shared steps
    assert calls[0][1] == (date(2023, 1, 1), date(2025, 12, 31))
    assert calls[1][1] == date(2024, 12, 31)
    assert calls[2][1:] == ("simple", (date(2025, 11, 3), date(2025, 12, 29)), False)
    for name in ("daily.parquet", "multipliers.pkl", "lost_sales_simple.parquet", "source.json",
                 "timing.json"):
        assert (output / name).exists(), name
    source = json.loads((output / "source.json").read_text(encoding="utf-8"))
    assert source["decision_date"] == "2025-11-03" and source["measure_weeks"] == 8
    assert source["db"]["path"] == str(db.resolve())
    timing = json.loads((output / "timing.json").read_text(encoding="utf-8"))
    assert set(timing["steps"]) == {"daily", "multipliers", "simple"}
    assert timing["steps"]["simple"]["total_lost_sales"] == 4.0
    assert all(a["elapsed_s"] >= 0 for a in timing["steps"].values())

    calls.clear()
    prep.main(argv)                     # everything is ready: no step runs
    assert calls == []


def test_rebuilding_an_upper_step_rebuilds_the_ones_below(tmp_path, db, fake):
    calls, _ = fake
    output = tmp_path / "output"
    argv = ["--output", str(output), "--db", str(db)]
    prep.main(argv)
    calls.clear()
    (output / "multipliers.pkl").unlink()     # the middle one missing: it and simple are built
    prep.main(argv)
    assert _names(calls) == ["multipliers", "lost_sales"]
    calls.clear()
    (output / "daily.parquet").unlink()       # the top one missing: all
    prep.main(argv)
    assert _names(calls) == ["daily", "multipliers", "lost_sales"]
    calls.clear()
    prep.main(argv + ["--rebuild"])
    assert _names(calls) == ["daily", "multipliers", "lost_sales"]


@pytest.mark.parametrize("change", ["decision", "db"])
def test_output_deleted_when_source_changes(tmp_path, db, fake, change):
    calls, state = fake
    output = tmp_path / "output"
    prep.main(["--output", str(output), "--db", str(db)])
    calls.clear()
    if change == "decision":
        state["decision"] = date(2025, 10, 27)
    else:
        con = duckdb.connect(str(db))
        con.execute("insert into t values (2)")
        con.close()
    prep.main(["--output", str(output), "--db", str(db)])
    assert _names(calls) == ["daily", "multipliers", "lost_sales"]    # all from scratch
    source = json.loads((output / "source.json").read_text(encoding="utf-8"))
    assert source["decision_date"] == state["decision"].isoformat()


def test_output_built_for_another_decision_is_an_error(tmp_path, db, fake):
    _, state = fake
    output = tmp_path / "output"
    prep.main(["--output", str(output), "--db", str(db)])
    con = duckdb.connect(str(db), read_only=True)
    try:
        k = prep.read_loss(output, con, DECISION, 8)
        assert list(k["lost_sales"]) == [1.5, 2.5]
        with pytest.raises(RuntimeError, match="python -m block_transfer.prep"):
            prep.read_loss(output, con, date(2025, 10, 27), 8)    # another decision date
        with pytest.raises(RuntimeError, match="python -m block_transfer.prep"):
            prep.read_loss(output, con, DECISION, 4)               # other measurement weeks
    finally:
        con.close()
    # the db changed (another v4 file): stale even with the same decision date and weeks
    con = duckdb.connect(str(db))
    con.execute("insert into t values (2)")
    con.close()
    con = duckdb.connect(str(db), read_only=True)
    try:
        with pytest.raises(RuntimeError, match="python -m block_transfer.prep"):
            prep.read_loss(output, con, DECISION, 8)
    finally:
        con.close()


def test_missing_output_names_the_command(tmp_path, db):
    con = duckdb.connect(str(db), read_only=True)
    try:
        with pytest.raises(RuntimeError, match=r"python -m block_transfer\.prep"):
            prep.read_loss(tmp_path / "missing", con, DECISION, 8)
        (tmp_path / "empty").mkdir()
        with pytest.raises(RuntimeError, match=r"python -m block_transfer\.prep"):
            prep.read_loss(tmp_path / "empty", con, DECISION, 8)
    finally:
        con.close()
