"""`report.py` tests: `prep` outputs in the toy v4 world + a fake referee.

The toy world is the shared library's fixture (`conftest.write_toy_db`, the same set-up
as `test_prep.py`). The fake referee writes unmet demand to two of the 2025 rows of the
Simple loss table, to one eligible day not in the loss table (in stock) and to one
ineligible cell-day.
"""

import json
from pathlib import Path

import pandas as pd
import pytest
from conftest import write_toy_db
from retail_analytics import evaluate

import report
from stockout import prep

pytestmark = pytest.mark.filterwarnings("ignore:Mean of empty slice:RuntimeWarning")

HEADINGS = ["=== DATA ===", "=== STORY ===", "=== MULTIPLIERS ===", "=== ESTIMATION ===",
            "=== DECOMPOSITION ===", "=== LUMODA ===", "=== CAUSE TREE ==="]


@pytest.fixture(scope="module")
def toy_db(tmp_path_factory) -> Path:
    return write_toy_db(tmp_path_factory.mktemp("data") / "lumoda-v4.duckdb")


@pytest.fixture(scope="module")
def output(toy_db, tmp_path_factory) -> Path:
    directory = tmp_path_factory.mktemp("output")
    prep.main(["--output", str(directory), "--db", str(toy_db)])
    return directory


@pytest.fixture(scope="module")
def fake_referee(output, tmp_path_factory) -> Path:
    directory = tmp_path_factory.mktemp("referee")
    k = pd.read_parquet(output / "lost_sales_simple.parquet")
    k = k[k["date"].dt.year == 2025].head(2)
    assert len(k) == 2
    g = pd.read_parquet(output / "daily.parquet", filters=[("day_state", "in", ["in_stock"])])
    in_stock = g[g["date"].dt.year == 2025].head(1)
    rows = [(r.date, str(r.store_id), str(r.product_id), 3, 0, 3, 1, 2) for r in k.itertuples()]
    rows += [(r.date, str(r.store_id), str(r.product_id), 2, 1, 1, 0, 1) for r in in_stock.itertuples()]
    rows.append((pd.Timestamp("2025-01-08"), "S002", "MDL0001-BLK-L", 1, 0, 1, 1, 0))
    unmet = pd.DataFrame(rows, columns=["date", "store_id", "product_id", "demand", "own_sales",
                                        "unmet_demand", "substituted", "permanent_loss"])
    unmet.to_parquet(directory / "unmet_demand.parquet", index=False)
    pd.DataFrame({"date": pd.Series(dtype="datetime64[ns]"), "store_id": pd.Series(dtype=str),
                  "product_id": pd.Series(dtype=str), "units": pd.Series(dtype="int32")}
                 ).to_parquet(directory / "substitute_sales.parquet", index=False)
    (directory / "meta.json").write_text(json.dumps({"seed": 0}), encoding="utf-8")
    return directory


@pytest.fixture(autouse=True)
def toy_story(monkeypatch):
    """The owner's choice is in the real data; in the toy the default choice is a toy cell-day
    (S001 × MDL0001-BLK-M is out_of_stock on 2025-01-09, the base scenario)."""
    monkeypatch.setattr(report, "STORY_CHOICE", ("MDL0001-BLK", "S001", "2025-01-09"))


def _argv(output, db, referee_dir):
    return ["--output", str(output), "--db", str(db), "--referee", str(referee_dir)]


def test_english_number_format():
    assert report.s(1234567) == "1,234,567"
    assert report.s(0.555, 2) == "0.56"
    assert report.s(-3.2, 1) == "−3.2"
    assert report.pct(0.1234) == "12.3%"
    assert report.spct(-0.032) == "−3.2%"
    assert report.spct(0.027) == "+2.7%"
    assert report.mn(3456789) == "3.5 million"
    assert report.s(float("nan")) == "—"


def test_report_headings(output, toy_db, fake_referee, capsys):
    assert report.main(_argv(output, toy_db, fake_referee)) == 0
    text = capsys.readouterr().out
    places = [text.find(b) for b in HEADINGS]
    assert all(p >= 0 for p in places), dict(zip(HEADINGS, places))
    assert places == sorted(places)
    # the fake referee's 2025 unmet demand: 3 + 3 (in the loss table) + 1 (in stock) + 1 (outside)
    assert "the referee's 2025 unmet demand: 8 units" in text
    assert "on the cell-days in the loss table (Σ unmet above): 6 units" in text
    assert "not in this data" in text
    assert "the owner's choice, the fiction gate (R25); strict search: criteria not met:" in text
    assert "central warehouse, Ali MDL0001-BLK-M:" in text and "operational" in text
    assert "restock (the chosen store" in text and "Branch × operational / final stock-out" in text


def test_story_search(output, toy_db, fake_referee, capsys):
    assert report.main(_argv(output, toy_db, fake_referee) + ["--story", "search"]) == 0
    assert "no story candidate" in capsys.readouterr().out


def test_conservation_check():
    report.conservation("equal", 10.0, 10.0 + 1e-12)
    with pytest.raises(report.ConservationError, match="not equal"):
        report.conservation("not equal", 10.0, 9.0)


def test_report_stops_when_conservation_breaks(output, toy_db, fake_referee, monkeypatch):
    original = evaluate.breakdowns

    def broken(matched, con, estimate="lost_sales"):
        df = original(matched, con, estimate)
        return df.iloc[1:].reset_index(drop=True) if len(df) > 1 else df.iloc[0:0]

    monkeypatch.setattr(evaluate, "breakdowns", broken)
    with pytest.raises(report.ConservationError):
        report.main(_argv(output, toy_db, fake_referee))


def test_missing_output_names_the_command(output, toy_db, fake_referee, tmp_path, capsys):
    empty = tmp_path / "empty"
    empty.mkdir()
    assert report.main(_argv(empty, toy_db, fake_referee)) != 0
    assert "python -m stockout.prep" in capsys.readouterr().err
    assert report.main(_argv(output, toy_db, tmp_path / "no_referee")) != 0
    assert "python -m retail_analytics.referee" in capsys.readouterr().err


def test_story_by_hand(output, toy_db, fake_referee, capsys):
    # S001 × MDL0001-BLK-M is out_of_stock on 2025-01-09 (the toy world's base scenario)
    argv = _argv(output, toy_db, fake_referee)
    assert report.main(argv + ["--story", "MDL0001-BLK,S001,2025-01-09"]) == 0
    text = capsys.readouterr().out
    assert "chosen by hand (--story); strict search: criteria not met:" in text
    assert "outside the loss table" in text
    # no out_of_stock size in that store on that day: a clear error
    assert report.main(argv + ["--story", "MDL0001-BLK,S002,2025-01-20"]) == 2
    assert "no out_of_stock size" in capsys.readouterr().err


def test_final_stockout_includes_a_cell_never_in_stock():
    # A: last in-stock opening 01-05 -> 01-04 operational, 01-06 final; B: never opened in stock -> final (R26)
    df = pd.DataFrame({"date": pd.to_datetime(["2025-01-04", "2025-01-06", "2025-01-03"]),
                       "store_id": pd.Categorical(["S1", "S1", "S1"]),
                       "product_id": pd.Categorical(["A", "A", "B"])})
    last = pd.DataFrame({"m": ["S1", "S1"], "u": ["A", "B"],
                         "last": pd.to_datetime(["2025-01-05", None])})
    final, never = report._is_final_stockout(df, last)
    assert final.tolist() == [False, True, True] and never.tolist() == [False, False, True]


def test_loss_on_a_sold_out_last_in_stock_day_is_final():
    # A's last in-stock opening is 01-05 and it sold out that day (a loss row): that day's loss
    # is a final stock-out; the sold-out day on 01-04 is operational, as the cell was restocked
    df = pd.DataFrame({"date": pd.to_datetime(["2025-01-04", "2025-01-05"]),
                       "store_id": pd.Categorical(["S1", "S1"]),
                       "product_id": pd.Categorical(["A", "A"])})
    last = pd.DataFrame({"m": ["S1"], "u": ["A"], "last": pd.to_datetime(["2025-01-05"])})
    final, _ = report._is_final_stockout(df, last)
    assert final.tolist() == [False, True]


def test_report_stops_when_source_json_does_not_match(output, toy_db, fake_referee, tmp_path, capsys):
    import shutil
    copy = tmp_path / "output"
    shutil.copytree(output, copy)
    trace = json.loads((copy / "source.json").read_text(encoding="utf-8"))
    (copy / "source.json").write_text(json.dumps({**trace, "size": trace["size"] + 1}), encoding="utf-8")
    assert report.main(_argv(copy, toy_db, fake_referee)) == 2
    assert "built from another v4 file" in capsys.readouterr().err
    (copy / "source.json").unlink()
    assert report.main(_argv(copy, toy_db, fake_referee)) == 2
    assert "source.json does not exist" in capsys.readouterr().err
