"""prepare: writing the daily table, the multipliers and the lost-sales table (toy world)."""

from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from retail_analytics import order, prepare

WINDOW = (date(2025, 1, 6), date(2025, 1, 26))


@pytest.fixture
def daily(toy_con, tmp_path):
    path = tmp_path / "daily.parquet"
    prepare.write_daily(toy_con, path, WINDOW)
    return path


def test_daily_stays_in_the_window(daily):
    g = pd.read_parquet(daily)
    assert list(g.columns) == prepare.DAILY_COLUMNS
    assert g["date"].min() >= pd.Timestamp(WINDOW[0])
    assert g["date"].max() <= pd.Timestamp(WINDOW[1])
    assert {"out_of_stock", "sold_out", "in_stock"} <= set(g["day_state"].astype(str))


def test_daily_keeps_canonical_categories(daily):
    # parquet keeps the category universe in canonical order (ONL last), so the codes
    # read back are the codes written
    g = pd.read_parquet(daily)
    stores = list(g["store_id"].cat.categories)
    assert stores == order.sort("store_id", stores) == ["S001", "S002", "ONL"]
    products = list(g["product_id"].cat.categories)
    assert products == order.sort("product_id", products)


def test_target_range_writes_only_the_range_rows(toy_con, daily, tmp_path):
    start, end = date(2025, 1, 9), date(2025, 1, 14)
    full = tmp_path / "full.parquet"
    ranged = tmp_path / "ranged.parquet"
    prepare.write_lost_sales(toy_con, "naive", daily, tmp_path / "none.pkl", full)
    summary = prepare.write_lost_sales(toy_con, "naive", daily, tmp_path / "none.pkl", ranged,
                                       target_range=(start, end))
    t = pd.read_parquet(full)
    a = pd.read_parquet(ranged)

    assert len(a) > 0
    assert a["date"].between(pd.Timestamp(start), pd.Timestamp(end), inclusive="left").all()
    expected = t[(t["date"] >= pd.Timestamp(start)) & (t["date"] < pd.Timestamp(end))]
    assert len(a) < len(t)
    assert len(a) == len(expected)
    key = ["date", "store_id", "product_id"]
    cut = lambda d: d.sort_values(key).reset_index(drop=True)   # noqa: E731
    pd.testing.assert_frame_equal(cut(a), cut(expected))
    assert summary["target_rows"] == len(a)
    assert summary["total_lost_sales"] == pytest.approx(float(expected["lost_sales"].sum()))


def test_target_range_does_not_change_the_training_pool(toy_con, daily, tmp_path):
    full = prepare.write_lost_sales(toy_con, "naive", daily, tmp_path / "none.pkl",
                                    tmp_path / "f.parquet")
    narrow = prepare.write_lost_sales(toy_con, "naive", daily, tmp_path / "none.pkl",
                                      tmp_path / "n.parquet",
                                      target_range=(date(2025, 1, 9), date(2025, 1, 14)))
    assert narrow["pool_rows"] == full["pool_rows"]
    assert set(full) == {"pool_rows", "target_rows", "tail_rows", "total_lost_sales"}


def test_without_causes_no_cause_column(toy_con, daily, tmp_path):
    with_ = tmp_path / "with.parquet"
    without = tmp_path / "without.parquet"
    prepare.write_lost_sales(toy_con, "naive", daily, tmp_path / "none.pkl", with_)
    prepare.write_lost_sales(toy_con, "naive", daily, tmp_path / "none.pkl", without,
                             with_causes=False)
    assert "cause" in pd.read_parquet(with_).columns
    s = pd.read_parquet(without)
    assert "cause" not in s.columns and "opportunity" not in s.columns
    pd.testing.assert_frame_equal(s, pd.read_parquet(with_)[list(s.columns)])


def test_atomic_write_leaves_no_temporary_file(toy_con, daily, tmp_path, monkeypatch):
    lost = tmp_path / "lost.parquet"
    prepare.write_lost_sales(toy_con, "naive", daily, tmp_path / "none.pkl", lost)
    assert not list(tmp_path.glob("*.writing"))

    # if the write is interrupted: the old file stays as it was, the temporary one goes
    lost.write_bytes(b"old")

    def interrupt(self, path, *a, **k):
        Path(path).write_bytes(b"half")
        raise OSError("disk full")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", interrupt)
    with pytest.raises(OSError, match="disk full"):
        prepare.write_lost_sales(toy_con, "naive", daily, tmp_path / "none.pkl", lost)
    assert lost.read_bytes() == b"old"
    assert not list(tmp_path.glob("*.writing"))


def test_unknown_estimator_name_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="unknown estimator"):
        prepare.estimator("none", tmp_path / "m.pkl")


@pytest.mark.filterwarnings("ignore:Mean of empty slice:RuntimeWarning")
def test_multipliers_learn_up_to_learn_end(toy_con, daily, tmp_path):
    path = tmp_path / "multipliers.pkl"
    early = prepare.write_multipliers(toy_con, daily, path, date(2025, 1, 12))
    whole = prepare.write_multipliers(toy_con, daily, path, WINDOW[1])
    assert 0 < early < whole
    assert not list(tmp_path.glob("*.writing"))
    assert prepare.estimator("simple", path) is not None
