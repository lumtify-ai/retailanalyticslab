"""`warehouse_to_store.forecast`: LightGBM features (two paths, one function), the
training set, the content identity.

The toy world (`_world`): two physical stores (S0 Mall, S1 High Street) and ONL; three
options (o0 two sizes, o1 one size, o2 two sizes). The calendar starts on the world's day
0 (2022-07-04, a Monday); the offline matrix from `OFFLINE_START` (2023-01-01, the
world's day 181). The two paths must give the same feature table for the same date.
"""

import pickle
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from warehouse_to_store import forecast, source
from warehouse_to_store.constants import GAME_START, TRAINING_END
from warehouse_to_store.forecast import FEATURES, OFFLINE_START, Forecaster

DAY0 = pd.Timestamp("2022-07-04")
N = 1000                     # 2022-07-04 .. 2025-03-30
HOLIDAYS = ("2024-03-06", "2024-03-07")
BF = ("2023-11-24",)


def _world():
    sku_option = np.array([0, 0, 1, 2, 2])
    cm, cs = [], []
    for m in (0, 1, 2):                                   # 2 = ONL
        for s in range(len(sku_option)):
            cm.append(m)
            cs.append(s)
    cm, cs = np.array(cm), np.array(cs)
    t = pd.DataFrame({"date": pd.date_range(DAY0, periods=N, freq="D")})
    days = t["date"].dt.strftime("%Y-%m-%d")
    t["is_holiday"] = days.isin(HOLIDAYS + BF).to_numpy()
    t["is_black_friday"] = days.isin(BF).to_numpy()
    return SimpleNamespace(
        cell_store=cm, cell_sku=cs, cell_option=sku_option[cs], cell_online=cm == 2,
        sku_option=sku_option, sku_size_share=np.array([0.5, 0.5, 1.0, 0.5, 0.5]),
        options=pd.DataFrame({"line": ["Collection", "Basic", "NOS"],
                              "category": ["Tops", "Accessories", "Bottoms"],
                              "size_set": ["Women's Alpha", "One Size", "Women's Numeric"]}),
        products=pd.DataFrame({"size_order": [1, 2, 1, 1, 2]}),
        stores=pd.DataFrame({"type": ["Mall", "High Street", "Online"]}),
        calendar=t,
    )


@pytest.fixture(scope="module")
def d():
    w = _world()
    h = source.build_cell_map(w)
    rng = np.random.default_rng(7)
    C = len(h.pair)
    sales = rng.poisson(0.8, (N, C)).astype(np.int32)
    in_stock = rng.random((N, C)) < 0.85
    sales[~in_stock & (rng.random((N, C)) < 0.7)] = 0
    return w, h, sales, in_stock


def _view(sales, in_stock, d):
    k = int((pd.Timestamp(d) - DAY0).days)
    return SimpleNamespace(day=k, date=pd.Timestamp(d), sales_history=sales[:k], in_stock_history=in_stock[:k])


# ------------------------------------------------------------------ two paths


def test_features_two_paths_same(d):
    """The same calendar day: the offline matrix (row 0 = 2023-01-01, future rows inside
    too) and the toy View (row 0 = the world's day 0, only before today) → exactly the
    same table. The window covers both the holiday and the lag blocks."""
    w, h, sales, in_stock = d
    off = int((pd.Timestamp(OFFLINE_START) - DAY0).days)
    assert off == 181
    at_off = forecast.build_attributes(w, h, OFFLINE_START)
    at_view = forecast.view_attributes(w, h)
    for day in ("2024-03-04", "2023-11-20", "2023-03-06"):
        k_off = at_off.row(day)
        assert at_view.row(day) == k_off + off
        a = forecast.feature_table(sales[off:], in_stock[off:], h, at_off, k_off)
        b = forecast.view_features(_view(sales, in_stock, day), h, at_view)
        pd.testing.assert_frame_equal(a, b)
        assert list(a.columns) == FEATURES and len(a) == len(h.pair_store)
    x = forecast.feature_table(sales[off:], in_stock[off:], h, at_off, at_off.row("2024-03-04"))
    assert (x["holiday_days"] == 2).all() and (x["bf_days"] == 0).all()
    x = forecast.feature_table(sales[off:], in_stock[off:], h, at_off, at_off.row("2023-11-20"))
    assert (x["holiday_days"] == 0).all() and (x["bf_days"] == 1).all()   # BF does not mix into holidays


def test_view_alignment_checked(d):
    w, h, sales, in_stock = d
    wrong = forecast.build_attributes(w, h, OFFLINE_START)
    with pytest.raises(ValueError, match="not aligned"):
        forecast.view_features(_view(sales, in_stock, "2024-03-04"), h, wrong)


def test_attributes_calendar_not_covering_raises(d):
    w, h, _, _ = d
    with pytest.raises(ValueError, match="does not cover"):
        forecast.build_attributes(w, h, "2021-01-01")


def test_feature_values(d):
    """lag / mean blocks back from `[k−7, k−1]`; in-stock days; the chain physical only;
    categories the world's fixed list (in canonical order)."""
    w, h, sales, in_stock = d
    at = forecast.view_attributes(w, h)
    k = at.row("2024-03-04")
    x = forecast.feature_table(sales, in_stock, h, at, k)
    week = [np.bincount(h.pair, weights=sales[k - 7 * (i + 1):k - 7 * i].sum(0), minlength=len(h.pair_store))
            for i in range(8)]
    for i in range(4):
        assert np.allclose(x[f"lag{i + 1}"], week[i])
    assert np.allclose(x["mean4"], np.mean(week[:4], axis=0))
    assert np.allclose(x["mean8"], np.mean(week, axis=0))
    assert np.allclose(x["chain_lag1"], week[0][~h.pair_online].sum())
    seen = np.zeros((7, len(h.pair_store)), bool)
    for j, day in enumerate(range(k - 7, k)):
        seen[j, h.pair[in_stock[day] | (sales[day] > 0)]] = True
    assert np.allclose(x["in_stock_days"], seen.sum(0))
    # The Turkish edition's order (AVM, Cadde, Online sorted as text), not the English text order
    assert list(x["store_type"].cat.categories) == ["Mall", "High Street", "Online"]
    assert list(x["line"].cat.categories) == ["Basic", "Collection", "NOS"]
    assert list(x["category"].cat.categories) == ["Accessories", "Bottoms", "Tops"]


def test_features_do_not_read_the_decision_day_or_later(d):
    w, h, sales, in_stock = d
    at = forecast.view_attributes(w, h)
    k = at.row("2024-03-04")
    s2, f2 = sales.copy(), in_stock.copy()
    s2[k:] = 999
    f2[k:] = ~f2[k:]
    pd.testing.assert_frame_equal(forecast.feature_table(sales, in_stock, h, at, k),
                                  forecast.feature_table(s2, f2, h, at, k))


def test_alignment_real_world():
    """In the real (SMALL) v4 world the calendar starts on 2022-07-04: offline row 0 =
    2023-01-01 = the world's day 181 (`w.calendar.iloc[181:]`)."""
    from warehouse_to_store import engine   # test: to build the world (not a decision module)

    w = engine.world("small")
    h = source.build_cell_map(w)
    assert pd.Timestamp(w.calendar["date"].iloc[181]) == pd.Timestamp(OFFLINE_START)
    off, view = forecast.build_attributes(w, h, OFFLINE_START), forecast.view_attributes(w, h)
    assert off.row(OFFLINE_START) == 0 and view.row(OFFLINE_START) == 181
    assert view.row(GAME_START) == off.row(GAME_START) + 181
    assert np.array_equal(view.holiday[181:], off.holiday) and np.array_equal(view.bf[181:], off.bf)
    assert len(off.line) == len(h.pair_store)


# ------------------------------------------------------------------ training


def test_training_does_not_see_end_day_or_later(d):
    """With the rows of `end_day` and later corrupted (X, y) is the same; every target
    week ends before `end_day`."""
    w, h, sales, in_stock = d
    at = forecast.build_attributes(w, h, OFFLINE_START)
    s, f = sales[181:], in_stock[181:]
    end = at.row("2024-06-17")
    X, y = forecast.training_set(s, f, h, at, end)
    s2, f2 = s.copy(), f.copy()
    s2[end:] = 999
    f2[end:] = ~f2[end:]
    X2, y2 = forecast.training_set(s2, f2, h, at, end)
    pd.testing.assert_frame_equal(X, X2)
    assert np.array_equal(y, y2) and len(y) > 0
    mondays = forecast.training_mondays(at, end)
    assert max(mondays) + 7 < end and min(mondays) >= 56
    assert all(pd.Timestamp(OFFLINE_START + pd.Timedelta(days=k)).dayofweek == 0 for k in mondays)


def test_training_rows_physical_and_observable(d):
    """The rows are only physical pairs with an in-stock day in the target week; the
    target is the sales of `[k+1, k+7]`."""
    w, h, sales, in_stock = d
    at = forecast.build_attributes(w, h, OFFLINE_START)
    s, f = sales[181:].copy(), in_stock[181:].copy()
    mondays = forecast.training_mondays(at, at.row("2023-05-01"))
    k = mondays[0]
    p0 = int(np.flatnonzero(~h.pair_online)[0])
    c0 = np.flatnonzero(h.pair == p0)
    s[k + 1:k + 8, c0] = 0
    f[k + 1:k + 8, c0] = False                    # p0 has no in-stock day in the target week
    X, y = forecast.training_set(s, f, h, at, mondays[0] + 8)  # one Monday
    physical = np.flatnonzero(~h.pair_online)
    expected = [o for o in physical if o != p0]
    assert len(y) == len(expected)
    target = np.bincount(h.pair, weights=s[k + 1:k + 8].sum(0), minlength=len(h.pair_store))
    assert np.allclose(y, target[expected])
    assert np.allclose(X["lag1"], np.bincount(h.pair, weights=s[k - 7:k].sum(0), minlength=len(h.pair_store))[expected])


def _small_model(d, parameters=None):
    w, h, sales, in_stock = d
    at = forecast.build_attributes(w, h, OFFLINE_START)
    X, y = forecast.training_set(sales[181:], in_stock[181:], h, at, at.row("2024-06-17"))
    p = parameters or {"num_leaves": 7, "n_estimators": 20, "learning_rate": 0.1, "min_child_samples": 5}
    return Forecaster.fit(X, y, p), X


def test_identity_from_content(d, tmp_path):
    """The identity comes from the model text + parameters: the same model gives the same
    identity after two pickle round trips (unfrozen) and a file round trip; a change of
    parameters changes it."""
    t, X = _small_model(d)
    k = t.identity
    assert len(k) == 64
    two = pickle.loads(pickle.dumps(pickle.loads(pickle.dumps(t))))
    assert two.identity == k and two.freeze().identity == k
    assert np.array_equal(two.predict(X), t.predict(X))
    frozen = t.freeze()
    assert frozen._identity == k and frozen.freeze() is frozen
    path = tmp_path / "model.json"
    t.save(path)
    back = Forecaster.load(path)
    assert back.identity == k and np.array_equal(back.predict(X), t.predict(X))
    t2, _ = _small_model(d, {"num_leaves": 7, "n_estimators": 21, "learning_rate": 0.1, "min_child_samples": 5})
    assert t2.identity != k
    again, _ = _small_model(d)
    assert again.identity == k                      # deterministic training


def test_prediction_not_negative_or_nan(d):
    t, X = _small_model(d)
    p = t.predict(X)
    assert p.shape == (len(X),) and (p >= 0).all() and np.isfinite(p).all()
    with pytest.raises(ValueError, match="FEATURES"):
        t.predict(X[FEATURES[::-1]])


def test_zero_target_rejected(d):
    _, X = _small_model(d)
    with pytest.raises(ValueError, match="zero"):
        Forecaster.fit(X, np.zeros(len(X)))


def test_poisson_deviance():
    assert forecast.poisson_deviance(np.array([0.0, 2.0]), np.array([1e-9, 2.0])) == pytest.approx(2e-6 / 2, abs=1e-9)
    assert forecast.poisson_deviance(np.array([3.0]), np.array([1.0])) == pytest.approx(2 * (3 * np.log(3) - 2))


# ------------------------------------------------------------------ real data


@pytest.mark.data
def test_training_time(tmp_path):
    """Path 0 training (the published DuckDB, `[2023-01-01, TRAINING_END)`): the time and
    the validation deviance are printed (for the report and the log); the model beats
    the lag forecasts in validation; a save/load round trip keeps the identity. The model
    the game uses is not a side effect of this test: `python -m warehouse_to_store.game
    preparation` (`game.prepare_forecaster`) writes `output/forecast/path0.json`
    explicitly."""
    import json

    from warehouse_to_store import engine   # test: to build the world (not a decision module)

    if not source.DATABASE.exists():
        pytest.skip(f"no English v4 data at {source.DATABASE} (build it in data/)")
    w = engine.world("full")
    h = source.build_cell_map(w)
    con = source.connect()
    try:
        t, summary = forecast.train_offline(con, w, h, TRAINING_END)
    finally:
        con.close()
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    assert summary["end"] == TRAINING_END.isoformat() == "2025-08-17"
    assert summary["validation_deviance"] < min(summary["validation_deviance_lag1"],
                                                summary["validation_deviance_mean4"])
    assert t.identity == summary["identity"]
    t.save(tmp_path / "path0.json")
    assert Forecaster.load(tmp_path / "path0.json").identity == t.identity
