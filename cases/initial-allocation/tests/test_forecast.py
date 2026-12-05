"""`initial_allocation.forecast`: the LightGBM (Poisson) store × option early-demand forecaster.

The unit tests use a synthetic learning table built by hand (the columns of
`learning.learning_table`; stores 0..5); the decision-time leakage test uses the long toy world
(test_learning). The test marked `data` reads the published v4 file."""

import pickle
import time

import numpy as np
import pandas as pd
import pytest

from initial_allocation import constants, forecast, learning, ordering

M = 6
STORES = pd.DataFrame({
    "type": ["Mall", "Mall", "High Street", "High Street", "Mall", "High Street"],
    "region": ["Marmara", "Marmara", "Aegean", "Central Anatolia", "Aegean", "Marmara"],
    "city": ["Istanbul", "Bursa", "Izmir", "Ankara", "Izmir", "Istanbul"],
    "area_sqm": [600, 450, 300, 520, 410, 380],
    "capacity": [6000, 4500, 3000, 5200, 4100, 3800],
})
FAST = {"num_leaves": 8, "learning_rate": 0.1, "n_estimators": 60, "min_child_samples": 5}
SUB = ["Dress", "Blouse", "Trousers"]
FIT = ["regular", "slim", "oversized"]
SEG = ["low", "mid", "high"]
STORE_FACTOR = np.array([2.0, 1.0, 0.5, 1.5, 1.0, 0.8])
SUB_FACTOR = {"Dress": 3.0, "Blouse": 1.0, "Trousers": 0.4}
# the store's category leaning: 0-1 like Dress, 2-3 like Trousers (the signal the mix feature carries)
LEANING = {0: {"Dress": 1.8, "Trousers": 0.5}, 1: {"Dress": 1.8, "Trousers": 0.5},
           2: {"Dress": 0.5, "Trousers": 1.8}, 3: {"Dress": 0.5, "Trousers": 1.8}}


def _attributes(o: int, season: str = "SS24") -> dict:
    return {"category": "Tops", "subcategory": SUB[o % 3], "price_segment": SEG[(o // 3) % 3],
            "fit": FIT[(o // 9) % 3], "fabric": f"k{o % 4}", "colour": f"r{o % 5}", "pattern": "plain",
            "gender": "Women" if o % 2 else "Men", "wave": 1 + o % 3,
            "list_price": 300.0 + 10 * (o % 7), "season_code": season, "initial_buy": 500 + 20 * (o % 11)}


def synthetic(n_option: int = 45, seed: int = 7, first: int = 0, out_of_stock=()) -> pd.DataFrame:
    """Demand = store factor × subcategory factor × the store's category leaning × noise; the
    `out_of_stock` (option, store) pairs become in_stock_days 0 / demand NaN rows."""
    rng = np.random.default_rng(seed)
    rows = []
    for o in range(first, first + n_option):
        attrs = _attributes(o)
        scale = rng.uniform(0.7, 1.4)
        for m in range(M):
            t = (12.0 * STORE_FACTOR[m] * SUB_FACTOR[attrs["subcategory"]]
                 * LEANING.get(m, {}).get(attrs["subcategory"], 1.0) * scale * rng.uniform(0.8, 1.25))
            if (o, m) in out_of_stock:
                rows.append({"option": o, "store": m, "sales": 3, "in_stock_days": 0, "demand": np.nan, **attrs})
            else:
                rows.append({"option": o, "store": m, "sales": int(t), "in_stock_days": 42, "demand": t, **attrs})
    df = pd.DataFrame(rows)
    return df[[*learning.EARLY_COLUMNS, *learning.ATTRIBUTES, "initial_buy"]]


def _new_rows(o: int = 500) -> pd.DataFrame:
    """Forecast rows for a new option: every store, attributes only (no demand)."""
    attrs = _attributes(o, "SS25")
    df = pd.DataFrame([{"store": m, **attrs} for m in range(M)])
    return df


# ---------------------------------------------------------------- mix


def test_mix_shares_and_missing_keys():
    t = synthetic(n_option=12)
    k = forecast.mix(t)
    assert list(k.columns) == ["store", "feature", "value", "share"]
    assert set(k["feature"]) == {"subcategory", "fit", "price_segment"}
    # per store the shares of each feature sum to 1
    total = k.groupby(["store", "feature"])["share"].sum()
    np.testing.assert_allclose(total.to_numpy(), 1.0)
    # by hand: store 2, subcategory shares
    m2 = t[t["store"] == 2]
    expected = m2.groupby("subcategory")["demand"].sum() / m2["demand"].sum()
    got = k[(k["store"] == 2) & (k["feature"] == "subcategory")].set_index("value")["share"]
    pd.testing.assert_series_equal(got.sort_index(), expected.sort_index(), check_names=False)


def test_mix_out_of_stock_row_left_out():
    t = synthetic(n_option=12)
    extra = synthetic(n_option=4, first=100, out_of_stock={(o, m) for o in range(100, 104) for m in range(M)})
    extra["sales"] = 9999
    pd.testing.assert_frame_equal(forecast.mix(t), forecast.mix(pd.concat([t, extra], ignore_index=True)))


def test_mix_rows_in_turkish_order():
    """The rows come in (store, feature, value) order with features and values in the order of
    their Turkish names (alt_kategori < fiyat_segmenti < kalip; Bluz < Elbise < Pantolon), as
    the Turkish table."""
    k = forecast.mix(synthetic(n_option=30))      # 30 options: every subcategory, segment and fit
    s0 = k[k["store"] == 0]
    assert list(dict.fromkeys(s0["feature"])) == ["subcategory", "price_segment", "fit"]
    assert s0.loc[s0["feature"] == "subcategory", "value"].tolist() == ["Blouse", "Dress", "Trousers"]
    # fit: oversize < regular < slim in both editions; price segment: orta is known, the toy
    # labels low / high are not (they sort after, by text)
    assert s0.loc[s0["feature"] == "fit", "value"].tolist() == ["oversized", "regular", "slim"]
    assert s0.loc[s0["feature"] == "price_segment", "value"].tolist() == ["mid", "high", "low"]


# ---------------------------------------------------------------- features


def test_features_same_columns_training_and_forecast():
    t = synthetic()
    k = forecast.mix(t)
    training = forecast.features(t, STORES, k)
    new = forecast.features(_new_rows(), STORES, k)
    assert list(training.columns) == list(new.columns) == forecast.FEATURES
    assert [d.name for d in training.dtypes] == [d.name for d in new.dtypes]    # category lists per call
    for c in forecast.CATEGORICAL:
        assert isinstance(training[c].dtype, pd.CategoricalDtype), c
    assert len(training) == len(t) and len(new) == M
    assert training.index.equals(t.index)
    # store features are matched by index; the season type from the season code
    y = new.iloc[3]
    assert (y["store_type"], y["store_region"], y["store_city"]) == ("High Street", "Central Anatolia", "Ankara")
    assert (y["area_sqm"], y["capacity"]) == (520, 5200)
    assert new["season_type"].astype(str).unique().tolist() == ["SS"]
    aw = _new_rows().assign(season_code="AW25")
    assert forecast.features(aw, STORES, k)["season_type"].astype(str).unique().tolist() == ["AW"]
    # mix: store 3's Dress share
    share = k[(k["store"] == 3) & (k["feature"] == "subcategory") & (k["value"] == _new_rows()["subcategory"][0])]
    assert y["share_subcategory"] == pytest.approx(share["share"].iloc[0])


def test_features_categories_in_turkish_order():
    """Each categorical's categories come in the order of the Turkish labels, so every row
    carries the Turkish code (LightGBM bins categories by their codes)."""
    x = forecast.features(synthetic(), STORES, forecast.mix(synthetic()))
    assert list(x["store_type"].cat.categories) == ["Mall", "High Street"]               # AVM < Cadde
    assert list(x["store_region"].cat.categories) == ["Aegean", "Marmara", "Central Anatolia"]  # Ege < Marmara < İç Anadolu
    assert list(x["store_city"].cat.categories) == ["Ankara", "Bursa", "Istanbul", "Izmir"]
    assert list(x["gender"].cat.categories) == ["Men", "Women"]                          # Erkek < Kadın
    assert list(x["subcategory"].cat.categories) == ["Blouse", "Dress", "Trousers"]      # Bluz < Elbise < Pantolon
    for c in forecast.CATEGORICAL:
        kind = forecast._CATEGORY_KIND[c]
        cats = list(x[c].cat.categories)
        assert cats == (sorted(cats) if kind is None else ordering.sort_values(cats, kind)), c


def test_features_unknown_store_and_value():
    t = synthetic()
    k = forecast.mix(t[t["store"] != 5])          # store 5 has no history (newly opened)
    new = _new_rows().assign(fit="new-cut", price_segment="mid")
    x = forecast.features(new, STORES, k)
    assert np.isnan(x.loc[5, "share_subcategory"])     # store unknown: missing
    assert (x.loc[:4, "share_fit"] == 0.0).all()       # store known, fit not in the past: zero share
    assert x.loc[:4, "share_price_segment"].between(0, 1).all()
    assert "new-cut" in set(x["fit"].astype(str))


def test_training_features_do_not_see_own_option():
    """A training row's mix feature is built from the options other than its own (folded by
    option): when the option's own demand changes, its own rows' features do not."""
    t = synthetic()
    X, y = forecast.training_features(t, STORES)
    assert list(X.columns) == forecast.FEATURES and len(X) == len(y) == len(t)
    broken = t.copy()
    o = 11
    broken.loc[broken["option"] == o, "demand"] *= 50.0
    X2, y2 = forecast.training_features(broken, STORES)
    own = (t["option"] == o).to_numpy()
    pd.testing.assert_frame_equal(X[own], X2[own])
    assert (y2[own] > y[own]).all()
    # the others' feature (in the same folds) changes: the feature really comes from other options
    assert not X["share_subcategory"].equals(X2["share_subcategory"])


# ---------------------------------------------------------------- forecaster


def test_out_of_stock_rows_out_of_training():
    t = synthetic()
    extra = synthetic(n_option=6, first=200, out_of_stock={(o, m) for o in range(200, 206) for m in range(M)})
    extra["sales"] = 5000
    t2 = pd.concat([t, extra], ignore_index=True)
    # a partly out-of-stock option: an out-of-stock cell row drops only that cell
    a = forecast.Forecaster.train(t, STORES, FAST)
    b = forecast.Forecaster.train(t2, STORES, FAST)
    assert a.identity == b.identity
    np.testing.assert_array_equal(a.predict(forecast.features(_new_rows(), STORES, a.history_mix)),
                                  b.predict(forecast.features(_new_rows(), STORES, b.history_mix)))
    X, y = forecast.training_features(t2, STORES)
    assert len(X) == len(y) == len(t) and np.isfinite(y).all()
    partial = t.copy()
    partial.loc[partial.index[:3], ["in_stock_days", "demand"]] = [0, np.nan]
    X, _ = forecast.training_features(partial, STORES)
    assert len(X) == len(t) - 3


def test_empty_or_zero_training_refused():
    t = synthetic(n_option=10)
    with pytest.raises(ValueError, match="empty"):
        forecast.Forecaster.train(t.iloc[:0], STORES, FAST)
    t["demand"] = 0.0
    with pytest.raises(ValueError, match="empty"):
        forecast.Forecaster.train(t, STORES, FAST)


def test_identity_from_content():
    t = synthetic()
    a = forecast.Forecaster.train(t, STORES, FAST).freeze()
    assert len(a.identity) == 64 and a.freeze() is a
    # the same over two pickle round trips (the RPT lesson on pickle identity)
    b = pickle.loads(pickle.dumps(a))
    c = pickle.loads(pickle.dumps(b))
    assert a.identity == b.identity == c.identity
    # an unfrozen one has the same content digest
    d = forecast.Forecaster.train(t, STORES, FAST)
    assert d.identity == a.identity
    # training again gives the same model (seed and thread count fixed)
    assert forecast.Forecaster.train(synthetic(), STORES, FAST).identity == a.identity
    # the identity changes with the content: parameters, data
    assert forecast.Forecaster.train(t, STORES, {**FAST, "n_estimators": 61}).identity != a.identity
    assert forecast.Forecaster.train(synthetic(seed=8), STORES, FAST).identity != a.identity
    # a trained model gives the same forecast after a round trip
    x = forecast.features(_new_rows(), STORES, a.history_mix)
    np.testing.assert_array_equal(a.predict(x), c.predict(x))


def test_identity_independent_of_row_order():
    """The same rows in shuffled order: the mix shares (a float sum) and LightGBM's thresholds
    are the same, the model text and the identity exactly the same (the identity enters the run
    cache key)."""
    t = synthetic(n_option=60)
    a = forecast.Forecaster.train(t, STORES, FAST)
    for seed in (1, 2):
        shuffled = t.sample(frac=1.0, random_state=seed)
        b = forecast.Forecaster.train(shuffled, STORES, FAST)
        assert b.model.model_to_string() == a.model.model_to_string()
        assert b.identity == a.identity
        pd.testing.assert_frame_equal(b.history_mix, a.history_mix)
        assert b.validation == a.validation
    # the training features' order is canonical (option, store) too
    X, y = forecast.training_features(t.sample(frac=1.0, random_state=3), STORES)
    X0, y0 = forecast.training_features(t, STORES)
    pd.testing.assert_frame_equal(X, X0)
    np.testing.assert_array_equal(y, y0)


def test_unknown_parameter_refused():
    t = synthetic(n_option=12)
    with pytest.raises(ValueError, match="parameter"):
        forecast.Forecaster.train(t, STORES, {**FAST, "max_depth": 3})
    with pytest.raises(ValueError, match="parameter"):
        forecast.Forecaster.train(t, STORES, {k: v for k, v in FAST.items() if k != "n_estimators"})
    with pytest.raises(ValueError, match="parameter"):
        forecast.validate(synthetic(), STORES, {**FAST, "reg_alpha": 1.0})


def test_single_row_forecast_same_as_batch():
    """Forecasting a row on its own is the same as forecasting it inside a full batch (the
    category lists are built per call; LightGBM maps them to the model's list). An unseen value
    included."""
    m = forecast.Forecaster.train(synthetic(n_option=60), STORES, FAST)
    batch = pd.concat([
        _new_rows(500),
        _new_rows(501).assign(colour="never-seen", fit="new-fit"),
        _new_rows(502).assign(subcategory="Blouse", season_code="AW25"),
    ], ignore_index=True)
    together = m.predict(forecast.features(batch, STORES, m.history_mix))
    for i in range(len(batch)):
        one = m.predict(forecast.features(batch.iloc[[i]], STORES, m.history_mix))
        np.testing.assert_allclose(one, together[[i]], rtol=0, atol=1e-12)


def test_forecast_contract():
    t = synthetic()
    m = forecast.Forecaster.train(t, STORES, FAST)
    x = forecast.features(_new_rows(), STORES, m.history_mix)
    p = m.predict(x)
    assert p.shape == (M,) and p.dtype == np.float64 and np.isfinite(p).all() and (p >= 0).all()
    with pytest.raises(ValueError, match="FEATURES"):
        m.predict(x[["area_sqm"]])
    with pytest.raises(ValueError, match="FEATURES"):
        m.predict(x[list(reversed(forecast.FEATURES))])
    # an unknown category does not break it (LightGBM counts it as missing)
    new = _new_rows().assign(colour="never-seen", fabric="never-seen")
    assert np.isfinite(m.predict(forecast.features(new, STORES, m.history_mix))).all()


def test_forecast_learns_the_signal():
    """The synthetic demand is the product of the store and subcategory factors: the model finds
    both the store order and the subcategory order; the validation deviance is below the
    store-mean baseline."""
    m = forecast.Forecaster.train(synthetic(n_option=60), STORES, FAST)
    p = {}
    for sub in SUB:
        rows = _new_rows().assign(subcategory=sub)
        p[sub] = m.predict(forecast.features(rows, STORES, m.history_mix))
    assert p["Dress"].sum() > p["Blouse"].sum() > p["Trousers"].sum()
    assert np.argmax(p["Blouse"]) == 0 and np.argmin(p["Blouse"]) == 2       # the store factor order
    d = m.validation
    assert d["deviance_model"] < d["deviance_base"]
    assert d["deviance_share_model"] < d["deviance_share_base"]
    assert d["n_validation_options"] == 12 and d["n_training_options"] == 48
    assert d["n_validation"] == 12 * M and d["n_training"] == 48 * M


def test_validation_split_by_option():
    t = synthetic(n_option=30)
    # the excluded options never enter training; the same call twice gives the same result
    d1 = forecast.validate(t, STORES, FAST)
    d2 = forecast.validate(t, STORES, FAST)
    assert d1 == d2
    out = np.arange(0, 6)
    d3 = forecast.validate(t, STORES, FAST, excluded=out)
    assert d3["n_validation_options"] == 6 and d3["n_validation"] == 6 * M and d3["n_training"] == 24 * M
    assert forecast.validate(t[t["option"] < 3], STORES, FAST) == {}       # too few options: no validation


def test_poisson_deviance():
    assert forecast.poisson_deviance(np.array([2.0, 0.0]), np.array([2.0, 0.0])) == pytest.approx(0.0, abs=1e-5)
    assert forecast.poisson_deviance(np.array([0.0]), np.array([3.0])) == pytest.approx(6.0)
    assert forecast.poisson_deviance(np.array([4.0]), np.array([2.0])) == pytest.approx(2 * (4 * np.log(2) - 2))


# ---------------------------------------------------------------- decision time (long toy world)


def test_training_does_not_see_after_decision():
    """When the sales, stock and arrivals after the decision day are broken, the learning table,
    the trained model and its identity do not change; when the demand before the decision is
    broken they do (the test is sensitive)."""
    from test_learning import history_tables, history_world

    w, t = history_world(), history_tables()
    decision = pd.Timestamp("2025-02-01")
    stores = w.stores.assign(area_sqm=500, capacity=5000)
    p = {"num_leaves": 4, "learning_rate": 0.1, "n_estimators": 20, "min_child_samples": 1}
    table = learning.learning_table(t, w, decision)
    before = forecast.Forecaster.train(table, stores, p)

    broken = {name: df.copy() for name, df in t.items()}
    for name in ("sales", "stock"):
        d = broken[name]
        after = d["date"] >= decision
        assert after.any()
        d.loc[after, "units"] = d.loc[after, "units"] * 7 + 3
    sh = broken["shipment"]
    after = sh["arrival_date"] >= decision
    sh.loc[after, "units"] = sh.loc[after, "units"] * 5 + 1
    table2 = learning.learning_table(broken, w, decision)
    pd.testing.assert_frame_equal(table, table2)
    trained_after = forecast.Forecaster.train(table2, stores, p)
    assert trained_after.identity == before.identity

    earlier = table.copy()
    earlier["demand"] = earlier["demand"] * 2.0
    assert forecast.Forecaster.train(earlier, stores, p).identity != before.identity


# ---------------------------------------------------------------- real data


@pytest.mark.data
def test_training_time():
    """The published v4: training with the seasons closed before the SS25 decision day
    (2025-02-01). The time, row count and validation Poisson deviance go to the log (seen with
    `-s`)."""
    from initial_allocation import engine, source

    w = engine.world("full")
    decision = pd.Timestamp("2025-02-01")
    con = source.connect()
    try:
        t = source.published_tables(con)
    finally:
        con.close()
    t0 = time.perf_counter()
    table = learning.learning_table(t, w, decision)
    t1 = time.perf_counter()
    del t
    m = forecast.Forecaster.train(table, w.stores, forecast.DEFAULTS).freeze()
    t2 = time.perf_counter()
    d = m.validation
    print(f"\nlearning table {t1 - t0:.1f} s, {len(table)} rows; training (validation + final) {t2 - t1:.1f} s")
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()})
    # a second validation holding out SS24 wave 3 (in the time direction)
    out = np.unique(table.loc[(table["season_code"] == constants.CALIBRATION_SEASON) & (table["wave"] == 3), "option"])
    d3 = forecast.validate(table, w.stores, forecast.DEFAULTS, excluded=out)
    print("SS24 wave 3:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d3.items()})
    print("identity", m.identity)

    assert d["deviance_model"] < d["deviance_base"] and d["deviance_share_model"] < d["deviance_share_base"]
    assert d3["deviance_model"] < d3["deviance_base"]
    assert sorted(set(table["season_code"])) == ["AW23", "SS23", "SS24"]
    # the same table, the same identity
    assert forecast.Forecaster.train(table, w.stores, forecast.DEFAULTS).identity == m.identity


def test_label_orders_proven_against_glossary():
    """Each `ordering.LABELS` tuple is the English values of its glossary domain in the order of
    their Turkish values (sorted as text, as the Turkish categoricals sort them)."""
    import retail_lab_data.glossary as glossary

    domains = glossary.load().domains
    for kind, domain in (("fit", "fit"), ("fabric", "fabric"), ("colour", "colour"), ("pattern", "pattern"),
                         ("gender", "product_gender"), ("region", "region")):
        tr_to_en = domains[domain]
        assert ordering.LABELS[kind] == tuple(tr_to_en[v] for v in sorted(tr_to_en)), kind
    # the categoricals the forecaster takes from the shared keys
    for kind, domain in (("category", "category"), ("subcategory", "subcategory"),
                         ("price_segment", "price_segment"), ("store_type", "store_type"), ("city", "city")):
        tr_to_en = domains[domain]
        assert ordering.sort_values(tr_to_en.values(), kind) == [tr_to_en[v] for v in sorted(tr_to_en)], kind
