"""`initial_allocation.lookalike`: the lookalike index through the attribute hierarchy, the
absolute forecast, uncertainty.

The learning table is built by hand (the columns of `learning.learning_table`); stores 0..3."""

import pickle

import numpy as np
import pandas as pd
import pytest

from initial_allocation import learning, lookalike

M = 4
NEW = {"category": "Tops", "subcategory": "Dress", "price_segment": "mid",
       "fit": "A", "initial_buy": 1000}


def _table(options: list[dict]) -> pd.DataFrame:
    """options: {"o", "demand": {m: value}, attributes..., "initial_buy", "season_code"?}."""
    rows = []
    for d in options:
        attrs = {"category": "Tops", "subcategory": "Dress", "price_segment": "mid",
                 "fit": "A", "fabric": "cotton", "colour": "Black", "pattern": "plain", "gender": "Women",
                 "wave": 1, "list_price": 500.0, "season_code": "SS24", "initial_buy": 1000}
        attrs.update({k: v for k, v in d.items() if k not in ("o", "demand", "out_of_stock")})
        for m, t in d["demand"].items():
            rows.append({"option": d["o"], "store": m, "sales": int(t), "in_stock_days": 42,
                         "demand": float(t), **attrs})
        for m in d.get("out_of_stock", ()):
            rows.append({"option": d["o"], "store": m, "sales": 0, "in_stock_days": 0,
                         "demand": np.nan, **attrs})
    df = pd.DataFrame(rows)
    return df[[*learning.EARLY_COLUMNS, *learning.ATTRIBUTES, "initial_buy"]]


ALL = np.ones(M, dtype=bool)


def test_hierarchy_values():
    assert lookalike.HIERARCHY == (("subcategory", "price_segment", "fit"),
                                   ("subcategory", "price_segment"), ("subcategory",),
                                   ("category",), ())


def test_hierarchy_fallback():
    t = _table([
        {"o": 1, "demand": {0: 30, 1: 10, 2: 20, 3: 20}},                        # level 0
        {"o": 2, "demand": {0: 20, 1: 20, 2: 20, 3: 20}},                        # level 0
        {"o": 3, "fit": "B", "demand": {0: 10, 1: 30, 2: 20, 3: 20}},            # level 1
        {"o": 4, "fit": "C", "demand": {0: 40, 1: 0, 2: 20, 3: 20}},             # level 1
        {"o": 5, "subcategory": "Blouse", "demand": {0: 5, 1: 5, 2: 5, 3: 25}},  # level 3
    ])
    # min_count 3: 2 options at the first level -> the second level (4 options)
    index, level, _ = lookalike.learn(t, min_count=3).index(NEW, ALL)
    assert level == 1
    np.testing.assert_allclose(index, [(1.5 + 1 + .5 + 2) / 4, (.5 + 1 + 1.5 + 0) / 4, 1, 1])
    index, level, _ = lookalike.learn(t, min_count=2).index(NEW, ALL)
    assert level == 0
    np.testing.assert_allclose(index, [1.25, .75, 1, 1])
    # 5 options only at the category; 6 at no level -> the last level (the whole past)
    assert lookalike.learn(t, min_count=5).index(NEW, ALL)[1] == 3
    assert lookalike.learn(t, min_count=6).index(NEW, ALL)[1] == 4
    # the new option's subcategory is not in the past: it falls to the category
    assert lookalike.learn(t, min_count=1).index({**NEW, "subcategory": "Skirt"}, ALL)[1] == 3


def test_unobserved_store_from_upper_level():
    t = _table([
        {"o": 1, "demand": {0: 30, 1: 10}, "out_of_stock": [2]},                  # level 0
        {"o": 2, "demand": {0: 20, 1: 20}},                                        # level 0
        {"o": 3, "fit": "B", "demand": {0: 10, 1: 20, 2: 30}},                    # level 1
        {"o": 4, "subcategory": "Blouse", "demand": {0: 10, 1: 10, 2: 10}},       # level 3
    ])
    e = lookalike.learn(t, min_count=2)
    index, level, absolute = e.index(NEW, ALL)
    assert level == 0
    # store 2 has no observation at level 0 (an out-of-stock row does not count): level 1's
    # value 30/20; store 3 has no history at all: the average store (1), its absolute forecast
    # the mean of the observed candidates
    np.testing.assert_allclose(index, [(1.5 + 1) / 2, (.5 + 1) / 2, 1.5, 1.0])
    np.testing.assert_allclose(absolute[:3], [25, 15, 30])
    assert absolute[3] == pytest.approx(np.mean([25, 15, 30]))


def test_index_relative_to_candidate_set():
    """In each past option the rate is relative to the mean of its own candidate set: different
    candidate sets and different scales give the same index if the stores' relative rates are
    the same."""
    one = _table([{"o": 1, "demand": {0: 30, 1: 10, 2: 20, 3: 20}}])
    various = _table([
        {"o": 1, "demand": {0: 30, 1: 10, 2: 20, 3: 20}},
        {"o": 2, "demand": {0: 150, 1: 50}},                  # only two candidates, 5 times the scale
        {"o": 3, "demand": {0: 60, 1: 20, 2: 40}},            # three candidates
    ])
    expected = [1.5, .5, 1, 1]
    np.testing.assert_allclose(lookalike.learn(one, 1).index(NEW, ALL)[0], expected)
    np.testing.assert_allclose(lookalike.learn(various, 1).index(NEW, ALL)[0], expected)
    # the new option's candidate set does not change the candidates' values; 0 for a non-candidate
    candidate = np.array([True, True, True, False])
    index, _, absolute = lookalike.learn(various, 1).index(NEW, candidate)
    np.testing.assert_allclose(index, [1.5, .5, 1, 0])
    assert absolute[3] == 0 and (absolute[:3] > 0).all()


def test_absolute_forecast_scaled_by_initial_buy():
    t = _table([
        {"o": 1, "initial_buy": 1000, "demand": {0: 30, 1: 10, 2: 20}},
        {"o": 2, "initial_buy": 3000, "demand": {0: 150, 1: 50}},
    ])
    e = lookalike.learn(t, min_count=1)
    _, _, absolute = e.index({**NEW, "initial_buy": 2000}, ALL)
    # store 0: mean demand 90, the lookalikes' mean initial buy 2000 -> 90 × 2000 / 2000
    # store 2: an observation only in option 1 -> 20 × 2000 / 1000
    np.testing.assert_allclose(absolute[:3], [90, 30, 40])
    _, _, double = e.index({**NEW, "initial_buy": 4000}, ALL)
    np.testing.assert_allclose(double, 2 * absolute)


def test_learn_out_of_stock_and_unsold_option():
    t = _table([
        {"o": 1, "demand": {0: 30, 1: 10}},
        {"o": 2, "demand": {0: 0, 1: 0}},                     # never sold: relative rate undefined
        {"o": 3, "demand": {}, "out_of_stock": [0, 1]},       # no observation at all
    ])
    e = lookalike.learn(t, min_count=1)
    assert e.option.tolist() == [1]
    assert e.relative.shape == e.demand.shape == (1, 2)


def test_learn_season_kind():
    t = _table([
        {"o": 1, "season_code": "SS23", "demand": {0: 30, 1: 10}},
        {"o": 2, "season_code": "AW23", "demand": {0: 10, 1: 30}},
        {"o": 3, "season_code": "SS24", "demand": {0: 20, 1: 20}},
    ])
    assert lookalike.learn(t, 1, season_kind="SS").option.tolist() == [1, 3]
    assert lookalike.learn(t, 1, season_kind="AW").option.tolist() == [2]
    assert lookalike.learn(t, 1).option.tolist() == [1, 2, 3]
    with pytest.raises(ValueError):
        lookalike.learn(t, 1, season_kind="WINTER")
    with pytest.raises(ValueError):
        lookalike.learn(t, 0)


def test_index_wide_store_axis():
    """Stores the table has not seen (e.g. opened later) count as unobserved up to the length
    of the candidate array."""
    t = _table([{"o": 1, "demand": {0: 30, 1: 10}}])
    index, _, absolute = lookalike.learn(t, 1).index(NEW, np.ones(6, dtype=bool))
    np.testing.assert_allclose(index, [1.5, .5, 1, 1, 1, 1])
    with pytest.raises(ValueError):
        lookalike.learn(t, 1).index(NEW, np.ones(1, dtype=bool))


def test_index_identity_from_content():
    t = _table([
        {"o": 1, "demand": {0: 30, 1: 10, 2: 20, 3: 20}},
        {"o": 2, "fit": "B", "demand": {0: 20, 1: 20}, "out_of_stock": [3]},
    ])
    e = lookalike.learn(t, min_count=3)
    k = e.identity
    assert isinstance(k, str) and len(k) == 64
    # the content, not the row order or the DataFrame's identity
    shuffled = t.sample(frac=1.0, random_state=1).reset_index(drop=True)
    assert lookalike.learn(shuffled, min_count=3).identity == k
    assert lookalike.learn(t.copy(), min_count=3).identity == k
    # changes when the content changes: demand, attribute, initial buy, threshold
    t2 = t.copy()
    t2.loc[0, "demand"] += 1
    t3 = t.copy()
    t3.loc[t3["option"] == 2, "price_segment"] = "premium"
    t4 = t.copy()
    t4.loc[t4["option"] == 2, "initial_buy"] = 2000
    assert len({k, lookalike.learn(t2, 3).identity, lookalike.learn(t3, 3).identity,
                lookalike.learn(t4, 3).identity, lookalike.learn(t, 2).identity}) == 5
    # freeze: a copy that keeps the identity; the second time itself; kept in a pickle
    s = e.freeze()
    assert s.identity == k and s.freeze() is s
    assert pickle.loads(pickle.dumps(s)).identity == k
    np.testing.assert_array_equal(s.index(NEW, ALL)[0], e.index(NEW, ALL)[0])
    # what was learnt is read-only
    with pytest.raises(ValueError):
        e.relative[0, 0] = 9.0


def test_identity_independent_of_row_order_real_demand():
    """With real-valued (non-integer) demand too the row order changes neither the identity nor
    what was learnt, bit for bit (a float sum depends on the order; `learn` sums in canonical
    order)."""
    rng = np.random.default_rng(7)
    options = []
    for o in range(50):
        stores = np.flatnonzero(rng.random(84) < 0.8)
        options.append({"o": o, "fit": ["A", "B", "C"][o % 3],
                        "price_segment": ["mid", "premium"][o % 2],
                        "initial_buy": float(rng.integers(500, 5000)),
                        "demand": {int(m): float(rng.gamma(2.0, 7.3)) for m in stores}})
    t = _table(options)
    e = lookalike.learn(t, min_count=3)
    candidate = np.ones(84, dtype=bool)
    index, _, absolute = e.index(NEW, candidate)
    for seed in range(10):
        k = lookalike.learn(t.sample(frac=1.0, random_state=seed).reset_index(drop=True), min_count=3)
        assert k.identity == e.identity
        for name in ("demand", "relative", "initial_buy", "option"):
            assert getattr(k, name).tobytes() == getattr(e, name).tobytes(), name
        i2, _, a2 = k.index(NEW, candidate)
        assert i2.tobytes() == index.tobytes() and a2.tobytes() == absolute.tobytes()


def test_learn_duplicate_row_refused():
    t = _table([{"o": 1, "demand": {0: 30, 1: 10}}])
    with pytest.raises(ValueError, match="more than one"):
        lookalike.learn(pd.concat([t, t.iloc[[0]]], ignore_index=True), 1)


def test_uncertainty():
    same = _table([
        {"o": 1, "demand": {0: 30, 1: 10, 2: 20, 3: 20}},
        {"o": 2, "demand": {0: 60, 1: 20, 2: 40, 3: 40}},
    ])
    assert lookalike.uncertainty(lookalike.learn(same, 1), NEW, ALL) == pytest.approx(0.0)
    t = _table([
        {"o": 1, "demand": {0: 30, 1: 10}},
        {"o": 2, "demand": {0: 10, 1: 30}},
        {"o": 3, "fit": "B", "demand": {0: 20, 1: 20, 2: 20}},
    ])
    e = lookalike.learn(t, min_count=2)
    index, level, absolute = e.index(NEW, np.array([True, True, True, False]))
    assert level == 0
    # stores 0 and 1: relative (1.5, .5) / (.5, 1.5) -> CV = std(ddof=1) / mean = .7071;
    # store 2 has a single observation at level 1: CV undefined, not in the mean; weight the
    # absolute forecast
    cv = np.std([1.5, .5], ddof=1) / 1.0
    assert absolute[0] == pytest.approx(absolute[1])
    assert lookalike.uncertainty(e, NEW, np.array([True, True, True, False])) == pytest.approx(cv)
    # undefined if no store has two observations
    one = _table([{"o": 1, "demand": {0: 30, 1: 10}}])
    assert np.isnan(lookalike.uncertainty(lookalike.learn(one, 1), NEW, ALL))
