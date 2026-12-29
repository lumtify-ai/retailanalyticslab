"""The assignment equals brute force on a small example; capacity; the speed table by hand."""

import itertools

import numpy as np
import pandas as pd
import pytest

from supplier_performance import selection as S


def test_assignment_by_brute_force():
    r = np.random.default_rng(3)
    for _ in range(5):
        n, s = 7, 3
        x, demand = r.uniform(0.8, 1.2, (n, s)), r.integers(100, 500, n).astype(float)
        value, cap, lum = demand * r.uniform(1, 3, n), np.array([900.0, 900.0, 900.0]), r.integers(0, s, n)
        cap_open = np.maximum(cap, np.bincount(lum, weights=demand, minlength=s))
        best = min((sum(value[i] * x[i, a] for i, a in enumerate(pick)) for pick in itertools.product(range(s), repeat=n)
                    if (np.bincount(pick, weights=demand, minlength=s) <= cap_open).all()))
        a = S.assign(x, value, demand, np.array(["Z"] * n), cap, lum)
        assert (np.bincount(a, weights=demand, minlength=s) <= cap_open + 1e-6).all()
        assert value @ x[np.arange(n), a] == pytest.approx(best, rel=1e-3)


def test_a_non_candidate_is_not_chosen_and_seasons_are_separate():
    x = np.array([[1.0, np.inf, np.nan], [2.0, 1.0, np.inf]] * 2)
    a = S.assign(x, np.ones(4), np.full(4, 10.0), np.array(["A", "A", "B", "B"]), np.full(3, 10.0), np.array([0, 0, 0, 0]))
    assert a.tolist() == [0, 1, 0, 1]


def test_value_of_speed_by_hand():
    r = pd.DataFrame({"origin": ["Domestic", "Domestic", "Far East"], "wave": [1, 1, 1], "initial": [100, 100, 200], "cost": [10.0, 10.0, 5.0],
                      "repeat": [50, 0, 100], "extra_units": [40, 0, 20], "extra_price": [20.0, 0.0, 10.0]})
    h = S.value_of_speed(r)
    assert h.loc["Domestic", 1] == pytest.approx((800 - 500) / 2000)
    assert h.loc["Far East", 1] == pytest.approx((200 - 500) / 1000)
