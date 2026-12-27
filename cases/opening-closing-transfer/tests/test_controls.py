import numpy as np

from opening_closing import controls, fill, optimiser
from test_optimiser import objective


def _example(rng):
    gain = -np.sort(-rng.uniform(0, 100, (3, 4, 3)), axis=2)
    loss = np.sort(rng.uniform(0, 60, (3, 4, 3)), axis=2)
    loss[1, 0, 1:] = np.inf
    return gain, loss, rng.uniform(0, 10, 4)


def test_ranking_is_the_best_when_routes_are_free():
    rng = np.random.default_rng(5)
    for _ in range(20):
        gain, loss, unit = _example(rng)
        route = np.zeros((3, 3))
        a, b = (f(gain, loss, route, unit) for f in (controls.spread, optimiser.solve))
        assert abs(objective(a, gain, loss, route, unit) - objective(b, gain, loss, route, unit)) < 1e-6


def test_valid_and_never_above_the_programme_when_routes_cost():
    rng = np.random.default_rng(6)
    for _ in range(20):
        gain, loss, unit = _example(rng)
        route = rng.uniform(20, 120, (3, 3))
        x = controls.spread(gain, loss, route, unit)
        assert x.sum(axis=(0, 1)).max() <= 9 and x.sum(axis=0).max() <= 3 and x[1, :, 0].sum() <= 1
        a, b = (objective(y, gain, loss, route, unit) for y in (x, optimiser.solve(gain, loss, route, unit)))
        assert -1e-9 <= a <= b + 1e-2


def test_the_fill_cap_holds_and_a_wide_one_is_the_ranking():
    rng = np.random.default_rng(7)
    for _ in range(20):
        gain, loss, unit = _example(rng)
        gain, route = gain[:1], rng.uniform(5, 60, (3, 1))
        assert fill.capped(4)(gain, loss, route, unit).sum() <= 4
        x = fill.capped(10**6)(gain, loss, route, unit)
        np.testing.assert_array_equal(x, controls.spread(gain, loss, route, unit))
