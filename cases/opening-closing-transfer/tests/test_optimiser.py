import itertools

import numpy as np

from opening_closing import optimiser


def test_the_value_falls_and_its_limits():
    v = optimiser.value([100.0, 100.0], [2.0, 0.0], [1.0, 3.0], [0, 0], 6)
    assert (np.diff(v, axis=1) <= 1e-12).all()
    assert (v[1] <= 70.0 + 1e-9).all()          # with no demand before the markdown, 70% at most
    np.testing.assert_allclose(optimiser.value([100.0], [2.0], [1.0], [2], 4)[0], v[0, 2:6])


def objective(x, gain, loss, route, unit):
    V, R, S = x.shape
    t = -(x.sum(axis=(0, 1)) * unit).sum() - (route * (x.sum(axis=2) > 0)).sum()
    for r in range(R):
        for s in range(S):
            t += gain[r, s, :x[:, r, s].sum()].sum()
    for v in range(V):
        for s in range(S):
            t -= loss[v, s, :x[v, :, s].sum()].sum()
    return t


def test_the_same_as_brute_force():
    """2 donors × 2 receivers × 2 SKUs, at most 2 units per SKU: every distribution is counted."""
    rng = np.random.default_rng(3)
    for _ in range(8):
        gain = -np.sort(-rng.uniform(0, 100, (2, 2, 2)), axis=2)
        loss = np.sort(rng.uniform(0, 60, (2, 2, 2)), axis=2)
        loss[1, 0, 1] = np.inf
        route, unit = rng.uniform(0, 60, (2, 2)), rng.uniform(0, 10, 2)
        best = 0.0
        for t in itertools.product(range(3), repeat=8):
            x = np.array(t).reshape(2, 2, 2)
            if x.sum(axis=0).max() <= 2 and x.sum(axis=1).max() <= 2:
                best = max(best, objective(x, gain, loss, route, unit))
        x = optimiser.solve(gain, loss, route, unit)
        assert abs(objective(x, gain, loss, route, unit) - best) < 1e-6


def test_empty_when_the_route_costs_more():
    assert optimiser.solve(np.full((1, 1, 1), 50.0), np.zeros((1, 1, 1)), np.array([[60.0]]), np.zeros(1)).sum() == 0
