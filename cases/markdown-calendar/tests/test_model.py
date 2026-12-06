"""Tests of the weekly dynamic programme (`markdown_calendar.model`): equivalence with brute force and the
edge behaviour."""

import itertools
import time

import numpy as np
import pytest

from markdown_calendar.constants import STEPS, STOCK_BUCKETS
from markdown_calendar.model import Solution, _sales_curves, ladder_index, solve, weekly_sales

RATE3 = np.array([0.0, 0.30, 0.50])


def _toy(*, d=None, w=(0.6, 0.4), multiplier=None, rate=RATE3, T=3, X0=100.0, salvage=0.2,
         returns=0.1, list_price=100.0, k0=0, allowed=None):
    """A three-week, two-cell, three-step toy. Demand falls a little from week to week."""
    d = np.array([[30.0, 20.0], [26.0, 17.0], [22.0, 14.0]])[:T] if d is None else np.asarray(d, float)
    K = len(rate)
    if multiplier is None:   # a multiplier around ε = 2 per step, the same every week
        multiplier = np.tile(1.0 + 2.0 * np.asarray(rate), (T, 1))
    effective = np.tile(np.asarray(rate, float), (T, 1))
    allowed = np.ones((T, K), bool) if allowed is None else allowed
    return dict(d=d, w=np.asarray(w, float), X0=X0, list_price=list_price,
                multiplier=np.asarray(multiplier, float), effective_rate=effective, k0=k0, allowed=allowed,
                returns=returns, salvage=salvage)


def _brute_force(p):
    """Plays every monotone path without a grid, with the same fluid dynamics; (the best revenue, the best
    path, the second-best revenue).

    A path applies the rule of staying on a step that is not allowed in the same way as the DP: it is
    chosen among the allowed steps `k' >= k`, if none, it stays."""
    T, K = p["multiplier"].shape
    result = []
    for path in itertools.product(range(K), repeat=T):
        k, valid = p["k0"], True
        for t, kp in enumerate(path):
            candidate = [j for j in range(k, K) if p["allowed"][t, j]] or [k]
            if kp not in candidate:
                valid = False
                break
            k = kp
        if not valid:
            continue
        X, revenue = p["X0"], 0.0
        for t, kp in enumerate(path):
            sigma = min(X, sum(min(X * w, dn * p["multiplier"][t, kp]) for w, dn in zip(p["w"], p["d"][t])))
            revenue += sigma * p["list_price"] * (1 - p["effective_rate"][t, kp]) * (1 - p["returns"])
            X -= sigma
        result.append((revenue + p["salvage"] * p["list_price"] * X, path))
    result.sort(key=lambda s: -s[0])
    return result[0][0], np.array(result[0][1]), (result[1][0] if len(result) > 1 else None)


# --- ladder ---------------------------------------------------------------------------------------

def test_fitting_to_the_ladder():
    assert ladder_index(0.0) == 0
    assert ladder_index(0.05) == 1                 # the nearest step above
    assert ladder_index(0.20) == 1                 # if equal, itself
    assert ladder_index(0.2000000001) == 1         # floating-point equality
    assert ladder_index(0.21) == 2
    assert ladder_index(0.50) == 4
    assert ladder_index(0.60) == 5
    assert ladder_index(0.70) == 5
    assert ladder_index(0.95) == len(STEPS) - 1    # above 70% to 70%
    assert [ladder_index(k) for k in STEPS] == list(range(len(STEPS)))


# --- weekly sales ---------------------------------------------------------------------------------

def test_weekly_sales_form_and_value():
    X = np.array([0.0, 10.0, 100.0])
    s = weekly_sales(X, np.array([30.0, 20.0]), np.array([0.6, 0.4]), 1.0)
    assert s.shape == (3,)
    assert s[0] == 0.0
    assert s[1] == pytest.approx(10.0)          # stock-limited: 6 + 4
    assert s[2] == pytest.approx(50.0)          # demand-limited: min(60,30) + min(40,20)
    s2 = weekly_sales(X, np.array([30.0, 20.0]), np.array([0.6, 0.4]), 1.5)
    assert s2[2] == pytest.approx(75.0)         # m grows demand: min(60, 45) + min(40, 30)


def test_fast_sales_curve_equals_the_reference():
    """The sorted-cumulative computation the DP uses equals the definition, `weekly_sales` (cells with a
    zero share and zero demand included)."""
    rng = np.random.default_rng(3)
    d = rng.uniform(0, 5, 40)
    d[:4] = 0.0
    w = rng.dirichlet(np.ones(40))
    w[4:9] = 0.0
    X = np.linspace(0, 300, 61)
    m = np.array([1.0, 1.4, 2.2, 3.5])
    fast = _sales_curves(X, d, w, m)
    for j, mj in enumerate(m):
        ref = np.minimum(weekly_sales(X, d, w, mj), X)
        np.testing.assert_allclose(fast[j], ref, rtol=1e-12, atol=1e-12)


# --- DP: brute force ------------------------------------------------------------------------------

def _random_toy(seed):
    """A varied but always cheap brute-forceable toy: stock plentiful for demand, elasticity 2..7, ε per week."""
    rng = np.random.default_rng(seed)
    rate = np.array([0.0, 0.20, 0.50])
    eps = rng.uniform(2.0, 7.0, size=(3, 1))
    multiplier = 1.0 + eps * rate[None] * rng.uniform(0.8, 1.2, size=(3, 3))
    multiplier[:, 0] = 1.0
    return _toy(d=rng.uniform(2.0, 14.0, size=(3, 2)), multiplier=multiplier, rate=rate,
                salvage=float(rng.uniform(0.0, 0.3)), returns=float(rng.uniform(0.0, 0.2)),
                X0=float(rng.uniform(60.0, 140.0)))


@pytest.mark.parametrize("seed", range(12))
def test_dp_brute_force(seed):
    """The DP's path equals the gridless best of every monotone path.

    The DP path is itself a feasible path, so it cannot beat the brute force's best; since the path is
    played without a grid, on a fine grid (buckets=2001) the gap is only the interpolation error at a
    decision threshold. The worst gap measured ~3e-12 TRY (even at buckets=48); the budget is the brief's
    absolute 1e-6 TRY."""
    p = _random_toy(seed)
    best, path, second = _brute_force(p)
    c = solve(**p, buckets=2001)
    assert isinstance(c, Solution)
    assert c.expected_revenue <= best + 1e-9
    assert c.expected_revenue == pytest.approx(best, abs=1e-6)
    if second is not None and best - second > 1.0:      # if the winner is alone by a clear margin the path is the same
        np.testing.assert_array_equal(c.steps, path)


def test_dp_brute_force_varied():
    """The brute-force test is meaningful: the seeds give different paths (non-zero, going deeper)."""
    paths = {tuple(_brute_force(_random_toy(s))[1]) for s in range(12)}
    assert len(paths) >= 3
    assert any(max(y) > 0 for y in paths)


def test_dp_brute_force_markdown_pays():
    """In the toy a markdown is really chosen: the brute force's best path has a non-zero step.

    (For the test to mean something: if all were 0 the DP and the brute force would match trivially.)"""
    p = _toy(d=[[8.0, 5.0], [8.0, 5.0], [8.0, 5.0]], salvage=0.1)
    best, path, _ = _brute_force(p)
    assert path.max() > 0
    c = solve(**p, buckets=2001)
    assert c.expected_revenue == pytest.approx(best, abs=1e-6)
    np.testing.assert_array_equal(c.steps, path)
    assert np.all(np.diff(c.steps) >= 0)


def test_dp_brute_force_allowed_and_k0():
    """The allowed mask and the starting step are the same in the brute force too."""
    allowed = np.array([[True, False, True], [False, False, False], [True, True, False]])
    p = _toy(d=[[10.0, 6.0], [9.0, 6.0], [8.0, 5.0]], salvage=0.1, allowed=allowed, k0=1)
    best, path, _ = _brute_force(p)
    c = solve(**p, buckets=2001)
    assert c.expected_revenue == pytest.approx(best, abs=1e-6)


# --- edge behaviour -------------------------------------------------------------------------------

def test_dp_zero_stock():
    p = _toy(X0=0.0)
    c = solve(**p)
    np.testing.assert_array_equal(c.steps, np.zeros(3, int))
    assert c.expected_revenue == 0.0
    assert c.expected_left == 0.0
    np.testing.assert_array_equal(c.expected_sales, np.zeros(3))


def test_dp_plentiful_demand():
    """If demand exceeds the stock by far a markdown is unnecessary: the first week's sales are already the stock."""
    p = _toy(d=np.full((3, 2), 500.0))
    c = solve(**p)
    np.testing.assert_array_equal(c.steps, np.zeros(3, int))
    assert c.expected_left == pytest.approx(0.0)


def test_dp_elasticity_near_zero():
    """ε → 0: the multiplier ≈ 1, a markdown does not lift sales, it only lowers the price."""
    p = _toy(multiplier=np.ones((3, 3)) + np.array([0.0, 1e-6, 2e-6]), d=[[8.0, 5.0]] * 3)
    c = solve(**p)
    np.testing.assert_array_equal(c.steps, np.zeros(3, int))


def test_dp_elasticity_going_to_infinity():
    """ε → ∞ (spec §3.3): every positive step lifts demand without bound, even the shallowest markdown
    clears the stock that week. If the salvage is below the shallowest step's net price the DP sells at
    full price, the last week goes down to the shallowest step, nothing left; a deep step is never chosen
    (the same stock would sell cheaper). The same as the brute force; the larger ε, the less is left."""
    d = [[8.0, 5.0]] * 3                                            # 13 units a week at full price, stock 100
    left = []
    for eps in (0.5, 2.0, 8.0, 60.0):
        p = _toy(d=d, multiplier=np.tile((1.0 - RATE3) ** -eps, (3, 1)), salvage=0.2)
        c = solve(**p, buckets=2001)
        best, _, _ = _brute_force(p)
        assert c.expected_revenue == pytest.approx(best, rel=1e-6), eps
        left.append(c.expected_left)
    np.testing.assert_array_equal(c.steps, [0, 0, 1])
    assert c.expected_left == pytest.approx(0.0, abs=1e-6)
    assert c.expected_revenue == pytest.approx(26 * 90.0 + 74 * 63.0, rel=1e-9)     # 2 weeks at full price, the rest at 30%
    assert all(a >= b - 1e-9 for a, b in zip(left, left[1:])) and left[0] > 0


def test_dp_high_salvage():
    """A salvage value ≥ 1: the stock left is worth more than a sale, no markdown."""
    for salvage in (1.0, 1.5):
        p = _toy(d=[[8.0, 5.0]] * 3, salvage=salvage)
        c = solve(**p)
        np.testing.assert_array_equal(c.steps, np.zeros(3, int))


def test_no_shallowing():
    """With a starting step k0 = 3 no week stays below 3; the path is monotone."""
    rate = np.array(STEPS)
    K = len(rate)
    T = 6
    rng = np.random.default_rng(7)
    for _ in range(5):
        d = rng.uniform(3, 20, size=(T, 4))
        multiplier = np.tile(1.0 + rng.uniform(0.5, 2.5) * rate, (T, 1))
        p = _toy(d=d, w=np.full(4, 0.25), multiplier=multiplier, rate=rate, T=T, X0=200.0,
                 salvage=float(rng.uniform(0, 0.5)), k0=3)
        c = solve(**p)
        assert c.steps.min() >= 3
        assert np.all(np.diff(c.steps) >= 0)
    # with k0 = 3 the sales path is searched in a narrower set than with k0 = 0; the brute force too: revenue k0=3 <= k0=0
    p0 = dict(p, k0=0)
    assert solve(**p0).expected_revenue >= c.expected_revenue - 1e-9


def test_allowed_mask():
    """A step that is not allowed is not chosen; if no allowed k' >= k exists the step stays."""
    rate = np.array(STEPS)
    K, T = len(rate), 5
    d = np.full((T, 3), 5.0)
    multiplier = np.tile(1.0 + 2.0 * rate, (T, 1))
    # only 0% and 50% allowed: the DP cannot choose anything else
    allowed = np.zeros((T, K), bool)
    allowed[:, [0, 4]] = True
    p = _toy(d=d, w=np.full(3, 1 / 3), multiplier=multiplier, rate=rate, T=T, X0=100.0, salvage=0.0,
             allowed=allowed)
    c = solve(**p)
    assert set(c.steps.tolist()) <= {0, 4}
    # no week allowed: it stays at k0
    p2 = dict(p, allowed=np.zeros((T, K), bool), k0=2)
    c2 = solve(**p2)
    np.testing.assert_array_equal(c2.steps, np.full(T, 2))
    # with k0 = 5 only 0% and 50% allowed: both below k0; it stays at 5
    p3 = dict(p, k0=5)
    np.testing.assert_array_equal(solve(**p3).steps, np.full(T, 5))
    # if nothing is allowed after week 3 those weeks stay
    al = allowed.copy()
    al[2:] = False
    c4 = solve(**dict(p, allowed=al))
    assert np.all(c4.steps[2:] == c4.steps[1])


def test_deterministic_and_shallow_on_a_tie():
    """The same input gives the same output; if two steps are worth the same the shallow one is chosen."""
    # two steps with exactly the same multiplier and rate: an equal value
    rate = np.array([0.0, 0.3, 0.3])
    multiplier = np.array([[1.0, 1.5, 1.5]] * 3)
    p = _toy(d=[[8.0, 5.0]] * 3, rate=rate, multiplier=multiplier, salvage=0.0)
    a, b = solve(**p), solve(**p)
    np.testing.assert_array_equal(a.steps, b.steps)
    assert a.expected_revenue == b.expected_revenue
    assert a.steps.tolist() == [1, 1, 1]       # a markdown pays; of the two equal steps the shallow one


def test_tie_margin():
    """A deep step better by floating-point noise (relative ~1e-14) counts as equal; the shallow one is chosen."""
    rate = np.array([0.0, 0.3, 0.3])
    multiplier = np.array([[1.0, 1.5, 1.5 * (1 + 1e-14)]] * 3)
    p = _toy(d=[[8.0, 5.0]] * 3, rate=rate, multiplier=multiplier, salvage=0.0)
    assert solve(**p).steps.tolist() == [1, 1, 1]
    multiplier[:, 2] = 1.5 * (1 + 1e-6)     # really better: the deep one is chosen
    assert 2 in solve(**dict(p, multiplier=multiplier)).steps.tolist()


def test_path_consistency():
    """The path reported is consistent in itself: revenue, sales and leftover come from the same fluid dynamics."""
    p = _toy(d=[[10.0, 6.0], [9.0, 6.0], [8.0, 5.0]], salvage=0.15)
    c = solve(**p)
    X, revenue = p["X0"], 0.0
    for t in range(3):
        k = c.steps[t]
        s = min(X, sum(min(X * w, dn * p["multiplier"][t, k]) for w, dn in zip(p["w"], p["d"][t])))
        assert c.expected_sales[t] == pytest.approx(s)
        revenue += s * p["list_price"] * (1 - p["effective_rate"][t, k]) * (1 - p["returns"])
        X -= s
    assert c.expected_left == pytest.approx(X)
    assert c.expected_revenue == pytest.approx(revenue + p["salvage"] * p["list_price"] * X)


def test_speed_real_scale():
    """T=17, 600 cells, 6 steps, 48 buckets: one solution far below 50 ms (measured ~ a tenth)."""
    T, N, K = 17, 600, len(STEPS)
    rng = np.random.default_rng(1)
    d = rng.uniform(0.0, 1.0, size=(T, N))
    w = rng.dirichlet(np.ones(N))
    rate = np.array(STEPS)
    multiplier = np.tile(1.0 + 1.8 * rate, (T, 1))
    effective = np.tile(rate, (T, 1))
    kw = dict(d=d, w=w, X0=500.0, list_price=900.0, multiplier=multiplier, effective_rate=effective, k0=0,
              allowed=np.ones((T, K), bool), returns=0.08, salvage=0.3, buckets=STOCK_BUCKETS)
    solve(**kw)          # warm-up
    least = min(_time(lambda: solve(**kw)) for _ in range(5))
    assert least < 0.050, f"solve {least * 1000:.1f} ms"


def _time(f):
    t0 = time.perf_counter()
    f()
    return time.perf_counter() - t0


def test_speed_helpers_identical():
    """The batched sales curves, row-by-row interpolation and the one-row choice; bit for bit the same as the
    original computations (the speed-up does not change behaviour)."""
    from markdown_calendar.model import _choose, _choose_one, _interp_rows, _sales_curves_all
    rng = np.random.default_rng(7)
    T, N, K, B = 5, 9, 6, 11
    X = np.linspace(0.0, 37.0, B)
    d = rng.gamma(1.0, 2.0, (T, N))
    d[:, 2] = 0.0
    w = rng.dirichlet(np.ones(N))
    w[4] = 0.0
    m = rng.uniform(1.0, 4.0, (T, K))
    every = _sales_curves_all(X, d, w, m)
    for t in range(T):
        np.testing.assert_array_equal(every[t], _sales_curves(X, d[t], w, m[t]))
    F = rng.normal(size=(K, B))
    for x in (0.0, X[3], 0.5 * (X[3] + X[4]), 36.99, X[-1], 40.0, 1e-300):
        np.testing.assert_array_equal(_interp_rows(x, X, F), [np.interp(x, X, F[k]) for k in range(K)])
    for _ in range(50):
        q = rng.normal(size=K)
        q[rng.integers(K)] = q.max()                       # a tie
        candidate = rng.random(K) < 0.6
        candidate[rng.integers(K)] = True
        assert _choose_one(q, candidate) == int(_choose(q[:, None], candidate[None, :])[1][0, 0])
