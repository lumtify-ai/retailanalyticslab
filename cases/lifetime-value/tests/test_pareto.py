"""The classic model: calibration on customers generated with known parameters, and equality with a numerical integral."""

import numpy as np
import pytest
from scipy.integrate import dblquad
from scipy.stats import gamma

from lifetime_value import pareto

PAR = np.log([1.2, 4.0, 0.9, 12.0])


def generate(n, horizon, seed=3):
    r = np.random.default_rng(seed)
    lam, mu = r.gamma(1.2, 1 / 4.0, n), r.gamma(.9, 1 / 12.0, n)
    life, span = r.exponential(1 / mu), r.uniform(1, 12, n)
    x, last, came = np.zeros(n), np.zeros(n), np.zeros(n, bool)
    for i in range(n):
        t = 0.0
        while True:
            t += r.exponential(1 / lam[i])
            if t > min(life[i], span[i] + horizon):
                break
            if t <= span[i]:
                x[i] += 1
                last[i] = t
            else:
                came[i] = True
    return x, last, span, ~came, life > span


def test_the_probability_equals_the_numerical_integral():
    x, last, span, H = 3, 5.0, 9.0, 12.0
    front = lambda m, l: gamma.pdf(l, 1.2, scale=1 / 4) * gamma.pdf(m, .9, scale=1 / 12) * l ** x
    alive = lambda m, l: front(m, l) * l / (l + m) * np.exp(-(l + m) * span) + front(m, l) * m / (l + m) * np.exp(-(l + m) * span)
    dead = lambda m, l: front(m, l) * m / (l + m) * (np.exp(-(l + m) * last) - np.exp(-(l + m) * span))
    never = lambda m, l: alive(m, l) * (m / (l + m) + l / (l + m) * np.exp(-(l + m) * H))
    S, O, Y = (dblquad(f, 0, 6, 0, 3, epsabs=1e-9)[0] for f in (alive, dead, never))
    none, living = pareto.absence(PAR, [x], [last], [span], H)
    assert living[0] == pytest.approx(S / (S + O), abs=.01)
    assert none[0] == pytest.approx((O + Y) / (S + O), abs=.01)


def test_calibrated_at_known_parameters():
    x, last, span, absent, alive = generate(20_000, 12.0)
    par = pareto.learn(x, last, span)
    p, h = pareto.absence(par, x, last, span, 12.0)
    assert p.mean() == pytest.approx(absent.mean(), abs=.015)
    assert h.mean() == pytest.approx(alive.mean(), abs=.03)
    for k in range(5):
        i = (p >= np.quantile(p, k / 5)) & (p <= np.quantile(p, (k + 1) / 5))
        assert p[i].mean() == pytest.approx(absent[i].mean(), abs=.035)


def test_the_silence_of_a_frequent_customer_weighs_more():
    """The same silence: the probability of having left is higher for the one who came often."""
    _, h = pareto.absence(PAR, [10, 1], [5.5, 5.5], [12, 12], 12.0)
    assert h[0] < h[1]


def test_expected_visits_equal_a_simulation():
    r = np.random.default_rng(5)
    n = 40_000
    lam, mu = r.gamma(1.2, 1 / 4.0, n), r.gamma(.9, 1 / 12.0, n)
    life = r.exponential(1 / mu)
    x, later = np.zeros(n), np.zeros(n)
    last = np.zeros(n)
    for i in range(n):
        t = 0.0
        while (t := t + r.exponential(1 / lam[i])) <= min(life[i], 24.0):
            if t <= 12:
                x[i], last[i] = x[i] + 1, t
            else:
                later[i] += 1
    b = pareto.expected_visits(PAR, x, last, np.full(n, 12.0), 12.0)
    assert b.mean() == pytest.approx(later.mean(), rel=.03)
    for a in (x == 0, (x > 0) & (x <= 3), x > 3):
        assert b[a].mean() == pytest.approx(later[a].mean(), rel=.06)
