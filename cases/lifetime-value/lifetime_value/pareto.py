"""The classic customer model (Pareto/NBD), full Bayes on a grid.

Every customer has a hidden visit rate λ and a hidden rate of leaving μ; until leaving, the customer comes at rate λ. Across the chain
both are gamma distributed. Three numbers from the customer's history are enough: the number of visits after the first one x, the time
between the first and the last visit `last`, and the time from the first visit to the decision day `span` (all in months). The
likelihood (with λ and μ fixed):

    has not left:  λ^x · e^{−(λ+μ)·span}
    has left:      λ^x · μ/(λ+μ) · ( e^{−(λ+μ)·last} − e^{−(λ+μ)·span} )

The closed form needs a hypergeometric function; here λ and μ are summed over equal-probability slices of the gamma distribution.
The file comes from the Customer Churn case (`cases/customer-churn`); this case adds `expected_visits`.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.stats import gamma

MONTH = 365 / 12
SLICES = 48


def _grid(par, slices: int = SLICES):
    """par = log(r, alpha, s, beta): λ ~ Gamma(r, alpha), μ ~ Gamma(s, beta) (rate parameters). The midpoints of the slices."""
    r, a, s, b = np.exp(par)
    q = (np.arange(slices) + 0.5) / slices
    lam = np.maximum(gamma.ppf(q, r) / a, 1e-9)
    mu = np.maximum(gamma.ppf(q, s) / b, 1e-9)
    L, M = np.meshgrid(lam, mu, indexing="ij")
    return L.ravel(), M.ravel()


def _parts(par, x, last, span, slices=SLICES):
    """The (dead, alive) log-weights [customer, grid]."""
    L, M = _grid(par, slices)
    t = L + M
    common = np.outer(x, np.log(L))
    gap = np.maximum(span - last, 0)                         # from the last visit to the decision day
    with np.errstate(divide="ignore"):                       # a customer who came today cannot have left: log 0
        dead = common + np.log(M / t) - np.outer(last, t) + np.log(-np.expm1(-np.outer(gap, t)))
    return dead, common - np.outer(span, t), L, M


def _group(x, last, span):
    a = np.column_stack([np.asarray(x, float), np.asarray(last, float), np.asarray(span, float)])
    u, inverse, count = np.unique(a, axis=0, return_inverse=True, return_counts=True)
    return u, inverse.ravel(), count


def learn(x, last, span, sample: int = 60_000, seed: int = 0) -> np.ndarray:
    """The four parameters (log) by maximum likelihood. On a large set a sample with a fixed seed is enough."""
    x, last, span = (np.asarray(v, float) for v in (x, last, span))
    if len(x) > sample:
        i = np.random.default_rng(seed).choice(len(x), sample, replace=False)
        x, last, span = x[i], last[i], span[i]
    # rounding to weeks in learning only: equal triples merge
    h = MONTH / 7
    u, _, count = _group(x, np.round(last * h) / h, np.round(span * h) / h)

    def loss(p):
        if np.abs(p).max() > 8:
            return 1e9
        o, s, _, _ = _parts(p, u[:, 0], u[:, 1], u[:, 2], 24)
        lo = np.logaddexp(o, s)
        m = lo.max(1)
        return -(count * (m + np.log(np.exp(lo - m[:, None]).mean(1)))).sum() / count.sum()

    best = min((minimize(loss, b, method="Nelder-Mead", options=dict(maxiter=600, xatol=1e-3, fatol=1e-7))
                for b in ([0.0, 1.0, 0.0, 2.0], [0.5, 0.5, -0.5, 1.0])), key=lambda s: s.fun)
    return best.x


def absence(par, x, last, span, horizon: float, chunk: int = 4_000) -> tuple[np.ndarray, np.ndarray]:
    """(the probability of not coming at all in the horizon, the probability of not having left on the decision day)."""
    u, inverse, _ = _group(x, last, span)
    none, alive = np.empty(len(u)), np.empty(len(u))
    for i in range(0, len(u), chunk):
        v = u[i:i + chunk]
        o, s, L, M = _parts(par, v[:, 0], v[:, 1], v[:, 2])
        m = np.maximum(o.max(1), s.max(1))[:, None]
        o, s = np.exp(o - m), np.exp(s - m)
        total = o.sum(1) + s.sum(1)
        t = L + M
        never = M / t + L / t * np.exp(-t * horizon)     # a customer who has not left never coming in the horizon
        alive[i:i + chunk] = s.sum(1) / total
        none[i:i + chunk] = (o.sum(1) + (s * never).sum(1)) / total
    return none[inverse], alive[inverse]


def expected_visits(par, x, last, span, horizon: float, chunk: int = 4_000) -> np.ndarray:
    """The expected number of visits in the horizon: λ · (1 − e^{−μ·horizon}) / μ if the customer has not left, 0 if the customer has."""
    u, inverse, _ = _group(x, last, span)
    b = np.empty(len(u))
    for i in range(0, len(u), chunk):
        v = u[i:i + chunk]
        o, s, L, M = _parts(par, v[:, 0], v[:, 1], v[:, 2])
        m = np.maximum(o.max(1), s.max(1))[:, None]
        o, s = np.exp(o - m), np.exp(s - m)
        b[i:i + chunk] = (s * (L * -np.expm1(-M * horizon) / M)).sum(1) / (o.sum(1) + s.sum(1))
    return b[inverse]
