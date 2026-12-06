"""A weekly dynamic programme per option (spec §3.3).

A decision module: numpy and `constants` only; it touches neither the hidden truth nor the
measurement side (AST lock). Demand (`d`), the sellable-stock shares (`w`) and the price multipliers
(`multiplier`) come in from outside as arrays.

**Dynamics.** Weeks t = 0..T-1 (from the decision Monday to the exit). State (t, k, X): the step k in
force at the start of week t and the stock left X. X is held on a uniform grid of `buckets` points
from 0 to X0; the value function is interpolated linearly in between. The decision k' >= k with
`allowed[t, k']`; if no allowed k' >= k exists, k' = k (stay: a rate is never taken back, a step
outside the rule is not forced).

    σ_t(k', X) = min(X, Σ_n min(X · w_n, d_t,n · multiplier[t, k']))
    reward     = σ · list · (1 − effective_rate[t, k']) · (1 − returns)
    V_T(k, X)  = salvage · list · X

Sales are fluid (the expected value, not random): X' = X − σ. On a tie the shallow step is chosen (to
go deeper the value must be more than 1e-12 larger, relatively); the result is deterministic.

**Path.** `Solution.steps` is the expected (fluid) path from X0 and k0. Along the path each week's
decision is chosen again from that week's decision-value (`Q`) curves, interpolated at that week's
actual X (not rounded to the grid); revenue, sales and the leftover come from this path.
"""

from dataclasses import dataclass

import numpy as np

from .constants import STEPS, STOCK_BUCKETS

_EQUAL = 1e-12      # the relative difference counted as a tie
_RATE_MARGIN = 1e-9  # floating-point margin when comparing with the ladder


@dataclass(frozen=True)
class Solution:
    steps: np.ndarray           # [T] int: the step per week on the expected path
    expected_sales: np.ndarray  # [T] weekly sales on the expected path (units)
    expected_revenue: float     # the path's total reward + salvage value (TRY)
    expected_left: float        # the stock left at the exit X_T (units)


def ladder_index(rate: float) -> int:
    """The index of the nearest step in STEPS at or above `rate`; above 70% it is 70%."""
    for i, k in enumerate(STEPS):
        if rate <= k + _RATE_MARGIN:
            return i
    return len(STEPS) - 1


def weekly_sales(X: np.ndarray, d: np.ndarray, w: np.ndarray, m: float) -> np.ndarray:
    """`σ = Σ_n min(X · w_n, d_n · m)` for one week; returns [B] (for every value of X).

    X: bucket values [B]; d: that week's cell base demand [N]; w: sellable-stock share [N];
    m: price multiplier (promotion included)."""
    X = np.asarray(X, float)
    return np.minimum(X[:, None] * w[None, :], (d * m)[None, :]).sum(axis=1)


def _sales_curves(X: np.ndarray, d: np.ndarray, w: np.ndarray, m: np.ndarray) -> np.ndarray:
    """The same value as `weekly_sales` for every multiplier m, O(K · B · log N): [K, B] (stock-capped).

    Cell n is demand-limited while X · w_n >= d_n · m, that is X / m >= r_n = d_n / w_n. r_n does not
    depend on the multiplier: the cells are sorted once by r_n and with cumulative sums every (m, X)
    gives `m · Σ_{r_n <= X/m} d_n + X · Σ_{r_n > X/m} w_n`. A cell with a zero stock share never
    sells."""
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(w > 0, d / w, np.inf)
    order = np.argsort(r, kind="stable")
    r = r[order]
    total_d = np.concatenate(([0.0], np.cumsum(d[order])))
    total_w = np.concatenate(([0.0], np.cumsum(w[order])))
    n = np.searchsorted(r, X[None, :] / m[:, None], side="right")     # demand-limited cells
    sigma = m[:, None] * total_d[n] + X[None, :] * (total_w[-1] - total_w[n])
    return np.minimum(sigma, X[None, :])


def _sales_curves_all(X: np.ndarray, d: np.ndarray, w: np.ndarray, m: np.ndarray) -> np.ndarray:
    """`_sales_curves(X, d[t], w, m[t])` for every week at once: [T, K, B] (the same arithmetic).

    The sales curves do not depend on the value function; they are computed once before the backward
    pass."""
    T = d.shape[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(w[None, :] > 0, d / w[None, :], np.inf)
    order = np.argsort(r, axis=1, kind="stable")
    r = np.take_along_axis(r, order, axis=1)
    zero = np.zeros((T, 1))
    total_d = np.concatenate((zero, np.cumsum(np.take_along_axis(d, order, axis=1), axis=1)), axis=1)
    total_w = np.concatenate((zero, np.cumsum(w[order], axis=1)), axis=1)
    y = X[None, None, :] / m[:, :, None]                                        # [T, K, B]
    n = np.stack([np.searchsorted(r[t], y[t], side="right") for t in range(T)])  # demand-limited cells
    row = np.arange(T)[:, None, None]
    sigma = (m[:, :, None] * total_d[row, n]
             + X[None, None, :] * (total_w[:, -1][:, None, None] - total_w[row, n]))
    return np.minimum(sigma, X[None, None, :])


def _choose(Q: np.ndarray, candidate: np.ndarray):
    """For every row the largest Q among the candidates; on a tie the shallow step.

    Q: [K, B] every step's decision value; candidate: [R, K] bool, the allowed steps per row (at least
    one True in each row). Returns (the chosen value [R, B], the chosen step [R, B]). The chosen one is
    the shallowest candidate within a relative `_EQUAL` of the largest value: to go deeper the value
    must be larger than that."""
    masked = np.where(candidate[:, :, None], Q[None], -np.inf)    # [R, K, B]
    largest = masked.max(axis=1, keepdims=True)
    near = masked >= largest - _EQUAL * np.abs(largest)
    index = near.argmax(axis=1)                                   # the first True = the shallowest
    R, _K, B = masked.shape
    return masked[np.arange(R)[:, None], index, np.arange(B)[None, :]], index


def _choose_one(q: np.ndarray, candidate: np.ndarray) -> int:
    """`_choose` for one row and one stock point (the same rule): q [K], candidate [K] -> step."""
    v = np.where(candidate, q, -np.inf)
    largest = v.max()
    return int(np.argmax(v >= largest - _EQUAL * abs(largest)))


def _interp_rows(x: float, xp: np.ndarray, F: np.ndarray) -> np.ndarray:
    """`np.interp(x, xp, F[k])` for every row of F (the same formula and end rules), with one search."""
    if x >= xp[-1]:
        return F[:, -1].copy()
    if x < xp[0]:
        return F[:, 0].copy()
    j = int(np.searchsorted(xp, x, side="right")) - 1
    if xp[j] == x:
        return F[:, j].copy()
    slope = (F[:, j + 1] - F[:, j]) / (xp[j + 1] - xp[j])
    return slope * (x - xp[j]) + F[:, j]


def _candidates(allowed: np.ndarray) -> np.ndarray:
    """[T, K(k), K(k')] bool: the allowed steps at or deeper than k; if none, k itself (stay)."""
    K = allowed.shape[1]
    candidate = allowed[:, None, :] & np.triu(np.ones((K, K), bool))[None]
    candidate |= ~candidate.any(axis=2)[:, :, None] & np.eye(K, dtype=bool)[None]
    return candidate


def solve(d: np.ndarray, w: np.ndarray, X0: float, list_price: float, multiplier: np.ndarray,
          effective_rate: np.ndarray, k0: int, allowed: np.ndarray, returns: float, salvage: float,
          buckets: int = STOCK_BUCKETS) -> Solution:
    """Solves the weekly dynamic programme and returns the expected path (see the module docstring).

    d: [T, N] week × cell base demand; w: [N] sellable-stock share; X0: the sellable stock at decision
    time; list_price: the list price; multiplier, effective_rate, allowed: [T, K] week × step price
    multiplier (promotion included), effective rate and permission mask; k0: the step in force;
    returns: the returns share; salvage: the value of a unit left after the exit relative to the list
    price; buckets: the points of the stock grid."""
    d = np.asarray(d, float)
    w = np.asarray(w, float)
    multiplier = np.asarray(multiplier, float)
    effective_rate = np.asarray(effective_rate, float)
    allowed = np.asarray(allowed, bool)
    T, K = multiplier.shape
    if d.shape[0] != T or effective_rate.shape != (T, K) or allowed.shape != (T, K) or w.shape != d.shape[1:]:
        raise ValueError(f"inconsistent shapes: d {d.shape}, w {w.shape}, multiplier {multiplier.shape}, "
                         f"effective_rate {effective_rate.shape}, allowed {allowed.shape}")
    if not 0 <= k0 < K:
        raise ValueError(f"k0 = {k0} is off the ladder (K = {K})")
    if buckets < 2:
        raise ValueError("buckets must be at least 2")

    X0 = float(X0)
    # With X0 = 0 the scale is 1 so the grid does not break; every X stays 0 anyway.
    grid = np.linspace(0.0, X0 if X0 > 0 else 1.0, buckets)
    unit = list_price * (1.0 - returns)
    reward_rate = unit * (1.0 - effective_rate)                     # [T, K] TRY per unit sold

    candidate = _candidates(allowed)
    V = np.tile(salvage * list_price * grid, (K, 1))                # V_T(k, ·) does not depend on the step
    step = grid[-1] / (buckets - 1)
    row = np.arange(K)[:, None]
    Q = np.empty((T, K, buckets))
    sigmas = _sales_curves_all(grid, d, w, multiplier) if T else np.zeros((0, K, buckets))
    for t in range(T - 1, -1, -1):
        sigma = sigmas[t]                                           # [K, B]
        left = np.minimum(np.maximum(grid[None, :] - sigma, 0.0), grid[-1]) / step
        i = np.minimum(left.astype(int), buckets - 2)               # linear interpolation inside a bucket
        f = left - i
        Q[t] = sigma * reward_rate[t][:, None] + V[row, i] * (1.0 - f) + V[row, i + 1] * f
        V = _choose(Q[t], candidate[t])[0]

    # The expected (fluid) path: every week the Q curves are interpolated at the actual X and chosen again.
    steps = np.zeros(T, dtype=int)
    sales = np.zeros(T)
    X, k, revenue = X0, k0, 0.0
    for t in range(T):
        k = _choose_one(_interp_rows(X, grid, Q[t]), candidate[t, k])
        sigma = min(X, float(weekly_sales(np.array([X]), d[t], w, multiplier[t, k])[0]))
        steps[t], sales[t] = k, sigma
        revenue += sigma * reward_rate[t, k]
        X = max(X - sigma, 0.0)
    revenue += salvage * list_price * X
    return Solution(steps=steps, expected_sales=sales, expected_revenue=float(revenue), expected_left=float(X))
