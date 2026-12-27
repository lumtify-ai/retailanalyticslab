"""The integer programme of a transfer: how many units between which pair of stores?

For every SKU the value of the n-th unit falls (`value`), and every pair of stores that is used pays one carriage fee. The decision:

    maximise  Σ the receivers' gain − Σ the donors' loss − route fee · (routes used) − unit fee · units

Variables: a donor step (v, s, n), a receiver step (r, s, n), a flow (v, r, s) and a route (v, r) ∈ {0, 1}. With the routes fixed,
what is left is a transport problem and has an integer solution; the flows are asked to be integers all the same.
"""

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_array
from scipy.stats import poisson

from opening_closing import constants as c

RELATIVE_GAP = 1e-4


def value(price, d1, d2, on_hand, n: int, second: float = 1.0 - c.MARKDOWN_RATE) -> np.ndarray:
    """[k, n] the expected revenue of the 1st..n-th unit put on top of the `on_hand` units: the list price if it sells before the
    markdown (Poisson `d1`), `second` × list price if it sells after (`d1 + d2`)."""
    price, d1, d2, on_hand = (np.asarray(x, dtype=float)[:, None] for x in (price, d1, d2, on_hand))
    j = on_hand + np.arange(1, n + 1)[None, :]
    before = poisson.sf(j - 1, d1)
    ever = poisson.sf(j - 1, d1 + d2)
    return price * (before + second * (ever - before))


def solve(gain: np.ndarray, loss: np.ndarray, route_try: np.ndarray, unit_try: np.ndarray) -> np.ndarray:
    """`gain` [R, S, n] the value of the receivers' n-th unit (not rising), `loss` [V, S, n] the price of the n-th unit a donor gives
    (not falling; inf for a step it cannot give), `route_try` [V, R], `unit_try` [S]. Returns [V, R, S] units."""
    R, S, _ = gain.shape
    V = loss.shape[0]
    # Candidate flows: if even the first step does not pay, (v, r, s) is not built at all
    v, r, s = np.nonzero(gain[None, :, :, 0] - loss[:, None, :, 0] - unit_try[None, None, :] > 0)
    result = np.zeros((V, R, S), dtype=np.int64)
    if v.size == 0:
        return result
    vs = np.unique(v * S + s)
    rs = np.unique(r * S + s)
    vr = np.unique(v * R + r)
    give = [(i, k) for i, x in enumerate(vs) for k in np.flatnonzero(np.isfinite(loss[x // S, x % S]))]
    take = [(i, k) for i, x in enumerate(rs) for k in np.flatnonzero(gain[x // S, x % S] > 0)]
    F, K, A, Y = v.size, len(give), len(take), vr.size
    give_i, give_k = np.array(give).T
    take_i, take_k = np.array(take).T
    objective = np.concatenate([unit_try[s], loss[vs[give_i] // S, vs[give_i] % S, give_k],
                                -gain[rs[take_i] // S, rs[take_i] % S, take_k], route_try[vr // R, vr % R]]).astype(float)
    f = np.arange(F)
    fv, fr, fy = np.searchsorted(vs, v * S + s), np.searchsorted(rs, r * S + s), np.searchsorted(vr, v * R + r)
    give_cap = np.bincount(give_i, minlength=vs.size)
    take_cap = np.bincount(take_i, minlength=rs.size)
    cap = np.minimum(give_cap[fv], take_cap[fr])
    b1, b2 = vs.size, vs.size + rs.size
    row = np.concatenate([fv, give_i, b1 + fr, b1 + take_i, b2 + f, b2 + f])
    column = np.concatenate([f, F + np.arange(K), f, F + K + np.arange(A), f, F + K + A + fy])
    data = np.concatenate([np.ones(F), -np.ones(K), np.ones(F), -np.ones(A), np.ones(F), -cap.astype(float)])
    M = coo_array((data, (row, column)), shape=(b2 + F, objective.size)).tocsr()
    lower = np.concatenate([np.zeros(b2), np.full(F, -np.inf)])
    x = milp(objective, constraints=LinearConstraint(M, lower, np.zeros(b2 + F)),
             bounds=Bounds(0, np.concatenate([cap, np.ones(K + A + Y)])),
             integrality=np.concatenate([np.ones(F), np.zeros(K + A), np.ones(Y)]),
             options={"mip_rel_gap": RELATIVE_GAP})
    if x.x is None:
        raise RuntimeError(f"the programme could not be solved: {x.message}")
    result[v, r, s] = np.rint(x.x[:F]).astype(np.int64)
    return result
