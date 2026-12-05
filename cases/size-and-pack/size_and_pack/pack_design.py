"""Pack design: K shared 7-unit patterns, the store → pattern assignment, a DC limit per size.

Rule: this is a decision module; it reads only the store curves estimated at decision time (the
output of `curve`) and the expected number of packs. It imports neither `perakende_veri`, nor the
hidden truth, nor the measurement modules (referee, metrics) (AST lock, `tests/test_leak.py`).

**Candidates** (`candidates`). Five-size integer vectors whose total is `units` (main case:
`PACK_UNITS` = 7); the `CORE_SIZES` (2, 3, 4) at least 1 in every pack, the other sizes at least 0
(spec §4.1: to prevent broken size sets). A 7-unit pack has 70 candidates (once the three core
units are taken, the ways to spread the remaining 4 units over five sizes, C(8, 4)). The order is
lexicographic (0-1-1-1-4 … 4-1-1-1-0); ties are broken in that order.

**The mismatch measure** (`mismatch`; chosen before the results were seen, not to be changed).
When pattern p is sent to a store m with curve e_m that will receive w_m packs, the *expected
shortfall in units* is

    U(p, e_m, w_m) = w_m × Σ_b max(0, a × e_mb − p_b)        (a = Σ_b p_b = 7)

that is, the units of the store's demand for the same number of units, spread by its size
shares, that the pack does not carry (the curve wants 2.1 units of size 4, the pack carries 1:
1.1 units short). Why: its unit is the unit of stock and its weight is the number of packs, so it
adds up directly across stores ("units standing in the wrong size in the chain's initial
allocation"); since the shortfalls and the surpluses of the sizes balance each other
(Σ_b (a e_mb − p_b) = 0) it is also the surplus, and U = w_m × a × L1(p/a, e_m) / 2: it ranks
exactly as the L1 measure does, so choosing "units short or L1" does not change the design, it
only turns the unit into units. Logarithmic measures such as KL are undefined at a size with zero
units (sizes 1 and 5 can be 0). The total mismatch is Σ_m U(p_{a(m)}, e_m, w_m).

**Weight** w_m: the store's expected number of initial-allocation packs (Lumoda's plan on the
decision day; T4 supplies it). A store with zero weight enters neither the cost nor the DC load;
it still takes, among the chosen patterns, the one nearest its own curve (unweighted).

**Search** (`design`).
- K ∈ {1, 2, 3, 4}: every set of K candidates is scanned in lexicographic order; in each set
  every store is assigned the pattern with the smallest mismatch (on a tie the first pattern of
  the set), and the set with the smallest total is chosen (on a tie, within a relative 1e-9, the
  first set in lexicographic order). For a 7-unit pack at K = 4 that is C(70, 4) = 916,895 sets:
  a full search, `is_optimal = True`. When the number of sets exceeds `FULL_SEARCH_LIMIT` (e.g.
  K = 3 for a 12-unit pack) the search alternates (assignment / each group's best pattern; a
  greedy start and `RESTARTS` random starts, seeded with `SEED`), `is_optimal = False`.
- K = "store": every store takes its own best pattern among all candidates (the whole candidate
  set).
- Only the patterns used remain in the result (spec §4.1 "at most K pack types"): if there are
  fewer distinct curves than K, `patterns` has fewer than K rows; the patterns are in
  lexicographic order and `assignment` is the index into that order.

**DC limit** (spec §0/11; a hard limit when `dc_share` is given). The units of size b sent to the
stores do not exceed the units in the DC:

    Σ_m w_m × p_{a(m), b} ≤ dc_share_b × a × Σ_m w_m

that is, `dc_share_b` = units of size b in the DC / total units shipped in the initial allocation
(a × Σ w); its total may exceed 1 (stock left in the DC). The objective is lexicographic: first
the smallest total excess (units), then the smallest mismatch with that excess. The search first
finds the unconstrained best; if it meets the limit it is the best (the limit can only raise the
cost). If not (`method = "mip"`, `_constrained`):
0. K = 1: every candidate is evaluated directly (one assignment), exactly.
1. If at some size even the pattern with the fewest units exceeds the DC (Σw × min_p p_b > dc_b),
   every extra unit in that size raises the excess by one and lowers the excess in the other
   sizes by at most one: the smallest excess is built only from the patterns with the fewest
   units in those sizes. The candidate set is cut down to them, the limit on those sizes is
   lifted, and the remaining problem is solved the same way (the remedy for branch and bound
   failing to prune when the DC cannot be met). If excess remains in the remaining problem,
   `is_optimal = False` because of the chance of a tie.
2. The store-specific constrained design is solved with a mixed-integer model
   (`_constrained_assign`: HiGHS, `mip_rel_gap = 0`; store → candidate assignment and an excess
   per size; the (store, pattern) pairs dominated in the sizes that can bind do not enter the
   model; if the LP relaxation of the first stage gives zero excess it is solved directly under
   "no excess"). This is a lower bound for every K; for K = "store", or when it uses at most K
   patterns, it is the result.
3. Otherwise branch and bound over the K-sets (`_constrained_sets`): each set's lower bound on the
   excess (as if every store took the set's pattern with the fewest units in that size; the lower
   bound of 2 if larger) and lower bound on the mismatch (the unconstrained total) are cheap. The
   sets are sorted by these bounds; first those that might get down to the lower-bound excess are
   solved with a one-stage model (excess ≤ lower bound; one that cannot is skipped with proof); if
   none can, every set is solved with the two-stage model; the scan stops when a bound passes the
   best value or the best value meets the lower bound of 2. Among equal values the first set in
   this processing order (bounds, then lexicographic order) stays; ties of the assignment inside a
   set are broken by the solver (deterministically).
   A set's lower bound on the excess is taken over every partition of the sizes (the load on a
   part ≥ Σw × the set's pattern with the fewest units in that part; the parts' excesses are added,
   the largest over the partitions). Each pass has its own `_MIP_MAX` model budget; if it runs out
   the best found is returned, `is_optimal = False` (no time limit: it would break
   reproducibility). If the budget runs out before any choice is made, a safe fallback
   (`_fallback`): the unconstrained best set or the K heaviest patterns of the store-specific
   design, with a constrained assignment; no case raises an error.
4. When the number of sets exceeds the full-search limit (K ≥ 3 for a 12-unit pack) a
   constrained alternating search (`_constrained_alternating`): constrained assignment in the
   set ↔ each group's pattern with the smallest (excess, mismatch) while the other groups are
   fixed. Starts: the patterns of the unconstrained alternating search, the K heaviest patterns
   of the store-specific constrained design, the constrained design of K − 1 with one pattern
   added, and `_CONSTRAINED_STARTS` seeded random K-sets from the candidate pool (the stores'
   unconstrained bests, the store-specific patterns). `is_optimal` is true only if the lower bound
   of 2 is reached.
5. Every unproven result for K is compared with the constrained result for K − 1 and the better
   one stays: monotone in K.
If the solver cannot solve a model (HiGHS "Solve error") it is tried again without presolve; if
it still fails, that set is skipped unproven, `is_optimal = False`; the design does not fail.
What HiGHS prints to stdout is silenced. If the excess is not zero no design meets the limit: the
design with the smallest mismatch among those with the smallest total excess is returned,
`dc_feasible = False`, `dc_excess` the units over the limit per size. `is_optimal` is true for a
full search and for the solver's proven optimum; it is also true when the alternating search
reaches the store-specific lower bound. The patterns are counted only from the ones the weighted
stores use.

**Determinism.** Randomness is only in the alternating search and is seeded; the same input gives
the same output; the order of the store rows does not change the result (inside, the stores are
processed in `store_id` order, the canonical order of `ordering`, which is the Turkish edition's
text order of its store ids).
"""

import os
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import chain, combinations, islice
from math import comb
from typing import Literal

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp

from size_and_pack import constants, ordering

COLUMNS = tuple(f"s{i}" for i in range(1, constants.SIZE_COUNT + 1))
FULL_SEARCH_LIMIT = 2_000_000   # the most candidate sets a full search scans
RESTARTS = 64                   # random starts of the alternating search
_ALTERNATION_MAX = 100
_TIE = 1e-9                     # relative tie tolerance (lexicographic order breaks it)
_DC_TOL = 1e-6                  # units; tolerance of the DC limit and of the excess
_CHUNK = 16_384                 # sets evaluated at once in a full search
_CONSTRAINED_STARTS = 32        # extra random starts of the constrained alternating search
_MIP_MAX = 3_000                # most set models in constrained branch and bound (beyond: is_optimal = False)
STORE = "store"                 # K of the store-specific design


@dataclass(frozen=True)
class Design:
    """A pack design (module note)."""
    patterns: np.ndarray            # [K', 5] integers, K' ≤ K, lexicographic order, every pattern used
    assignment: pd.Series           # store_id → row index into `patterns` (the input curve's order)
    total_mismatch: float           # Σ_m expected shortfall in units
    is_optimal: bool                # proven best (full search or an optimal MIP)
    method: str                     # "full" | "alternating" | "mip"
    dc_feasible: bool | None = None  # None when no dc_share was given
    dc_excess: np.ndarray | None = None    # [5] units over the DC (zero when feasible)


def candidates(units: int = constants.PACK_UNITS) -> np.ndarray:
    """Every pattern totalling `units` with the core sizes ≥ 1 and the other sizes ≥ 0 [n, 5], in
    lexicographic order."""
    B = constants.SIZE_COUNT
    core = np.zeros(B, dtype=np.int64)
    core[[b - 1 for b in constants.CORE_SIZES]] = 1
    rest = units - int(core.sum())
    if rest < 0:
        raise ValueError(f"the core sizes do not fit into a pack of {units} units")
    rows = []
    for bars in combinations(range(rest + B - 1), B - 1):     # stars and bars
        edges = (-1,) + bars + (rest + B - 1,)
        rows.append(tuple(edges[i + 1] - edges[i] - 1 for i in range(B)))
    return np.array(sorted(rows), dtype=np.int64) + core


def pattern_name(pattern) -> str:
    return "-".join(str(int(x)) for x in pattern)


def _shortfall(E: np.ndarray, A: np.ndarray) -> np.ndarray:
    """[M, n] expected shortfall in units per pack (rounded to 12 decimals, so that numerical
    noise does not break ties)."""
    a = A.sum(axis=1)[None, :, None]
    return np.round(np.maximum(0.0, a * E[:, None, :] - A[None, :, :]).sum(axis=2), 12)


def mismatch(pack, curve_row, weight: float = 1.0) -> float:
    """Expected shortfall in units: weight × Σ_b max(0, a × curve_b − pack_b), a = the pack's
    units (module note)."""
    p = np.asarray(pack, dtype="float64")
    e = np.asarray(curve_row, dtype="float64")
    return float(weight * np.round(np.maximum(0.0, p.sum() * e - p).sum(), 12))


def nearest_pattern(curve_row, units: int = constants.PACK_UNITS) -> np.ndarray:
    """The pattern with the smallest mismatch to one curve (on a tie the first in lexicographic
    order)."""
    A = candidates(units)
    return A[int(np.argmin(_shortfall(np.asarray(curve_row, float)[None, :], A)[0]))]


def _le_tol(x: float, y: float) -> bool:
    return x <= y + _TIE * max(1.0, abs(y))


def _sets(C: np.ndarray, K: int):
    """Every K-set of candidates in lexicographic order, chunk by chunk: (sets [c, K],
    unconstrained total [c])."""
    CT = C.T
    it = combinations(range(C.shape[1]), K)
    while True:
        block = np.fromiter(chain.from_iterable(islice(it, _CHUNK)), dtype=np.int64)
        if block.size == 0:
            return
        block = block.reshape(-1, K)
        yield block, CT[block].min(axis=1).sum(axis=1)


def _full(C: np.ndarray, K: int) -> np.ndarray:
    """A full scan of every K-set of candidates (lexicographic order); the best set [K]."""
    best, chosen = np.inf, None
    for block, total in _sets(C, K):
        low = total.min()
        if chosen is None or not _le_tol(best, low):
            i = int(np.flatnonzero(total <= low + _TIE * max(1.0, abs(low)))[0])
            best, chosen = float(total[i]), block[i]
    return chosen


def _alternating(C: np.ndarray, K: int, seed: int) -> np.ndarray:
    """Alternating search (assignment ↔ the group's best pattern), greedy + random starts."""
    n = C.shape[1]
    rng = np.random.default_rng(seed)
    greedy: list[int] = []
    for _ in range(K):
        base = C[:, greedy].min(axis=1) if greedy else np.full(C.shape[0], np.inf)
        greedy.append(int(np.argmin(np.minimum(base[:, None], C).sum(axis=0))))
    starts = [np.array(greedy)] + [rng.choice(n, K, replace=False) for _ in range(RESTARTS)]
    best, chosen = np.inf, None
    for S in starts:
        S = np.sort(S)
        for _ in range(_ALTERNATION_MAX):
            group = np.argmin(C[:, S], axis=1)
            new = S.copy()
            for g in range(len(S)):
                member = group == g
                if member.any():
                    new[g] = int(np.argmin(C[member].sum(axis=0)))
            new = np.unique(new)
            if np.array_equal(new, S):
                break
            S = new
        total = float(C[:, S].min(axis=1).sum())
        if chosen is None or total < best - _TIE * max(1.0, abs(best)) or (
                _le_tol(total, best) and tuple(S) < tuple(chosen)):
            best, chosen = total, S
    return chosen


def _excess(w: np.ndarray, A: np.ndarray, choice: np.ndarray, cap: np.ndarray) -> np.ndarray:
    """[5] units over the DC (zero within tolerance)."""
    a = np.maximum(0.0, w @ A[choice] - cap)
    a[a <= _DC_TOL] = 0.0
    return a


@contextmanager
def _quiet():
    """Silences the lines HiGHS prints at C level to stdout (file descriptor 1)."""
    try:
        sys.stdout.flush()
        old = os.dup(1)
    except (OSError, ValueError, AttributeError):
        old = None
    if old is None:
        yield
        return
    null = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(null, 1)
        yield
    finally:
        os.dup2(old, 1)
        os.close(null)
        os.close(old)


def _solve(objective, integrality, bounds, constraints):
    """`milp` (HiGHS, `mip_rel_gap = 0`); on a solver error again without presolve. Returns
    (result | None, status): "optimal", "infeasible" (proven), "unproven" (a solution without a
    proof of optimality), "error"."""
    spare = None
    for presolve in (True, False):
        with _quiet():
            r = milp(objective, integrality=integrality, bounds=bounds, constraints=constraints,
                     options={"mip_rel_gap": 0.0, "presolve": presolve})
        if r.status == 0 and r.x is not None:
            return r, "optimal"
        if r.status == 2:
            return None, "infeasible"
        if r.x is not None and spare is None:
            spare = r
    return (spare, "unproven") if spare is not None else (None, "error")


def _undominated(C: np.ndarray, w: np.ndarray, A: np.ndarray, cap: np.ndarray) -> list[np.ndarray]:
    """The undominated candidates per store. q dominates p ⇔ q's mismatch is ≤ and in every size
    that can bind (Σw × most units > DC) its units are ≤ (if equal everywhere, the smaller index).
    A store moving from a dominated pattern to the dominating one raises neither the excess nor the
    mismatch: the model is built with the undominated (store, pattern) pairs only and stays exact."""
    n = C.shape[1]
    binding = w.sum() * A.max(axis=0) > cap + _DC_TOL
    Ab = A[:, binding]
    fewer = (Ab[:, None, :] <= Ab[None, :, :]).all(axis=2)          # [q, p]: q ≤ p in every binding size
    same = (Ab[:, None, :] == Ab[None, :, :]).all(axis=2)
    before = np.arange(n)[:, None] < np.arange(n)[None, :]
    result = []
    for c in C:
        cheaper, equal = c[:, None] <= c[None, :], c[:, None] == c[None, :]
        dominated = (fewer & cheaper & ~(same & equal)) | (same & equal & before)
        result.append(np.flatnonzero(~dominated.any(axis=0)))
    return result


def _constrained_assign(C: np.ndarray, w: np.ndarray, A: np.ndarray, cap: np.ndarray,
                        excess_max: float | None = None):
    """DC-constrained assignment with the given patterns (the rows of A), a mixed-integer model:
    first the smallest total excess (units), then the smallest mismatch with that excess. If
    `excess_max` is given the first stage is skipped and the mismatch is minimised under
    excess ≤ `excess_max`. Returns (an A row index per store | None, total excess, mismatch,
    status) — the status of `_solve`."""
    M = C.shape[0]
    B = A.shape[1]
    pairs = _undominated(C, w, A, cap)
    mi = np.concatenate([np.full(len(c), m) for m, c in enumerate(pairs)])
    pi = np.concatenate(pairs)
    nx, nv = len(mi), len(mi) + B                    # x (store, pattern pair) | s (b)
    one = sparse.csr_array((np.ones(nx), (mi, np.arange(nx))), shape=(M, nv))      # one pattern per store
    load = np.hstack([w[mi][None, :] * A[pi].T, -np.eye(B)])                       # Σ w A x − s ≤ cap
    constraints = [LinearConstraint(one, 1.0, 1.0), LinearConstraint(load, -np.inf, cap)]
    integrality = np.r_[np.ones(nx), np.zeros(B)]
    bounds = Bounds(np.zeros(nv), np.r_[np.ones(nx), np.full(B, np.inf)])
    objective1 = np.r_[np.zeros(nx), np.ones(B)]
    objective2 = np.r_[C[mi, pi], np.zeros(B)]

    def result(r, status):
        x = r.x[:nx]
        o = np.lexsort((-x, mi))
        first = np.r_[True, mi[o][1:] != mi[o][:-1]]
        choice = np.empty(M, dtype=np.int64)
        choice[mi[o][first]] = pi[o][first]
        return choice, float(_excess(w, A, choice, cap).sum()), float(C[np.arange(M), choice].sum()), status

    proven = True
    if excess_max is None:
        # if the LP relaxation of the first stage gives zero excess, solve directly under "no
        # excess" (the common case; the integer model of the first stage can be costly); otherwise
        # an integer first stage
        r0, _ = _solve(objective1, np.zeros(nv), bounds, constraints)
        if r0 is not None and float(r0.fun) <= _DC_TOL:
            extra = LinearConstraint(objective1[None, :], -np.inf, _DC_TOL)
            r2, d2 = _solve(objective2, integrality, bounds, constraints + [extra])
            if r2 is not None:
                return result(r2, "optimal" if d2 == "optimal" else "unproven")
        r1, d1 = _solve(objective1, integrality, bounds, constraints)
        if r1 is None:                               # the model with excess variables is always feasible
            return None, np.inf, np.inf, "error"
        excess_max, proven = float(r1.fun) + _DC_TOL, d1 == "optimal"
    constraints.append(LinearConstraint(objective1[None, :], -np.inf, excess_max))
    r2, d2 = _solve(objective2, integrality, bounds, constraints)
    if r2 is None:
        return None, np.inf, np.inf, d2
    return result(r2, "optimal" if proven and d2 == "optimal" else "unproven")


def _better(a: tuple, b: tuple) -> bool:
    """Is a strictly better than b on (excess, mismatch) (outside the tolerance)?"""
    if a[0] < b[0] - _DC_TOL:
        return True
    return abs(a[0] - b[0]) <= _DC_TOL and a[1] < b[1] - _TIE * max(1.0, abs(b[1]))


def _value(C, w, A, choice, cap) -> tuple:
    return float(_excess(w, A, choice, cap).sum()), float(C[np.arange(len(w)), choice].sum())


def _per_store(C: np.ndarray, w: np.ndarray, A: np.ndarray, cap: np.ndarray):
    """The store-specific constrained design and a lower bound valid for every K (excess,
    mismatch). If the model cannot be solved with proof the lower bound is the cheap bound:
    excess ≥ Σ_b max(0, Σw × min_p A_pb − cap_b), mismatch ≥ Σ_m min_p U. Returns (assignment |
    None, lower bound, proven)."""
    choice, a, m, status = _constrained_assign(C, w, A, cap)
    if status == "optimal":
        return choice, (a, m), True
    cheap = (float(np.maximum(0.0, w.sum() * A.min(axis=0) - cap).sum()), float(C.min(axis=1).sum()))
    return choice, cheap, False


def _fallback(C: np.ndarray, w: np.ndarray, A: np.ndarray, cap: np.ndarray, sets) -> np.ndarray:
    """A safe design when the search could not choose: a constrained assignment in every given
    candidate set (the unconstrained assignment if the solver fails); the one with the smallest
    (excess, mismatch). Never returns None."""
    best, chosen = None, None
    for S in sets:
        S = np.unique(np.asarray(S, dtype=np.int64))
        if S.size == 0:
            continue
        y = _constrained_assign(C[:, S], w, A[S], cap)[0]
        choice = S[y] if y is not None else S[np.argmin(C[:, S], axis=1)]
        value = _value(C, w, A, choice, cap)
        if chosen is None or _better(value, best):
            best, chosen = value, choice
    return chosen


def _heaviest(choice: np.ndarray, w: np.ndarray, K: int, n: int) -> np.ndarray:
    """The K patterns with the largest total weight in the assignment (on a tie the smaller index)."""
    pos = w > 0
    heavy = np.bincount(choice[pos], weights=w[pos], minlength=n)
    return np.array([int(p) for p in np.lexsort((np.arange(n), -heavy)) if heavy[p] > 0][:K], dtype=np.int64)


def _partitions(B: int) -> tuple[np.ndarray, np.ndarray]:
    """The non-empty subsets of the sizes [31, B] (0/1) and every partition [52, 31] (which
    subsets each partition is made of)."""
    subsets = np.array([[(t >> b) & 1 for b in range(B)] for t in range(1, 2 ** B)], dtype=np.int64)

    def split(rest):
        if not rest:
            yield []
            return
        first, others = rest[0], rest[1:]
        for r in range(len(others) + 1):
            for mates in combinations(others, r):
                part = (first, *mates)
                for more in split([x for x in others if x not in mates]):
                    yield [part, *more]

    partitions = []
    for p_ in split(list(range(B))):
        row = np.zeros(len(subsets), dtype=np.int64)
        for part in p_:
            row[sum(1 << x for x in part) - 1] = 1
        partitions.append(row)
    return subsets, np.array(partitions)


def _constrained_sets(C: np.ndarray, w: np.ndarray, A: np.ndarray, cap: np.ndarray, K: int,
                      lower_bound: tuple, fallbacks=()):
    """DC-constrained exact search over the K-sets (branch and bound; module note). Each pass has
    its own model budget (`_MIP_MAX`); if it runs out before any set can be chosen, a safe design
    from `_fallback` among `fallbacks` (and the unconstrained best set) is returned, unproven.
    Returns (a candidate index per store, is it the best)."""
    W = w.sum()
    s_low = lower_bound[0]                          # the excess lower bound, independent of K
    keys, sets = [], []
    # a set's excess lower bound: for each partition of the sizes Σ_part max(0, Σw × min_{p∈S} p(part) −
    # dc(part)) (the load on a part is at least that); the largest over the partitions, s_low if smaller
    subsets, partition = _partitions(A.shape[1])
    A_sub = A @ subsets.T                                           # [n, 31]
    cap_sub = np.where(subsets == 1, cap[None, :], 0.0).sum(axis=1)  # [31] (an infinite DC is safe)
    for block, total in _sets(C, K):
        g = np.maximum(0.0, W * A_sub[block].min(axis=1) - cap_sub)      # [c, 31]
        sl = np.maximum((g @ partition.T).max(axis=1), s_low)
        keys.append(np.c_[np.round(sl, 9), np.round(total, 9)])
        sets.append(block)
    keys, sets = np.vstack(keys), np.vstack(sets)
    order = np.lexsort((np.arange(len(sets)), keys[:, 1], keys[:, 0]))
    d = {"best": (np.inf, np.inf), "choice": None, "proof": True, "models": 0}

    def scan(order_, target):
        d["models"] = 0                             # every pass has its own budget
        for i in order_:
            sl, low_t = keys[i]
            e = d["best"]
            threshold = e[1] + _TIE * max(1.0, abs(e[1]))
            if sl > e[0] + _DC_TOL or (sl >= e[0] - _DC_TOL and low_t > threshold):
                return
            if d["choice"] is not None and not _better(lower_bound, e):
                return                              # the lower bound is reached: nothing better
            S = sets[i]
            local = np.argmin(C[:, S], axis=1)
            value = _value(C, w, A, S[local], cap)
            proven = True
            if value[0] > s_low + _DC_TOL:          # the unconstrained assignment misses the lower bound: a model
                if d["models"] >= _MIP_MAX:
                    d["proof"] = False
                    return
                d["models"] += 1
                y, a, m, status = _constrained_assign(C[:, S], w, A[S], cap, target)
                if status == "infeasible":          # the set cannot get down to the target excess (proven): skip
                    continue
                if y is None:
                    d["proof"] = False
                    continue
                local, value, proven = y, (a, m), status == "optimal"
            if d["choice"] is None or _better(value, e):
                d["best"], d["choice"] = value, S[local]
            d["proof"] = d["proof"] and proven

    # pass 1: the sets whose excess might get down to the lower bound, a one-stage model (excess ≤ lower bound)
    scan(order[keys[order, 0] <= s_low + _DC_TOL], s_low + _DC_TOL)
    if d["choice"] is None or d["best"][0] > s_low + _DC_TOL:
        # no K-set got down to the lower bound: every set, the two-stage model
        earlier = d["choice"]
        d["best"], d["choice"] = (np.inf, np.inf), None
        scan(order, None)
        if d["choice"] is None and earlier is not None:
            d["choice"], d["proof"] = earlier, False
    if d["choice"] is None:                         # the budget ran out without a choice: a safe fallback
        return _fallback(C, w, A, cap, [sets[order[0]], *fallbacks]), False
    return d["choice"], d["proof"]


def _constrained_alternating(C: np.ndarray, w: np.ndarray, A: np.ndarray, cap: np.ndarray, starts):
    """DC-constrained alternating search: constrained assignment in the set (`_constrained_assign`)
    ↔ each group's pattern with the smallest (excess, mismatch) while the other groups are fixed.
    No step makes the value worse. Returns the best assignment (candidate indexes)."""
    n = C.shape[1]
    best, chosen = None, None

    def candidate(choice):
        nonlocal best, chosen
        value = _value(C, w, A, choice, cap)
        if chosen is None or _better(value, best) or (
                not _better(best, value) and tuple(np.unique(choice)) < tuple(np.unique(chosen))):
            best, chosen = value, choice.copy()

    for S0 in starts:
        S = np.unique(S0)
        for _ in range(_ALTERNATION_MAX):
            y = _constrained_assign(C[:, S], w, A[S], cap)[0]
            if y is None:
                break
            choice = S[y]
            candidate(choice)
            load = w @ A[choice]
            for g in np.unique(choice):
                member = choice == g
                Wg = w[member].sum()
                if Wg == 0:
                    continue
                base = load - Wg * A[g]
                excess = np.maximum(0.0, base[None, :] + Wg * A - cap[None, :])
                excess[excess <= _DC_TOL] = 0.0
                p = int(np.lexsort((np.arange(n), np.round(C[member].sum(axis=0), 9),
                                    np.round(excess.sum(axis=1), 6)))[0])
                choice[member] = p
                load = base + Wg * A[p]
            candidate(choice)
            new = np.unique(choice)
            if np.array_equal(new, S):
                break
            S = new
    return chosen


def _constrained(C: np.ndarray, w: np.ndarray, A: np.ndarray, cap: np.ndarray, K: int | None,
                 seed: int, per_store=None) -> tuple[np.ndarray, bool]:
    """DC-constrained design (module note). `per_store`: the same problem's `_per_store`, solved
    earlier (so that the K − 1 recursion does not solve it again). Returns (assignment, is it the
    best)."""
    K = None if K is None else min(K, C.shape[1])
    W, fewest = w.sum(), A.min(axis=0)
    if K == 1:                                       # one pattern: every candidate is evaluated directly
        excess = np.maximum(0.0, W * A - cap[None, :])
        excess[excess <= _DC_TOL] = 0.0
        key = (np.arange(len(A)), np.round(C.sum(axis=0), 9), np.round(excess.sum(axis=1), 6))
        p = int(np.lexsort(key)[0])
        return np.full(len(w), p), True
    over = W * fewest - cap > _DC_TOL
    if over.any():
        # Every pattern exceeds the DC in these sizes; every extra unit raises the excess by one and
        # lowers it by at most one in the other sizes: the smallest excess is built only from the
        # patterns with the fewest units in these sizes (R).
        R = np.flatnonzero((A[:, over] == fewest[over]).all(axis=1))
        cap_R = np.where(over, np.inf, cap)
        local, proven = _constrained(C[:, R], w, A[R], cap_R, K, seed)
        # a pattern outside R stays equal only if it lowers the excess in the other sizes by the same
        # amount: impossible if the sub-problem has no excess; if it has, optimality is not claimed
        return R[local], proven and not _excess(w, A[R], local, cap_R).any()
    if per_store is None:
        per_store = _per_store(C, w, A, cap)
    y, low, per_store_proven = per_store
    pos = w > 0
    if y is not None and per_store_proven and (K is None or len(np.unique(y[pos])) <= K):
        return y, True
    if K is None:
        return (y if y is not None else np.argmin(C, axis=1)), False
    n = C.shape[1]
    heavy = _heaviest(y, w, n, n) if y is not None else np.array([], dtype=np.int64)
    fallbacks = [heavy[:K]] if heavy.size else []
    earlier = None                                   # the constrained design of K − 1 (when needed)
    if comb(n, K) <= FULL_SEARCH_LIMIT:
        choice, proven = _constrained_sets(C, w, A, cap, K, low, fallbacks)
    else:
        unconstrained = _alternating(C, K, seed)
        starts = [unconstrained, *fallbacks]
        if K > 1:                                    # K − 1's constrained design + one pattern: monotonicity
            earlier = _constrained(C, w, A, cap, K - 1, seed, per_store)[0]
            o = np.unique(earlier[pos])
            extra = [p for p in list(heavy) + list(unconstrained) if p not in set(o)]
            starts.append(np.r_[o, extra[:1]].astype(np.int64))
        # cheap multiple starts: seeded random K-sets from the candidate pool (the stores'
        # unconstrained bests, the store-specific constrained patterns)
        pool = np.unique(np.r_[np.argmin(C[pos], axis=1), heavy]).astype(np.int64)
        if pool.size > K:
            rng = np.random.default_rng(seed)
            starts += [rng.choice(pool, K, replace=False) for _ in range(_CONSTRAINED_STARTS)]
        choice = _constrained_alternating(C, w, A, cap, starts)
        if choice is None:                           # no start could solve a model
            choice = _fallback(C, w, A, cap, starts)
        proven = per_store_proven and not _better(low, _value(C, w, A, choice, cap))
    if not proven and K > 1:                         # an unproven result cannot be worse than K − 1's
        if earlier is None:
            earlier = _constrained(C, w, A, cap, K - 1, seed, per_store)[0]
        if _better(_value(C, w, A, earlier, cap), _value(C, w, A, choice, cap)):
            choice = earlier
    return choice, proven


def design(curve: pd.DataFrame, weight: pd.Series, K: int | Literal["store"],
           dc_share=None, *, units: int = constants.PACK_UNITS, seed: int = constants.SEED) -> Design:
    """K shared patterns and an assignment for the store curves (`curve`, rows `store_id`,
    columns s1..s5, rows summing to one); with `dc_share` [5] a DC limit per size (module note).
    A repeated `store_id` is an error."""
    if K != STORE and not (isinstance(K, (int, np.integer)) and K >= 1):
        raise ValueError(f"K must be a positive integer or 'store': {K!r}")
    if not curve.index.is_unique or not weight.index.is_unique:
        raise ValueError("store_id must not repeat (curve and weight)")
    order = sorted(curve.index, key=lambda m: ordering.key("store_id", m))
    E = curve.loc[order, list(COLUMNS)].to_numpy(dtype="float64")
    if np.isnan(E).any() or not np.allclose(E.sum(axis=1), 1.0, atol=1e-6) or (E < 0).any():
        raise ValueError("curve rows must be non-negative shares summing to one")
    missing = set(order) - set(weight.index)
    if missing:
        raise ValueError(f"stores without a weight: {ordering.sort_values(missing, 'store_id')[:5]}")
    w = weight.loc[order].to_numpy(dtype="float64")
    if np.isnan(w).any() or (w < 0).any():
        raise ValueError("weights must be non-negative numbers")
    if dc_share is not None:
        dc_share = np.asarray(dc_share, dtype="float64")
        if dc_share.shape != (len(COLUMNS),) or (dc_share < 0).any() or np.isnan(dc_share).any():
            raise ValueError("dc_share must be five non-negative numbers")

    A = candidates(units)
    n = len(A)
    D = _shortfall(E, A)
    C = w[:, None] * D
    pos = w > 0

    set_k = None if K == STORE else min(int(K), n)
    if set_k is None:
        chosen_set, optimal, method = np.arange(n), True, "full"
    elif comb(n, set_k) <= FULL_SEARCH_LIMIT:
        chosen_set, optimal, method = _full(C, set_k), True, "full"
    else:
        chosen_set, optimal, method = _alternating(C, set_k, seed), False, "alternating"
    choice = chosen_set[np.argmin(C[:, chosen_set], axis=1)]
    if not optimal and _le_tol(float(C[np.arange(len(w)), choice].sum()), float(C.min(axis=1).sum())):
        optimal = True                                   # reached the store-specific lower bound

    dc_feasible = dc_excess = None
    if dc_share is not None:
        cap = dc_share * units * w.sum()
        if _excess(w, A, choice, cap).any():
            method = "mip"
            choice, optimal = _constrained(C, w, A, cap, set_k, seed)
        dc_excess = _excess(w, A, choice, cap)
        dc_feasible = not dc_excess.any()

    # the patterns are counted from the weighted stores; a zero-weight store (it enters neither the
    # cost nor the DC) takes, among the patterns used, the one nearest its own curve
    used = np.unique(choice[pos]) if pos.any() else np.unique(choice)
    if (~pos).any():
        choice = choice.copy()
        choice[~pos] = used[np.argmin(D[np.ix_(~pos, used)], axis=1)]
    assignment = pd.Series(np.searchsorted(used, choice), index=pd.Index(order, name="store_id"),
                           name="pattern").reindex(curve.index)
    assignment.index.name = "store_id"
    return Design(patterns=A[used].copy(), assignment=assignment,
                  total_mismatch=float(C[np.arange(len(order)), choice].sum()),
                  is_optimal=optimal, method=method, dc_feasible=dc_feasible, dc_excess=dc_excess)


def pattern_profile_crosstab(design: Design, profile: pd.Series) -> pd.DataFrame:
    """Profile × pattern store counts (for the report; the columns in `patterns` order, `1-2-2-1-1`;
    the profile rows in canonical order, which is the Turkish edition's text order of its profile
    names: `pd.crosstab` sorts them as text)."""
    names = [pattern_name(d) for d in design.patterns]
    pattern = pd.Categorical([names[i] for i in design.assignment], categories=names)
    c = pd.crosstab(pd.Series(profile.reindex(design.assignment.index).to_numpy(), name="profile"),
                    pd.Series(pattern, name="pattern"), dropna=False)
    return ordering.sort_index(c, {"profile": "profile"})
