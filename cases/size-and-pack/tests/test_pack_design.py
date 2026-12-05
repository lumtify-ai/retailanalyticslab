"""Pack design (`pack_design`): candidates, mismatch, K patterns, assignment, the DC limit.

The toy tests use `conftest`'s profile shares (`SHARE`, `PROFILE`) directly as curves; the `data`
test prints K = 1..4 and the store patterns with the real curves of the SS25 decision.

Ported from the Turkish `tests/test_paket_tasarim.py`: the same inputs and the same numbers.
"""

from itertools import combinations, product

import numpy as np
import pandas as pd
import pytest
from conftest import PROFILE, SHARE

from size_and_pack import constants
from size_and_pack import pack_design as pd_

S = list(pd_.COLUMNS)
CHAIN = np.array([0.1023, 0.2184, 0.3111, 0.2449, 0.1233])


def _curve(shares: dict[str, tuple]) -> pd.DataFrame:
    df = pd.DataFrame([np.asarray(p, float) / np.sum(p) for p in shares.values()],
                      index=pd.Index(list(shares), name="store_id"), columns=S)
    return df


def _toy() -> pd.DataFrame:
    return _curve({m: SHARE[p] for m, p in PROFILE.items()})


def _weight(curve: pd.DataFrame, values=None) -> pd.Series:
    if values is None:
        values = np.arange(1, len(curve) + 1, dtype=float)
    return pd.Series(values, index=curve.index, dtype="float64")


def _cost(design: pd_.Design, curve, weight) -> float:
    return sum(pd_.mismatch(design.patterns[i], curve.loc[m].to_numpy(), weight[m])
               for m, i in design.assignment.items())


def _load(design: pd_.Design, weight) -> np.ndarray:
    """Units sent per size (Σ weight × pattern)."""
    return sum(weight[m] * design.patterns[i] for m, i in design.assignment.items())


# ---------------------------------------------------------------------------
# Candidates and mismatch
# ---------------------------------------------------------------------------


def test_candidates_constraint():
    A = pd_.candidates()
    expected = sorted(p for p in product(range(8), repeat=5)
                      if sum(p) == 7 and all(p[b - 1] >= 1 for b in constants.CORE_SIZES))
    assert A.shape == (70, 5) and A.dtype.kind == "i"
    assert [tuple(r) for r in A] == expected                     # the whole set, lexicographic order
    assert tuple(constants.LUMODA_PACK) in expected
    A12 = pd_.candidates(12)
    assert A12.shape == (715, 5) and (A12.sum(axis=1) == 12).all()
    assert (A12[:, 1:4] >= 1).all() and (A12 >= 0).all()


def test_mismatch_units_short():
    e = np.array([1, 2, 2, 1.5, 0.5]) / 7
    # units short: 0.5 short in size 4; 3 packs → 1.5 units
    assert pd_.mismatch((1, 2, 2, 1, 1), e, 3.0) == pytest.approx(1.5)
    assert pd_.mismatch((1, 2, 2, 2, 0), e, 3.0) == pytest.approx(1.5)
    assert pd_.mismatch((1, 2, 2, 1, 1), np.array([1, 2, 2, 1, 1]) / 7, 5.0) == 0.0
    # expected shortfall = weight × pack units × L1(pack share, curve) / 2
    p = np.array([1, 1, 2, 2, 1])
    assert pd_.mismatch(p, CHAIN, 2.0) == pytest.approx(2.0 * 7 * np.abs(p / 7 - CHAIN).sum() / 2)


def test_nearest_pattern_tie_lexicographic():
    e = np.array([1, 2, 2, 1.5, 0.5]) / 7          # (1,2,2,1,1) and (1,2,2,2,0) tie
    assert tuple(pd_.nearest_pattern(e)) == (1, 2, 2, 1, 1)


# ---------------------------------------------------------------------------
# Design
# ---------------------------------------------------------------------------


def test_k1_nearest_to_chain():
    # if every store is on the chain curve, the single pattern is the 7-unit pack nearest the chain
    E = _curve({f"M{i}": CHAIN for i in range(5)})
    t = pd_.design(E, _weight(E), 1)
    assert t.patterns.shape == (1, 5)
    assert tuple(t.patterns[0]) == tuple(pd_.nearest_pattern(CHAIN))
    bf = min(pd_.candidates(), key=lambda p: (pd_.mismatch(p, CHAIN, 1.0), tuple(p)))
    assert tuple(t.patterns[0]) == tuple(bf)
    # with mixed stores K = 1 is the best single pack: the brute-force minimum of the weighted total
    E, w = _toy(), _weight(_toy())
    t = pd_.design(E, w, 1)
    brute = min(pd_.candidates(), key=lambda p: (round(sum(pd_.mismatch(p, E.loc[m].to_numpy(), w[m])
                                                           for m in E.index), 9), tuple(p)))
    assert tuple(t.patterns[0]) == tuple(brute) and t.is_optimal
    assert t.total_mismatch == pytest.approx(_cost(t, E, w))


def test_design_deterministic():
    E, w = _toy(), _weight(_toy())
    for K in (1, 2, 3, "store"):
        a, b = pd_.design(E, w, K), pd_.design(E, w, K)
        np.testing.assert_array_equal(a.patterns, b.patterns)
        pd.testing.assert_series_equal(a.assignment, b.assignment)
        # the row order does not change the result
        rev = pd_.design(E.iloc[::-1], w.iloc[::-1], K)
        np.testing.assert_array_equal(a.patterns, rev.patterns)
        pd.testing.assert_series_equal(a.assignment, rev.assignment.loc[a.assignment.index])
    # on a tie the first pattern in lexicographic order
    E1 = _curve({"M1": (1, 2, 2, 1.5, 0.5)})
    assert tuple(pd_.design(E1, _weight(E1), 1).patterns[0]) == (1, 2, 2, 1, 1)


def test_mismatch_falls_as_k_grows():
    E, w = _toy(), _weight(_toy())
    t = {K: pd_.design(E, w, K) for K in (1, 2, 3, 4, "store")}
    u = [t[K].total_mismatch for K in (1, 2, 3, 4, "store")]
    assert all(x >= y - 1e-12 for x, y in zip(u, u[1:]))
    assert u[0] > u[1] > u[2]
    # three profiles, three patterns: every store takes its own best pattern
    assert u[2] == pytest.approx(u[-1])
    assert all(t[K].is_optimal for K in t)
    # K = 2 full search: the same as brute force
    D = {m: [pd_.mismatch(p, E.loc[m].to_numpy(), w[m]) for p in pd_.candidates()] for m in E.index}
    brute = min(sum(min(D[m][i], D[m][j]) for m in E.index) for i, j in combinations(range(70), 2))
    assert u[1] == pytest.approx(brute)


def test_every_candidate_gets_a_pattern():
    E, w = _toy(), _weight(_toy())
    for K in (1, 2, 3, 4, "store"):
        t = pd_.design(E, w, K)
        assert list(t.assignment.index) == list(E.index) and t.assignment.index.name == "store_id"
        assert t.assignment.between(0, len(t.patterns) - 1).all()
        assert set(t.assignment) == set(range(len(t.patterns)))        # every pattern in at least one store
        assert [tuple(r) for r in t.patterns] == sorted(tuple(r) for r in t.patterns)
        assert (t.patterns.sum(axis=1) == 7).all() and (t.patterns[:, 1:4] >= 1).all()
        if K != "store":
            assert len(t.patterns) <= K
    # three distinct curves: at most three patterns are used at K = 4
    assert len(pd_.design(E, w, 4).patterns) == 3
    # a zero-weight store also takes (outside the cost) the pattern nearest its own curve
    w0 = w.copy()
    w0["S06"] = 0.0
    t = pd_.design(E, w0, 3)
    i = t.assignment["S06"]
    assert all(pd_.mismatch(t.patterns[i], E.loc["S06"].to_numpy(), 1.0)
               <= pd_.mismatch(d, E.loc["S06"].to_numpy(), 1.0) for d in t.patterns)


def test_store_pattern_exact():
    E, w = _toy(), _weight(_toy())
    t = pd_.design(E, w, "store")
    for m in E.index:
        assert tuple(t.patterns[t.assignment[m]]) == tuple(pd_.nearest_pattern(E.loc[m].to_numpy()))
    assert t.total_mismatch == pytest.approx(
        sum(min(pd_.mismatch(p, E.loc[m].to_numpy(), w[m]) for p in pd_.candidates()) for m in E.index))
    assert t.is_optimal and t.dc_feasible is None


def _brute_constrained(E, w, K, dc_share):
    """The brute force of the constrained design on a small example: every K-set × every assignment."""
    A = pd_.candidates()
    ms = list(E.index)
    D = np.array([[pd_.mismatch(p, E.loc[m].to_numpy(), w[m]) for p in A] for m in ms])
    cap = np.asarray(dc_share) * 7 * w.sum()
    W = w.loc[ms].to_numpy()
    best = np.inf
    assignments = np.array(list(product(range(K), repeat=len(ms))))     # [T, M]
    for s in combinations(range(len(A)), K):
        s = np.array(s)
        choice = s[assignments]                                         # [T, M]
        load = np.einsum("m,tmb->tb", W, A[choice])
        ok = (load <= cap + 1e-9).all(axis=1)
        if ok.any():
            cost = D[np.arange(len(ms)), choice][ok].sum(axis=1).min()
            best = min(best, cost)
    return best


def test_dc_limit():
    E = _curve({m: SHARE[PROFILE[m]] for m in ("S01", "S04", "S06", "S07", "S05")})
    w = _weight(E, [3.0, 1.0, 2.0, 2.0, 1.0])
    free = pd_.design(E, w, 2)
    load = _load(free, w) / (7 * w.sum())
    # a loose limit: the result does not change
    loose = pd_.design(E, w, 2, dc_share=np.full(5, 1.0))
    np.testing.assert_array_equal(loose.patterns, free.patterns)
    assert loose.dc_feasible and not loose.dc_excess.any() and loose.method == "full"
    # a binding limit: in size 5 below the free design's share
    dc = np.array([1.0, 1.0, 1.0, 1.0, load[4] - 0.05])
    t = pd_.design(E, w, 2, dc_share=dc)
    assert t.dc_feasible and t.is_optimal and not t.dc_excess.any() and t.method == "mip"
    assert (_load(t, w) <= dc * 7 * w.sum() + 1e-9).all()
    assert t.total_mismatch > free.total_mismatch
    assert t.total_mismatch == pytest.approx(_cost(t, E, w))
    assert t.total_mismatch == pytest.approx(_brute_constrained(E, w, 2, dc))
    # the store-specific pattern meets the limit too
    tm = pd_.design(E, w, "store", dc_share=dc)
    assert tm.dc_feasible and (_load(tm, w) <= dc * 7 * w.sum() + 1e-9).all()
    assert tm.total_mismatch <= t.total_mismatch + 1e-9
    # the store-specific constrained design uses three patterns: at K = 3 the lower bound itself is the result
    assert len(tm.patterns) == 3
    t3 = pd_.design(E, w, 3, dc_share=dc)
    assert t3.total_mismatch == pytest.approx(tm.total_mismatch) and t3.is_optimal
    assert t3.total_mismatch == pytest.approx(_brute_constrained(E, w, 3, dc))
    # an impossible limit (every pack has at least 1 unit of size 3): the design with the smallest excess, flagged
    impossible = np.array([1.0, 1.0, 0.05, 1.0, 1.0])
    t = pd_.design(E, w, 2, dc_share=impossible)
    assert t.dc_feasible is False
    np.testing.assert_allclose(t.dc_excess, [0, 0, w.sum() * (1 - 7 * 0.05), 0, 0], atol=1e-6)
    assert (t.patterns[:, 2] == 1).all()


def test_large_pack_alternating():
    """12-unit pack (715 candidates): at K = 3 the number of sets exceeds the full-search limit,
    an alternating search."""
    E, w = _toy(), _weight(_toy())
    t1 = pd_.design(E, w, 1, units=12)
    t3 = pd_.design(E, w, 3, units=12)
    assert t1.method == "full" and t1.is_optimal and t3.method == "alternating"
    assert (t3.patterns.sum(axis=1) == 12).all()
    assert t3.total_mismatch < t1.total_mismatch
    np.testing.assert_array_equal(t3.patterns, pd_.design(E, w, 3, units=12).patterns)
    # three profiles: the alternating search reaches the store-specific lower bound, optimality is proven
    assert t3.is_optimal
    assert t3.total_mismatch == pytest.approx(pd_.design(E, w, "store", units=12).total_mismatch)
    # ten distinct curves: if the lower bound is not reached optimality is not claimed
    rng = np.random.default_rng(7)
    E10 = _curve({f"M{i:02d}": tuple(rng.dirichlet(np.full(5, 3.0))) for i in range(10)})
    t = pd_.design(E10, _weight(E10), 3, units=12)
    low = pd_.design(E10, _weight(E10), "store", units=12).total_mismatch
    assert t.method == "alternating" and t.total_mismatch > low and not t.is_optimal


def test_pattern_profile_crosstab():
    E, w = _toy(), _weight(_toy())
    t = pd_.design(E, w, 3)
    profile = pd.Series(PROFILE).rename_axis("store_id")
    c = pd_.pattern_profile_crosstab(t, profile)
    assert list(c.columns) == [pd_.pattern_name(d) for d in t.patterns]
    assert c.to_numpy().sum() == len(E)
    # the rows in the Turkish order of the profile names (buyuk, kucuk, orta)
    assert list(c.index) == ["large", "small", "medium"]
    assert c.index.name == "profile" and c.columns.name == "pattern"
    assert ((c > 0).sum(axis=1) == 1).all()                       # every profile in one pattern


def test_input_checks():
    E, w = _toy(), _weight(_toy())
    with pytest.raises(ValueError):
        pd_.design(E, w.drop("S01"), 2)
    with pytest.raises(ValueError):
        pd_.design(E, w * -1, 2)
    with pytest.raises(ValueError):
        pd_.design(E, w, 0)
    with pytest.raises(ValueError):
        pd_.design(E, w, 2, dc_share=np.ones(4))
    with pytest.raises(ValueError):                                  # a repeated store_id
        pd_.design(pd.concat([E, E.iloc[:1]]), w, 2)


def _review_input():
    """The reviewer's reproduction: the second draw of rng(11), 6 stores."""
    rng = np.random.default_rng(11)
    for _ in range(2):
        E = rng.dirichlet(np.full(5, 4.0), size=6)
        w = rng.integers(1, 6, size=6).astype(float)
    curve = pd.DataFrame(E, index=pd.Index([f"M{i}" for i in range(6)], name="store_id"), columns=S)
    return curve, pd.Series(w, index=curve.index)


def test_infeasible_dc_solver_error_does_not_crash(capfd):
    """An infeasible DC (below Σw in the core sizes): HiGHS used to fail with 'Solve error'. The
    smallest excess (16 − 11.2 = 4.8 units in sizes 2 and 3) and the smallest mismatch with that
    excess (independent brute force 35.92847), proven; HiGHS prints nothing to stdout."""
    E, w = _review_input()
    assert w.tolist() == [2.0, 4.0, 1.0, 2.0, 3.0, 4.0]
    t = pd_.design(E, w, 3, dc_share=np.array([0.05, 0.1, 0.1, 1, 1]))
    assert t.dc_feasible is False and t.is_optimal
    np.testing.assert_allclose(t.dc_excess, [0, 4.8, 4.8, 0, 0], atol=1e-6)
    assert t.total_mismatch == pytest.approx(35.92847175917345, abs=1e-7)
    assert (t.patterns[:, 1:3] == 1).all() and len(t.patterns) <= 3
    assert capfd.readouterr().out == ""


def test_solver_error_unproven(monkeypatch):
    """If the solver can never solve, the design does not fail; optimality is not claimed."""
    from types import SimpleNamespace

    E = _curve({m: SHARE[PROFILE[m]] for m in ("S01", "S04", "S06", "S07", "S05")})
    w = _weight(E, [3.0, 1.0, 2.0, 2.0, 1.0])
    free = pd_.design(E, w, 2)
    dc = np.array([1.0, 1.0, 1.0, 1.0, _load(free, w)[4] / (7 * w.sum()) - 0.05])
    calls = []

    def broken(*a, **k):
        calls.append(k["options"]["presolve"])
        return SimpleNamespace(status=4, x=None, fun=None, message="Solve error")

    monkeypatch.setattr(pd_, "milp", broken)
    for K in (2, "store"):
        t = pd_.design(E, w, K, dc_share=dc)
        assert not t.is_optimal and t.method == "mip" and len(t.assignment) == len(E)
    assert True in calls and False in calls                          # tried again without presolve


def _value(t: pd_.Design, w, dc, units=7):
    excess = np.maximum(0.0, _load(t, w) - np.asarray(dc) * units * w.sum())
    excess[excess <= 1e-6] = 0.0
    return round(excess.sum(), 6), t.total_mismatch


def test_budget_runs_out_safe_fallback(monkeypatch):
    """If the model budget runs out before a choice is made (formerly a ValueError; five of the
    K = 2 cases below) a safe fallback is returned: it does not fail, cannot be better than the
    unbudgeted result, and is not worse than K − 1."""
    inputs = []
    for seed in range(3):
        rng = np.random.default_rng(seed)
        E = _curve({f"M{i}": tuple(rng.dirichlet(np.full(5, 4.0))) for i in range(6)})
        inputs.append((E, _weight(E, rng.integers(1, 6, size=6).astype(float))))
    dcs = (np.array([.1, .2, .2, .2, .1]), np.array([.13, .17, .3, .17, .1]))
    Ks = ((1, 2, 3), (1, 2))                                          # per DC (for time)
    full = {(i, j, K): pd_.design(E, w, K, dc_share=d)
            for i, (E, w) in enumerate(inputs) for j, d in enumerate(dcs) for K in Ks[j]}
    monkeypatch.setattr(pd_, "_MIP_MAX", 1)
    unproven = 0
    for i, (E, w) in enumerate(inputs):
        for j, d in enumerate(dcs):
            earlier = None
            for K in Ks[j]:
                t = pd_.design(E, w, K, dc_share=d)
                assert list(t.assignment.index) == list(E.index) and len(t.patterns) <= K
                value, best = _value(t, w, d), _value(full[i, j, K], w, d)
                assert value >= (best[0], best[1] - 1e-9)                # cannot beat the best
                if earlier is not None:
                    assert value <= (earlier[0], earlier[1] + 1e-9)      # monotone in K
                if not t.is_optimal:
                    unproven += 1
                else:
                    assert value[0] == best[0] and value[1] == pytest.approx(best[1])
                earlier = value
    assert unproven > 0                                                 # the budget path really ran


def test_constrained_deterministic():
    E = _curve({m: SHARE[PROFILE[m]] for m in ("S01", "S04", "S06", "S07", "S05")})
    w = _weight(E, [3.0, 1.0, 2.0, 2.0, 1.0])
    dc = np.array([1.0, 1.0, 1.0, 1.0, _load(pd_.design(E, w, 2), w)[4] / (7 * w.sum()) - 0.05])
    for K in (2, 3, "store"):
        a = pd_.design(E, w, K, dc_share=dc)
        b = pd_.design(E.iloc[::-1], w.iloc[::-1], K, dc_share=dc)
        assert a.method == "mip"
        np.testing.assert_array_equal(a.patterns, b.patterns)
        pd.testing.assert_series_equal(a.assignment, b.assignment.loc[a.assignment.index])
        np.testing.assert_array_equal(a.patterns, pd_.design(E, w, K, dc_share=dc).patterns)


def test_zero_weight_pattern_not_counted():
    """The patterns are counted from the weighted stores: if the large profile has zero weight two
    patterns remain at K = 3 (formerly the unused pattern of the optimal set went to a zero-weight
    store)."""
    E = _toy()
    w = _weight(E)
    w[["S06", "S07"]] = 0.0
    for dc in (None, np.full(5, 1.0)):
        t = pd_.design(E, w, 3, dc_share=dc)
        assert len(t.patterns) == 2
        assert set(t.assignment[w > 0]) == {0, 1}


def test_large_pack_constrained_patterns_searched():
    """The alternating path for a 12-unit pack at K = 3: if the DC binds, the patterns are searched
    under the limit; the result meets it and is not worse than K = 2's constrained best
    (monotone)."""
    E, w = _toy(), _weight(_toy())
    free = pd_.design(E, w, 3, units=12)
    load = _load(free, w) / (12 * w.sum())
    dc = np.array([1.0, 1.0, 1.0, load[3] - 0.02, load[4] - 0.03])
    t = {K: pd_.design(E, w, K, dc_share=dc, units=12) for K in (1, 2, 3)}
    assert all(t[K].dc_feasible and t[K].method == "mip" for K in t)
    assert all((_load(t[K], w) <= dc * 12 * w.sum() + 1e-6).all() for K in t)
    assert t[1].total_mismatch >= t[2].total_mismatch - 1e-9 >= t[3].total_mismatch - 2e-9
    assert t[3].total_mismatch > free.total_mismatch
    # the reviewer's weak case (12 stores, rng(3), DC [.165, 1, 1, .199, 1]): without multiple
    # starts K = 3 stayed equal to K = 2 (71.1); with multiple starts it improves for certain
    rng = np.random.default_rng(3)
    E12 = _curve({f"M{i:02d}": tuple(r) for i, r in enumerate(rng.dirichlet(np.full(5, 4.0), size=12))})
    w12 = _weight(E12, rng.integers(1, 6, size=12).astype(float))
    d12 = np.array([.165, 1, 1, .199, 1])
    u2, u3 = (pd_.design(E12, w12, K, dc_share=d12, units=12).total_mismatch for K in (2, 3))
    assert u2 == pytest.approx(71.0999, abs=1e-3) and u3 < u2 - 1


# ---------------------------------------------------------------------------
# Real data
# ---------------------------------------------------------------------------


@pytest.mark.data
def test_design_ss25():
    """The curves of the SS25 decision, equal weight: K = 1..4 and the store patterns, the profile
    crosstab."""
    from size_and_pack import curve, source

    con = source.connect()
    k = source.scope(source.scope_tables(con, constants.DECISION_DAY), constants.DECISION_DAY)
    e = curve.store_curve(curve.curve_tables(con, constants.DECISION_DAY), k, constants.DECISION_DAY)
    w = pd.Series(1.0, index=e.store.index)
    lumoda = sum(pd_.mismatch(constants.LUMODA_PACK, r.to_numpy(), 1.0) for _, r in e.store.iterrows())
    print(f"\nchain: {np.round(e.chain, 4).tolist()}; nearest to the chain: "
          f"{pd_.pattern_name(pd_.nearest_pattern(e.chain))}; Lumoda {pd_.pattern_name(constants.LUMODA_PACK)} "
          f"mismatch {lumoda:.3f} (per pack {lumoda / len(w):.4f})")
    earlier = lumoda
    for K in (1, 2, 3, 4, "store"):
        t = pd_.design(e.store, w, K)
        c = pd_.pattern_profile_crosstab(t, e.profile)
        print(f"K={K}: {[pd_.pattern_name(d) for d in t.patterns]} mismatch {t.total_mismatch:.3f} "
              f"(per pack {t.total_mismatch / len(w):.4f}) is_optimal={t.is_optimal} method={t.method}")
        print(c.to_string() if K != "store" else c.loc[:, c.sum() > 0].to_string())
        assert t.total_mismatch <= earlier + 1e-9 and t.is_optimal
        assert t.assignment.index.equals(e.store.index)
        assert K == "store" or len(t.patterns) <= K
        earlier = t.total_mismatch
    # a realistic DC (R11): the size share of the SS25 Collection first order / initial allocation ratio ~0.70
    buy = con.execute("""
        select u.size_order, sum(s.units) from purchase_order s join product u using (product_id)
        where u.season_code = 'SS25' and u.line = 'Collection' and s.type = 'initial'
          and s.order_date < ? and u.size_order between 1 and 5 and u.size_set <> 'One Size'
        group by 1 order by 1""", [constants.DECISION_DAY]).fetchnumpy()
    share = buy["sum(s.units)"].astype(float) / buy["sum(s.units)"].sum()
    dc = share / 0.70
    print(f"buy share {np.round(share, 4).tolist()}; dc_share (/0.70) {np.round(dc, 4).tolist()}")
    for units, Ks in ((7, (1, 2)), (12, (1, 2, 3, "store"))):
        for K in Ks:
            t = pd_.design(e.store, w, K, dc_share=dc, units=units)
            print(f"{units}-unit K={K} dc: {[pd_.pattern_name(d) for d in t.patterns]} mismatch "
                  f"{t.total_mismatch:.3f} method={t.method} feasible={t.dc_feasible} is_optimal={t.is_optimal}")
            assert t.dc_feasible and t.is_optimal
    # diagnosis (measurement only): had it been designed with the true size share
    from size_and_pack import referee

    g = referee.true_share().reindex(e.store.index)
    for K in (1, 2, 3, "store"):
        t = pd_.design(g, w, K)
        print(f"true share K={K}: {[pd_.pattern_name(d) for d in t.patterns]} "
              f"mismatch {t.total_mismatch:.3f}")
