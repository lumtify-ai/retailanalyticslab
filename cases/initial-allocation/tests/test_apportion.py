"""`initial_allocation.apportion`: pack content, the shippable upper bound U, the candidate mask,
apportioning.

Toy world (`conftest`): option 2 (OPT-A, Men's Alpha, SKUs 10..14), option 5 (OPT-X, an
accessory in one size, SKU 25); stores S1..S4 (physical), SO (Outlet), ONL."""

import copy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from initial_allocation import apportion, constants
from initial_allocation.apportion import UNCAPPED, apportion as share_out
from initial_allocation.source import build_map

M = 6   # stores in the toy world: S1 S2 S3 S4 SO ONL
SKU_A = slice(10, 15)    # OPT-A's sizes
SKU_X = 25               # OPT-X (accessory)


def _view(w, dc=None, closing=(), closed=()):
    """The public view of the decision moment: `dc_stock` [S], store indexes with a closing
    decision and closed today."""
    S, Mm = len(w.products), len(w.stores)
    k = np.zeros(Mm, dtype=bool)
    k[list(closing)] = True
    a = np.ones(Mm, dtype=bool)
    a[list(closed)] = False
    return SimpleNamespace(world=w, dc_stock=np.full(S, 10**6) if dc is None else dc,
                           closing_decided=k, store_open=a)


def _world_initial_buy(w, o, units):
    w2 = copy.copy(w)
    w2.initial_buy = w.initial_buy.copy()
    w2.initial_buy[o] = units
    return w2


# ---------------------------------------------------------------------------
# Pack content
# ---------------------------------------------------------------------------


def test_pack_content(world):
    np.testing.assert_array_equal(apportion.pack_content(world, 2), [1, 2, 2, 1, 1])
    np.testing.assert_array_equal(apportion.pack_content(world, 0), [1, 2, 2, 1, 1])
    np.testing.assert_array_equal(apportion.pack_content(world, 5), [6])      # accessory, one size
    assert apportion.pack_units(world, 2) == 7
    assert apportion.pack_units(world, 5) == 6


def test_pack_content_in_size_order(world):
    w = copy.copy(world)
    p = world.packs.iloc[::-1].reset_index(drop=True)      # rows in reverse order
    w.packs = p
    np.testing.assert_array_equal(apportion.pack_content(w, 2), [1, 2, 2, 1, 1])
    p = world.packs.copy()
    p.loc[p["size_set"] == "Men's Alpha", "units"] = [3, 1, 4, 1, 5]
    w.packs = p
    np.testing.assert_array_equal(apportion.pack_content(w, 2), [3, 1, 4, 1, 5])
    assert apportion.pack_units(w, 2) == 14


# ---------------------------------------------------------------------------
# Shippable upper bound U
# ---------------------------------------------------------------------------


def _dc_sizes(w, dc_a):
    dc = np.full(len(w.products), 10**6)
    dc[SKU_A] = dc_a
    return dc


def test_upper_bound_smallest_size_binds(world):
    """Initial buy 1,000, sizes 10/22/32/24/12 -> 100 packs; DC 90 in the smallest size -> 90."""
    w = _world_initial_buy(world, 2, 1000)
    h = build_map(w)
    dc = _dc_sizes(w, [100, 220, 320, 240, 120])
    assert apportion.upper_bound(_view(w, dc), 2, h) == 100
    dc[10] = 90
    assert apportion.upper_bound(_view(w, dc), 2, h) == 90
    dc[10] = 100
    dc[11] = 150          # the second size has 2 units in the pack: ⌊150 / 2⌋ = 75
    assert apportion.upper_bound(_view(w, dc), 2, h) == 75
    dc[11] = 220
    dc[14] = 99           # the last size
    assert apportion.upper_bound(_view(w, dc), 2, h) == 99


def test_upper_bound_lumoda_share_binds(world):
    h = build_map(world)
    w = _world_initial_buy(world, 2, 1004)
    assert apportion.upper_bound(_view(w), 2, h) == 100            # ⌊1004 × 0.70 ÷ 7⌋ = ⌊100.4⌋
    w = _world_initial_buy(world, 2, 1000)
    assert apportion.upper_bound(_view(w), 2, h) == 100
    # Lumoda's share binds not when the DC falls short but when it is enough: plenty of DC stock,
    # U = the share's ceiling
    dc = _dc_sizes(w, [10**5] * 5)
    assert apportion.upper_bound(_view(w, dc), 2, h) == 100


def test_upper_bound_inherits_lumoda_float_rounding(world):
    """The t = 0 arm wants Lumoda's total (R11): the first term is Lumoda's floating-point
    expression. 700 × 0.70 // 7 is 69 in floating point (the exact value 70); U must be 69."""
    assert 700 * 0.70 // 7 == 69.0            # the floating-point trap itself
    w = _world_initial_buy(world, 2, 700)
    u = apportion.upper_bound(_view(w), 2, build_map(w))
    assert u == 69 and isinstance(u, int)


def test_upper_bound_accessory_one_size(world):
    h = build_map(world)
    assert world.initial_buy[5] == 600
    assert apportion.upper_bound(_view(world), 5, h) == 70       # ⌊600 × 0.70 ÷ 6⌋
    dc = np.full(len(world.products), 10**6)
    dc[SKU_X] = 25
    assert apportion.upper_bound(_view(world, dc), 5, h) == 4  # ⌊25 ÷ 6⌋


def test_upper_bound_dc_empty(world):
    h = build_map(world)
    dc = _dc_sizes(world, [100, 100, 0, 100, 100])
    assert apportion.upper_bound(_view(world, dc), 2, h) == 0


def test_upper_bound_from_the_share_constant(world, monkeypatch):
    """The share is read from `constants.LUMODA_INITIAL_SHARE` (U changes if the constant does)."""
    w = _world_initial_buy(world, 2, 1000)
    monkeypatch.setattr(constants, "LUMODA_INITIAL_SHARE", 0.5)
    assert apportion.upper_bound(_view(w), 2, build_map(w)) == 71       # ⌊500 ÷ 7⌋


# ---------------------------------------------------------------------------
# Candidate mask
# ---------------------------------------------------------------------------


def test_candidate_mask_default(world):
    h = build_map(world)
    g = _view(world)
    np.testing.assert_array_equal(apportion.candidate_mask(g, 2, h), [1, 1, 1, 1, 0, 0])
    # the Outlet option's only physical cell (SO) is an outlet transfer: no candidate
    assert not apportion.candidate_mask(g, 4, h).any()
    assert apportion.candidate_mask(g, 5, h).dtype == bool


def test_candidate_mask_closing_decision(world):
    h = build_map(world)
    np.testing.assert_array_equal(
        apportion.candidate_mask(_view(world, closing=[1]), 2, h), [1, 0, 1, 1, 0, 0])


def test_candidate_mask_opening_and_closing_date(world):
    h = build_map(world)
    launch = world.options["launch_date"].iloc[2]
    w = copy.copy(world)
    m = world.stores.copy()
    m.loc[0, "opening_date"] = launch + pd.Timedelta(days=30)    # S1: opens after launch
    m.loc[1, "opening_date"] = launch - pd.Timedelta(days=5)     # S2: will open before launch
    m.loc[2, "closing_date"] = launch                            # S3: closes on launch day
    m.loc[3, "closing_date"] = launch + pd.Timedelta(days=1)     # S4: closes after launch
    w.stores = m
    # all closed today: only those opening by launch and not closing before launch
    g = _view(w, closed=[0, 1, 2, 3])
    np.testing.assert_array_equal(apportion.candidate_mask(g, 2, h), [0, 1, 0, 1, 0, 0])
    # open today: the opening date is not looked at, the closing date still drops
    g = _view(w)
    np.testing.assert_array_equal(apportion.candidate_mask(g, 2, h), [1, 1, 0, 1, 0, 0])


def test_candidate_mask_no_exit_opening_nat(world):
    h = build_map(world)
    w = copy.copy(world)
    m = world.stores.copy()
    m["opening_date"] = pd.NaT
    w.stores = m
    g = _view(w, closed=[0])
    np.testing.assert_array_equal(apportion.candidate_mask(g, 2, h), [0, 1, 1, 1, 0, 0])


# ---------------------------------------------------------------------------
# Apportioning
# ---------------------------------------------------------------------------


def _all(n):
    return np.ones(n, dtype=bool)


def test_apportion_largest_remainder():
    # targets 3.5 / 2.1 / 1.4 -> bases 3,2,1; the remaining 1 goes to the largest fraction (0.5)
    s = share_out(7, np.array([5., 3., 2.]), _all(3), min_display=False)
    np.testing.assert_array_equal(s, [4, 2, 1])
    # equal fractions: the earlier index wins
    s = share_out(10, np.ones(3), _all(3), min_display=False)
    np.testing.assert_array_equal(s, [4, 3, 3])
    s = share_out(11, np.ones(3), _all(3), min_display=False)
    np.testing.assert_array_equal(s, [4, 4, 3])
    assert s.dtype == np.int64


def test_apportion_tie_in_float_noise_goes_to_index():
    share = np.array([0.1, 0.2, 0.3, 0.4, 0.1, 0.2, 0.3, 0.4])      # the pairs part in floating point
    s = share_out(5, share, _all(8), min_display=False)
    np.testing.assert_array_equal(s, share_out(5, share, _all(8), min_display=False))
    # equal-share pairs: the first index gets no less than the second
    assert (s[:4] >= s[4:]).all()


def test_apportion_total_kept():
    rng = np.random.default_rng(7)
    for _ in range(300):
        n = int(rng.integers(1, 30))
        total = int(rng.integers(0, 120))
        share = rng.random(n) * (rng.random(n) < 0.8)
        candidate = rng.random(n) < 0.8
        for md in (True, False):
            s = share_out(total, share, candidate, min_display=md)
            some = candidate & (share > 0)
            assert s.shape == (n,) and s.dtype == np.int64
            assert (s >= 0).all() and (s[~some] == 0).all()
            assert s.sum() == (total if some.any() else 0)


def test_apportion_total_zero():
    np.testing.assert_array_equal(share_out(0, np.ones(3), _all(3)), [0, 0, 0])
    np.testing.assert_array_equal(share_out(-5, np.ones(3), _all(3)), [0, 0, 0])


def test_min_display():
    share = np.array([100., 1., 1., 1.])
    # off: the plain largest remainder, the largest store takes the remaining pack
    np.testing.assert_array_equal(share_out(10, share, _all(4), min_display=False), [10, 0, 0, 0])
    # on: those whose share is below 1 pack go ahead for the remaining packs (in the largest
    # fraction order, on a tie by index); nobody loses from their whole part
    np.testing.assert_array_equal(share_out(10, share, _all(4)), [9, 1, 0, 0])
    np.testing.assert_array_equal(share_out(12, share, _all(4), min_display=False), [12, 0, 0, 0])
    np.testing.assert_array_equal(share_out(12, share, _all(4)), [11, 1, 0, 0])
    # as many small stores get 1 as there are remaining packs
    np.testing.assert_array_equal(share_out(10, np.array([10., 1., 1., 1.]), _all(4)), [7, 1, 1, 1])
    # if packs fall short, 1 pack or none: the total is not exceeded
    s = share_out(2, share, _all(4))
    np.testing.assert_array_equal(s, [1, 1, 0, 0])
    assert s.sum() == 2
    # small fractions are ordered among themselves by the largest fraction
    s = share_out(10, np.array([100., 1., 3., 2.]), _all(4))
    np.testing.assert_array_equal(s, [9, 0, 1, 0])
    # a store without share > 0 gets nothing
    s = share_out(5, np.array([10., 0., 0.1]), _all(3))
    assert s[1] == 0 and s.sum() == 5


def test_min_display_takes_nothing_from_whole_part():
    rng = np.random.default_rng(3)
    for _ in range(200):
        n = int(rng.integers(2, 25))
        total = int(rng.integers(1, 80))
        share = rng.random(n) ** 3
        s_a = share_out(total, share, _all(n), min_display=True)
        base = np.floor(total * share / share.sum()).astype(int)
        assert (s_a >= base).all() and s_a.sum() == total
        tiny = total * share / share.sum() < 1
        assert (s_a[tiny] <= 1).all()


def test_no_pack_outside_candidates():
    candidate = np.array([True, False, True, False])
    s = share_out(10, np.array([1., 5., 1., 5.]), candidate)
    np.testing.assert_array_equal(s, [5, 0, 5, 0])
    s = share_out(10, np.array([1., 5., 1., 5.]), candidate, cap_packs=np.array([2, 9, 9, 9]))
    np.testing.assert_array_equal(s, [2, 0, 8, 0])


def test_zero_share_is_empty_not_equal():
    """The shares sum to 0: no pack goes anywhere (the arm chooses its own fallback)."""
    for md in (True, False):
        s = share_out(10, np.zeros(4), _all(4), min_display=md)
        np.testing.assert_array_equal(s, [0, 0, 0, 0])
    # the candidates' share is zero, a non-candidate's positive: still empty
    s = share_out(10, np.array([0., 0., 5., 5.]), np.array([True, True, False, False]))
    np.testing.assert_array_equal(s, [0, 0, 0, 0])
    # no candidate
    np.testing.assert_array_equal(share_out(10, np.ones(3), np.zeros(3, dtype=bool)), [0, 0, 0])


def test_cap_reapportions():
    # equal share: 4 stores x 25; the first store's cap 10 -> the 15 left over 5 each to the others
    s = share_out(100, np.ones(4), _all(4), cap_packs=np.array([10, 99, 99, 99]))
    np.testing.assert_array_equal(s, [10, 30, 30, 30])
    # repeated: the second round binds another store too
    s = share_out(100, np.ones(4), _all(4), cap_packs=np.array([10, 28, 99, 99]))
    np.testing.assert_array_equal(s, [10, 28, 31, 31])
    # the third round
    s = share_out(100, np.ones(4), _all(4), cap_packs=np.array([10, 28, 29, 99]))
    np.testing.assert_array_equal(s, [10, 28, 29, 33])
    # if the cap does not bind the result equals the uncapped one
    np.testing.assert_array_equal(
        share_out(100, np.ones(4), _all(4), cap_packs=np.array([50, 50, 50, 50])),
        share_out(100, np.ones(4), _all(4)))


def test_cap_reapportions_proportionally():
    # shares 1:2:3, total 60 -> 10 / 20 / 30; the third's cap 12 -> 18 left over, 1:2 -> 6 / 12
    s = share_out(60, np.array([1., 2., 3.]), _all(3), cap_packs=np.array([99, 99, 12]))
    np.testing.assert_array_equal(s, [16, 32, 12])


def test_everyone_at_cap_remainder_not_allocated():
    s = share_out(100, np.ones(3), _all(3), cap_packs=np.array([5, 6, 7]))
    np.testing.assert_array_equal(s, [5, 6, 7])
    assert s.sum() == 18 < 100
    # a non-candidate's cap does not count, nor does a zero-share store's
    s = share_out(100, np.array([1., 1., 0., 1.]), np.array([True, True, True, False]),
                  cap_packs=np.array([5, 6, 70, 70]))
    np.testing.assert_array_equal(s, [5, 6, 0, 0])


def test_zero_cap_store_gets_nothing():
    s = share_out(9, np.ones(3), _all(3), cap_packs=np.array([0, 99, 99]))
    np.testing.assert_array_equal(s, [0, 5, 4])


def test_cap_sentinel_means_uncapped():
    """`UNCAPPED`: the store has no cap (a store whose forecast is NaN); `None` every store
    uncapped."""
    assert UNCAPPED == np.iinfo(np.int64).max
    cap = np.array([3, UNCAPPED, UNCAPPED, UNCAPPED])
    s = share_out(40, np.ones(4), _all(4), cap_packs=cap)
    np.testing.assert_array_equal(s, [3, 13, 12, 12])
    np.testing.assert_array_equal(
        share_out(40, np.ones(4), _all(4), cap_packs=np.full(4, UNCAPPED)),
        share_out(40, np.ones(4), _all(4), cap_packs=None))
    # everyone uncapped and a large total: the sentinel does not overflow the total
    s = share_out(10**6, np.ones(4), _all(4), cap_packs=np.full(4, UNCAPPED))
    assert s.sum() == 10**6


def test_cap_and_min_display_together():
    share = np.array([100., 1., 1., 1.])
    s = share_out(10, share, _all(4), cap_packs=np.array([6, 99, 99, 99]))
    # the first store stays at 6; the 4 left over go to the three small stores (each above 1: target 1.33)
    np.testing.assert_array_equal(s, [6, 2, 1, 1])
    s = share_out(10, share, _all(4), cap_packs=np.array([1, 99, 99, 99]))
    np.testing.assert_array_equal(s, [1, 3, 3, 3])


def test_cap_random_properties():
    rng = np.random.default_rng(11)
    for _ in range(400):
        n = int(rng.integers(1, 25))
        total = int(rng.integers(0, 150))
        share = rng.random(n) * (rng.random(n) < 0.85)
        candidate = rng.random(n) < 0.85
        cap = rng.integers(0, 12, n)
        cap[rng.random(n) < 0.2] = UNCAPPED
        for md in (True, False):
            s = share_out(total, share, candidate, cap_packs=cap, min_display=md)
            some = candidate & (share > 0) & (cap > 0)
            assert (s <= cap).all() and (s[~some] == 0).all() and (s >= 0).all()
            capacity = sum(int(x) for x in cap[some])      # the sentinel's total overflows int64
            assert s.sum() == min(total, capacity)


def test_deterministic_and_input_unchanged():
    share = np.array([0.3, 0.3, 0.3, 0.1])
    candidate = _all(4)
    cap = np.array([4, 99, 99, 99])
    copies = [a.copy() for a in (share, candidate, cap)]
    a = share_out(23, share, candidate, cap_packs=cap)
    b = share_out(23, share, candidate, cap_packs=cap)
    np.testing.assert_array_equal(a, b)
    for x, y in zip((share, candidate, cap), copies):
        np.testing.assert_array_equal(x, y)


def test_input_validation():
    with pytest.raises(ValueError, match="share"):
        share_out(5, np.array([1., -1.]), _all(2))
    with pytest.raises(ValueError, match="share"):
        share_out(5, np.array([1., np.nan]), _all(2))
    with pytest.raises(ValueError, match="candidate"):
        share_out(5, np.ones(3), _all(2))
    with pytest.raises(ValueError, match="cap"):
        share_out(5, np.ones(2), _all(2), cap_packs=np.array([1, 2, 3]))
    with pytest.raises(ValueError, match="cap"):
        share_out(5, np.ones(2), _all(2), cap_packs=np.array([1, -2]))


# ---------------------------------------------------------------------------
# The real v4 world: compared with Lumoda
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def real_world():
    from initial_allocation import engine
    return engine.world()


@pytest.mark.data
def test_real_pack_content_with_pack_table(real_world):
    from perakende_veri.v4.politika import paket_tablosu
    w = real_world
    n = w.native                                  # the generator's own (Turkish) world
    _, set_idx, content = paket_tablosu(n.paketler)
    for o in range(len(w.options)):
        expected = content[set_idx[n.optionlar["beden_seti"].iloc[o]]]
        expected = expected[expected > 0]       # filled sizes, in size order
        np.testing.assert_array_equal(apportion.pack_content(w, o), expected)
        assert apportion.pack_units(w, o) == expected.sum()


@pytest.mark.data
def test_real_upper_bound_equals_lumoda_total(real_world):
    """With plenty of DC stock U's first term is, in every SS25 Collection option, Lumoda's
    `toplam` (the expression in v4's `lumoda_ilk_dagitim`: initial buy * ILK_DAGITIM_PAYI //
    pack units)."""
    from perakende_veri.v4.politika import paket_tablosu
    from perakende_veri.v4.sabitler import ILK_DAGITIM_PAYI

    from initial_allocation.source import game_options
    assert constants.LUMODA_INITIAL_SHARE == ILK_DAGITIM_PAYI
    w = real_world
    n = w.native
    h = build_map(w)
    g = _view(w)
    _, set_idx, content = paket_tablosu(n.paketler)
    chosen = game_options(w, constants.GAME_SEASON)
    assert len(chosen) == 210
    floating = 0
    for o in chosen:
        pk = int(content[set_idx[n.optionlar.at[o, "beden_seti"]]].sum())
        total = int(w.initial_buy[o] * ILK_DAGITIM_PAYI // pk)       # the line in lumoda_ilk_dagitim
        assert apportion.upper_bound(g, o, h) == total
        floating += total != int(w.initial_buy[o]) * 7 // (10 * pk)
    print(f"U = Lumoda's total, {len(chosen)} options; 1 pack below the exact value in {floating} options")
    assert floating == 36


@pytest.mark.data
def test_real_upper_bound_dc_split_by_size(real_world):
    """DC stock at 10/22/32/24/12 of the initial buy: in a five-size option the smallest size
    binds and U equals Lumoda's share or a little below (a share that does not divide exactly)."""
    w = real_world
    h = build_map(w)
    share = np.array([10, 22, 32, 24, 12]) / 100
    chosen = [o for o in range(len(w.options)) if len(apportion.pack_content(w, o)) == 5][:50]
    for o in chosen:
        skus = np.flatnonzero(h.sku_option == o)
        skus = skus[np.argsort(h.sku_size_order[skus])]
        dc = np.zeros(len(w.products), dtype=np.int64)
        dc[skus] = np.floor(w.initial_buy[o] * share).astype(np.int64)
        u = apportion.upper_bound(_view(w, dc), o, h)
        assert u == min(int(dc[skus[b]]) // int(c) for b, c in enumerate(apportion.pack_content(w, o)))
        assert u <= int(w.initial_buy[o] * constants.LUMODA_INITIAL_SHARE // 7)


class _Proxy:
    """Wraps the generator's real world, replacing only `plan_tablolari` with an equal target
    (the generator's own names: `lumoda_ilk_dagitim` reads them)."""

    def __init__(self, n):
        self._n = n
        mp = pd.DataFrame([(s, c, st, 1.0) for s, c in set(zip(n.optionlar["sezon_kodu"],
                                                               n.optionlar["ust_kategori"]))
                           for st in n.magazalar["magaza_id"]],
                          columns=["sezon_kodu", "ust_kategori", "magaza_id", "satis_hedefi"])
        self.plan_tablolari = {"magaza_plan": mp}

    def __getattr__(self, name):
        return getattr(self._n, name)


@pytest.mark.data
def test_real_candidate_mask_with_lumoda(real_world):
    """For every option `candidate_mask` is a superset of the stores that get packs in Lumoda's
    initial allocation; equal when the total packs exceed the candidate count (with an equal
    target, in closing and closed-store scenarios)."""
    from perakende_veri.v4.politika import lumoda_ilk_dagitim
    w = real_world
    h = build_map(w)
    proxy = _Proxy(w.native)
    Mg = len(w.stores)
    rng = np.random.default_rng(5)
    closing = rng.random(Mg) < 0.08
    closed = rng.random(Mg) < 0.15
    scenarios = [_view(w), _view(w, closing=np.flatnonzero(closing), closed=np.flatnonzero(closed))]
    equal = above = 0
    for g in scenarios:
        # Lumoda's rule reads the generator's view (its own names)
        native = SimpleNamespace(dunya=proxy, depo=g.dc_stock, kapanacak=g.closing_decided,
                                 acik_magaza=g.store_open)
        for o in range(len(w.options)):
            candidate = apportion.candidate_mask(g, o, h)
            lum = lumoda_ilk_dagitim(native, o)
            assert not (lum > 0)[~candidate].any(), f"option {o}: a pack outside the candidates"
            if candidate.any() and lum.sum() >= candidate.sum():
                np.testing.assert_array_equal(lum > 0, candidate)
                equal += 1
            else:
                above += 1
    assert equal > 100
    print(f"candidate mask equal to Lumoda's {equal}, only a superset {above} (option x scenario)")
