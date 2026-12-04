"""`warehouse_to_store.allocation`: constrained allocation (spec §3.4–3.5, §0 decision 10).

Toy world: `n` physical stores (S1…Sn) and ONL (the last store); options with five sizes,
pack [1, 2, 2, 1, 1] (a carton of 7). SKU `5o + b` is size `b` of option `o` (in size
order); cell `m × S + s` (every SKU in every store). The store–option pair order is
`build_cell_map`'s: (store, option) ascending.

The ledger is built directly in the test (`closed`, `loose` are public fields); `allocate`
draws it down itself. The SMALL-world test (`test_engine_mask_equals_engine`) runs with the
real engine (the tests may import `perakende_veri`; the module may not,
`tests/test_leak.py`).
"""

from math import inf
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from warehouse_to_store import constants
from warehouse_to_store.allocation import (
    PACK_RULES,
    UNCONSTRAINED,
    PackRule,
    allocate,
    engine_mask,
    pack_allowed,
)
from warehouse_to_store.ledger import ShadowLedger

PACK = np.array([1, 2, 2, 1, 1])
B = 5

# The generator's raw output (its own names): the shipment frame, its fields day / kind /
# destination cell / units, and the shipment kind of replenishment
RAW_SHIPMENTS = "sevkiyat"
DAY, KIND, DESTINATION_CELL, UNITS = "gun", "tip", "hedef_hucre", "adet"
RAW_REPLENISHMENT = "replenishment"


def _world(stores=3, options=1):
    M, O = stores + 1, options
    S = B * O
    packs = pd.DataFrame({"pack_id": ["PK01"] * B, "size_set": ["Alpha"] * B,
                          "size_order": [1, 2, 3, 4, 5], "units": PACK})
    opts = pd.DataFrame({"line": ["Collection"] * O, "size_set": ["Alpha"] * O,
                         "launch_day": [0] * O, "exit_day": [10**6] * O})
    products = pd.DataFrame({"size_order": [1, 2, 3, 4, 5] * O})
    st = pd.DataFrame({"store_id": [f"S{i + 1}" for i in range(stores)] + ["ONL"],
                       "type": ["Mall"] * stores + ["Online"]})
    cs = np.repeat(np.arange(M), S)
    ck = np.tile(np.arange(S), M)
    so = np.repeat(np.arange(O), B)
    return SimpleNamespace(
        packs=packs, options=opts, products=products, stores=st,
        sku_option=so, cell_sku=ck, cell_store=cs, cell_option=so[ck],
        cell_online=cs == stores, cell_outlet_transfer=np.zeros(M * S, dtype=bool),
    )


def _S(w):
    return len(w.sku_option)


def _OC(w):
    return len(w.stores) * len(w.options)


def _cell(w, m, s):
    return m * _S(w) + s


def _request(w, need: dict) -> np.ndarray:
    """{(store, option): [5] size need} → [C]."""
    x = np.zeros(len(w.cell_sku), dtype=np.int64)
    for (m, o), v in need.items():
        for b, a in enumerate(v):
            x[_cell(w, m, B * o + b)] = a
    return x


def _ledger(w, loose=None, closed=None):
    d = ShadowLedger(w, constants.LOOSE_SHARE)
    if loose is not None:
        d.loose = np.asarray(loose, dtype=np.int64).copy()
    if closed is not None:
        d.closed = np.asarray(closed, dtype=np.int64).copy()
    return d


def _allocate(w, ledger, request, **kw):
    setting = dict(rule=PACK_RULES["A"](), cap=inf, priority="cover",
                   forecast_pair=np.ones(_OC(w)), on_hand_c=np.zeros(len(w.cell_sku), dtype=np.int64),
                   mask_c=~np.asarray(w.cell_online))
    setting.update(kw)
    return allocate(request, ledger, w, **setting)


def _pair_totals(w, dispatch, o=0):
    """Units of option `o` shipped per physical store."""
    n = len(w.stores) - 1
    return [int(sum(dispatch.cell_units[_cell(w, m, B * o + b)] for b in range(B))) for m in range(n)]


def _sizes(w, dispatch, m, o=0):
    return [int(dispatch.cell_units[_cell(w, m, B * o + b)]) for b in range(B)]


# ------------------------------------------------------------- pack rule


def test_pack_rule_a():
    a = PACK_RULES["A"]()              # α = 0.6, β = 2
    assert not pack_allowed(np.array([0, 0, 5, 0, 0]), PACK, a)   # one size
    assert pack_allowed(np.array([1, 2, 2, 1, 1]), PACK, a)
    # Σn = 4 < 0.6 × 7 = 4.2
    assert not pack_allowed(np.array([1, 1, 1, 1, 0]), PACK, a)
    # Σn is enough but one size is short by (2 − 0) = 2, which passes β
    assert not pack_allowed(np.array([3, 0, 2, 1, 1]), PACK, a)
    # carton units from the content: the accessory carton (6 units, one size)
    assert pack_allowed(np.array([5]), np.array([6]), a)          # 5 ≥ 3.6 and 6 − 5 < 2
    assert not pack_allowed(np.array([4]), np.array([6]), a)      # 6 − 4 = 2, passes β
    assert not pack_allowed(np.array([3]), np.array([6]), a)      # 3 < 0.6 × 6


def test_pack_rule_b_and_c():
    b = PACK_RULES["B"](gamma=0.6)
    assert pack_allowed(np.array([1, 1, 1, 1, 1]), PACK, b)      # 5/7
    assert not pack_allowed(np.array([0, 1, 1, 1, 0]), PACK, b)  # 3/7
    assert not pack_allowed(np.array([0, 9, 9, 0, 0]), PACK, b)  # min(content, n): 4/7
    n = np.array([1, 2, 2, 1, 0])                                 # A passes, 6/7 < 0.9
    assert pack_allowed(n, PACK, PACK_RULES["A"]())
    assert not pack_allowed(n, PACK, PACK_RULES["C"](gamma=0.9))
    assert pack_allowed(PACK, PACK, PACK_RULES["C"]())


def test_pack_rule_none_and_validation():
    assert not pack_allowed(PACK * 9, PACK, PACK_RULES["none"]())
    assert set(PACK_RULES) == {"none", "A", "B", "C"}
    with pytest.raises(ValueError):
        PackRule("A", None, 2, None)       # A needs α
    with pytest.raises(ValueError):
        PackRule("Z", None, None, None)


# ------------------------------------------------------- order: loose first


def test_loose_first_then_cartons():
    """A need worth two cartons; a carton's worth of loose units, plenty of closed
    cartons. Loose goes first (7 units), the remaining [1, 2, 2, 1, 1] passes rule A: one
    carton. (In the v2 order, cartons first, two cartons would go and the loose units
    would never be used.)"""
    w = _world(stores=1)
    d = _ledger(w, loose=PACK, closed=[5])
    dispatch = _allocate(w, d, _request(w, {(0, 0): 2 * PACK}))
    assert dispatch.loose_units == 7 and dispatch.carton_count == 1 and dispatch.carton_units == 7
    assert _sizes(w, dispatch, 0) == (2 * PACK).tolist()
    assert d.loose.sum() == 0 and d.closed.tolist() == [4]


def test_carton_never_opened():
    """Loose stock 0, closed cartons there, a need of 3 units in one size: the rule does
    not pass, nothing goes; loose stock does not grow from closed (under any rule)."""
    w = _world(stores=1)
    request = _request(w, {(0, 0): [0, 0, 3, 0, 0]})
    for name in ("none", "A", "B", "C"):
        d = _ledger(w, loose=np.zeros(5), closed=[5])
        dispatch = _allocate(w, d, request, rule=PACK_RULES[name]())
        assert dispatch.cell_units.sum() == 0 and dispatch.carton_count == 0
        assert d.loose.sum() == 0 and d.closed.tolist() == [5]


def test_carton_never_opened_random():
    """On every constrained call: loose stock only falls, closed only by full cartons;
    shipped to stores = taken from loose + cartons × content (per SKU)."""
    rng = np.random.default_rng(7)
    w = _world(stores=4, options=2)
    for _ in range(40):
        loose = rng.integers(0, 6, _S(w))
        closed = rng.integers(0, 4, 2)
        d = _ledger(w, loose, closed)
        request = rng.integers(0, 4, len(w.cell_sku))
        name = rng.choice(["none", "A", "B", "C"])
        dispatch = _allocate(w, d, request, rule=PACK_RULES[name](), cap=float(rng.integers(0, 30)),
                             priority=rng.choice(["cover", "need", "equal", "proportional"]))
        assert (d.loose <= loose).all() and (d.closed <= closed).all()
        shipped = np.bincount(w.cell_sku, dispatch.cell_units, minlength=_S(w))
        cartons = closed - d.closed
        assert np.array_equal(shipped, (loose - d.loose) + cartons[w.sku_option] * np.tile(PACK, 2))
        assert dispatch.carton_count == cartons.sum() and dispatch.carton_units == 7 * cartons.sum()
        assert dispatch.loose_units == (loose - d.loose).sum()


def test_no_carton_when_rule_fails():
    """No carton goes to an M + L need (it would bloat S, XS, XL), under rule A; if there
    is M loose it goes, still no carton for the rest."""
    w = _world(stores=1)
    request = _request(w, {(0, 0): [0, 0, 2, 1, 0]})
    d = _ledger(w, loose=np.zeros(5), closed=[9])
    dispatch = _allocate(w, d, request)
    assert dispatch.cell_units.sum() == 0 and d.closed.tolist() == [9]
    d = _ledger(w, loose=[0, 0, 1, 0, 0], closed=[9])
    dispatch = _allocate(w, d, request)
    assert _sizes(w, dispatch, 0) == [0, 0, 1, 0, 0] and dispatch.carton_count == 0


def test_carton_reevaluated_after_every_carton():
    """A remaining need of 1.5 cartons: after the first carton the remaining
    [1, 1, 1, 0, 0] does not pass A, no second carton goes."""
    w = _world(stores=1)
    d = _ledger(w, loose=np.zeros(5), closed=[9])
    dispatch = _allocate(w, d, _request(w, {(0, 0): [2, 3, 3, 1, 1]}))
    assert dispatch.carton_count == 1 and _sizes(w, dispatch, 0) == PACK.tolist()


# --------------------------------------------------------------------- cap


def test_cap_not_exceeded():
    w = _world(stores=3)
    request = _request(w, {(m, 0): [2, 2, 2, 2, 2] for m in range(3)})
    d = _ledger(w, loose=np.full(5, 100), closed=[0])
    dispatch = _allocate(w, d, request, cap=7.5, rule=PACK_RULES["none"]())
    assert dispatch.loose_units == 7 and dispatch.cell_units.sum() == 7
    assert dispatch.cap_fill == 1.0                  # a binding fractional cap: ⌊7.5⌋ = 7 full
    # Cartons do not count against the cap: a full carton goes even with a cap of 0
    d = _ledger(w, loose=np.full(5, 100), closed=[5])
    dispatch = _allocate(w, d, _request(w, {(0, 0): PACK}), cap=0.0)
    assert dispatch.loose_units == 0 and dispatch.carton_count == 1 and dispatch.cap_fill == 0.0
    # with the proportional priority too
    d = _ledger(w, loose=np.full(5, 100), closed=[0])
    dispatch = _allocate(w, d, request, cap=7.5, priority="proportional")
    assert dispatch.loose_units == 7


def test_cap_fill_on_a_fractional_cap():
    """The fill is divided by ⌊cap⌋: a binding fractional cap 1.0; a non-binding one a
    fraction; 0 when ⌊cap⌋ = 0; cartons do not count against the cap (on a finite cap too)."""
    w = _world(stores=2)
    for priority in ("cover", "proportional"):
        d = _ledger(w, loose=np.full(5, 100), closed=[0])
        dispatch = _allocate(w, d, _request(w, {(0, 0): [9] * 5, (1, 0): [9] * 5}), cap=12.9,
                             priority=priority, rule=PACK_RULES["none"]())
        assert dispatch.loose_units == 12 and dispatch.cap_fill == 1.0
    d = _ledger(w, loose=np.full(5, 100), closed=[0])
    dispatch = _allocate(w, d, _request(w, {(0, 0): [1, 1, 1, 0, 0]}), cap=12.9)
    assert dispatch.cap_fill == pytest.approx(3 / 12)
    d = _ledger(w, loose=np.full(5, 100), closed=[3])
    dispatch = _allocate(w, d, _request(w, {(0, 0): PACK}), cap=0.7)
    assert dispatch.loose_units == 0 and dispatch.carton_count == 1 and dispatch.cap_fill == 0.0
    # Cartons do not count against the cap: cap 2, 2 loose units + 1 carton (7 units) go, fill 1.0
    d = _ledger(w, loose=[0, 0, 2, 0, 0], closed=[3])
    dispatch = _allocate(w, d, _request(w, {(0, 0): PACK + np.array([0, 0, 2, 0, 0])}), cap=2.0)
    assert dispatch.loose_units == 2 and dispatch.carton_count == 1 and dispatch.cap_fill == 1.0


def test_cap_fill_zero_when_cap_infinite():
    w = _world(stores=1)
    d = _ledger(w, loose=np.full(5, 100), closed=[0])
    dispatch = _allocate(w, d, _request(w, {(0, 0): [1, 1, 1, 1, 1]}))
    assert dispatch.loose_units == 5 and dispatch.cap_fill == 0.0


# --------------------------------------------------------------- priority


def _three_stores(priority):
    """6 loose units in one SKU (size M); need S1 6, S2 3, S3 2; forecast S1 1, S2 5, S3 3;
    no store stock."""
    w = _world(stores=3)
    request = _request(w, {(0, 0): [0, 0, 6, 0, 0], (1, 0): [0, 0, 3, 0, 0], (2, 0): [0, 0, 2, 0, 0]})
    d = _ledger(w, loose=[0, 0, 6, 0, 0], closed=[0])
    forecast = np.array([1.0, 5.0, 3.0, 1.0])          # pairs: S1, S2, S3, ONL
    dispatch = _allocate(w, d, request, priority=priority, forecast_pair=forecast, rule=PACK_RULES["none"]())
    return _pair_totals(w, dispatch)


def test_priority_cover_need_equal_proportional():
    # cover: (stock + shipped + 1) / forecast ascending: S2 .2, S3 .33, S2 .4, S2 .6, S3 .67, S1 1
    assert _three_stores("cover") == [1, 3, 2]
    # need: the largest remaining need first; ties in (store, option) order
    assert _three_stores("need") == [5, 1, 0]
    # equal: shipped units in turn; ties by cover
    assert _three_stores("equal") == [2, 2, 2]
    # proportional: 6 × (6, 3, 2) / 11 = 3.27 / 1.64 / 1.09 → 3, 1, 1 + the largest remainder S2
    assert _three_stores("proportional") == [3, 2, 1]


def test_cover_counts_store_stock():
    w = _world(stores=2)
    request = _request(w, {(0, 0): [0, 0, 3, 0, 0], (1, 0): [0, 0, 3, 0, 0]})
    on_hand = np.zeros(len(w.cell_sku), dtype=np.int64)
    on_hand[_cell(w, 0, 2)] = 10                       # 10 units on S1's shelf
    d = _ledger(w, loose=[0, 0, 3, 0, 0], closed=[0])
    dispatch = _allocate(w, d, request, on_hand_c=on_hand, rule=PACK_RULES["none"]())
    assert _pair_totals(w, dispatch) == [0, 3]


@pytest.mark.parametrize("need, forecast, closed, priority, expected", [
    # S1's need and forecast are large: cover piles onto it, equal gives everyone a carton
    ((3, 1, 1), (9, 1, 1.5), 3, "cover", [21, 0, 0]),
    ((3, 1, 1), (9, 1, 1.5), 3, "equal", [7, 7, 7]),
    # S2's need is large, S3's forecast: cover S3 then S2; need and proportional
    # (D'Hondt) both cartons to S2
    ((1, 3, 1), (1, 2, 9), 2, "cover", [0, 7, 7]),
    ((1, 3, 1), (1, 2, 9), 2, "need", [0, 14, 0]),
    ((1, 3, 1), (1, 2, 9), 2, "proportional", [0, 14, 0]),
])
def test_priority_in_the_carton_stage(need, forecast, closed, priority, expected):
    """No loose stock; the stores' needs are multiples of a carton (`need` × pack)."""
    w = _world(stores=3)
    request = _request(w, {(m, 0): k * PACK for m, k in enumerate(need)})
    d = _ledger(w, loose=np.zeros(5), closed=[closed])
    dispatch = _allocate(w, d, request, priority=priority, forecast_pair=np.array([*forecast, 1.0]))
    assert _pair_totals(w, dispatch) == expected
    assert dispatch.carton_count == closed and d.closed.tolist() == [0]


def test_sizes_balanced_in_the_loose_stage():
    """Within a pair units go to sizes in turn in proportion to the request (it does not
    use up the first size and starve the next)."""
    w = _world(stores=1)
    d = _ledger(w, loose=np.full(5, 100), closed=[0])
    dispatch = _allocate(w, d, _request(w, {(0, 0): [4, 4, 4, 4, 4]}), cap=10.0)
    assert _sizes(w, dispatch, 0) == [2, 2, 2, 2, 2]


# ------------------------------------------------------ stock and mask


def test_shadow_stock_not_exceeded():
    """Random: units shipped per SKU ≤ loose + closed units; the loose stage does not
    exceed loose stock, the carton stage does not exceed closed cartons; the ledger never
    goes negative; shipped ≤ request."""
    rng = np.random.default_rng(11)
    w = _world(stores=5, options=2)
    for _ in range(40):
        loose = rng.integers(0, 4, _S(w))
        closed = rng.integers(0, 3, 2)
        d = _ledger(w, loose, closed)
        request = rng.integers(0, 9, len(w.cell_sku))
        rule = UNCONSTRAINED if rng.random() < 0.25 else PACK_RULES[rng.choice(["none", "A", "B", "C"])]()
        dispatch = _allocate(w, d, request, rule=rule,
                             priority=rng.choice(["cover", "need", "equal", "proportional"]),
                             forecast_pair=rng.random(_OC(w)) * 5)
        shipped = np.bincount(w.cell_sku, dispatch.cell_units, minlength=_S(w))
        assert (shipped <= loose + closed[w.sku_option] * np.tile(PACK, 2)).all()
        assert (d.loose >= 0).all() and (d.closed >= 0).all()
        assert np.array_equal(d.closed_units() + d.loose + shipped,
                              closed[w.sku_option] * np.tile(PACK, 2) + loose)
        if rule.name in ("none", "unconstrained"):     # without cartons shipped ≤ request
            assert (dispatch.cell_units <= np.where(w.cell_online, 0, request)).all()


def test_nothing_outside_the_mask():
    w = _world(stores=3)
    request = _request(w, {(m, 0): 2 * PACK for m in range(3)})
    request[np.asarray(w.cell_online)] = 5                       # requests on the ONL cells too
    mask = ~np.asarray(w.cell_online) & (np.asarray(w.cell_store) != 1)   # S2 masked
    for rule in (PACK_RULES["A"](), UNCONSTRAINED):
        for priority in ("cover", "need", "equal", "proportional"):
            d = _ledger(w, loose=PACK * 2, closed=[6])
            dispatch = _allocate(w, d, request, rule=rule, priority=priority, mask_c=mask)
            assert dispatch.cell_units[~mask].sum() == 0
            assert dispatch.cell_units[mask].sum() > 0


def test_no_carton_to_a_masked_content_cell():
    """If the cell of one of the carton's sizes is masked, no carton goes to that pair."""
    w = _world(stores=1)
    mask = ~np.asarray(w.cell_online)
    mask[_cell(w, 0, 4)] = False                                 # the XL cell masked
    d = _ledger(w, loose=np.zeros(5), closed=[3])
    dispatch = _allocate(w, d, _request(w, {(0, 0): PACK}), mask_c=mask)
    assert dispatch.cell_units.sum() == 0 and d.closed.tolist() == [3]


# ----------------------------------------------------------- unconstrained


def test_unconstrained_all_stock_as_loose():
    """Unconstrained: closed cartons go unit by unit too (the ledger opens the carton
    itself); no pack rule, no cap."""
    w = _world(stores=1)
    d = _ledger(w, loose=np.zeros(5), closed=[2])
    dispatch = _allocate(w, d, _request(w, {(0, 0): [0, 0, 3, 0, 0]}), rule=UNCONSTRAINED)
    assert _sizes(w, dispatch, 0) == [0, 0, 3, 0, 0]
    assert dispatch.carton_count == 0 and dispatch.loose_units == 3 and dispatch.cap_fill == 0.0
    # 2 cartons opened (2 of size M each), the content went to loose, 3 units taken
    assert d.closed.tolist() == [0] and d.loose.tolist() == [2, 4, 1, 2, 2]
    with pytest.raises(ValueError):
        _allocate(w, d, _request(w, {(0, 0): [0, 0, 1, 0, 0]}), rule=UNCONSTRAINED, cap=10.0)


def test_unconstrained_ledger_arrays_change_in_place():
    """Unconstrained, opening a carton changes the ledger's arrays in place: a reference
    taken earlier sees the change."""
    w = _world(stores=1)
    d = _ledger(w, loose=np.zeros(5), closed=[2])
    loose, closed = d.loose, d.closed
    _allocate(w, d, _request(w, {(0, 0): [0, 0, 3, 0, 0]}), rule=UNCONSTRAINED)
    assert d.loose is loose and d.closed is closed
    assert loose.tolist() == [2, 4, 1, 2, 2] and closed.tolist() == [0]


def test_unconstrained_proportional_equals_engine_cut():
    """Unconstrained + proportional = the engine's proportional cut (ledger total = DC)."""
    from perakende_veri.v4.motor.durum import orantili_kes as engine_proportional_cut

    rng = np.random.default_rng(3)
    w = _world(stores=6, options=2)
    for _ in range(20):
        loose = rng.integers(0, 6, _S(w))
        closed = rng.integers(0, 3, 2)
        d = _ledger(w, loose, closed)
        dc = d.closed_units() + d.loose
        request = rng.integers(0, 6, len(w.cell_sku))
        mask = ~np.asarray(w.cell_online)
        dispatch = _allocate(w, d, request, rule=UNCONSTRAINED, priority="proportional", mask_c=mask)
        expected = engine_proportional_cut(np.where(mask, request, 0), np.asarray(w.cell_sku), dc)
        assert np.array_equal(dispatch.cell_units, expected)


# ------------------------------------------------------- the engine's mask


def test_engine_mask_toy():
    w = _world(stores=2, options=2)
    w.options["exit_day"] = [10**6, 20]
    w.cell_outlet_transfer = np.asarray(w.cell_store) == 1
    view = SimpleNamespace(world=w, day=20, initial_allocation_day=np.array([5, 3]),
                           store_open=np.array([True, True, True]))
    m = engine_mask(view)
    cs, co = np.asarray(w.cell_store), np.asarray(w.cell_option)
    assert np.array_equal(m, (cs == 0) & (co == 0))      # S2 outlet, ONL, o1 exited
    view.initial_allocation_day = np.array([20, 3])     # initial allocation today: not yet
    assert not engine_mask(view).any()
    view.initial_allocation_day = np.array([5, 3])
    view.store_open = np.array([False, True, True])
    assert not engine_mask(view).any()


def test_engine_mask_equals_engine():
    """SMALL world, a short run, a probe policy: every Monday it requests one unit for
    every cell (ONL included), per SKU no more than the DC stock (so the engine does not
    cut). The engine zeroes the request outside the mask and ships the request inside it
    as it is."""
    from perakende_veri.v4.motor import simule_et
    from perakende_veri.v4.politika import Politikalar

    from warehouse_to_store import engine

    w = engine.world("small")
    ck = np.asarray(w.cell_sku)
    C = len(ck)
    rng = np.random.default_rng(0)
    record = {}

    def probe(view):
        perm = rng.permutation(C)
        cells_sorted = perm[np.argsort(ck[perm], kind="stable")]       # by SKU, random within a SKU
        start = np.searchsorted(ck[cells_sorted], ck[cells_sorted], side="left")
        rank = np.arange(C) - start
        request = np.zeros(C, dtype=np.int64)
        request[cells_sorted[rank < np.asarray(view.dc_stock)[ck[cells_sorted]]]] = 1
        record[int(view.day)] = (request, engine_mask(view), np.array(view.initial_allocation_day),
                                 np.array(view.store_open))
        return request

    raw = simule_et(w.native, Politikalar(**{engine.HOOKS["replenishment"]: engine._Hook(probe, w)}),
                    gun_sayisi=260)
    sv = raw[RAW_SHIPMENTS]
    sv = sv[sv[KIND] == RAW_REPLENISHMENT]
    reason = dict.fromkeys(("online", "outlet", "before_initial_allocation", "exited", "store_closed"), 0)
    co, cs = np.asarray(w.cell_option), np.asarray(w.cell_store)
    exit_day = w.options["exit_day"].to_numpy()[co]
    inside = 0
    for day, (request, mask, initial, open_) in record.items():
        shipped = np.zeros(C, dtype=np.int64)
        s = sv[sv[DAY] == day]
        np.add.at(shipped, s[DESTINATION_CELL].to_numpy(), s[UNITS].to_numpy())
        assert np.array_equal(shipped, np.where(mask, request, 0)), day
        inside += int(request[mask].sum())
        requested = request > 0
        reason["online"] += int((requested & np.asarray(w.cell_online)).sum())
        reason["outlet"] += int((requested & np.asarray(w.cell_outlet_transfer)).sum())
        reason["before_initial_allocation"] += int((requested & (initial[co] >= day)).sum())
        reason["exited"] += int((requested & (exit_day <= day)).sum())
        reason["store_closed"] += int((requested & ~open_[cs]).sum())
    assert inside > 0
    # Every branch of the mask was exercised (a cell requested and zeroed by the engine for every reason)
    assert all(v > 0 for v in reason.values()), reason
