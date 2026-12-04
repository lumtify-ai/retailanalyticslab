"""`warehouse_to_store.ledger`: the shadow ledger (spec §3.4; Ruling R8).

Toy world: two options (o0 Collection, loose share 20%; o1 NOS, 40%), each with five sizes,
pack [1, 2, 2, 1, 1] (a carton of 7). SKUs 0–4 are o0's sizes, 5–9 o1's (in size order).
Stores S1 (physical) and ONL; every SKU has an S1 cell and an ONL cell (cell 2s S1, 2s+1
ONL).

The view is fake (`_view`): the ledger reads only `day`, `dc_stock`, `sales_history`,
`open_orders` and `world`. The SMALL-world tests run with the engine's real view (the tests
may import `perakende_veri`; the module may not).
"""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from warehouse_to_store import constants, ledger
from warehouse_to_store.ledger import ShadowLedger, carton_contents, size_skus, split

PACK = np.array([1, 2, 2, 1, 1])
LOOSE_SHARE = constants.LOOSE_SHARE
O0, O1 = slice(0, 5), slice(5, 10)

# The generator's raw output (its own names): the order, sales, shipment and quality
# frames; the order field of the actual delivery day and the units; the row fields day /
# cell / kind / units / defective
RAW_ORDERS, RAW_SALES, RAW_SHIPMENTS, RAW_QUALITY = "siparis", "satis", "sevkiyat", "kalite"
ACTUAL_DAY, ORDER_UNITS = "gerceklesen_gun", "adetler"
DAY, CELL, KIND, UNITS, DEFECTIVE = "gun", "hucre", "tip", "adet", "hatali"
RAW_INITIAL_ALLOCATION = "ilk_dagitim"   # the generator's shipment kind


def _world(launch=(5, 5)):
    packs = pd.DataFrame({
        "pack_id": ["PK01"] * 5,
        "size_set": ["Alpha"] * 5,
        "size_order": [1, 2, 3, 4, 5],
        "units": PACK,
    })
    options = pd.DataFrame({"line": ["Collection", "NOS"], "size_set": ["Alpha", "Alpha"],
                            "launch_day": list(launch)})
    products = pd.DataFrame({"size_order": [1, 2, 3, 4, 5] * 2})
    stores = pd.DataFrame({"store_id": ["S1", "ONL"], "type": ["Mall", "Online"]})
    S = 10
    return SimpleNamespace(
        packs=packs, options=options, products=products, stores=stores,
        sku_option=np.repeat([0, 1], 5),
        cell_sku=np.repeat(np.arange(S), 2), cell_store=np.tile([0, 1], S),
        cell_online=np.tile([False, True], S), cell_option=np.repeat([0, 1], 10),
    )


def _vector(o0=(), o1=()):
    """[S]: the size units of o0 and o1 (filled with 0 on the right when short)."""
    v = np.zeros(10, dtype=np.int64)
    v[:len(o0)] = o0
    v[5:5 + len(o1)] = o1
    return v


def _order(o, units, order_day=-30, kind="repeat"):
    sk = np.arange(5) + 5 * o
    return {"kind": kind, "option": o, "order_day": order_day, "planned_day": order_day + 35,
            "skus": sk, "units": np.asarray(units, dtype=np.int64), "supplier": 0}


def _view(w, day, dc, orders=(), online=None):
    """A fake view. `online`: {day: [S] online sales} (to the ONL cells)."""
    C = len(w.cell_sku)
    sales = np.zeros((day, C), dtype=np.int16)
    for d, v in (online or {}).items():
        sales[d, 2 * np.arange(10) + 1] = v
    return SimpleNamespace(world=w, day=day, dc_stock=np.asarray(dc, dtype=np.int64),
                           sales_history=sales, open_orders=tuple(orders))


def _initial(day, o, packs_s1):
    return {"day": day, "args": (o,), "output": np.array([packs_s1, 0])}


def _outlet(day, source, destination, sku, units):
    tr = SimpleNamespace(source=np.array(source), destination=np.array(destination),
                         sku=np.array(sku), units=np.array(units))
    return {"day": day, "args": (np.array([0]),), "output": tr}


def _invariant(d, dc):
    assert np.array_equal(d.closed_units() + d.loose, dc)
    assert (d.closed >= 0).all() and (d.loose >= 0).all()


# ------------------------------------------------------------ carton contents


def test_carton_contents_toy():
    w = _world()
    contents, carton_units = carton_contents(w)
    assert contents.tolist() == [PACK.tolist()] * 2
    assert carton_units.tolist() == [7, 7]
    assert size_skus(w).tolist() == [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]


# ------------------------------------------------------------------ split


def test_split_full_cartons_and_loose_share():
    w = _world()
    cartons, loose = split(_vector(10 * PACK, 10 * PACK), w, LOOSE_SHARE)
    # o0: 70 balanced units → 10 cartons; 20% loose → 8 closed cartons + 14 loose units
    assert cartons[0] == 8 and loose[O0].sum() == 14
    assert loose[O0].tolist() == (2 * PACK).tolist()
    # o1 (NOS, 40%): 10 cartons → 6 closed + 28 loose
    assert cartons[1] == 6 and loose[O1].sum() == 28


def test_split_unbalanced_sizes():
    w = _world()
    # o0's 4th size has 5 units: the carton count is limited by it (5); closed ⌊5 × 0.8⌋ = 4
    cartons, loose = split(_vector([10, 20, 20, 5, 10]), w, LOOSE_SHARE)
    assert cartons[0] == 4
    assert loose[O0].tolist() == [6, 12, 12, 1, 6]
    # if one size is missing altogether no carton can be made: all loose
    cartons, loose = split(_vector([10, 20, 20, 0, 10]), w, LOOSE_SHARE)
    assert cartons[0] == 0 and loose[O0].tolist() == [10, 20, 20, 0, 10]


def test_split_floating_point_rounding():
    w = _world()
    # 5 cartons × (1 − 0.4) = 3 exactly (must not be 2.999… in floating point)
    cartons, _ = split(_vector((), 5 * PACK), w, LOOSE_SHARE)
    assert cartons[1] == 3
    # ⌊142 × 0.8⌋ = 113
    cartons, _ = split(_vector([143, 286, 285, 143, 143]), w, LOOSE_SHARE)
    assert cartons[0] == 113


# -------------------------------------------------------------------- ledger


def test_start_with_split_and_dc_copied():
    w = _world()
    dc = _vector(10 * PACK, 10 * PACK)
    d = ShadowLedger(w, LOOSE_SHARE)
    d.start(_view(w, 0, dc))
    assert d.closed.tolist() == [8, 6]
    _invariant(d, _vector(10 * PACK, 10 * PACK))
    dc[:] = 0                         # the ledger stays the same even if the view's array changes later
    assert d.closed.tolist() == [8, 6]
    _invariant(d, _vector(10 * PACK, 10 * PACK))


def test_read_only_dc_view_is_copied():
    w = _world()
    live = _vector(10 * PACK)
    view = live.view()
    view.flags.writeable = False      # like the engine's View.dc_stock
    d = ShadowLedger(w, LOOSE_SHARE)
    d.start(_view(w, 0, view))
    d.take_loose(_vector([1]))        # the ledger's array must be writable
    live += 5                         # the live array changes, the ledger does not
    assert d.loose[O0].sum() == 13


def test_initial_allocation_gross_from_closed_cartons():
    """1,000 units arrive in the same interval, 700 of them (100 packs) leave with the
    initial allocation: closed = ⌊(1,000 / 7) × 0.8⌋ − 100 = 13 cartons; splitting the net
    +300 would give 33."""
    w = _world()
    incoming = np.array([143, 286, 285, 143, 143])
    d = ShadowLedger(w, LOOSE_SHARE)
    d.start(_view(w, 0, np.zeros(10, dtype=np.int64), [_order(0, incoming)]))
    dc = _vector(incoming - 100 * PACK)
    u = d.reconcile(_view(w, 7, dc), [_initial(3, 0, 100)], [])
    assert d.closed[0] == 13
    assert split(dc, w, LOOSE_SHARE)[0][0] == 33            # the net split would give another result
    assert d.loose[O0].tolist() == (incoming - 113 * PACK).tolist()
    assert (u.delivered_units, u.delivered_closed_cartons, u.delivered_loose_units) == (1000, 113, 209)
    assert (u.initial_allocation_logged_cartons, u.initial_allocation_closed_cartons,
            u.initial_allocation_loose_units) == (100, 100, 0)
    assert u.unexplained_minus_units == 0 and u.unexplained_plus_units == 0
    _invariant(d, dc)


def test_initial_allocation_upper_bound_carries_and_drops_when_expired():
    """The log is the policy's decision (an upper bound): a shipment the engine postponed
    carries to the next Monday; the rest drops when the option's last shipment day
    (max(launch, decision)) has passed."""
    w = _world(launch=(10, 10))
    dc = _vector(20 * PACK)                               # 16 closed + 4 cartons loose
    d = ShadowLedger(w, LOOSE_SHARE)
    d.start(_view(w, 0, dc))
    log = [_initial(3, 0, 10)]
    dc = dc - _vector(6 * PACK)                           # 6 packs left this week
    u = d.reconcile(_view(w, 7, dc), log, [])
    assert d.closed[0] == 10 and d.loose[O0].tolist() == (4 * PACK).tolist()
    assert (u.initial_allocation_closed_cartons, u.initial_allocation_pending_cartons,
            u.initial_allocation_dropped_cartons) == (6, 4, 0)
    dc = dc - _vector(3 * PACK)                           # the postponed 3 packs (day 9)
    u = d.reconcile(_view(w, 14, dc), log, [])
    assert d.closed[0] == 7
    assert (u.initial_allocation_logged_cartons, u.initial_allocation_closed_cartons) == (0, 3)
    assert (u.initial_allocation_pending_cartons, u.initial_allocation_dropped_cartons) == (0, 1)
    dc = dc - _vector(PACK)                               # expired: unexplained, loose first
    u = d.reconcile(_view(w, 21, dc), log, [])
    assert d.closed[0] == 7 and u.initial_allocation_closed_cartons == 0
    assert u.unexplained_minus_units == 7 and d.loose[O0].tolist() == (3 * PACK).tolist()
    _invariant(d, dc)


def test_initial_allocation_from_loose_when_closed_is_not_enough():
    w = _world()
    dc = _vector(5 * PACK)                                # 4 closed, 1 carton loose
    d = ShadowLedger(w, LOOSE_SHARE)
    d.start(_view(w, 0, dc))
    dc = dc - _vector(5 * PACK)
    u = d.reconcile(_view(w, 7, dc), [_initial(2, 0, 5)], [])
    assert (u.initial_allocation_closed_cartons, u.initial_allocation_loose_units) == (4, 7)
    assert d.closed[0] == 0 and d.loose.sum() == 0


def test_online_sales_loose_first():
    w = _world()
    dc = _vector(10 * PACK)                               # 8 closed + loose [2,4,4,2,2]
    d = ShadowLedger(w, LOOSE_SHARE)
    d.start(_view(w, 0, dc))
    sold = _vector([0, 0, 3, 0, 0])
    dc = dc - sold
    u = d.reconcile(_view(w, 7, dc, online={2: sold}), [], [])
    assert d.closed[0] == 8 and d.loose[O0].tolist() == [2, 4, 1, 2, 2]
    assert u.online_units == 3 and u.opened_cartons == 0
    # when loose is not enough, from closed: a carton is opened (2 of size M come out)
    dc = dc - sold
    u = d.reconcile(_view(w, 14, dc, online={10: sold}), [], [])
    assert d.closed[0] == 7 and d.loose[O0].tolist() == [3, 6, 0, 3, 3]
    assert u.opened_cartons == 1
    _invariant(d, dc)


def test_online_sales_from_stock_that_came_back():
    """A plus arriving in the interval (e.g. a closure return) goes to loose before the
    online sales: the ledger never goes negative at any step."""
    w = _world()
    d = ShadowLedger(w, LOOSE_SHARE)
    d.start(_view(w, 0, np.zeros(10, dtype=np.int64)))
    sold = _vector([0, 0, 3, 0, 0])
    dc = _vector([0, 0, 2, 0, 0])                         # +5 came back, 3 sold online
    u = d.reconcile(_view(w, 7, dc, online={4: sold}), [], [])
    assert u.unexplained_plus_units == 5 and u.online_units == 3
    _invariant(d, dc)


def test_unexplained_difference_item():
    w = _world()
    dc = _vector(10 * PACK, 10 * PACK)
    d = ShadowLedger(w, LOOSE_SHARE)
    d.start(_view(w, 0, dc))
    # o0 size S +4 (return / recall: to loose), o1 size XS −5 (quality rejection etc.:
    # loose first, then closed)
    dc = dc + _vector([0, 4], [-5])
    u = d.reconcile(_view(w, 7, dc), [], [])
    assert (u.unexplained_plus_units, u.unexplained_minus_units) == (4, 5)
    assert d.loose[1] == 4 + 4                            # o0 S: 4 loose + 4 plus
    # o1 XS: 4 loose were there, 1 short remained → a carton was opened
    assert d.closed[1] == 5 and d.loose[5] == 0 and u.opened_cartons == 1
    _invariant(d, dc)


def test_own_shipment_taken_in_allocate():
    w = _world()
    dc = _vector(10 * PACK)
    d = ShadowLedger(w, LOOSE_SHARE)
    d.start(_view(w, 0, dc))
    d.take_loose(_vector([1, 2, 0, 0, 0]))
    d.take_cartons(np.array([2, 0]))
    dc = dc - _vector([1, 2]) - 2 * _vector(PACK)
    u = d.reconcile(_view(w, 7, dc), [], [])
    assert u.own_shipped_units == 3 + 14
    assert u.unexplained_plus_units == 0 and u.unexplained_minus_units == 0
    assert d.closed[0] == 6
    _invariant(d, dc)


def test_outlet_upper_bound_loose_first():
    w = _world()
    dc = _vector(10 * PACK)                               # 8 closed + loose [2,4,4,2,2]
    d = ShadowLedger(w, LOOSE_SHARE)
    d.start(_view(w, 0, dc))
    # from the DC to S1 (0) XS 3 and S 10 requested; the engine drops the DC → ONL (1) and
    # the DC → DC rows; a store-to-store row does not concern the DC
    log = [_outlet(4, [-1, -1, -1, -1, 0], [0, 0, 1, -1, 0], [0, 1, 2, 3, 4], [3, 10, 4, 2, 9])]
    dc = dc - _vector([3, 6])                             # the engine trimmed S to 6
    u = d.reconcile(_view(w, 7, dc), [], log)
    assert u.outlet_units == 9 and u.unexplained_minus_units == 0
    # XS: 2 loose + 1 carton opened; S: 4 loose + 2 (from the same carton) → loose S 0
    assert d.closed[0] == 7 and d.loose[O0].tolist() == [0, 0, 6, 3, 3]
    _invariant(d, dc)


def test_delivery_only_dropped_orders():
    w = _world()
    a, b = _order(0, 10 * PACK, order_day=-30), _order(1, 10 * PACK, order_day=-20)
    d = ShadowLedger(w, LOOSE_SHARE)
    d.start(_view(w, 0, np.zeros(10, dtype=np.int64), [a, b]))
    new = _order(0, 99 * PACK, order_day=0)              # placed in the interval: not a delivery
    dc = _vector(10 * PACK)
    u = d.reconcile(_view(w, 7, dc, [b, new]), [], [])
    assert u.delivered_units == 70 and d.closed.tolist() == [8, 0]
    _invariant(d, dc)


def test_ledger_invariant_every_monday():
    """Mixed weeks of deliveries, online sales, initial allocation, own shipments and
    unexplained differences: the invariant holds at the end of every reconciliation."""
    w = _world(launch=(12, 30))
    rng = np.random.default_rng(7)
    d = ShadowLedger(w, LOOSE_SHARE)
    dc = _vector(30 * PACK, 12 * PACK)
    open_orders = [_order(0, 40 * PACK + np.array([0, 1, 3, 0, 2]), order_day=-40),
                   _order(1, 25 * PACK, order_day=-10)]
    d.start(_view(w, 0, dc, open_orders))
    log = [_initial(10, 0, 12)]
    for week in range(1, 7):
        day = 7 * week
        if week == 2:                                     # o0 delivery + initial allocation (12 packs)
            dc = dc + _vector(open_orders[0]["units"]) - _vector(12 * PACK)
            open_orders = open_orders[1:]
        if week == 4:
            dc = dc + _vector((), 25 * PACK)
            open_orders = []
        online = np.minimum(rng.integers(0, 3, 10), dc)
        dc = dc - online
        noise = rng.integers(-2, 3, 10)
        dc = np.maximum(dc + noise, 0)
        d.reconcile(_view(w, day, dc, open_orders, online={day - 3: online}), log, [])
        _invariant(d, dc)
        shipped = np.minimum(d.loose, rng.integers(0, 3, 10))
        d.take_loose(shipped)
        dc = dc - shipped
    assert len(d.log_table()) == 7                        # start + 6 weeks
    assert d.log_table()[0]["start"] is True


def test_taking_more_than_stock_fails():
    w = _world()
    d = ShadowLedger(w, LOOSE_SHARE)
    d.start(_view(w, 0, _vector(10 * PACK)))
    loose_before, closed_before = d.loose.copy(), d.closed.copy()
    with pytest.raises(ValueError):
        d.take_loose(_vector([3]))                        # loose XS 2
    with pytest.raises(ValueError):
        d.take_cartons(np.array([9, 0]))                  # closed 8
    with pytest.raises(ValueError):
        d.take_loose(_vector([-1]))
    with pytest.raises(ValueError):
        d.take_cartons(np.array([0, -1]))
    assert np.array_equal(d.loose, loose_before) and np.array_equal(d.closed, closed_before)


def test_reconciliation_order_checked():
    w = _world()
    d = ShadowLedger(w, LOOSE_SHARE)
    with pytest.raises(RuntimeError):
        d.reconcile(_view(w, 7, np.zeros(10, dtype=np.int64)), [], [])   # before start
    d.start(_view(w, 7, np.zeros(10, dtype=np.int64)))
    with pytest.raises(ValueError):
        d.reconcile(_view(w, 7, np.zeros(10, dtype=np.int64)), [], [])   # the same day


def test_log_table_items():
    w = _world()
    d = ShadowLedger(w, LOOSE_SHARE)
    d.start(_view(w, 0, _vector(10 * PACK)))
    d.reconcile(_view(w, 7, _vector(10 * PACK)), [], [])
    t = d.log_table()
    assert [r["day"] for r in t] == [0, 7]
    assert t[0]["closed_cartons"] == 8 and t[0]["loose_units"] == 14
    assert {"delivered_units", "online_units", "initial_allocation_closed_cartons", "outlet_units",
            "unexplained_plus_units", "unexplained_minus_units", "own_shipped_units"} <= set(t[1])


def test_module_does_not_import_hidden_truth():
    import ast
    tree = ast.parse(open(ledger.__file__, encoding="utf-8").read())
    names = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            names |= {a.name for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            names.add(n.module or "")
    assert not any(a.startswith(("perakende_veri", "retail_lab_data", "retail_analytics.referee",
                                 "warehouse_to_store.engine"))
                   or a == "engine" for a in names)


# -------------------------------------------------------- the real SMALL world


def test_carton_contents_real_world():
    from perakende_veri.v4.politika import paket_tablosu

    from warehouse_to_store import engine

    w = engine.world("small")
    contents, carton_units = carton_contents(w)
    skus = size_skus(w)
    # The generator's pack table on its own (Turkish) packs; set indexes by its size sets
    _, set_idx, ct = paket_tablosu(w.native.paketler)
    native_sets = w.native.optionlar["beden_seti"].to_numpy()
    size_order = w.products["size_order"].to_numpy()
    for o in range(len(w.options)):
        p = set_idx[native_sets[o]]
        sk = skus[o][skus[o] >= 0]
        assert np.array_equal(np.sort(sk), np.flatnonzero(np.asarray(w.sku_option) == o))
        assert np.array_equal(contents[o, :len(sk)], ct[p, size_order[sk]])
        assert carton_units[o] == ct[p].sum()
    accessory = (w.options["size_set"] == "One Size").to_numpy()
    assert set(carton_units[accessory]) == {6} and set(carton_units[~accessory]) == {7}


def test_small_world_run_with_real_flows():
    """In the SMALL world with the engine's real view: after the game starts the arm never
    ships (own shipment 0), the ledger reconciles every Monday. Deliveries and online sales
    equal the engine's record exactly; the part of the initial allocation taken from closed
    cartons does not exceed the engine's initial-allocation shipment and explains most of
    it."""
    from perakende_veri.v4.motor import simule_et
    from perakende_veri.v4.politika import Politikalar

    from warehouse_to_store import engine

    w = engine.world("small")
    dates = pd.DatetimeIndex(w.calendar["date"])
    start = int(np.flatnonzero(dates == pd.Timestamp(constants.GAME_START))[0])
    last = start + 12 * 7
    r_initial = engine.Recorder(engine.lumoda("initial_allocation"))
    r_outlet = engine.Recorder(engine.lumoda("outlet_transfer"))
    base = engine.lumoda("replenishment")
    sl = ShadowLedger(w, LOOSE_SHARE)

    def arm(view):
        if view.day < start:
            return base(view)
        if view.day == start:
            sl.start(view)
        else:
            sl.reconcile(view, r_initial.log, r_outlet.log)
        return np.zeros(len(w.cell_sku), dtype=np.int64)

    hooks = {engine.HOOKS["replenishment"]: engine._Hook(arm, w),
             engine.HOOKS["initial_allocation"]: engine._Hook(r_initial, w),
             engine.HOOKS["outlet_transfer"]: engine._Hook(r_outlet, w)}
    raw = simule_et(w.native, Politikalar(**hooks), gun_sayisi=last + 1)
    t = pd.DataFrame(sl.log_table())
    assert len(t) == 13 and t["start"].iloc[0]
    weeks = t.iloc[1:]
    assert (weeks["own_shipped_units"] == 0).all()

    # Delivery: gross units of the orders realised in (previous Monday, Monday]
    orders = raw[RAW_ORDERS]
    for _, r in weeks.iterrows():
        expected = sum(int(np.sum(s[ORDER_UNITS])) for s in orders
                       if r["previous_day"] < s[ACTUAL_DAY] <= r["day"])
        assert r["delivered_units"] == expected

    # Online: gross online sales of the days [previous Monday, Monday)
    sales = raw[RAW_SALES]
    onl = np.asarray(w.cell_online)
    positive = sales[(sales[UNITS] > 0) & onl[sales[CELL].to_numpy()]]
    for _, r in weeks.iterrows():
        g_ = positive[(positive[DAY] >= r["previous_day"]) & (positive[DAY] < r["day"])]
        assert r["online_units"] == int(g_[UNITS].sum())

    # Initial allocation: the matched part (from closed + from loose) close to the engine's
    # real shipment. The log is an upper bound so there may be more: while the engine fits
    # the packs into a DC shrunk by quality rejection it trims, and the remaining log matches
    # the same week's quality-rejection shortfall (the price of Ruling R8); the excess cannot
    # exceed the quality rejections in the window.
    sv = raw[RAW_SHIPMENTS]
    initial = int(sv[(sv[KIND] == RAW_INITIAL_ALLOCATION) & (sv[DAY] > start) & (sv[DAY] <= last)][UNITS].sum())
    quality = raw[RAW_QUALITY]
    defective = int(quality[(quality[DAY] > start) & (quality[DAY] <= last)][DEFECTIVE].sum())
    matched = int((weeks["initial_allocation_closed_units"] + weeks["initial_allocation_loose_units"]).sum())
    assert initial > 0
    assert 0.98 * initial <= matched <= initial + defective
    # The log is an upper bound: logged packs ≥ matched + dropped + pending
    assert (weeks["initial_allocation_logged_cartons"].sum()
            >= weeks["initial_allocation_closed_cartons"].sum() + weeks["initial_allocation_dropped_cartons"].sum())
