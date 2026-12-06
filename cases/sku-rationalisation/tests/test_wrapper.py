"""`sku_rationalisation.wrapper.Cut`: drops the cut options from every hook's output, leaves the kept ones
unchanged (toy world: 3 options, 2 cells and 1 SKU per option).

Ported from the Turkish `tests/test_sarmalayici.py`."""

from types import SimpleNamespace

import numpy as np
import pytest
from initial_allocation import engine

from sku_rationalisation.wrapper import Cut

# cell → option: c0,c1 → o0; c2,c3 → o1; c4,c5 → o2. SKU s → option s.
W = SimpleNamespace(cell_option=np.array([0, 0, 1, 1, 2, 2]), sku_option=np.array([0, 1, 2]))
V = SimpleNamespace(world=W, day=7)


def fixed(output):
    def f(view, *args):
        return output
    return f


def transfers():
    return engine.Transfers(source=np.array([0, 1, 2, -1]), destination=np.array([1, 2, -1, 0]),
                            sku=np.array([0, 1, 2, 1]), units=np.array([5, 6, 7, 8]))


def _empty_transfers():
    e = np.array([], dtype=np.int64)
    return engine.Transfers(source=e, destination=e, sku=e, units=e)


def test_initial_allocation_zero_for_the_cut():
    p = Cut(fixed(np.array([3, 1, 2])), {1})
    np.testing.assert_array_equal(p(V, 1), [0, 0, 0])
    np.testing.assert_array_equal(p(V, np.int64(1)), [0, 0, 0])
    np.testing.assert_array_equal(p(V, 0), [3, 1, 2])


def test_replenishment_zero_in_the_cut_cells():
    p = Cut(fixed(np.array([1, 2, 3, 4, 5, 6], dtype=np.int64)), {1})
    r = p(V)
    np.testing.assert_array_equal(r, [1, 2, 0, 0, 5, 6])
    assert r.dtype == np.int64
    with pytest.raises(TypeError):
        Cut(fixed(np.array([1, 2])), {1})(V)


def test_rpt_cut_keys_drop():
    p = Cut(fixed({0: 10, 1: np.array([3, 4]), np.int64(2): 7}), {1, 2})
    assert p(V) == {0: 10}


def test_transfers_cut_skus_drop():
    """The transfer hooks' argument (opening/closing `m`) is a store: the filter looks at the SKU, not the
    argument."""
    p = Cut(fixed(transfers()), {1})
    for args in ((), (1,), (np.array([1]),)):
        t = p(V, *args)
        assert isinstance(t, engine.Transfers)
        np.testing.assert_array_equal(t.sku, [0, 2])
        np.testing.assert_array_equal(t.source, [0, 2])
        np.testing.assert_array_equal(t.destination, [1, -1])
        np.testing.assert_array_equal(t.units, [5, 7])
    empty = Cut(fixed(_empty_transfers()), {1})(V)
    assert len(empty.sku) == 0


def test_markdown_not_applied_to_the_cut():
    """Ruling R16: the cut option's rate is 0 on every lane (the list price); the kept rows are byte for byte
    the same, the input array does not change; if the cut option's rate is already 0 the same object comes
    back."""
    rate = np.array([[0.3, 0.5, 0.3], [0.2, 0.7, 0.4], [0.1, 0.0, 0.1]], dtype=np.float64)
    before = rate.copy()
    r = Cut(fixed(rate), {1})(V)
    np.testing.assert_array_equal(r[1], [0, 0, 0])
    assert r[[0, 2]].tobytes() == before[[0, 2]].tobytes()
    assert r.dtype == rate.dtype and np.array_equal(rate, before)
    zero = rate.copy()
    zero[1] = 0
    assert Cut(fixed(zero), {1})(V) is zero
    with pytest.raises(TypeError):
        Cut(fixed(np.zeros((2, 3))), {2})(V)


def test_wrapper_leaves_the_kept_unchanged():
    """The kept options' decision is exactly the same; an empty set returns the same object; an output that
    does not carry a cut option is the same object too."""
    outputs = [np.array([3, 1, 2]), np.arange(1, 7), {0: 10, 2: np.array([1, 2])}, transfers(),
               np.full((3, 3), 0.2)]
    arguments = [(0,), (), (), (), ()]
    for c, a in zip(outputs, arguments):
        assert Cut(fixed(c), frozenset())(V, *a) is c
    # o1 cut; the kept values are the same
    np.testing.assert_array_equal(Cut(fixed(np.array([3, 1, 2])), {1})(V, 2), [3, 1, 2])
    r = Cut(fixed(np.arange(1, 7)), {1})(V)
    np.testing.assert_array_equal(r[[0, 1, 4, 5]], [1, 2, 5, 6])
    d = Cut(fixed({0: 10, 1: 4, 2: np.array([1, 2])}), {1})(V)
    assert d[0] == 10 and np.array_equal(d[2], [1, 2]) and 1 not in d
    t0 = transfers()
    t = Cut(fixed(t0), {1})(V)
    keep = t0.sku != 1
    for name in ("source", "destination", "sku", "units"):
        np.testing.assert_array_equal(getattr(t, name), getattr(t0, name)[keep])
    no_rpt = {0: 3}
    assert Cut(fixed(no_rpt), {1})(V) == no_rpt
    t_none = engine.Transfers(np.array([0]), np.array([1]), np.array([2]), np.array([4]))
    assert Cut(fixed(t_none), {1})(V) is t_none


def test_identity_and_delegation():
    """`parameters()` carries the cut set sorted; `policy_identity` reads `base`'s type; undefined attributes
    are delegated to `base`."""
    p = Cut(engine.lumoda("rpt"), {3, 1})
    assert p.parameters() == {"cut": [1, 3]}
    k = engine.policy_identity(p)
    assert k["parameters"] == {"cut": [1, 3]}
    assert k["base_policy"]["class_name"].endswith("LumodaRPT")

    class Base:
        needs_history = True

        def __call__(self, view):
            return {}

        def attach(self, recorders):
            self.attached = recorders

    b = Base()
    p = Cut(b, {0})
    assert p.needs_history is True
    p.attach({"rpt": 1})
    assert b.attached == {"rpt": 1}
    with pytest.raises(AttributeError):
        p.missing
    with pytest.raises(TypeError, match="unrecognised"):
        Cut(fixed("x"), {0})(V)


def test_greedy_rpt_stopped_in_the_engine(cut_option):
    """In the engine (SMALL, the cut option's multiplier 0): a greedy policy that gives the cut option an RPT
    every Monday brings goods unwrapped (order, DC stock, shipment, sale); the same policy with
    `simulation.policies`' wrappers brings nothing. Lumoda's RPT orders nothing for an option with no sales, so
    this path is closed by itself in the Lumoda run; the test shows the wrapper closes that path too."""
    from perakende_veri.v4 import tablolar as v4_tables
    from perakende_veri.v4.motor import simule_et
    from perakende_veri.v4.politika import Politikalar

    from sku_rationalisation import simulation

    o, oid = cut_option
    w = simulation.world("small", {oid: 0.0})
    skus = set(w.products.loc[w.products["option_id"].astype(str) == oid, "product_id"].astype(str))
    lumoda_rpt = engine.lumoda("rpt")

    def greedy(view):
        return {**lumoda_rpt(view), o: 50}

    def run(policies):
        hooks = {engine.HOOKS[a]: engine._Hook(p, w) for a, p in policies.items()}
        raw = simule_et(w.native, Politikalar(**hooks), operasyon_tohumu=engine.SEED)
        t = engine._english_tables(v4_tables.hareket_tablolari(w.native, raw))
        return [int(t[a]["product_id"].astype(str).isin(skus).sum()) for a in ("purchase_order", "shipment", "sales")]

    unwrapped = run({"rpt": greedy})
    assert all(x > 0 for x in unwrapped), unwrapped
    policies = simulation.policies(frozenset({o}))
    policies["rpt"] = engine.Recorder(Cut(greedy, {o}))
    assert run(policies) == [0, 0, 0]
