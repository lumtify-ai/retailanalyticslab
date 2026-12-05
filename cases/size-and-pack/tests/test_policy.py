"""`size_and_pack.policy`: pack rows for the world copy, the pack choice, Lumoda's shipped packs.

Toy world: v4's published `pack` table in English (the generator's `paketleri_uret` relabelled by
the engine through the glossary: one standard pack per size set, the accessories a one-size pack
of 6) and a few stores / options. The tests import `perakende_veri` (and the engine) only for the
comparison (the policy does not).

Ported from the Turkish `tests/test_politika.py`; the designed pack ids are English
(`PK01_00`, not `PKD00-PKT01`; module note of `policy`), and two tests are new: the glossary
relabels the generator-side ids of the simulation's copy to exactly the ids `add_packs` writes.
"""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from initial_allocation import engine
from perakende_veri.v4.politika import lumoda_paket_secimi, paket_tablosu
from perakende_veri.v4.urun import paketleri_uret
from retail_lab_data import glossary

from size_and_pack import constants, policy

PATTERNS = np.array([[1, 1, 2, 2, 1], [1, 2, 2, 1, 1], [0, 1, 2, 2, 2]])
_TR_COLUMNS = {"pack_id": "paket_id", "size_set": "beden_seti", "size_order": "beden_sira", "units": "adet"}
WA, MN, ONE = "Women's Alpha", "Men's Numeric", "One Size"


@pytest.fixture(scope="module")
def packs():
    return engine._english_frame("paket", paketleri_uret())


def _v4_pack_table(df: pd.DataFrame):
    """v4's `paket_tablosu` on an English table (it reads only the four columns)."""
    return paket_tablosu(df.rename(columns=_TR_COLUMNS))


def _world(packs, stores=("M1", "M2", "M3", "M4"), options=None):
    options = options or [("O1", WA), ("O2", MN), ("O3", ONE), ("O4", WA)]
    return SimpleNamespace(
        packs=packs,
        stores=pd.DataFrame({"store_id": list(stores)}),
        options=pd.DataFrame({"option_id": [o for o, _ in options],
                              "size_set": [b for _, b in options]}))


def _view(w, day=0):
    return SimpleNamespace(world=w, day=day)


# ---------------------------------------------------------------------------
# add_packs
# ---------------------------------------------------------------------------


def test_add_packs_standard_first(packs):
    """The new rows come after the standard packs: the first rows unchanged, every set's first
    pack (the engine's `setdefault` rule) stays standard; the one-size set (accessories) gets no
    pattern."""
    df, pack_map = policy.add_packs(packs, PATTERNS)
    n = len(packs)
    pd.testing.assert_frame_equal(df.iloc[:n].reset_index(drop=True), packs)
    assert list(df.columns) == list(packs.columns)
    assert df.dtypes.to_dict() == packs.dtypes.to_dict()
    _, std_old, _ = _v4_pack_table(packs)
    ids, std_new, content = _v4_pack_table(df)
    assert std_new == std_old                                   # the standard indexes did not change
    five = [s for s in std_old if s != ONE]
    assert len(df) == n + len(five) * len(PATTERNS) * constants.SIZE_COUNT
    assert not df.iloc[n:]["size_set"].eq(ONE).any()
    new = df.iloc[n:]["pack_id"].drop_duplicates()
    assert new.str.match(r"^PK\d{2}_\d{2}$").all()
    assert len(new) == len(five) * len(PATTERNS)
    for s in five:
        assert pack_map[(s, policy.STANDARD)] == std_old[s]
        for d, pattern in enumerate(PATTERNS):
            assert content[pack_map[(s, d)], 1:].tolist() == pattern.tolist()
    assert pack_map[(ONE, policy.STANDARD)] == std_old[ONE]
    assert (ONE, 0) not in pack_map


def test_add_packs_stable_and_empty(packs):
    """The same input gives the same table; an empty pattern list leaves the table unchanged;
    adding twice and a pattern that is not five long are refused."""
    a, ma = policy.add_packs(packs, PATTERNS)
    b, mb = policy.add_packs(packs.copy(), PATTERNS.tolist())
    pd.testing.assert_frame_equal(a, b)
    assert ma == mb
    empty, m_empty = policy.add_packs(packs, np.zeros((0, 5), dtype=np.int64))
    pd.testing.assert_frame_equal(empty, packs)
    assert set(d for _, d in m_empty) == {policy.STANDARD}
    with pytest.raises(ValueError):
        policy.add_packs(a, PATTERNS)
    with pytest.raises(ValueError):
        policy.add_packs(packs, [[1, 2, 2, 2]])
    with pytest.raises(ValueError):
        policy.add_packs(packs, [[1, 2, -1, 2, 3]])


def test_pack_indexes_consistent_with_the_table(packs):
    """The policy's index rule (`pack_indexes`, a copy) equals v4's `paket_tablosu` exactly; the
    map indexes lead to the table's `pack_id` (the `shipment.pack_id` categories are built in that
    order). 7- and 12-unit patterns are indexed consistently in the same copy."""
    patterns = np.vstack([PATTERNS, [[1, 2, 4, 3, 2], [2, 3, 4, 2, 1]]])
    df, pack_map = policy.add_packs(packs, patterns)
    ids, std = policy.pack_indexes(df)
    v4_ids, v4_std, content = _v4_pack_table(df)
    assert list(ids) == list(v4_ids) and std == v4_std
    categories = pd.Index(v4_ids.astype(str))        # the categories of tablolar.sevkiyat_tablosu
    for (s, d), i in pack_map.items():
        pid = categories[i]
        rows = df[df["pack_id"] == pid]
        assert set(rows["size_set"]) == {s}
        if d == policy.STANDARD:
            assert pid.startswith("PK") and policy.DESIGNED_SEPARATOR not in pid
        else:
            assert pid == f"{categories[std[s]]}_{d:02d}"
            assert rows.sort_values("size_order")["units"].tolist() == patterns[d].tolist()
            assert int(content[i].sum()) == int(patterns[d].sum())


def test_designed_ids_through_the_glossary():
    """The generator-side id of a designed pack (`PKT01_00`, which the simulation writes into the
    generator's copy) relabels to the English id `add_packs` writes (`PK01_00`)."""
    g = glossary.load()
    assert g.id("pack_id", "PKT01_00") == "PK01_00"
    assert g.id("pack_id", "PKT14_103") == "PK14_103"
    assert g.id("pack_id", "PKT01") == "PK01"


def test_native_copy_relabels_to_add_packs(packs):
    """The generator's pack table with the designed rows appended (ids `PKT.._d`, Turkish size
    sets) relabels through the engine to exactly the English table `add_packs` returns."""
    g = glossary.load()
    df, _ = policy.add_packs(packs, PATTERNS)
    native = paketleri_uret()
    size_set_tr = {en: tr for tr, en in g.domains["size_set"].items()}
    new = df.iloc[len(packs):]
    rows = pd.DataFrame({"paket_id": ["PKT" + p[len("PK"):] for p in new["pack_id"]],
                         "beden_seti": [size_set_tr[s] for s in new["size_set"]],
                         "beden_sira": new["size_order"].to_numpy(), "adet": new["units"].to_numpy()})
    native = pd.concat([native, rows], ignore_index=True).astype(native.dtypes.to_dict())
    pd.testing.assert_frame_equal(engine._english_frame("paket", native), df)


# ---------------------------------------------------------------------------
# PackChoice
# ---------------------------------------------------------------------------


def test_pack_choice_m_long(packs):
    """[M] int64 indexes: in a game option the store's pattern (the pack in the option's set); a
    store outside the assignment, an option outside the game and a set that is not five-size get
    the standard pack."""
    df, pack_map = policy.add_packs(packs, PATTERNS)
    w = _world(df)
    _, std = policy.pack_indexes(df)
    choice = policy.PackChoice({"M1": 0, "M2": 2, "M3": 1}, pack_map, patterns=PATTERNS,
                               options=["O1", "O2", "O3"])
    p = choice(_view(w), 0)
    assert p.dtype == np.int64 and p.shape == (4,)
    assert p.tolist() == [pack_map[(WA, 0)], pack_map[(WA, 2)], pack_map[(WA, 1)], std[WA]]
    assert choice(_view(w), 1).tolist() == [pack_map[(MN, 0)], pack_map[(MN, 2)], pack_map[(MN, 1)], std[MN]]
    assert choice(_view(w), 2).tolist() == [std[ONE]] * 4             # accessories: standard
    assert choice(_view(w), 3).tolist() == [std[WA]] * 4              # an option outside the game
    empty = policy.PackChoice({}, pack_map, patterns=PATTERNS, options=["O1"])
    assert empty(_view(w), 0).tolist() == [std[WA]] * 4               # validation arm: no assignment


def test_pack_choice_same_as_lumoda(packs):
    """A choice without an assignment gives the same index as Lumoda's `lumoda_paket_secimi`
    (the added rows do not change Lumoda, as the standard stays first)."""
    df, pack_map = policy.add_packs(packs, PATTERNS)
    w = _world(df)
    native = SimpleNamespace(dunya=SimpleNamespace(
        paketler=df.rename(columns=_TR_COLUMNS), magazalar=w.stores.rename(columns={"store_id": "magaza_id"}),
        optionlar=w.options.rename(columns={"size_set": "beden_seti"})), gun=0)
    choice = policy.PackChoice({}, pack_map, patterns=PATTERNS, options=["O1", "O2", "O3", "O4"])
    for o in range(4):
        assert choice(_view(w), o).tolist() == lumoda_paket_secimi(native, o).tolist()


def test_pack_choice_input_checks(packs):
    df, pack_map = policy.add_packs(packs, PATTERNS)
    with pytest.raises(ValueError):
        policy.PackChoice({"M1": 3}, pack_map, patterns=PATTERNS, options=["O1"])   # no such pattern
    with pytest.raises(ValueError):
        policy.PackChoice({"M1": -1}, pack_map, patterns=PATTERNS, options=["O1"])


def test_parameters_canonical(packs):
    """`parameters()` returns to JSON exactly; dict order, Series / dict and numpy types do not
    change the identity; it changes when a pattern or the assignment changes."""
    df, pack_map = policy.add_packs(packs, PATTERNS)
    a = policy.PackChoice({"M2": 2, "M1": 0}, pack_map, patterns=PATTERNS, options=["O2", "O1"])
    b = policy.PackChoice(pd.Series({"M1": np.int64(0), "M2": np.int64(2)}), dict(reversed(pack_map.items())),
                          patterns=PATTERNS.tolist(), options=np.array(["O1", "O2"]))
    pa, pb = a.parameters(), b.parameters()
    assert engine._canonical(pa) == pa
    assert json.dumps(pa, sort_keys=True) == json.dumps(pb, sort_keys=True)
    assert pa["patterns"] == PATTERNS.tolist() and pa["assignment"] == [["M1", 0], ["M2", 2]]
    c = policy.PackChoice({"M1": 0, "M2": 1}, pack_map, patterns=PATTERNS, options=["O1", "O2"])
    assert c.parameters() != pa

    base = lambda view, o: np.zeros(4, dtype=np.int64)  # noqa: E731
    n1 = policy.ShippedInitialAllocation({("O1", "M2"): 3, ("O1", "M1"): np.int64(2)}, base, ["O1"])
    n2 = policy.ShippedInitialAllocation({("O1", "M1"): 2, ("O1", "M2"): 3}, base, np.array(["O1"]))
    assert engine._canonical(n1.parameters()) == n1.parameters()
    assert n1.parameters() == n2.parameters()
    assert n1.parameters()["total"] == 5
    n3 = policy.ShippedInitialAllocation({("O1", "M1"): 2, ("O1", "M2"): 4}, base, ["O1"])
    assert n3.parameters() != n1.parameters()


def test_policy_identity_follows_base():
    """The engine's `policy_identity` carries `base` (Lumoda's rule) into the key, as the Turkish
    engine carries `temel`."""
    base = engine.lumoda("initial_allocation")
    p = policy.ShippedInitialAllocation({("O1", "M1"): 2}, base, ["O1"])
    k = engine.policy_identity(p)
    assert k["parameters"] == p.parameters()
    assert k["base_policy"]["class_name"].endswith("lumoda_ilk_dagitim")


# ---------------------------------------------------------------------------
# ShippedInitialAllocation
# ---------------------------------------------------------------------------


def test_shipped_initial_allocation(packs):
    """In a game option [M] = ns (0 if absent); in an option outside the game Lumoda's rule
    (`base`) unchanged."""
    w = _world(packs)
    calls = []

    def base(view, o):
        calls.append(o)
        return np.full(4, 9, dtype=np.int64)

    p = policy.ShippedInitialAllocation({("O1", "M3"): 4, ("O1", "M1"): 1, ("O2", "M4"): 2, ("O9", "M1"): 5},
                                        base, ["O1", "O2"])
    assert p.base is base
    a = p(_view(w), 0)
    assert a.dtype == np.int64 and a.tolist() == [1, 0, 4, 0]
    assert p(_view(w), 1).tolist() == [0, 0, 0, 2]
    assert calls == []
    assert p(_view(w), 3).tolist() == [9, 9, 9, 9] and calls == [3]
    with pytest.raises(ValueError):
        policy.ShippedInitialAllocation({("O1", "M1"): -1}, base, ["O1"])
