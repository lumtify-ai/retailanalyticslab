"""`size_and_pack.runner` and `simulation`: the world copy, the same goods, the validation arm, the
cache key, the paths.

Full-window runs in the SMALL world (~20 s each): Initial allocation's Lumoda (`engine.run`, without a
cache, once in the module), the case's validation arm, a 7-unit pattern arm (the same goods) and an arm
of a 12-unit pattern with the unconverted 7-unit `ns`, which the engine clips (the pack-aware
measurement of the clipping). The case's cache is in the module's temporary folder. The tests marked
`data` read Initial allocation's FULL cache read-only (no runs).

Ported from the Turkish `tests/test_kosucu.py`: the same checks and numbers; the English engine's names
(`engine.run`, `RunRecord`, `clip_table`), the English tables and the English designed pack ids
(`PK03_00` for the Turkish `PKD00-PKT03`).
"""

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from initial_allocation import engine
from initial_allocation import game as ia_game
from initial_allocation import metrics as ia_metrics
from initial_allocation import source as ia_source

import size_and_pack
from size_and_pack import constants, runner, simulation

P1 = np.array([[1, 1, 2, 2, 1]])
P12 = np.array([[1, 2, 4, 3, 2]])


# ---------------------------------------------------------------------------
# Toy
# ---------------------------------------------------------------------------


def test_convert_ns_12():
    """Per option a total of ⌊Σ units ÷ 12 + ½⌋ packs, to the stores by unit share with the largest
    remainder (on a tie the store_id order); a store whose share rounds to 0 gets 0 packs and is
    counted."""
    shipped = {("O1", "S1"): 70, ("O1", "S2"): 35, ("O1", "S3"): 7, ("O1", "S4"): 7,
               ("O2", "S2"): 14, ("O2", "S1"): 14, ("O3", "S1"): 0}
    ns = runner.convert_ns(shipped, 12)
    # O1: 119 units → ⌊9.92 + ½⌋ = 10 packs; targets 5.88 / 2.94 / 0.59 / 0.59; floors 5+2+0+0 = 7,
    # the remaining 3 to the largest fractions: S2 (0.94), S1 (0.88), S3 (0.59; tied with S4, store_id order)
    assert ns[("O1", "S1")] == 6 and ns[("O1", "S2")] == 3 and ns[("O1", "S3")] == 1
    assert ("O1", "S4") not in ns
    # O2: 28 units → 2 packs, 1 + 1; O3 without units
    assert ns[("O2", "S1")] == 1 and ns[("O2", "S2")] == 1
    assert ("O3", "S1") not in ns and all(v > 0 for v in ns.values())
    s = runner.conversion_summary(shipped, ns, 12)
    assert s["lumoda_units"] == 147 and s["arm_units"] == 12 * 12
    assert s["diff_units"] == 144 - 147
    assert s["zero_cells"] == 1 and s["cells"] == 6
    # the option total is kept: |12 × Σ packs − Σ units| ≤ 6 (O1: 120 − 119 = 1, O2: 24 − 28 = −4)
    assert s["option_max_diff"] == 4 and s["option_diff_limit"] == 6
    few = runner.convert_ns({("O1", "S1"): 21, ("O1", "S2"): 7, ("O1", "S3"): 7}, 12)
    assert few == {("O1", "S1"): 2, ("O1", "S2"): 1}                   # 35 → 3 packs; S3 0
    assert runner.conversion_summary({("O1", "S1"): 21, ("O1", "S2"): 7, ("O1", "S3"): 7}, few, 12)[
        "zero_cells"] == 1
    with pytest.raises(ValueError):
        runner.convert_ns(shipped, 0)
    # rounding down (14 units, R22): ⌊Σ ÷ a⌋; O1 119 units → 8 packs (112 ≤ 119), O2 28 → 2
    down = runner.convert_ns(shipped, 14, "down")
    totals = pd.Series(down).groupby(level=0).sum()
    assert totals.to_dict() == {"O1": 8, "O2": 2}
    s14 = runner.conversion_summary(shipped, down, 14, "down")
    assert s14["option_max_diff"] == 7 and s14["option_diff_limit"] == 13     # 119 − 112 ≤ 13
    assert sum(runner.convert_ns(shipped, 14).values()) == 9 + 2              # nearest: ⌊8.5 + ½⌋ = 9
    with pytest.raises(ValueError):
        runner.convert_ns(shipped, 14, "up")


def test_convert_ns_store_order_breaks_ties():
    """The largest-remainder tie goes to the store first in canonical order, whatever the order of the
    input (the Turkish `sorted(d)` of `M…` ids, the same order as the English `S…` ids)."""
    shipped = {("O1", "S10"): 7, ("O1", "S02"): 7, ("O1", "S01"): 7}
    ns = runner.convert_ns(shipped, 12)                                       # 21 → 2 packs, 0.58 each
    assert ns == {("O1", "S01"): 1, ("O1", "S02"): 1}
    assert runner.convert_ns(dict(reversed(list(shipped.items()))), 12) == ns


def _tables(shipment_rows, pack=None):
    product = pd.DataFrame({"product_id": [f"U{b}" for b in range(1, 6)] + ["V1"],
                            "option_id": ["O1"] * 5 + ["O2"], "size_order": [1, 2, 3, 4, 5, 1]})
    pack = pack if pack is not None else pd.DataFrame(
        {"pack_id": ["PK03"] * 5 + ["PK05"] + ["PK03_00"] * 5, "size_set": ["K"] * 5 + ["S"] + ["K"] * 5,
         "size_order": [1, 2, 3, 4, 5, 1] * 1 + [1, 2, 3, 4, 5], "units": [1, 2, 2, 1, 1, 6, 1, 1, 2, 2, 1]})
    s = pd.DataFrame(shipment_rows, columns=["date", "destination", "product_id", "units", "type", "pack_id"])
    s["date"] = pd.to_datetime(s["date"])
    for c in ("destination", "product_id", "type", "pack_id"):
        s[c] = s[c].astype("category")
    return {"shipment": s, "product": product, "pack": pack}


def test_lumoda_shipped_toy():
    """Shipped packs = the size's units ÷ the pack's content in that size (the shipment's `pack_id`);
    replenishment does not count; different counts per size or units that are not a multiple of the
    content are an error."""
    rows = [("2025-02-07", "S1", f"U{b}", 3 * a, "initial_allocation", "PK03")
            for b, a in zip(range(1, 6), (1, 2, 2, 1, 1))]
    rows += [("2025-02-07", "S2", f"U{b}", 2 * a, "initial_allocation", "PK03_00")
             for b, a in zip(range(1, 6), (1, 1, 2, 2, 1))]
    rows += [("2025-02-07", "S1", "V1", 12, "initial_allocation", "PK05"),
             ("2025-02-17", "S1", "U4", 5, "replenishment", "PK03")]
    t = _tables(rows)
    assert runner.lumoda_shipped(t) == {("O1", "S1"): 3, ("O1", "S2"): 2, ("O2", "S1"): 2}
    assert runner.shipped_units(t) == {("O1", "S1"): 21, ("O1", "S2"): 14, ("O2", "S1"): 12}
    table = runner.initial_allocation_table(t)
    assert set(table["pack_id"]) == {"PK03", "PK03_00", "PK05"}
    # the Turkish order: option, store, then the designed pack (PKD00-PKT03) before the published ones
    assert table[["option_id", "store_id", "pack_id"]].values.tolist() == [
        ["O1", "S1", "PK03"], ["O1", "S2", "PK03_00"], ["O2", "S1", "PK05"]]
    broken = list(rows)
    broken[0] = ("2025-02-07", "S1", "U1", 4, "initial_allocation", "PK03")       # 4 packs, the others 3
    with pytest.raises(RuntimeError):
        runner.lumoda_shipped(_tables(broken))
    broken[0] = ("2025-02-07", "S1", "U2", 5, "initial_allocation", "PK03")       # 5 not ÷ 2
    with pytest.raises(RuntimeError):
        runner.lumoda_shipped(_tables(broken))


def test_pack_key_turkish_order():
    """Pack ids sort as their Turkish ids: `PKD<d>-PKT<s>` (designed; by pattern, then set) before the
    published `PKT<s>`."""
    ids = ["PK01", "PK02_00", "PK01_01", "PK01_00", "PK02"]
    turkish = {"PK01": "PKT01", "PK02_00": "PKD00-PKT02", "PK01_01": "PKD01-PKT01", "PK01_00": "PKD00-PKT01",
               "PK02": "PKT02"}
    assert sorted(ids, key=runner._pack_key) == sorted(ids, key=lambda v: turkish[v])


def test_metric_key_turkish_order():
    """A list of metric names sorts by the metrics' Turkish names (glossary library.tsv)."""
    names = ["availability", "size_loss_share", "broken_pair_share_pct", "gross_profit_try",
             "first_sold_out_size_2", "availability_first4"]
    got = sorted(names, key=runner.metric_key)
    # beden_kayip_payi < brut_kar_tl < bulunabilirlik < bulunabilirlik_ilk4 < ilk_tukenen_beden_2 < kirik_cift…
    assert got == ["size_loss_share", "gross_profit_try", "availability", "availability_first4",
                   "first_sold_out_size_2", "broken_pair_share_pct"]


def _package_imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = set()
    for d in ast.walk(tree):
        if isinstance(d, ast.ImportFrom) and (d.module or "").startswith("size_and_pack"):
            names |= {a.name for a in d.names} if d.module == "size_and_pack" else {d.module.split(".")[1]}
        elif isinstance(d, ast.Import):
            names |= {a.name.split(".")[1] for a in d.names if a.name.startswith("size_and_pack.")}
    return names


def test_case_code_covers_what_affects_the_run():
    """The key's case code (`SIMULATION_MODULES`) covers `simulation`'s import closure inside the package
    (the case code that affects the simulation is in the key); measurement and grid (runner, game)
    outside."""
    package = Path(size_and_pack.__file__).resolve().parent
    closure, todo = set(), ["simulation"]
    while todo:
        m = todo.pop()
        if m in closure:
            continue
        closure.add(m)
        todo += sorted(_package_imports(package / f"{m}.py"))
    assert closure | {"__init__"} == set(simulation.SIMULATION_MODULES)
    assert not {"runner", "game", "curve", "pack_design", "referee"} & set(simulation.SIMULATION_MODULES)
    assert set(simulation.case_code_files()) == {f"size_and_pack/{m}.py" for m in simulation.SIMULATION_MODULES}


def test_every_module_classified_for_the_simulation():
    """Every module of the package is in `SIMULATION_MODULES` or `SIMULATION_EXCLUDED`, not both
    (Initial allocation's `RUN_MODULES` / `RUN_EXCLUDED` pattern)."""
    package = Path(size_and_pack.__file__).resolve().parent
    present = {p.stem for p in package.glob("*.py")}
    inside, outside = set(simulation.SIMULATION_MODULES), set(simulation.SIMULATION_EXCLUDED)
    assert not inside & outside
    assert present <= inside | outside, sorted(present - inside - outside)


def test_measurement_change_keeps_the_simulation(tmp_path, monkeypatch):
    """When measurement and grid code (runner, game, curve, design) changes, the simulation's case code
    digest and the run key stay the same (only the measurement is done again, Ruling R14); when the
    policy changes they change."""
    package = Path(size_and_pack.__file__).resolve().parent
    copy = tmp_path / "size_and_pack"
    copy.mkdir()
    for p in package.glob("*.py"):
        (copy / p.name).write_bytes(p.read_bytes())
    before = simulation.case_code_digest(copy)
    assert before == simulation.case_code_digest()
    w = engine.world("small")
    m = w.stores["store_id"].astype(str).tolist()[:3]
    h0 = simulation.prepare("p1", P1, {a: 0 for a in m}, None, scale="small")
    for name in ("runner", "game", "curve", "pack_design", "referee"):
        p = copy / f"{name}.py"
        if p.exists():
            p.write_text(p.read_text(encoding="utf-8") + "\n# a measurement change\n", encoding="utf-8")
    assert simulation.case_code_digest(copy) == before
    monkeypatch.setattr(simulation, "PACKAGE_ROOT", copy)
    assert simulation.prepare("p1", P1, {a: 0 for a in m}, None, scale="small").key == h0.key
    p = copy / "policy.py"
    p.write_text(p.read_text(encoding="utf-8") + "\n# a policy change\n", encoding="utf-8")
    assert simulation.case_code_digest(copy) != before
    assert simulation.prepare("p1", P1, {a: 0 for a in m}, None, scale="small").key != h0.key


# ---------------------------------------------------------------------------
# Key (without runs; SMALL world)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def w_small():
    return engine.world("small")


@pytest.fixture(scope="module")
def physical(w_small):
    m = w_small.stores
    return m.loc[~m["type"].astype(str).isin(["Online", "Outlet"]), "store_id"].astype(str).tolist()


def _game_ids(w):
    return set(w.options["option_id"].astype(str).to_numpy()[ia_source.game_options(w, "SS25")])


def test_key_changes(w_small, physical):
    """Patterns, assignment, ns and path change the key; the same input (dict order, Series / dict) gives
    the same key; the content carries the case code and Initial allocation's code digest."""
    assignment = {m: 0 for m in physical}
    game = sorted(_game_ids(w_small))
    ns = {(game[0], physical[0]): 2, ("OUTSIDE-GAME", physical[0]): 5}
    h = runner.prepare("p1", P1, assignment, ns, scale="small")
    same = runner.prepare("p1", P1.tolist(), pd.Series(dict(reversed(assignment.items()))), dict(ns),
                          scale="SMALL")
    assert h.key == same.key
    assert h.content["case"] == simulation.case_code_digest()
    assert h.content["code"] == engine.code_digest()
    assert h.content["scale"] == "small" and h.content["demand_seed"] is None
    two = np.vstack([P1, [[1, 2, 2, 1, 1]]])
    different = {
        "pattern": runner.prepare("p1", [[1, 2, 2, 1, 1]], assignment, ns, scale="small"),
        "assignment": runner.prepare("p1", two, {**assignment, physical[0]: 1}, ns, scale="small"),
        "ns": runner.prepare("p1", P1, assignment, {(game[0], physical[0]): 3}, scale="small"),
        "no_ns": runner.prepare("p1", P1, assignment, None, scale="small"),
        "path": runner.prepare("p1", P1, assignment, ns, path=2, scale="small"),
        "name": runner.prepare("p1b", P1, assignment, ns, scale="small"),
    }
    keys = {k: v.key for k, v in different.items()}
    assert h.key not in keys.values() and len(set(keys.values())) == len(keys)
    assignment2 = runner.prepare("p1", two, assignment, ns, scale="small")
    assert assignment2.key != different["assignment"].key                # only the assignment differs
    # an ns row of an option outside the game does not enter the policy (Lumoda's rule), nor the key
    assert runner.prepare("p1", P1, assignment, {(game[0], physical[0]): 2}, scale="small").key == h.key
    assert different["path"].content["demand_seed"] == ia_game.demand_seed(2)
    assert different["path"].content["parameters"]["path"] == 2
    with pytest.raises(ValueError):
        runner.prepare("p1", P1, {"NONE": 0}, ns, scale="small")              # a store not in the world
    with pytest.raises(ValueError):
        runner.prepare("p1", P1, assignment, {(game[0], "NONE"): 1}, scale="small")
    with pytest.raises(ValueError):
        runner.run("p1", P1, assignment, ns, scale="small", cache=engine.RUN_DIR)   # read-only


def test_world_copy_leaves_the_published_world(w_small):
    """The copy differs only in `packs` (the generator's other fields are the same objects); the
    published world does not change; the copy's English packs are `add_packs`' table."""
    from perakende_veri.v4.politika import paket_tablosu

    n = len(w_small.packs)
    w2, pack_map = runner.world_copy(w_small, P1)
    assert len(w_small.packs) == n and len(w_small.native.paketler) == n and len(w2.packs) > n
    assert w2.native.cesit is w_small.native.cesit and w2.native.lam is w_small.native.lam
    assert paket_tablosu(w2.native.paketler)[1] == paket_tablosu(w_small.native.paketler)[1]   # standard stays first
    assert all(i < len(w2.packs["pack_id"].unique()) for i in pack_map.values())
    designed = w2.packs["pack_id"].astype(str).iloc[n:]
    assert designed.str.fullmatch(r"PK\d+_00").all()
    assert w2.native.paketler["paket_id"].astype(str).iloc[n:].str.fullmatch(r"PKT\d+_00").all()


# ---------------------------------------------------------------------------
# SMALL runs
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    return tmp_path_factory.mktemp("size_and_pack_runs")


@pytest.fixture(scope="module")
def lumoda_small():
    """Initial allocation's Lumoda run (`engine.run`, SMALL, the full window, without a cache)."""
    return engine.run(name="lumoda", parameters={}, cache=None, scale="small")


@pytest.fixture(scope="module")
def validation(cache):
    return runner.run("validation", [constants.LUMODA_PACK], None, None, scale="small", cache=cache, lazy=False)


def test_validation_small(lumoda_small, validation, w_small):
    """The case's runner reproduces Initial allocation's Lumoda exactly with the standard pack and
    Lumoda's own initial allocation: every metric, the hidden truth, the movement tables and Lumoda's
    logs are the same (only the `pack` table carries the added rows, and `shipment.pack_id` the added
    categories)."""
    cmap = ia_source.build_map(w_small)
    expected = ia_metrics.compute(lumoda_small, w_small, cmap)
    found = runner.measure(validation)
    assert {a: found[a] for a in expected} == expected
    assert expected["clipped_units"] > 0                 # the engine clips Lumoda's pack
    assert found["pack_types"] == 1                      # 1-2-2-1-1, to every five-size set
    assert found["requested_units"] - found["initial_allocation_units"] == found["clipped_units"]
    pd.testing.assert_frame_equal(validation.truth, lumoda_small.truth)
    for name, df in lumoda_small.tables.items():
        d = validation.tables[name]
        if name == "pack":
            pd.testing.assert_frame_equal(d.iloc[:len(df)].reset_index(drop=True), df)
            assert d.iloc[len(df):]["pack_id"].astype(str).str.contains("_").all()
            continue
        if name == "shipment":
            assert list(d["pack_id"].cat.categories[:len(df["pack_id"].cat.categories)]) == list(
                df["pack_id"].cat.categories)
            d, df = d.assign(pack_id=d["pack_id"].astype(str)), df.assign(pack_id=df["pack_id"].astype(str))
        pd.testing.assert_frame_equal(d, df, obj=name)
    for name in ("initial_allocation", "rpt", "markdown"):
        pd.testing.assert_frame_equal(validation.logs[name], lumoda_small.logs[name], obj=name)
    assert validation.meta["types"] == {"pack_choice": "size_and_pack.policy.PackChoice"}


def test_first4_size_small(validation, w_small):
    """The first-4-weeks size metrics (Ruling R19): the window of `availability_first4`, [b_o,
    min(b_o + 28, c_o)); Initial allocation's `_size` method: with an endless window the season metrics
    come out exactly."""
    cmap = ia_source.build_map(w_small)
    full = ia_metrics.compute(validation, w_small, cmap)
    endless = runner.first4_size_metrics(validation, w_small, days=10**5)
    assert endless["broken_pair_share_pct_first4"] == full["broken_pair_share_pct"]
    assert endless["size_loss_share_first4"] == full["size_loss_share"]
    assert endless["in_stock_pair_days_first4"] == full["in_stock_pair_days"]
    o = runner.measure(validation)
    assert ia_metrics.FIRST4_DAYS == runner.FIRST4_DAYS == 28
    assert 0 < o["in_stock_pair_days_first4"] < o["in_stock_pair_days"]
    assert o == o | runner.first4_size_metrics(validation, w_small)
    assert 0 <= o["broken_pair_share_pct_first4"] <= 100 and 0 <= o["size_loss_share_first4"] <= 100


def test_lumoda_ns_from_path(validation, lumoda_small, cache):
    """A path's Lumoda `ns`: no Initial allocation cache in SMALL, the case's validation arm (read from
    the same cache) and the same as Initial allocation's Lumoda."""
    assert runner.allocation_lumoda(0, "small") is None
    ns, source = runner.lumoda_ns(0, scale="small", cache=cache)
    assert source.startswith("case:validation_") and ns == runner.lumoda_shipped(lumoda_small)
    assert ns == runner.lumoda_shipped(validation)


def test_same_goods_small(lumoda_small, w_small, physical, cache):
    """With a designed pattern (1-1-2-2-1, every physical store) every game (option, store) pair takes
    Lumoda's shipped packs: the shipped units equal Lumoda's, clipping 0; in the five-size options the
    pack is the new pattern, the accessory the standard one; a second call reads the cache with the same
    key."""
    ns = runner.lumoda_shipped(lumoda_small)
    game = _game_ids(w_small)
    k = runner.run("p1", P1, {m: 0 for m in physical}, ns, scale="small", cache=cache, lazy=False)
    assert not k.from_cache
    lumoda = {a: v for a, v in runner.shipped_units(lumoda_small).items() if a[0] in game}
    arm = {a: v for a, v in runner.shipped_units(k).items() if a[0] in game}
    assert arm == lumoda and sum(arm.values()) > 0
    assert runner.conservation(k, lumoda) == {"cells": len(lumoda), "diff_cells": 0, "diff_units": 0,
                                              "net_diff_units": 0}
    o = runner.measure(k)
    assert o["clipped_units"] == 0 and o["clipped_cells"] == 0 and o["clipped_options"] == 0
    assert o["pack_types"] == 1                          # one pattern (1-1-2-2-1), its own id per set
    t = runner.initial_allocation_table(k)
    t = t[t["option_id"].isin(game)]
    size_set = w_small.options.set_index(w_small.options["option_id"].astype(str))["size_set"].astype(str)
    accessory = t["option_id"].map(size_set) == "One Size"
    assert t.loc[~accessory, "pack_id"].str.endswith("_00").all() and (~accessory).any()
    assert t.loc[accessory, "pack_id"].str.fullmatch(r"PK\d+").all()
    # the size units are a multiple of the pattern: 1-1-2-2-1
    s = k.table("shipment", ["destination", "product_id", "units", "type", "pack_id"])
    s = s[(s["type"].astype(str) == "initial_allocation") & s["pack_id"].astype(str).str.endswith("_00")]
    b = s["product_id"].astype(str).map(w_small.products.set_index(
        w_small.products["product_id"].astype(str))["size_order"])
    share = s.assign(b=b.to_numpy()).groupby("b")["units"].sum()
    assert (share / share.loc[1]).tolist() == [1.0, 1.0, 2.0, 2.0, 1.0]
    # from the cache
    second = runner.run("p1", P1, {m: 0 for m in physical}, ns, scale="small", cache=cache)
    assert second.from_cache and second.meta["key"] == k.meta["key"]
    assert set(second.logs) == {"initial_allocation", "rpt", "markdown", "pack_choice"}


def test_clipping_pack_aware_small(lumoda_small, w_small, physical, cache):
    """A 12-unit pattern with the 7-unit `ns` (unconverted): the engine clips; the clipped units are
    requested − shipped packs × the units of the chosen pack (12), not Initial allocation's number that
    assumes 7."""
    ns = runner.lumoda_shipped(lumoda_small)
    k = runner.run("p12_clip", P12, {m: 0 for m in physical}, ns, scale="small", cache=cache)
    clip = engine.clip_table(k, w_small)
    clip = clip[clip["option_id"].isin(_game_ids(w_small))]
    assert len(clip)
    size_set = w_small.options.set_index(w_small.options["option_id"].astype(str))["size_set"].astype(str)
    size = np.where(clip["option_id"].map(size_set) == "One Size", 6, 12)
    expected = int(((clip["requested_packs"] - clip["shipped_packs"]).to_numpy() * size).sum())
    o = runner.measure(k)
    assert o["clipped_units"] == expected and o["clipped_cells"] == len(clip)
    assuming_standard = ia_metrics.compute(k, w_small, ia_source.build_map(w_small))["clipped_units"]
    assert assuming_standard != expected                     # Initial allocation's number, which assumes 7
    assert o["requested_units"] - o["initial_allocation_units"] == expected


def test_validate_fails_without_the_cache(validation, monkeypatch, capsys):
    """`validate` does not count the comparison as made without Initial allocation's cached Lumoda run
    (exit 1), even with exact metrics; with the cache and the same packs 0."""
    o = {"availability": 0.5, "clipped_units": 3.0}
    monkeypatch.setattr(runner, "run_validation", lambda path, scale: validation)
    monkeypatch.setattr(runner, "measure", lambda k: dict(o))
    monkeypatch.setattr(runner, "_reference", lambda path: dict(o))
    monkeypatch.setattr(runner, "allocation_lumoda", lambda path, scale: None)
    assert runner.validate(0, "full") == 1
    assert "could not be compared" in capsys.readouterr().out

    class Record:                                            # in place of Initial allocation's cache (folder name)
        folder = Path("lumoda_x")
        table = staticmethod(validation.table)

    monkeypatch.setattr(runner, "allocation_lumoda", lambda path, scale: Record())
    assert runner.validate(0, "full") == 0


# ---------------------------------------------------------------------------
# Real data: Initial allocation's cache (read-only, no FULL run)
# ---------------------------------------------------------------------------


def _ia_run_folders(name: str):
    return [d for d in engine.RUN_DIR.glob(f"{name}_*") if d.is_dir() and "writing" not in d.name]


@pytest.mark.data
def test_allocation_cache_unchanged():
    """Initial allocation's `lumoda` and `p<p>_lumoda` runs give the same key in this venv and open
    read-only from the cache (the case's code does not enter Initial allocation's key)."""
    if not _ia_run_folders("lumoda"):
        pytest.skip("no Initial allocation cache")
    before = sorted(p.name for p in engine.RUN_DIR.iterdir())
    k = runner.allocation_lumoda(0)
    assert k is not None and k.meta["key"] == runner.allocation_key(0)
    if ia_game.EXISTING_KEYS.get("lumoda"):
        assert runner.allocation_key(0) == ia_game.EXISTING_KEYS["lumoda"]
    paths_file = engine.RUN_DIR.parent / "paths.json"
    if paths_file.is_file():
        paths = json.loads(paths_file.read_text(encoding="utf-8"))["paths"]
        for p in range(1, constants.PATH_COUNT):
            assert runner.allocation_key(p) == paths[str(p)]["runs"]["lumoda"]["key"]
            assert runner.allocation_lumoda(p) is not None
    assert sorted(p.name for p in engine.RUN_DIR.iterdir()) == before


@pytest.mark.data
def test_lumoda_shipped_initial_allocation_cache():
    """The shipped packs of Initial allocation's cached `lumoda`: in the game options the unit total is
    Initial allocation's `initial_allocation_units`; multiples of 7; a plausible size (210 options)."""
    k = runner.allocation_lumoda(0)
    if k is None:
        pytest.skip("no Initial allocation cache")
    m = json.loads((engine.RUN_DIR.parent / "game.json").read_text(encoding="utf-8"))["runs"]["lumoda"]["metrics"]
    u = k.table("product", ["option_id", "line", "season_code"])
    game = set(u.loc[(u["line"].astype(str) == "Collection") & (u["season_code"].astype(str) == "SS25"),
                     "option_id"].astype(str))
    ns = runner.lumoda_shipped(k)
    units = runner.shipped_units(k)
    assert set(ns) == set(units)
    assert sum(v for (o, _), v in units.items() if o in game) == m["initial_allocation_units"]
    assert len(game) == 210 and len({o for o, _ in ns if o in game}) == 210
    assert len({s for o, s in ns if o in game}) == 69          # the case's scope: 69 candidates on the SS25 decision day


@pytest.mark.data
def test_measure_initial_allocation_lumoda():
    """The case's measurement (`measure`; the pack-aware clipping included) gives Initial allocation's
    recorded metrics exactly on its cached FULL `lumoda` run (no run; ~1 min, ~3 GB): with the standard
    7-unit pack the clipped units are Initial allocation's, requested − shipped = clipped."""
    k = runner.allocation_lumoda(0)
    if k is None:
        pytest.skip("no Initial allocation cache")
    ref = json.loads((engine.RUN_DIR.parent / "game.json").read_text(encoding="utf-8"))["runs"]["lumoda"]["metrics"]
    o = runner.measure(k)
    assert {a: o[a] for a in ref} == ref
    assert o["requested_units"] - o["initial_allocation_units"] == o["clipped_units"] > 0
    assert o["pack_types"] == 1                          # 1-2-2-1-1 (the accessory is no pattern)
