"""`repeat_order.engine`: the generator's only door, the run cache, the hidden truth, the
English relabelling.

The fast tests make short runs in the SMALL world (the window starts on day 181; an
`N_DAYS`-day run puts ~80 days into the window). Tests marked `data` need the FULL world;
the equivalence test is one full run (~4 min, ~6 GB; its result is written to the
`output/runs/` cache, later calls read it from there).

Where a test calls the generator itself (`perakende_veri.v4`), it compares through the
engine's relabelling (`engine._english_tables`, `World.native`): the generator speaks
Turkish, the case sees only the English tables. The generator's raw output keys
(`talep`, `gizli_kayip`, …) are the generator's own names, as in `engine.py`.
"""

import csv
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from repeat_order import engine

N_DAYS = 260   # a short run in the SMALL world: days [0, 260), the window starts on 181
SMALL = {"scale": "small", "n_days": N_DAYS}

# The generator's raw output keys (Turkish, as the generator speaks; see engine.py)
RAW_DEMAND, RAW_HIDDEN_LOSS = "talep", "gizli_kayip"

LIBRARY = Path(engine.CODE_ROOTS["glossary"]) / "library.tsv"


# ---------------------------------------------------------------------------
# The engine's own names against the glossary
# ---------------------------------------------------------------------------


def _engine_rows() -> dict[str, dict[str, str]]:
    """The `rpt_engine` rows of glossary/library.tsv, grouped by their note
    (note → {Turkish name: English name})."""
    rows: dict[str, dict[str, str]] = {}
    with open(LIBRARY, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["kind"] == "rpt_engine":
                rows.setdefault(r["note"], {})[r["name_tr"]] = r["name_en"]
    return rows


def test_engine_fields_match_the_glossary():
    """A name is decided once, in the glossary: every engine field dictionary equals
    the `rpt_engine` rows recorded for it in glossary/library.tsv (no more, no fewer)."""
    rows = _engine_rows()
    assert engine.WORLD_FIELDS == rows["world field"]
    assert engine.OPTION_FIELDS == rows["world option field"]
    assert engine.CALENDAR_FIELDS == rows["world calendar field"]
    assert engine.VIEW_FIELDS == rows["decision-morning view field"]
    assert engine.ORDER_FIELDS == rows["open-order field"]


def test_engine_hooks_frames_and_kinds_match_the_glossary():
    """The policy hooks whose names differ, the opening-stock order kind, the world's
    frames and methods and the view's world / open orders: each glossary row names a
    real attribute (frames and methods on `World`, the world and the open orders on
    `View`)."""
    rows = _engine_rows()
    hooks = {tr: en for en, tr in engine.HOOKS.items() if tr != en}
    assert hooks == rows["engine policy hook"]
    assert engine.ORDER_KINDS["baslangic"] == rows["engine order kind: the opening stock of day 0"]["baslangic"]
    for en in rows["world frame"].values():
        assert en in engine.World.__init__.__code__.co_names, en
    for en in rows["world method"].values():
        assert callable(getattr(engine.World, en)), en
    assert hasattr(engine.World, "_universe")
    assert rows["the plan summary's daily array (plan_ozeti.gunluk)"] == {"plan_ozeti": "plan_daily"}
    assert "plan_daily" in engine.World.__init__.__code__.co_names
    assert rows["the view's world"] == {"dunya": "world"}
    assert rows["view field"] == {"acik_siparisler": "open_orders"}
    assert isinstance(engine.View.__dict__["open_orders"], property)


# ---------------------------------------------------------------------------
# Cache key
# ---------------------------------------------------------------------------


def _source_tree(root):
    """A temporary tree mimicking the four source roots. repeat_order: modules in the
    list (engine, policy) and outside it (story); shared: those reached from the seed
    (source, stock) and from repeat_order's imports (extra > deep), the unreachable
    referee; glossary: the files that relabel the output."""
    (root / "repeat_order").mkdir(parents=True)
    (root / "repeat_order" / "engine.py").write_bytes(b"a = 1\n")
    (root / "repeat_order" / "policy.py").write_bytes(b"from retail_analytics import extra\n")
    (root / "repeat_order" / "story.py").write_bytes(b"h = 1\n")
    (root / "repeat_order" / "notes.txt").write_bytes(b"not a py file\n")
    s = root / "shared"
    s.mkdir()
    (s / "source.py").write_bytes(b"c = 3\n")
    (s / "stock.py").write_bytes(b"from retail_analytics import source\n")
    (s / "extra.py").write_bytes(b"def f():\n    from retail_analytics.deep import x\n")
    (s / "deep.py").write_bytes(b"x = 1\n")
    (s / "referee.py").write_bytes(b"import perakende_veri\n")
    (root / "v4" / "core").mkdir(parents=True)
    (root / "v4" / "core" / "loop.py").write_bytes(b"d = 4\n")
    g = root / "glossary"
    g.mkdir()
    for name in engine.GLOSSARY_FILES:
        (g / name).write_bytes(b"name_tr\tname_en\n")
    return {"repeat_order": root / "repeat_order", "shared": s, "v4": root / "v4", "glossary": g}


def test_cache_key_is_sensitive(tmp_path, monkeypatch):
    """Every component of the key changes the key: name, parameters, the two seeds,
    scale, number of days, policy type, every source that affects the run (the
    repeat_order list, the shared closure, v4, the glossary), the fingerprint of the v4
    file. Those that do not: the order of the parameter dictionary, line ends
    (CRLF/LF), a non-`.py` file, a repeat_order module outside the run (story; a new
    module not in the list), a module outside the shared closure (referee)."""
    monkeypatch.setattr(engine, "CODE_ROOTS", _source_tree(tmp_path / "code"))
    db = tmp_path / "v4.duckdb"
    db.write_bytes(b"0" * 100)
    monkeypatch.setattr(engine, "DATA_PATH", db)

    base = dict(name="arm", parameters={"threshold": 0.55, "week": [3, 6]}, demand_seed=None,
                operations_seed=engine.SEED, scale="full", n_days=None, types={})
    k0 = engine.cache_key(**base)
    assert k0 == engine.cache_key(**base)
    assert sorted(engine.code_files()) == [
        *(f"glossary/{n}" for n in sorted((*engine.GLOSSARY_FILES, "glossary.py"))),
        "repeat_order/engine.py", "repeat_order/policy.py",
        "shared/deep.py", "shared/extra.py", "shared/source.py", "shared/stock.py",
        "v4/core/loop.py"]

    changed = {
        "name": "other_arm",
        "parameters": {"threshold": 0.56, "week": [3, 6]},
        "demand_seed": 20261010,
        "operations_seed": engine.SEED + 1,
        "scale": "small",
        "n_days": 100,
        "types": {"rpt": "repeat_order.policy.Recommend"},
    }
    for field_, value in changed.items():
        assert engine.cache_key(**{**base, field_: value}) != k0, field_
    assert engine.cache_key(**{**base, "parameters": {"threshold": 0.55, "week": [3, 6], "new": 1}}) != k0
    # The dictionary order does not change the key
    assert engine.cache_key(**{**base, "parameters": {"week": [3, 6], "threshold": 0.55}}) == k0
    # A parameter that does not return to JSON (e.g. a callable) is rejected outright
    with pytest.raises(TypeError):
        engine.cache_key(**{**base, "parameters": {"f": len}})

    code = tmp_path / "code"
    for path, content in (                                    # those that do not change it
        (code / "repeat_order" / "notes.txt", b"changed\n"),
        (code / "repeat_order" / "engine.py", b"a = 1\r\n"),
        (code / "repeat_order" / "story.py", b"h = 2\n"),
        (code / "repeat_order" / "new.py", b"y = 1\n"),
        (code / "shared" / "referee.py", b"import perakende_veri.v4\n"),
    ):
        path.write_bytes(content)
        assert engine.cache_key(**base) == k0, path
    for path, content in (                                    # those that change it
        (code / "repeat_order" / "policy.py", b"from retail_analytics import extra\nk = 1\n"),
        (code / "repeat_order" / "oracle.py", b""),           # in the list, written later
        (code / "shared" / "stock.py", b"from retail_analytics import source\ns = 1\n"),
        (code / "shared" / "deep.py", b"x = 2\n"),            # policy > extra > deep
        (code / "v4" / "core" / "loop.py", b"d = 44\n"),
        (code / "glossary" / "values.tsv", b"domain\tvalue_tr\tvalue_en\n"),
    ):
        before = engine.cache_key(**base)
        path.write_bytes(content)
        assert engine.cache_key(**base) != before, path

    # v4 fingerprint: size and modification time
    before = engine.cache_key(**base)
    db.write_bytes(b"0" * 101)
    assert engine.cache_key(**base) != before
    before = engine.cache_key(**base)
    st = db.stat()
    os.utime(db, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    assert engine.cache_key(**base) != before
    before = engine.cache_key(**base)
    db.unlink()
    assert engine.cache_key(**base) != before


def test_code_sources_cover_the_real_files():
    """Real sources: the run modules, the shared closure and the glossary that relabels
    the output enter; measurement, narrative and the referee do not; the versions carry
    lightgbm and scikit-learn."""
    names = engine.code_files()
    for a in ("repeat_order/engine.py", "repeat_order/policy_info.py", "repeat_order/source.py",
              "repeat_order/policy.py", "repeat_order/allocation.py",
              "shared/source.py", "shared/stock.py", "shared/features.py", "shared/multipliers.py",
              "shared/demand.py", "shared/prepare.py", "shared/cause_tree.py", "shared/lost_sales.py",
              "v4/motor/dongu.py", "v4/politika.py",
              "glossary/columns.tsv", "glossary/values.tsv", "glossary/codes.tsv", "glossary/glossary.py"):
        assert a in names, a
    for a in ("repeat_order/story.py", "repeat_order/metrics.py", "repeat_order/paths.py",
              "repeat_order/__init__.py", "shared/referee.py", "shared/number_check.py",
              "shared/evaluate.py", "glossary/library.tsv"):
        assert a not in names, a
    versions = engine.key_content(name="a", parameters={}, demand_seed=None, operations_seed=1,
                                  scale="full", n_days=None, types={})["versions"]
    assert versions["lightgbm"] and versions["scikit-learn"] and versions["numpy"]


def _case_closure(start):
    """The repeat_order modules reached by imports from the `start` modules."""
    present = {p.stem for p in engine.PACKAGE_ROOT.glob("*.py")}
    seen, todo = set(), [m for m in start if m in present]
    while todo:
        m = todo.pop()
        if m in seen:
            continue
        seen.add(m)
        for name in engine.imports(engine.PACKAGE_ROOT / f"{m}.py", "repeat_order"):
            part = name.split(".")
            if part[0] == "repeat_order" and len(part) > 1 and part[1] in present:
                todo.append(part[1])
    return seen


def test_every_module_is_classified():
    """Every module in repeat_order/ either affects the run (RUN_MODULES) or does not
    (RUN_EXCLUDED), never both."""
    listed, excluded = set(engine.RUN_MODULES), set(engine.RUN_EXCLUDED)
    present = {p.stem for p in engine.PACKAGE_ROOT.glob("*.py")} - {"__init__"}
    assert present <= listed | excluded, f"unclassified repeat_order module: {present - listed - excluded}"
    assert not listed & excluded


def test_run_module_list_is_closed():
    """Every repeat_order module imported by the policy side (policy, allocation, oracle,
    engine) is in the list; in game's closure only RUN_EXCLUDED may be outside the list
    (measurement: if its result enters a policy it enters `parameters`)."""
    listed, excluded = set(engine.RUN_MODULES), set(engine.RUN_EXCLUDED)
    policy_side = _case_closure(("policy", "allocation", "oracle", "engine"))
    assert {"engine", "policy_info", "policy", "quantity"} <= policy_side   # the scan is not empty
    assert policy_side <= listed, policy_side - listed
    game = _case_closure(("game",))
    assert "policy" in game and game - excluded <= listed, game - excluded - listed


# ---------------------------------------------------------------------------
# Run and cache
# ---------------------------------------------------------------------------


def _same_run(a, b):
    assert sorted(a.tables) == sorted(b.tables)
    for name in a.tables:
        pd.testing.assert_frame_equal(a.tables[name], b.tables[name], obj=name)
    pd.testing.assert_frame_equal(a.truth, b.truth, obj="truth")
    assert sorted(a.logs) == sorted(b.logs)
    for name in a.logs:
        pd.testing.assert_frame_equal(a.logs[name], b.logs[name], obj=name)


class _RecordingRPT:
    """Wraps Lumoda's RPT and records every order it gives (`log_table`)."""

    def __init__(self):
        self.inner = engine.lumoda("rpt")
        self.rows = []

    def __call__(self, g):
        s = self.inner(g)
        self.rows += [(g.day, o, q) for o, q in s.items()]
        return s

    def log_table(self):
        return pd.DataFrame(self.rows, columns=["day", "option", "units"], dtype="int64")


def test_cache_second_call_does_not_run(tmp_path, monkeypatch):
    """The first call runs and writes; a second call with the same key returns the same
    run (tables, hidden truth, policy logs) without calling the engine at all. Another
    key runs again; a half-written record is not read."""
    first = engine.run(rpt=_RecordingRPT(), name="lumoda_recorded", parameters={}, cache=tmp_path, **SMALL)
    assert not first.from_cache
    assert first.meta["name"] == "lumoda_recorded" and first.meta["n_days"] == N_DAYS
    assert "rpt" in first.logs
    if sys.platform == "win32":
        assert first.meta["peak_memory_gb"] > 0
    assert len(list(tmp_path.iterdir())) == 1

    def forbidden(*a, **k):
        raise AssertionError("the cached run was run again")

    monkeypatch.setattr(engine, "_v4_simulate", forbidden)
    second = engine.run(rpt=_RecordingRPT(), name="lumoda_recorded", parameters={}, cache=tmp_path, **SMALL)
    assert second.from_cache
    _same_run(first, second)
    assert second.meta == first.meta

    # Another key (demand seed) is not in the cache: it tries to run
    with pytest.raises(AssertionError, match="again"):
        engine.run(rpt=_RecordingRPT(), name="lumoda_recorded", parameters={}, demand_seed=7,
                   cache=tmp_path, **SMALL)

    # meta.json is the last step of writing: without it the record is half-written and
    # is not read
    (folder,) = [d for d in tmp_path.iterdir() if d.is_dir()]
    (folder / "meta.json").unlink()
    with pytest.raises(AssertionError, match="again"):
        engine.run(rpt=_RecordingRPT(), name="lumoda_recorded", parameters={}, cache=tmp_path, **SMALL)


def test_broken_record_and_leftovers(tmp_path):
    """A record whose meta is complete but whose Parquet is broken or missing is deleted
    and run again; a `.writing-*` leftover older than this process is deleted, a newer
    one stays."""
    first = engine.run(name="lumoda", parameters={}, cache=tmp_path, **SMALL)
    (folder,) = [d for d in tmp_path.iterdir() if d.is_dir()]
    (folder / "table_sales.parquet").write_bytes(b"broken")
    with pytest.warns(UserWarning, match="broken"):
        second = engine.run(name="lumoda", parameters={}, cache=tmp_path, **SMALL)
    assert not second.from_cache
    _same_run(first, second)
    (folder / "truth.parquet").unlink()
    with pytest.warns(UserWarning, match="broken"):
        assert not engine.run(name="lumoda", parameters={}, cache=tmp_path, **SMALL).from_cache
    assert engine.run(name="lumoda", parameters={}, cache=tmp_path, **SMALL).from_cache

    old, new = tmp_path / "x_1.writing-1", tmp_path / "x_2.writing-2"
    old.mkdir()
    new.mkdir()
    os.utime(old, (1_000_000_000, 1_000_000_000))
    os.utime(new, (engine._PROCESS_START + 3600, engine._PROCESS_START + 3600))
    engine.run(name="lumoda", parameters={}, cache=tmp_path, **SMALL)
    assert not old.exists() and new.exists()


def test_lazy_run_record(tmp_path):
    """`lazy=True`: the big tables are not in memory, they are read from disk on demand
    (`RunRecord`); every table read and the filtered rows are the same as the full
    run's. There is no lazy run without the cache; a record with a missing Parquet is
    run again."""
    full = engine.run(rpt=_RecordingRPT(), name="lumoda_recorded", parameters={}, cache=tmp_path, **SMALL)
    k = engine.run(rpt=_RecordingRPT(), name="lumoda_recorded", parameters={}, cache=tmp_path,
                   lazy=True, **SMALL)
    assert isinstance(k, engine.RunRecord) and k.from_cache and k.meta == full.meta
    assert sorted(k.tables) == sorted(full.tables)
    for name in ("sales", "product", "purchase_order"):
        pd.testing.assert_frame_equal(k.tables[name], full.tables[name], obj=name)
    pd.testing.assert_frame_equal(k.truth, full.truth)
    pd.testing.assert_frame_equal(k.logs["rpt"], full.logs["rpt"])
    products = sorted(set(full.tables["sales"]["product_id"].astype(str)))[:7]
    for r in (k, full):
        s = r.table("sales", columns=["date", "product_id", "units"], products=products)
        assert list(s.columns) == ["date", "product_id", "units"] and len(s) > 0
        assert set(s["product_id"].astype(str)) <= set(products)
        g = r.table("truth", products=products)
        assert set(g["product_id"].astype(str)) <= set(products)
    a = k.table("sales", columns=["date", "product_id", "units"], products=products)
    b = full.table("sales", columns=["date", "product_id", "units"], products=products)
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(k.load().tables["stock"], full.tables["stock"])

    with pytest.raises(ValueError, match="lazy"):
        engine.run(name="lumoda", parameters={}, cache=None, lazy=True, **SMALL)

    (k.folder / "table_stock.parquet").unlink()
    with pytest.warns(UserWarning, match="missing"):
        again = engine.run(rpt=_RecordingRPT(), name="lumoda_recorded", parameters={}, cache=tmp_path,
                           lazy=True, **SMALL)
    assert not again.from_cache and (again.folder / "table_stock.parquet").exists()


def test_published_form_equals_publish():
    """A full run in the SMALL world: `published_form` of the relabelled movement tables
    = the relabelled `uret.yayimla` (the dirtying step exactly)."""
    from perakende_veri.v4.motor import simule_et
    from perakende_veri.v4.tablolar import hareket_tablolari
    from perakende_veri.v4.uret import yayimla

    w = engine.world("small")
    raw = simule_et(w.native)
    expected = engine._english_tables(yayimla(w.native, raw))
    new = engine.published_form(engine._english_tables(hareket_tablolari(w.native, raw)), "small")
    assert sorted(new) == sorted(expected)
    for name in expected:
        pd.testing.assert_frame_equal(new[name], expected[name], obj=name)


def _parquet_round_trip(df):
    """A Parquet round trip in memory (publishing is `to_parquet(index=False)`; the run
    tables also come back from Parquet: metadata such as a category's name drops)."""
    import io

    buffer = io.BytesIO()
    df.to_parquet(buffer, index=False)
    buffer.seek(0)
    return pd.read_parquet(buffer)


def test_run_defaults_to_lumoda_and_seed():
    """Without a policy, Lumoda: the tables are the Parquet round trip of the relabelled
    `hareket_tablolari`; the demand seed changes the demand."""
    from perakende_veri.v4.motor import simule_et
    from perakende_veri.v4.tablolar import hareket_tablolari

    w = engine.world("small")
    k = engine.run(name="lumoda", parameters={}, cache=None, **SMALL)
    raw = simule_et(w.native, gun_sayisi=N_DAYS)
    expected = engine._english_tables(hareket_tablolari(w.native, raw))
    assert sorted(k.tables) == sorted(expected)
    for name in expected:
        pd.testing.assert_frame_equal(k.tables[name], _parquet_round_trip(expected[name]), obj=name)
    b = engine.run(name="lumoda", parameters={}, demand_seed=20261010, cache=None, **SMALL)
    assert int(b.truth["demand"].sum()) != int(k.truth["demand"].sum())


def test_tables_are_english():
    """The run's tables carry the published English names: table and column names from
    the glossary, English ids and labels (no Turkish id or label survives the
    boundary)."""
    k = engine.run(name="lumoda", parameters={}, cache=None, **SMALL)
    assert {"sales", "stock", "dc_stock", "shipment", "purchase_order", "product", "store"} <= set(k.tables)
    sv = k.tables["shipment"]
    assert set(sv["source"].astype(str)) >= {"DC"} and "DEPO" not in set(sv["source"].astype(str))
    assert set(sv["type"].astype(str)) >= {"initial_allocation", "replenishment"}
    assert set(k.tables["purchase_order"]["type"].astype(str)) <= {"initial", "repeat", "continuous"}
    stores = set(k.tables["store"]["store_id"].astype(str))
    assert "ONL" in stores and all(s == "ONL" or s.startswith("S") for s in stores)
    assert set(k.tables["store"]["type"].astype(str)) <= {"Mall", "High Street", "Outlet", "Online"}
    assert list(k.truth.columns) == ["date", "store_id", "product_id", *engine.TRUTH_COLUMNS]


# ---------------------------------------------------------------------------
# Hidden truth
# ---------------------------------------------------------------------------


def test_truth_identities():
    """Cell-day identities (the referee's definition): own_sales + unmet_demand =
    demand, substituted + permanent_loss = unmet_demand; all ≥ 0; the rows are the
    cell-days with demand inside the window. The `unmet_demand > 0` subset is the
    referee's table itself; the totals agree with the raw run."""
    from perakende_veri.v4 import tablolar as v4t
    from perakende_veri.v4.motor import simule_et
    from retail_analytics import referee

    k = engine.run(name="lumoda", parameters={}, cache=None, **SMALL)
    g = k.truth
    assert list(g.columns) == ["date", "store_id", "product_id", *engine.TRUTH_COLUMNS]
    assert len(g) > 1000
    for s in engine.TRUTH_COLUMNS:
        assert g[s].dtype == np.int32 and (g[s] >= 0).all(), s
    assert (g["demand"] > 0).all()
    assert ((g["own_sales"] + g["unmet_demand"]) == g["demand"]).all()
    assert ((g["substituted"] + g["permanent_loss"]) == g["unmet_demand"]).all()
    assert g["date"].min() >= pd.Timestamp("2023-01-01")
    assert not g.duplicated(["date", "store_id", "product_id"]).any()
    assert (g["permanent_loss"] > 0).any() and (g["substituted"] > 0).any()

    w = engine.world("small")
    raw = simule_et(w.native, gun_sayisi=N_DAYS, kayit_talep=True)
    start, _ = v4t.pencere()
    assert int(g["demand"].sum()) == int(raw[RAW_DEMAND][start:].sum(dtype=np.int64))
    hl = raw[RAW_HIDDEN_LOSS]
    assert int(g["permanent_loss"].sum()) == int(hl.loc[hl["gun"] >= start, "adet"].sum())

    ref = referee.unmet_demand_table(w.native, raw)
    sub = g[g["unmet_demand"] > 0].reset_index(drop=True)
    assert list(sub.columns) == list(ref.columns)
    np.testing.assert_array_equal(sub["date"].to_numpy(), ref["date"].to_numpy())
    for s in ("store_id", "product_id"):
        np.testing.assert_array_equal(sub[s].astype(str).to_numpy(), ref[s].astype(str).to_numpy())
    for s in engine.TRUTH_COLUMNS:
        np.testing.assert_array_equal(sub[s].to_numpy(np.int64), ref[s].to_numpy(np.int64), err_msg=s)


# ---------------------------------------------------------------------------
# What the policy sees
# ---------------------------------------------------------------------------


HIDDEN_TRACES = ("hidden", "deviation", "lam", "elasticity", "capacity", "defective", "surprise",
                 "true", "truth")


def test_policy_view_small():
    """The option plan (the chain plan λ, launch → markdown and weekly), the initial buy,
    the supplier fields; no hidden field name."""
    from repeat_order.policy_info import PolicyInfo

    w = engine.world("small")
    pb = engine.policy_view(w)
    assert isinstance(pb, PolicyInfo)
    o = pb.options
    assert list(o["option_id"]) == list(w.options["option_id"])
    for s in ("season_code", "line", "launch_date", "markdown_start", "exit_date",
              "season_plan", "exit_plan", "initial_buy", "supplier_id", "origin", "repeat_order_weeks",
              "moq_per_option", "specialism", "initial_order_weeks", "cost_price", "list_price"):
        assert s in o.columns, s
    for df in (o, pb.plan_week):
        for s in df.columns:
            assert not any(trace in s for trace in HIDDEN_TRACES), s

    seasonal = w.options["seasonal"].to_numpy(dtype=bool)
    launch = w.options["launch_day"].to_numpy()
    markdown = w.options["markdown_day"].to_numpy()
    for i in np.flatnonzero(seasonal)[:25]:
        expected = w.forward_plan_option(int(launch[i]), int(markdown[i] - launch[i]))[i]
        assert o["season_plan"].iat[i] == pytest.approx(expected, rel=1e-9)
    np.testing.assert_array_equal(o["initial_buy"].to_numpy(), np.asarray(w.initial_buy))
    assert (o.loc[~seasonal, "initial_buy"] == 0).all()
    sup = w.suppliers.set_index("supplier_id")
    for s in ("repeat_order_weeks", "moq_per_option", "origin"):
        np.testing.assert_array_equal(o[s].to_numpy(), sup.loc[o["supplier_id"], s].to_numpy())

    # Weekly plan: seasonal only; the sum of the channels; the weeks run to exit
    pw = pb.plan_week
    assert set(pw["option_id"]) == set(o.loc[seasonal, "option_id"])
    assert np.allclose(pw["plan"], pw["store_plan"] + pw["online_plan"])
    total = pw.groupby("option_id")["plan"].sum()
    np.testing.assert_allclose(total.loc[o.loc[seasonal, "option_id"]].to_numpy(),
                               o.loc[seasonal, "exit_plan"].to_numpy(), rtol=1e-9)


# ---------------------------------------------------------------------------
# Real data
# ---------------------------------------------------------------------------


@pytest.mark.data
def test_initial_buy_plan_ratio():
    """Ruling R2: the published initial buy (purchase_order type='initial') per option is
    the initial buy the policy sees; initial buy ≈ plan × 0.93 (rounded up to the MOQ and
    to a multiple of 10, cut down by the supplier capacity)."""
    from repeat_order import source

    if not source.DATABASE.exists():
        pytest.skip("no v4 data")
    pb = engine.policy_view(engine.world())
    o = pb.options
    o = o[o["season_code"].isin(source.FULL_SEASONS)].set_index("option_id")
    ratio = o["initial_buy"] / o["season_plan"]
    # The base before rounding: plan × 0.93 → up to a multiple of 10 and of the MOQ
    base = np.maximum(np.ceil(o["season_plan"] * 0.93 / 10 - 1e-9) * 10, o["moq_per_option"])
    rounded = o["initial_buy"] == base
    print(f"\ninitial buy / plan: median {ratio.median():.4f}, 10% {ratio.quantile(.1):.4f}, "
          f"90% {ratio.quantile(.9):.4f}; equal to plan × 0.93 rounded "
          f"{int(rounded.sum())} / {len(o)}; at the MOQ floor {(base == o['moq_per_option']).sum()}")
    assert 0.92 <= ratio.median() <= 0.95
    assert rounded.mean() > 0.9

    con = source.connect()
    try:
        initial = con.execute(
            "select option_id, sum(units) as units from purchase_order where type = 'initial' "
            "group by 1").df()
    finally:
        con.close()
    initial = initial.set_index("option_id")["units"]
    common = o.index.intersection(initial.index)
    assert len(common) == len(o)
    np.testing.assert_array_equal(initial.loc[common].to_numpy(dtype=np.int64),
                                  o.loc[common, "initial_buy"].to_numpy(dtype=np.int64))


@pytest.mark.data
def test_current_arm_equals_the_published_tables():
    """Lumoda's policies + the default seeds through `engine.run` are the published v4:
    the run's clean tables with `published_form` (the same dirty records as publishing)
    equal each of the 18 published tables in values, types and order (against the
    English Parquet export; DuckDB row counts, Σ units, daily sales). The
    `unmet_demand > 0` subset of the hidden truth equals the referee's cache. The run is
    written to `output/runs/`."""
    from retail_analytics import referee

    from repeat_order import source

    parquet = source.DATABASE.parent / "retail"
    if not source.DATABASE.exists() or not parquet.exists():
        pytest.skip("no published v4")
    k = engine.run(name="lumoda", parameters={}, cache=engine.RUN_DIR)
    print(f"\nrun: {'from the cache' if k.from_cache else 'new'}; "
          f"{k.meta.get('total_seconds')} s; peak memory {k.meta.get('peak_memory_gb')} GB")
    tables = engine.published_form(k.tables, "full")

    published = sorted(p.stem for p in parquet.glob("*.parquet"))
    assert sorted(tables) == published
    for name in published:
        # The English export writes every string column as VARCHAR (data/relabel.py); the
        # engine keeps the generator's categoricals (the Turkish export kept them as ENUM).
        # Values and order must be equal, exactly; the string and nullable-integer dtypes
        # are the export's choice (VARCHAR, BIGINT).
        run = _parquet_round_trip(tables[name])
        run = run.assign(**{c: run[c].astype(object) for c in run.columns
                            if isinstance(run[c].dtype, pd.CategoricalDtype)})
        pd.testing.assert_frame_equal(run, pd.read_parquet(parquet / f"{name}.parquet"), obj=name,
                                      check_dtype=False, check_exact=True)

    con = source.connect()
    try:
        for name in published:
            n = con.execute(f"select count(*) from {name}").fetchone()[0]
            assert len(tables[name]) == int(n), name
        units = con.execute("select sum(units) from sales").fetchone()[0]
        db = con.execute("select date, sum(units) as units from sales group by date order by date").df()
    finally:
        con.close()
    assert int(tables["sales"]["units"].sum()) == int(units)
    new = tables["sales"].groupby("date", observed=True)["units"].sum().sort_index()
    np.testing.assert_array_equal(pd.to_datetime(db["date"]).to_numpy(), pd.to_datetime(new.index).to_numpy())
    np.testing.assert_array_equal(db["units"].to_numpy(dtype=np.int64), new.to_numpy(dtype=np.int64))

    g = k.truth
    assert ((g["own_sales"] + g["unmet_demand"]) == g["demand"]).all()
    assert ((g["substituted"] + g["permanent_loss"]) == g["unmet_demand"]).all()
    try:
        r = referee.read()
    except FileNotFoundError:
        return
    ref = r["unmet_demand"]
    sub = g[g["unmet_demand"] > 0].reset_index(drop=True)
    assert len(sub) == len(ref)
    np.testing.assert_array_equal(sub["date"].to_numpy(), ref["date"].to_numpy())
    for s in ("store_id", "product_id"):
        np.testing.assert_array_equal(sub[s].astype(str).to_numpy(), ref[s].astype(str).to_numpy())
    for s in engine.TRUTH_COLUMNS:
        np.testing.assert_array_equal(sub[s].to_numpy(), ref[s].to_numpy(), err_msg=s)
