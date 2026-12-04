"""`warehouse_to_store.engine`: the generator's only door, the recorders, the run cache, the
hidden truth, the English relabelling.

The fast tests make short runs in the SMALL world (the window starts on day 181; an
`N_DAYS`-day run puts ~80 days into the window; in that time there are initial allocation
decisions and an outlet transfer day). The equivalence with the published v4 is in
`test_equivalence.py` (marked `data`, one FULL run).

Where a test calls the generator itself (`perakende_veri.v4`), it compares through the
engine's relabelling (`engine._english_tables`, `World.native`): the generator speaks
Turkish, the case sees only the English tables. The generator's raw output keys (`talep`,
`gizli_kayip`, …) are the generator's own names, as in `engine.py`.
"""

import csv
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from warehouse_to_store import engine

N_DAYS = 260   # a short run in the SMALL world: days [0, 260), the window starts on 181
SMALL = {"scale": "small", "n_days": N_DAYS}

# The generator's raw output keys (Turkish, as the generator speaks; see engine.py)
RAW_DEMAND, RAW_HIDDEN_LOSS = "talep", "gizli_kayip"

LIBRARY = Path(engine.CODE_ROOTS["glossary"]) / "library.tsv"


# ---------------------------------------------------------------------------
# The engine's own names against the glossary
# ---------------------------------------------------------------------------


def _library_rows(kind: str) -> dict[str, dict[str, str]]:
    """The `kind` rows of glossary/library.tsv, grouped by their note (note → {Turkish
    name: English name})."""
    rows: dict[str, dict[str, str]] = {}
    with open(LIBRARY, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["kind"] == kind:
                rows.setdefault(r["note"], {})[r["name_tr"]] = r["name_en"]
    return rows


def test_engine_fields_match_the_glossary():
    """A name is decided once, in the glossary: every engine field dictionary shared with
    the RPT case equals the `rpt_engine` rows recorded for it; the outlet transfer fields
    and the recorder's log entry equal the `wts_engine` rows."""
    rows = _library_rows("rpt_engine")
    assert engine.WORLD_FIELDS == rows["world field"]
    assert engine.OPTION_FIELDS == rows["world option field"]
    assert engine.CALENDAR_FIELDS == rows["world calendar field"]
    assert engine.VIEW_FIELDS == rows["decision-morning view field"]
    assert engine.ORDER_FIELDS == rows["open-order field"]
    hooks = {tr: en for en, tr in engine.HOOKS.items() if tr != en}
    assert hooks == rows["engine policy hook"]
    own = _library_rows("wts_engine")
    assert engine.TRANSFER_FIELDS == own["outlet transfer request field (store row; -1 the DC)"] | own[
        "outlet transfer request field"]
    entry = own["recorder log entry"] | own["recorder log entry and log table column"]
    assert set(entry.values()) == {"day", "args", "output"}
    assert own["a run's hidden-truth table"] == {"gercek": engine.TRUTH}
    assert own["run flag and meta key: Lumoda's initial allocation and outlet transfer recorded"] == {
        "kaydedici": "record"}
    assert set(engine.RECORDED) <= set(engine.HOOKS)


# ---------------------------------------------------------------------------
# Cache key
# ---------------------------------------------------------------------------


def _source_tree(root):
    """A temporary tree mimicking the four source roots. warehouse_to_store: modules in
    the list (engine, policy) and outside it (metrics); shared: those reached from the
    seed (source, stock) and from the case's imports (extra > deep), the unreachable
    referee; glossary: the files that relabel the output."""
    v = root / engine.PACKAGE_NAME
    v.mkdir(parents=True)
    (v / "engine.py").write_bytes(b"a = 1\n")
    (v / "policy.py").write_bytes(b"from retail_analytics import extra\n")
    (v / "metrics.py").write_bytes(b"h = 1\n")
    (v / "notes.txt").write_bytes(b"not a py file\n")
    s = root / "shared"
    s.mkdir()
    (s / "source.py").write_bytes(b"c = 3\n")
    (s / "stock.py").write_bytes(b"from retail_analytics import source\n")
    (s / "extra.py").write_bytes(b"def f():\n    from retail_analytics.deep import x\n")
    (s / "deep.py").write_bytes(b"x = 1\n")
    (s / "referee.py").write_bytes(b"import perakende_veri\n")
    (root / "v4" / "motor").mkdir(parents=True)
    (root / "v4" / "motor" / "dongu.py").write_bytes(b"d = 4\n")
    g = root / "glossary"
    g.mkdir()
    for name in engine.GLOSSARY_FILES:
        (g / name).write_bytes(b"name_tr\tname_en\n")
    return {engine.PACKAGE_NAME: v, "shared": s, "v4": root / "v4", "glossary": g}


def test_cache_key_is_sensitive(tmp_path, monkeypatch):
    """Every component of the key changes the key: name, parameters, the two seeds, the
    initial buy ratio, the record flag, scale, number of days, policy type and identity,
    every source that affects the run (the case list, the shared closure, v4, the
    glossary), the fingerprint of the v4 file. Those that do not: the order of the
    parameter dictionary, line ends (CRLF/LF), a non-`.py` file, a case module outside the
    run (metrics; a new module not in the list), a module outside the shared closure
    (referee)."""
    monkeypatch.setattr(engine, "CODE_ROOTS", _source_tree(tmp_path / "code"))
    db = tmp_path / "v4.duckdb"
    db.write_bytes(b"0" * 100)
    monkeypatch.setattr(engine, "DATA_PATH", db)

    base = dict(name="arm", parameters={"threshold": 0.55, "week": [3, 6]}, initial_buy_ratio=1.0,
                record=True, demand_seed=None, operations_seed=engine.SEED, scale="full",
                n_days=None, types={})
    k0 = engine.cache_key(**base)
    assert k0 == engine.cache_key(**base)
    assert sorted(engine.code_files()) == [
        *(f"glossary/{n}" for n in sorted((*engine.GLOSSARY_FILES, "glossary.py"))),
        "shared/deep.py", "shared/extra.py", "shared/source.py", "shared/stock.py",
        "v4/motor/dongu.py", "warehouse_to_store/engine.py", "warehouse_to_store/policy.py"]

    changed = {
        "name": "other_arm",
        "parameters": {"threshold": 0.56, "week": [3, 6]},
        "initial_buy_ratio": 0.7,
        "record": False,
        "demand_seed": 20261010,
        "operations_seed": engine.SEED + 1,
        "scale": "small",
        "n_days": 100,
        "types": {"replenishment": "warehouse_to_store.policy.RuleArm"},
        "policies": {"replenishment": {"parameters": {"cap": 0.6}}},
    }
    for field_, value in changed.items():
        assert engine.cache_key(**{**base, field_: value}) != k0, field_
    assert engine.cache_key(**{**base, "parameters": {"threshold": 0.55, "week": [3, 6], "new": 1}}) != k0
    # The dictionary order does not change the key; 1 and 1.0 are the same ratio
    assert engine.cache_key(**{**base, "parameters": {"week": [3, 6], "threshold": 0.55}}) == k0
    assert engine.cache_key(**{**base, "initial_buy_ratio": 1}) == k0
    # A parameter that does not return to JSON (e.g. a callable) is rejected outright
    with pytest.raises(TypeError):
        engine.cache_key(**{**base, "parameters": {"f": len}})

    code = tmp_path / "code"
    pkg = code / engine.PACKAGE_NAME
    for path, content in (                                    # those that do not change it
        (pkg / "notes.txt", b"changed\n"),
        (pkg / "engine.py", b"a = 1\r\n"),
        (pkg / "metrics.py", b"h = 2\n"),
        (pkg / "new.py", b"y = 1\n"),
        (code / "shared" / "referee.py", b"import perakende_veri.v4\n"),
    ):
        path.write_bytes(content)
        assert engine.cache_key(**base) == k0, path
    for path, content in (                                    # those that change it
        (pkg / "policy.py", b"from retail_analytics import extra\nk = 1\n"),
        (pkg / "ledger.py", b""),                             # in the list, written later
        (code / "shared" / "stock.py", b"from retail_analytics import source\ns = 1\n"),
        (code / "shared" / "deep.py", b"x = 2\n"),            # policy > extra > deep
        (code / "v4" / "motor" / "dongu.py", b"d = 44\n"),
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
    """Real sources: the run modules, the shared closure and the glossary that relabels the
    output enter; measurement, calibration and the referee do not; the versions carry
    lightgbm and scikit-learn."""
    names = engine.code_files()
    for a in ("warehouse_to_store/engine.py", "warehouse_to_store/source.py",
              "warehouse_to_store/constants.py", "warehouse_to_store/ordering.py",
              "shared/source.py", "shared/stock.py", "shared/features.py", "shared/multipliers.py",
              "shared/demand.py", "shared/prepare.py", "v4/motor/dongu.py", "v4/politika.py",
              "glossary/columns.tsv", "glossary/values.tsv", "glossary/codes.tsv", "glossary/glossary.py"):
        assert a in names, a
    for a in ("warehouse_to_store/metrics.py", "warehouse_to_store/calibration.py",
              "warehouse_to_store/__init__.py", "shared/referee.py", "shared/number_check.py",
              "glossary/library.tsv"):
        assert a not in names, a
    versions = engine.key_content(name="a", parameters={}, initial_buy_ratio=1.0, record=True,
                                  demand_seed=None, operations_seed=1, scale="full", n_days=None,
                                  types={})["versions"]
    assert versions["lightgbm"] and versions["scikit-learn"] and versions["numpy"]


def _case_closure(start):
    """The case modules reached by imports from the `start` modules."""
    present = {p.stem for p in engine.PACKAGE_ROOT.glob("*.py")}
    seen, todo = set(), [m for m in start if m in present]
    while todo:
        m = todo.pop()
        if m in seen:
            continue
        seen.add(m)
        for name in engine.imports(engine.PACKAGE_ROOT / f"{m}.py", engine.PACKAGE_NAME):
            part = name.split(".")
            if part[0] == engine.PACKAGE_NAME and len(part) > 1 and part[1] in present:
                todo.append(part[1])
    return seen


def test_every_module_is_in_one_list():
    """Every module in warehouse_to_store/ either affects the run (RUN_MODULES) or does not
    (RUN_EXCLUDED), never both. The calibration is outside the run (Ruling R5: its result
    enters through `parameters`). Every case module the run side (engine, policy,
    allocation, ledger) imports is in the list."""
    listed, excluded = set(engine.RUN_MODULES), set(engine.RUN_EXCLUDED)
    assert not listed & excluded
    assert "calibration" in excluded and "calibration" not in listed
    present = {p.stem for p in engine.PACKAGE_ROOT.glob("*.py")} - {"__init__"}
    assert {"engine", "source", "constants"} <= present        # the scan is not empty
    assert present <= listed | excluded, f"unclassified module: {present - listed - excluded}"
    run_side = _case_closure(("engine", "policy", "allocation", "ledger"))
    assert {"engine", "policy", "ordering"} <= run_side
    assert run_side <= listed, run_side - listed


# ---------------------------------------------------------------------------
# Recorder
# ---------------------------------------------------------------------------


class _V:
    def __init__(self, day):
        self.day = day


def test_recorder_calls_unchanged_and_copies():
    """The recorder calls what it wraps unchanged and returns the same object; the log
    (R3: `{"day", "args", "output"}`) gets a copy of the output: the log does not change
    even if the returned array changes later."""
    def initial(v, o):
        return np.array([0, 2, 0, 1], dtype=np.int64) * (o + 1)

    r = engine.Recorder(initial)
    out = r(_V(5), np.int64(3))
    np.testing.assert_array_equal(out, [0, 8, 0, 4])
    out[1] = 99                                 # even if the engine changes the output later
    r(_V(12), 0)
    assert [e["day"] for e in r.log] == [5, 12]
    assert r.log[0]["args"] == (3,) and type(r.log[0]["args"][0]) is int
    np.testing.assert_array_equal(r.log[0]["output"], [0, 8, 0, 4])
    assert r.base is initial

    t = r.log_table()
    assert list(t.columns) == ["day", "arg0", "index", "value"]
    assert t.to_dict("list") == {"day": [5, 5, 12, 12], "arg0": [3, 3, 0, 0],
                                 "index": [1, 3, 1, 3], "value": [8, 4, 2, 1]}
    assert all(t[c].dtype == np.int64 for c in t.columns)


def test_recorder_transfers_and_array_argument():
    """An output with array fields such as `Transfers` goes row by row; an array argument
    (the outlet transfer's `os`) stays in the log, not in the table. An empty log gives an
    empty table with a `day` column."""
    def outlet(v, os):
        n = len(os)
        return engine.Transfers(np.full(n, -1), np.arange(n) + 10, np.asarray(os) * 2, np.full(n, 3))

    r = engine.Recorder(outlet)
    assert list(r.log_table().columns) == ["day"] and len(r.log_table()) == 0
    os_ = np.array([4, 7])
    r(_V(30), os_)
    os_[0] = 0
    np.testing.assert_array_equal(r.log[0]["args"][0], [4, 7])
    t = r.log_table()
    assert list(t.columns) == ["day", "source", "destination", "sku", "units"]
    assert t.to_dict("list") == {"day": [30, 30], "source": [-1, -1], "destination": [10, 11],
                                 "sku": [8, 14], "units": [3, 3]}


def test_recorder_carries_the_identity_and_methods_of_what_it_wraps():
    """A recorder the case gives (Ruling R4) carries the type and identity of the policy it
    wraps into the key through `base`; `needs_history` and `attach` pass through to the
    wrapped policy."""
    class Arm:
        needs_history = True

        def __init__(self, cap):
            self.cap = cap
            self.attached = None

        def __call__(self, v):
            return np.zeros(3, dtype=np.int64)

        def parameters(self):
            return {"cap": self.cap}

        def attach(self, recorders):
            self.attached = recorders

    a, b = engine.Recorder(Arm(0.6)), engine.Recorder(Arm(1.6))
    assert engine.policy_identity(a) != engine.policy_identity(b)
    assert engine.policy_identity(a)["base_policy"]["class_name"].endswith("Arm")
    assert a.needs_history and not engine.Recorder(lambda v: 0).needs_history
    d = {"initial_allocation": object()}
    a.attach(d)
    assert a.base.attached is d
    engine.Recorder(lambda v: 0).attach(d)          # silent if what it wraps has no method


def test_transfers_cross_the_boundary_field_by_field():
    """Lumoda's outlet transfer rule returns the generator's `Transferler`; the English
    policy sees `Transfers` with the same arrays, and the hook gives the engine its own
    type back with the same arrays."""
    from perakende_veri.v4.politika import Transferler

    native = Transferler(np.array([1]), np.array([-1]), np.array([5]), np.array([2]))
    en = engine._to_english(native)
    assert isinstance(en, engine.Transfers)
    assert en.source is native.kaynak and en.destination is native.hedef
    assert en.sku is native.sku and en.units is native.adet
    back = engine._to_native(en)
    assert isinstance(back, Transferler) and back.kaynak is native.kaynak and back.adet is native.adet
    x = np.arange(3)
    assert engine._to_english(x) is x and engine._to_native(x) is x


# ---------------------------------------------------------------------------
# World
# ---------------------------------------------------------------------------


def test_world_buy_ratio_in_the_key():
    """`world(scale, initial_buy_ratio)` is cached in process; the ratio is in the key and
    changes only AW25's initial buy."""
    w1, w07 = engine.world("small"), engine.world("small", 0.7)
    assert engine.world("small", 1.0) is w1 and engine.world("small", 0.7) is w07
    diff = np.asarray(w1.initial_buy) != np.asarray(w07.initial_buy)
    assert diff.any()
    assert set(w1.options.loc[diff, "season_code"]) == {"AW25"}
    assert (np.asarray(w07.initial_buy)[diff] < np.asarray(w1.initial_buy)[diff]).all()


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


def _recorded_lumoda():
    return engine.Recorder(engine.lumoda("replenishment"))


def test_recorder_does_not_change_output():
    """`record=True` (the default; the initial allocation and the outlet transfer through
    recorders wrapping Lumoda) and `record=False` runs have identical tables and hidden
    truth; only the first has logs. The logs are not empty: the short run has initial
    allocation decisions and an outlet transfer day."""
    a = engine.run(name="lumoda", parameters={}, cache=None, **SMALL)
    b = engine.run(name="lumoda", parameters={}, cache=None, record=False, **SMALL)
    assert sorted(a.tables) == sorted(b.tables)
    for name in a.tables:
        pd.testing.assert_frame_equal(a.tables[name], b.tables[name], obj=name)
    pd.testing.assert_frame_equal(a.truth, b.truth, obj="truth")
    assert sorted(a.logs) == ["initial_allocation", "outlet_transfer"] and b.logs == {}
    initial = a.logs["initial_allocation"]
    assert list(initial.columns) == ["day", "arg0", "index", "value"] and len(initial) > 0
    assert len(a.logs["outlet_transfer"]) > 0
    # Every initial allocation shipment's option carries a pack decision in the log
    w = engine.world("small")
    s = a.tables["shipment"]
    s = s[s["type"].astype(str) == "initial_allocation"]
    assert len(s) > 0
    shipped = set(s["product_id"].astype(str).map(w.products.set_index("product_id")["option_id"]))
    decided = set(w.options["option_id"].to_numpy()[initial.loc[initial["value"] > 0, "arg0"].to_numpy()])
    assert shipped <= decided
    assert a.meta["record"] is True and b.meta["record"] is False
    assert a.meta["key"] != b.meta["key"]


def test_attach_gives_the_live_log():
    """`run` gives the same recorder objects to the replenishment policy with
    `attach(recorders)`: the policy sees the log grow live during the run; the run's log
    tables are those objects'."""
    class Watcher:
        def __init__(self):
            self.rec = None
            self.sizes = []

        def attach(self, recorders):
            self.rec = recorders

        def __call__(self, v):
            self.sizes.append((v.day, len(self.rec["initial_allocation"].log),
                               len(self.rec["outlet_transfer"].log)))
            return engine.lumoda("replenishment")(v)

    p = Watcher()
    k = engine.run(p, name="watcher", parameters={}, cache=None, **SMALL)
    assert set(p.rec) == {"initial_allocation", "outlet_transfer"}
    assert all(isinstance(v, engine.Recorder) for v in p.rec.values())
    initial = [b for _, b, _ in p.sizes]
    assert initial == sorted(initial) and initial[0] < initial[-1]   # growing live
    assert p.sizes[-1][2] > 0
    pd.testing.assert_frame_equal(k.logs["initial_allocation"], p.rec["initial_allocation"].log_table(),
                                  check_dtype=False)
    # Not attached with record=False
    q = Watcher()
    q.rec = {"initial_allocation": engine.Recorder(None), "outlet_transfer": engine.Recorder(None)}
    before = q.rec
    engine.run(q, name="watcher", parameters={}, cache=None, record=False, **SMALL)
    assert q.rec is before


def test_cache_second_call_does_not_run(tmp_path, monkeypatch):
    """The first call runs and writes; a second call with the same key returns the same
    run (tables, hidden truth, recorder logs) without calling the engine at all. Another
    key (demand seed, buy ratio, record flag) runs again; a half-written record is not
    read."""
    first = engine.run(_recorded_lumoda(), name="lumoda_recorded", parameters={}, cache=tmp_path, **SMALL)
    assert not first.from_cache
    assert first.meta["name"] == "lumoda_recorded" and first.meta["n_days"] == N_DAYS
    assert first.meta["initial_buy_ratio"] == 1.0
    assert sorted(first.logs) == ["initial_allocation", "outlet_transfer", "replenishment"]
    assert len(first.logs["replenishment"]) > 0
    assert first.meta["types"] == {"replenishment": "warehouse_to_store.engine.Recorder"}
    assert first.meta["policies"]["replenishment"]["base_policy"]["class_name"].endswith("lumoda_replenishment")
    if sys.platform == "win32":
        assert first.meta["peak_memory_gb"] > 0
    assert len(list(tmp_path.iterdir())) == 1

    def forbidden(*a, **k):
        raise AssertionError("the cached run was run again")

    monkeypatch.setattr(engine, "_v4_simulate", forbidden)
    second = engine.run(_recorded_lumoda(), name="lumoda_recorded", parameters={}, cache=tmp_path, **SMALL)
    assert second.from_cache
    _same_run(first, second)
    assert second.meta == first.meta

    for extra in ({"demand_seed": 7}, {"initial_buy_ratio": 0.7}, {"record": False}):
        with pytest.raises(AssertionError, match="again"):
            engine.run(_recorded_lumoda(), name="lumoda_recorded", parameters={}, cache=tmp_path,
                       **extra, **SMALL)

    # meta.json is the last step of writing: without it the record is half-written and is
    # not read
    (folder,) = [d for d in tmp_path.iterdir() if d.is_dir()]
    (folder / "meta.json").unlink()
    with pytest.raises(AssertionError, match="again"):
        engine.run(_recorded_lumoda(), name="lumoda_recorded", parameters={}, cache=tmp_path, **SMALL)


def test_broken_record_and_leftovers(tmp_path):
    """A record whose meta is complete but whose Parquet is broken or missing is deleted
    and run again; a `.writing-*` leftover older than this process is deleted, a newer one
    stays."""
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
    (`RunRecord`); every table read and the filtered rows are the same as the full run's.
    There is no lazy run without the cache; a record with a missing Parquet is run
    again."""
    full = engine.run(_recorded_lumoda(), name="lumoda_recorded", parameters={}, cache=tmp_path, **SMALL)
    k = engine.run(_recorded_lumoda(), name="lumoda_recorded", parameters={}, cache=tmp_path,
                   lazy=True, **SMALL)
    assert isinstance(k, engine.RunRecord) and k.from_cache and k.meta == full.meta
    assert sorted(k.tables) == sorted(full.tables)
    for name in ("sales", "product", "shipment"):
        pd.testing.assert_frame_equal(k.tables[name], full.tables[name], obj=name)
    pd.testing.assert_frame_equal(k.truth, full.truth)
    for name in full.logs:
        pd.testing.assert_frame_equal(k.logs[name], full.logs[name], obj=name)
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
        again = engine.run(_recorded_lumoda(), name="lumoda_recorded", parameters={}, cache=tmp_path,
                           lazy=True, **SMALL)
    assert not again.from_cache and (again.folder / "table_stock.parquet").exists()


def test_run_input_checks():
    for bad in (0.0, -0.5, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="buy ratio"):
            engine.run(name="lumoda", parameters={}, cache=None, initial_buy_ratio=bad, **SMALL)
    with pytest.raises(ValueError, match="file name"):
        engine.run(name="bad name", parameters={}, cache=None, **SMALL)
    with pytest.raises(ValueError, match="scale"):
        engine.run(name="lumoda", parameters={}, cache=None, scale="medium", n_days=N_DAYS)


def test_published_form_equals_publish():
    """A full run in the SMALL world: `published_form` of the relabelled movement tables =
    the relabelled `uret.yayimla` (the dirtying step exactly)."""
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
    """A Parquet round trip in memory (the run tables also come back from Parquet)."""
    import io

    buffer = io.BytesIO()
    df.to_parquet(buffer, index=False)
    buffer.seek(0)
    return pd.read_parquet(buffer)


def test_run_defaults_to_lumoda_and_seed():
    """Without a policy, Lumoda: the tables are the Parquet round trip of the relabelled
    `hareket_tablolari` (the recorders do not change the output); the demand seed changes
    the demand."""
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
    stores = set(k.tables["store"]["store_id"].astype(str))
    assert "ONL" in stores and all(s == "ONL" or s.startswith("S") for s in stores)
    assert set(k.tables["store"]["type"].astype(str)) <= {"Mall", "High Street", "Outlet", "Online"}
    assert list(k.truth.columns) == ["date", "store_id", "product_id", *engine.TRUTH_COLUMNS]


# ---------------------------------------------------------------------------
# Hidden truth
# ---------------------------------------------------------------------------


def test_truth_identities():
    """Cell-day identities (the referee's definition): own_sales + unmet_demand = demand,
    substituted + permanent_loss = unmet_demand; all ≥ 0; the rows are the cell-days with
    demand inside the window. The `unmet_demand > 0` subset is the referee's table itself;
    the totals agree with the raw run."""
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
