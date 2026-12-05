"""`initial_allocation.engine`: the generator's only door, the recorders, the schedule, the
clip table, the run cache, the hidden truth, the English relabelling.

The fast tests make short runs in the SMALL world (the window starts on day 181; an
`N_DAYS`-day run puts ~120 days into the window; in that time there are SS23's first
wave's initial allocation, RPT decisions and markdown steps). The equivalence with the
published v4 is in `test_equivalence.py` (marked `data`, one FULL run).

Where a test calls the generator itself (`perakende_veri.v4`), it compares through the
engine's relabelling (`engine._english_tables`, `World.native`): the generator speaks
Turkish, the case sees only the English tables. The generator's raw output keys (`talep`,
`gizli_kayip`, `siparis`, `fiyat`, …) and their fields are the generator's own names, as in
`engine.py`.
"""

import csv
import os
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from initial_allocation import engine

N_DAYS = 300   # a short run in the SMALL world: days [0, 300), the window starts on 181
SMALL = {"scale": "small", "n_days": N_DAYS}
HOOKS = ("initial_allocation", "replenishment", "rpt", "markdown")

# The generator's raw output keys and fields (Turkish, as the generator speaks; see engine.py)
RAW_DEMAND, RAW_HIDDEN_LOSS, RAW_ORDERS, RAW_PRICE = "talep", "gizli_kayip", "siparis", "fiyat"

LIBRARY = Path(engine.CODE_ROOTS["glossary"]) / "library.tsv"


@pytest.fixture(scope="module")
def lumoda_small():
    """The default Lumoda run (SMALL, `N_DAYS` days, no cache); once per module."""
    return engine.run(name="lumoda", parameters={}, cache=None, **SMALL)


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


def _library_names(kind: str) -> dict[str, str]:
    """The `kind` rows of glossary/library.tsv as {Turkish name: English name}."""
    return {tr: en for rows in _library_rows(kind).values() for tr, en in rows.items()}


def test_engine_fields_match_the_glossary():
    """A name is decided once, in the glossary: every engine field dictionary shared with
    the RPT and warehouse-to-store cases equals the rows recorded for it; this case's own
    log-table columns, schedule field and clip-table columns equal the `ia_*` rows."""
    rows = _library_rows("rpt_engine")
    assert engine.WORLD_FIELDS == rows["world field"]
    assert engine.OPTION_FIELDS == rows["world option field"]
    assert engine.CALENDAR_FIELDS == rows["world calendar field"]
    assert engine.VIEW_FIELDS == rows["decision-morning view field"]
    assert engine.ORDER_FIELDS == rows["open-order field"]
    hooks = {tr: en for en, tr in engine.HOOKS.items() if tr != en}
    assert hooks == rows["engine policy hook"]
    wts = _library_names("wts_engine")
    assert {wts[k] for k in ("gun", "args", "cikti")} == {"day", "args", "output"}
    assert (wts["indis"], wts["deger"], wts["gercek"]) == ("index", "value", engine.TRUTH)
    own = _library_names("ia_engine")
    assert (own["sutun"], own["alt"], own["option_sayisi"]) == ("column", "sub", "option_count")
    assert set(engine.HOOK_NAMES) <= set(engine.HOOKS) and set(engine.RECORDED) <= set(engine.HOOK_NAMES)
    columns = _library_names("ia_column")
    assert engine.CLIP_COLUMNS[2:] == [columns["istenen_paket"], columns["giden_paket"]]


# ---------------------------------------------------------------------------
# Cache key
# ---------------------------------------------------------------------------


def _source_tree(root):
    """A temporary tree mimicking the four source roots. initial_allocation: modules in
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
    """Every component of the key changes the key: name, parameters, the two seeds, scale,
    number of days, the type and identity of each of the four policy hooks, every source
    that affects the run (the case list, the shared closure, v4, the glossary), the
    fingerprint of the v4 file, the library versions. Those that do not: the order of the
    parameter dictionary, line ends (CRLF/LF), a non-`.py` file, a case module outside the
    run (metrics; a new module not in the list), a module outside the shared closure
    (referee)."""
    monkeypatch.setattr(engine, "CODE_ROOTS", _source_tree(tmp_path / "code"))
    db = tmp_path / "v4.duckdb"
    db.write_bytes(b"0" * 100)
    monkeypatch.setattr(engine, "DATA_PATH", db)

    base = dict(name="arm", parameters={"hold": 0.3, "week": [3, 6]}, demand_seed=None,
                operations_seed=engine.SEED, scale="full", n_days=None, types={})
    k0 = engine.cache_key(**base)
    assert k0 == engine.cache_key(**base)
    assert sorted(engine.code_files()) == [
        *(f"glossary/{n}" for n in sorted((*engine.GLOSSARY_FILES, "glossary.py"))),
        "initial_allocation/engine.py", "initial_allocation/policy.py",
        "shared/deep.py", "shared/extra.py", "shared/source.py", "shared/stock.py",
        "v4/motor/dongu.py"]

    changed = {
        "name": "other_arm",
        "parameters": {"hold": 0.15, "week": [3, 6]},
        "demand_seed": 20261019,
        "operations_seed": engine.SEED + 1,
        "scale": "small",
        "n_days": 100,
    }
    for field_, value in changed.items():
        assert engine.cache_key(**{**base, field_: value}) != k0, field_
    # Each hook's type and identity separately; the same type in another hook, another key
    keys = {k0}
    for hook in HOOKS:
        typed = {**base, "types": {hook: "initial_allocation.policy.Arm"}}
        ident = {**typed, "policies": {hook: {"parameters": {"hold": 0.3}}}}
        ident2 = {**typed, "policies": {hook: {"parameters": {"hold": 0.45}}}}
        for fields in (typed, ident, ident2):
            k = engine.cache_key(**fields)
            assert k not in keys, (hook, fields)
            keys.add(k)
    new = {"hold": 0.3, "week": [3, 6], "new": 1}
    assert engine.cache_key(**{**base, "parameters": new}) != k0
    # The dictionary order does not change the key; an empty policy identity does not
    # enter the content
    assert engine.cache_key(**{**base, "parameters": {"week": [3, 6], "hold": 0.3}}) == k0
    assert engine.cache_key(**{**base, "policies": {}}) == k0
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
        (pkg / "apportion.py", b""),                          # in the list, written later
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

    # Library versions (duckdb included)
    before = engine.cache_key(**base)
    real_version = engine._version
    monkeypatch.setattr(engine, "_version", lambda p: "0.0.0" if p == "duckdb" else real_version(p))
    assert engine.cache_key(**base) != before


def test_code_sources_cover_the_real_files():
    """Real sources: the run modules, the shared closure and the glossary that relabels the
    output enter; measurement, calibration and the referee do not; the versions carry
    lightgbm, scikit-learn and duckdb."""
    names = engine.code_files()
    for a in ("initial_allocation/engine.py", "initial_allocation/source.py",
              "initial_allocation/constants.py", "initial_allocation/ordering.py",
              "shared/source.py", "shared/stock.py", "v4/motor/dongu.py", "v4/politika.py",
              "glossary/columns.tsv", "glossary/values.tsv", "glossary/glossary.py"):
        assert a in names, a
    for a in ("initial_allocation/__init__.py", "initial_allocation/metrics.py",
              "shared/referee.py", "shared/number_check.py", "glossary/library.tsv"):
        assert a not in names, a
    versions = engine.key_content(name="a", parameters={}, demand_seed=None, operations_seed=1,
                                  scale="full", n_days=None, types={})["versions"]
    assert versions["lightgbm"] and versions["scikit-learn"] and versions["numpy"] and versions["duckdb"]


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
    """Every module in initial_allocation/ either affects the run (RUN_MODULES) or does not
    (RUN_EXCLUDED), never both. The calibration is outside the run (its result enters
    through `parameters`). Every case module the run side (the engine and the policy
    chain) imports is in the list."""
    listed, excluded = set(engine.RUN_MODULES), set(engine.RUN_EXCLUDED)
    assert listed == {"engine", "constants", "source", "learning", "lookalike", "forecast",
                      "apportion", "policy", "ordering"}
    assert excluded == {"metrics", "game", "paths", "story", "scenarios", "calibration"}
    assert not listed & excluded
    present = {p.stem for p in engine.PACKAGE_ROOT.glob("*.py")} - {"__init__"}
    assert {"engine", "source", "constants"} <= present        # the scan is not empty
    assert present <= listed | excluded, f"unclassified module: {present - listed - excluded}"
    run_side = _case_closure(("engine", "policy", "apportion", "forecast", "lookalike", "learning"))
    assert {"engine", "ordering"} <= run_side
    assert run_side <= listed, run_side - listed


# ---------------------------------------------------------------------------
# Recorder
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Transfer:
    source: np.ndarray
    destination: np.ndarray
    sku: np.ndarray
    units: np.ndarray


class _V:
    def __init__(self, day):
        self.day = day


def test_recorder_calls_unchanged_and_copies():
    """The recorder calls what it wraps unchanged and returns the same object; the log
    (`{"day", "args", "output"}`) gets a copy of the output: the log does not change even
    if the returned array changes later."""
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


def test_recorder_transfer_and_array_argument():
    """An output with array fields such as transfers goes row by row; an array argument
    stays in the log, not in the table. An empty log gives an empty table with a `day`
    column."""
    def outlet(v, os):
        n = len(os)
        return _Transfer(np.full(n, -1), np.arange(n) + 10, np.asarray(os) * 2, np.full(n, 3))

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


def test_recorder_rpt_dict_and_markdown_matrix():
    """An RPT output (a dict, option → units or a SKU array) goes one option per row
    (`index`, `value`; a SKU array in `sub` order); a markdown output ([O, 3] rate) its
    non-zero elements (`index`, `column`, `value` float). An empty dict and a zero matrix
    give no rows; they stay in the log."""
    answers = iter([{3: 40, 1: 20}, {}, {2: 10}])
    r = engine.Recorder(lambda v: next(answers))
    for d in (7, 14, 21):
        r(_V(d))
    assert len(r.log) == 3 and r.log[1]["output"] == {}
    t = r.log_table()
    assert list(t.columns) == ["day", "index", "value"]
    assert t.to_dict("list") == {"day": [7, 7, 21], "index": [3, 1, 2], "value": [40, 20, 10]}
    assert all(t[c].dtype == np.int64 for c in t.columns)

    arrays = engine.Recorder(lambda v: {4: np.array([1, 0, 2]), 6: 5})
    arrays(_V(7))
    assert arrays.log_table().to_dict("list") == {
        "day": [7, 7, 7, 7], "index": [4, 4, 4, 6], "sub": [0, 1, 2, -1], "value": [1, 0, 2, 5]}

    rates = iter([np.zeros((4, 3)), np.array([[0, 0, 0], [0.2, 0, 0.2], [0, 0.5, 0], [0, 0, 0]])])
    m = engine.Recorder(lambda v: next(rates))
    m(_V(7))
    m(_V(14))
    t = m.log_table()
    assert list(t.columns) == ["day", "index", "column", "value"]
    assert t.to_dict("list") == {"day": [14, 14, 14], "index": [1, 1, 2], "column": [0, 2, 1],
                                 "value": [0.2, 0.2, 0.5]}
    assert t["value"].dtype == np.float64 and t["index"].dtype == np.int64


def test_recorder_carries_the_identity_and_methods_of_what_it_wraps():
    """A recorder the case gives carries the type and identity of the policy it wraps into
    the key through `base`; `needs_history` and `attach` pass through to the wrapped
    policy."""
    class Arm:
        needs_history = True

        def __init__(self, hold):
            self.hold = hold
            self.attached = None

        def __call__(self, v, o):
            return np.zeros(3, dtype=np.int64)

        def parameters(self):
            return {"hold": self.hold}

        def attach(self, recorders):
            self.attached = recorders

    a, b = engine.Recorder(Arm(0.15)), engine.Recorder(Arm(0.30))
    assert engine.policy_identity(a) != engine.policy_identity(b)
    assert engine.policy_identity(a)["base_policy"]["class_name"].endswith("Arm")
    assert a.needs_history and not engine.Recorder(lambda v: 0).needs_history
    d = {"rpt": object()}
    a.attach(d)
    assert a.base.attached is d
    engine.Recorder(lambda v: 0).attach(d)          # silent if what it wraps has no method


# ---------------------------------------------------------------------------
# World, Lumoda
# ---------------------------------------------------------------------------


def test_world_cached_and_lumoda():
    """`world(scale)` is cached in process; `lumoda(name)` is v4's Lumoda policy (behind
    the English view)."""
    from perakende_veri.v4 import politika as v4p

    assert engine.world("small") is engine.world("small")
    with pytest.raises(ValueError, match="scale"):
        engine.world("medium")
    assert engine.lumoda("initial_allocation").native is v4p.lumoda_ilk_dagitim
    assert engine.lumoda("rpt").native is v4p.lumoda_rpt
    assert engine.lumoda("markdown").native is v4p.lumoda_markdown
    with pytest.raises(ValueError, match="Lumoda"):
        engine.lumoda("none")
    assert engine.RECORDED == ("initial_allocation", "rpt", "markdown")


# ---------------------------------------------------------------------------
# Run and recorders
# ---------------------------------------------------------------------------


def _parquet_round_trip(df):
    """A Parquet round trip in memory (the run tables also come back from Parquet)."""
    import io

    buffer = io.BytesIO()
    df.to_parquet(buffer, index=False)
    buffer.seek(0)
    return pd.read_parquet(buffer)


def _same_run(a, b, logs=True):
    assert sorted(a.tables) == sorted(b.tables)
    for name in a.tables:
        pd.testing.assert_frame_equal(a.tables[name], b.tables[name], obj=name)
    pd.testing.assert_frame_equal(a.truth, b.truth, obj="truth")
    if logs:
        assert sorted(a.logs) == sorted(b.logs)
        for name in a.logs:
            pd.testing.assert_frame_equal(a.logs[name], b.logs[name], obj=name)


def test_recorder_does_not_change_output(lumoda_small):
    """Lumoda's initial allocation, RPT and markdown decisions are wrapped in recorders in
    every run; the recorders do not change the output: the tables equal the Parquet round
    trip of the relabelled `hareket_tablolari` of a `simule_et` without recorders. The
    three logs are filled; every initial allocation shipment's option in the window carries
    a pack decision in the log; the logged markdown rates agree with the engine's `fiyat`
    record. The demand seed changes the demand."""
    from perakende_veri.v4.motor import simule_et
    from perakende_veri.v4.tablolar import hareket_tablolari

    a = lumoda_small
    w = engine.world("small")
    raw = simule_et(w.native, gun_sayisi=N_DAYS)
    expected = engine._english_tables(hareket_tablolari(w.native, raw))
    assert sorted(a.tables) == sorted(expected)
    for name in expected:
        pd.testing.assert_frame_equal(a.tables[name], _parquet_round_trip(expected[name]), obj=name)

    assert sorted(a.logs) == ["initial_allocation", "markdown", "rpt"]
    assert a.meta["types"] == {} and "policies" not in a.meta
    initial, rpt, md = (a.logs[k] for k in ("initial_allocation", "rpt", "markdown"))
    assert list(initial.columns) == ["day", "arg0", "index", "value"] and len(initial) > 0
    assert list(rpt.columns) == ["day", "index", "value"] and len(rpt) > 0
    assert list(md.columns) == ["day", "index", "column", "value"] and len(md) > 0
    s = a.tables["shipment"]
    s = s[s["type"].astype(str) == "initial_allocation"]
    assert len(s) > 0
    shipped = set(s["product_id"].astype(str).map(w.products.set_index("product_id")["option_id"]))
    decided = set(w.options["option_id"].to_numpy()[initial.loc[initial["value"] > 0, "arg0"].to_numpy()])
    assert shipped <= decided
    # An RPT decision becomes the engine's order (same option, same day, same total units)
    rs = [x for x in raw[RAW_ORDERS] if x["tip"] == "rpt"]
    assert sorted((int(x["siparis_gun"]), int(x["option"]), int(np.sum(x["adetler"]))) for x in rs) == \
        sorted(zip(rpt["day"], rpt["index"], rpt["value"]))
    # Markdown: every (day, option, lane) change in the engine's price record equals the logged rate
    f = raw[RAW_PRICE]
    logged = md.set_index(["day", "index", "column"])["value"]
    change = f[f["oran"] > 0].set_index(["gun", "option", "hat"])["oran"]
    common = change.index.intersection(logged.index)
    assert len(common) > 0
    np.testing.assert_array_equal(change.loc[common].to_numpy(), logged.loc[common].to_numpy())

    b = engine.run(name="lumoda", parameters={}, demand_seed=20261019, cache=None, **SMALL)
    assert int(b.truth["demand"].sum()) != int(a.truth["demand"].sum())


class _Watcher:
    """An injected policy that calls Lumoda's RPT unchanged and keeps its own log."""

    def __init__(self):
        self.days = []
        self.rec = None

    def attach(self, recorders):
        self.rec = recorders

    def __call__(self, view):
        self.days.append(int(view.day))
        return engine.lumoda("rpt")(view)

    def log_table(self):
        return pd.DataFrame({"day": np.asarray(self.days, dtype=np.int64)})


def test_injected_policy_gives_its_own_log(lumoda_small):
    """An injected policy takes the place of Lumoda's recorder: its log table comes from its
    own `log_table()`; the other two Lumoda decisions are still recorded and given to the
    policy with `attach`. A policy that calls Lumoda unchanged produces the same tables."""
    p = _Watcher()
    k = engine.run(rpt=p, name="watcher", parameters={}, cache=None, **SMALL)
    _same_run(k, lumoda_small, logs=False)
    assert sorted(k.logs) == ["initial_allocation", "markdown", "rpt"]
    pd.testing.assert_frame_equal(k.logs["rpt"], _parquet_round_trip(p.log_table()))
    assert len(p.days) > 0 and all(d % 7 == 0 for d in p.days)   # Mondays (day 0 is a Monday)
    for name in ("initial_allocation", "markdown"):
        pd.testing.assert_frame_equal(k.logs[name], lumoda_small.logs[name], obj=name)
    assert set(p.rec) == {"initial_allocation", "markdown"}
    assert all(isinstance(v, engine.Recorder) for v in p.rec.values())
    assert k.meta["types"] == {"rpt": f"{__name__}._Watcher"}


# ---------------------------------------------------------------------------
# Schedule
# ---------------------------------------------------------------------------


class _ReplayRPT:
    """The test's replayer (not the policy module's `ScheduledRPT`)."""

    def __init__(self, schedule):
        self.schedule = schedule

    def __call__(self, view):
        return self.schedule.rpt_on(view.day)

    def parameters(self):
        return {"schedule": self.schedule.identity}


class _ReplayMarkdown(_ReplayRPT):
    def __call__(self, view):
        return self.schedule.markdown_on(view.day)


def test_schedule_small_replay(lumoda_small, tmp_path):
    """`schedule(run)` is built from Lumoda's logged RPT and markdown decisions; an `rpt=`
    and `markdown=` run replaying it reproduces the Lumoda run's tables and hidden truth
    exactly. The schedule pickles; its identity comes from its content (`freeze`), the same
    after a round trip, another when the content changes. A day not in the log is an empty
    dict / a zero matrix. The content freezes (the identity cannot drift from the
    content); the identity cannot be given from outside, a stored identity in a pickle is
    checked against the content."""
    t = engine.schedule(lumoda_small)
    O = len(engine.world("small").options)
    assert t.option_count == O
    assert len(t.rpt) > 0 and len(t.markdown) > 0
    assert t.rpt_on(-5) == {} and not t.markdown_on(-5).any()
    assert t.markdown_on(-5).shape == (O, 3)
    day = max(t.markdown)
    m = t.markdown_on(day)
    m[:] = 0.9                                         # a returned copy; the schedule does not change
    assert t.markdown_on(day).max() < 0.9

    s = t.freeze()
    assert s.identity == t.identity and s.freeze() is s
    path = tmp_path / "schedule.pkl"
    path.write_bytes(pickle.dumps(s))
    back = pickle.loads(path.read_bytes())
    assert back.identity == s.identity and back._digest() == s.identity
    other = engine.Schedule(rpt={k: dict(v) for k, v in t.rpt.items()} | {0: {1: 10}},
                            markdown=t.markdown, option_count=O)
    assert other.identity != t.identity

    # Frozen content: the dicts are read-only, the arrays not writeable; the schedule does
    # not change even if the input dict changes later
    d_rpt, d_md = min(t.rpt), min(t.markdown)
    with pytest.raises(TypeError):
        s.rpt[d_rpt][next(iter(s.rpt[d_rpt]))] = 1
    with pytest.raises(TypeError):
        s.markdown[d_md] = np.zeros((O, 3))
    with pytest.raises(ValueError, match="read-only"):
        s.markdown[d_md][0, 0] = 0.5
    given = {7: {1: 10}}
    frozen = engine.Schedule(rpt=given, markdown={}, option_count=O).freeze()
    given[7][1] = 99
    assert frozen.rpt_on(7) == {1: 10} and frozen.identity == frozen._digest()
    # The identity cannot be given from outside; a stored identity in a pickle must match
    with pytest.raises(TypeError):
        engine.Schedule(rpt={}, markdown={}, option_count=O, _identity="fake")
    _, (rpt, md, o_, ident) = s.__reduce__()
    assert ident == s.identity
    with pytest.raises(ValueError, match="identity"):
        engine._restore_schedule(rpt, md, o_, "0" * 64)

    k = engine.run(rpt=_ReplayRPT(t), markdown=_ReplayMarkdown(t), name="scheduled", parameters={},
                   cache=None, **SMALL)
    _same_run(k, lumoda_small, logs=False)
    assert sorted(k.logs) == ["initial_allocation"]
    pd.testing.assert_frame_equal(k.logs["initial_allocation"], lumoda_small.logs["initial_allocation"])


# ---------------------------------------------------------------------------
# Clip table
# ---------------------------------------------------------------------------


def _toy_run(w):
    """A run built by hand in the toy world: A (index 2, launch 2025-02-10) is requested for
    four stores, the engine clips S2 from 2 to 1 and S4 from 1 to 0; S1 and S3 go in full.
    B's (index 3) launch is after the calendar: not compared. A replenishment row does not
    count."""
    D = w.calendar["date"]
    log = pd.DataFrame({
        "day": [1, 1, 1, 1, 2],
        "arg0": [2, 2, 2, 2, 3],
        "index": [0, 1, 2, 3, 0],          # S1 S2 S3 S4 ; B → S1
        "value": [3, 2, 1, 1, 4],
    })
    pack = w.packs.copy()
    product = w.products.set_index("product_id")
    rows = []
    for m, n in (("S1", 3), ("S2", 1), ("S3", 1)):
        for u in product.index[product["option_id"] == "OPT-A"]:
            row = (pack["pack_id"] == "PK01") & (pack["size_order"] == product.at[u, "size_order"])
            content = int(pack.loc[row, "units"].sum())
            rows.append((D.iloc[5], D.iloc[7], "DC", m, u, n * content, "initial_allocation", "PK01"))
    rows.append((D.iloc[9], D.iloc[10], "DC", "S4", "OPT-A-1", 4, "replenishment", None))
    shipment = pd.DataFrame(rows, columns=["date", "arrival_date", "source", "destination", "product_id",
                                           "units", "type", "pack_id"])
    return engine.Run(tables={"shipment": shipment, "pack": pack}, truth=pd.DataFrame(),
                      meta={"scale": "toy", "n_days": None}, logs={"initial_allocation": log})


def test_clip_table_toy(world):
    """The pack decision in the log ↔ the initial allocation in `shipment` (packs = units
    of a size ÷ the pack's content in that size): only the differing (option, store) rows;
    compared only for the options whose shipments stay in the run and the window. Size
    units that do not match the pack raise."""
    k = _toy_run(world)
    t = engine.clip_table(k, w=world)
    assert list(t.columns) == ["option_id", "store_id", "requested_packs", "shipped_packs"]
    assert t.to_dict("list") == {"option_id": ["OPT-A", "OPT-A"], "store_id": ["S2", "S4"],
                                 "requested_packs": [2, 1], "shipped_packs": [1, 0]}
    assert all(t[c].dtype == np.int64 for c in ("requested_packs", "shipped_packs"))

    s = k.tables["shipment"]
    broken = s.copy()
    i = broken.index[(broken["destination"] == "S1") & (broken["type"] == "initial_allocation")][0]
    broken.loc[i, "units"] += 1
    with pytest.raises(RuntimeError, match="pack"):
        engine.clip_table(engine.Run(tables={**k.tables, "shipment": broken}, truth=k.truth,
                                     meta=k.meta, logs=k.logs), w=world)


def test_clip_table_edge_cases(world):
    """An empty initial allocation log (a run ending before the first decision day; the
    `Recorder`'s empty table) gives an empty but typed table. The engine clips a negative
    request to zero, so a negative decision is not a clip. Every store of a decided option
    with no shipment at all is `shipped 0`."""
    k = _toy_run(world)
    empty = engine.Run(tables=k.tables, truth=k.truth, meta=k.meta,
                       logs={"initial_allocation": engine.Recorder(None).log_table()})
    t = engine.clip_table(empty, w=world)
    assert list(t.columns) == engine.CLIP_COLUMNS and len(t) == 0
    assert t["requested_packs"].dtype == np.int64 and t["shipped_packs"].dtype == np.int64

    log = pd.concat([k.logs["initial_allocation"],
                     pd.DataFrame({"day": [1], "arg0": [2], "index": [4], "value": [-2]})],
                    ignore_index=True)
    negative = engine.Run(tables=k.tables, truth=k.truth, meta=k.meta, logs={"initial_allocation": log})
    pd.testing.assert_frame_equal(engine.clip_table(negative, w=world), engine.clip_table(k, w=world))
    # index < 0: the arm's sentinel row (a decision summary without a candidate store) is not a request
    log = pd.concat([k.logs["initial_allocation"],
                     pd.DataFrame({"day": [1], "arg0": [2], "index": [-1], "value": [0]})],
                    ignore_index=True)
    sentinel = engine.Run(tables=k.tables, truth=k.truth, meta=k.meta, logs={"initial_allocation": log})
    pd.testing.assert_frame_equal(engine.clip_table(sentinel, w=world), engine.clip_table(k, w=world))
    requested = engine._requested(log, world, np.array([2]))
    assert sorted(requested["store_id"]) == ["S1", "S2", "S3", "S4"]      # −1 does not fall on the last store (ONL)

    s = k.tables["shipment"]
    unshipped = engine.Run(tables={**k.tables, "shipment": s[s["type"] != "initial_allocation"]},
                           truth=k.truth, meta=k.meta, logs=k.logs)
    t = engine.clip_table(unshipped, w=world)
    assert t.to_dict("list") == {"option_id": ["OPT-A"] * 4, "store_id": ["S1", "S2", "S3", "S4"],
                                 "requested_packs": [3, 2, 1, 1], "shipped_packs": [0, 0, 0, 0]}


def test_clip_table_sorts_canonically(world):
    """The rows come in the Turkish edition's order: by option id and store id in canonical
    order (`ONL` after every store id, as `M…` < `ONL` in Turkish; `S…` > `ONL` as text)."""
    k = _toy_run(world)
    log = pd.concat([k.logs["initial_allocation"],
                     pd.DataFrame({"day": [1], "arg0": [2], "index": [5], "value": [2]})],
                    ignore_index=True)
    t = engine.clip_table(engine.Run(tables=k.tables, truth=k.truth, meta=k.meta,
                                     logs={"initial_allocation": log}), w=world)
    assert t["store_id"].tolist() == ["S2", "S4", "ONL"]


def test_clip_table_small(lumoda_small):
    """In a SMALL run: the engine only clips (shipped ≤ requested); decisions before the
    window (the warm-up season) are not compared; the table carries only the options of
    the seasons in the window."""
    w = engine.world("small")
    t = engine.clip_table(lumoda_small)
    assert len(t) > 0                                  # the quality rejection clips Lumoda
    assert (t["shipped_packs"] <= t["requested_packs"]).all()
    assert (t["shipped_packs"] != t["requested_packs"]).all()
    launch = pd.to_datetime(w.options.set_index("option_id")["launch_date"])
    assert (launch.loc[t["option_id"]] >= pd.Timestamp("2023-01-01")).all()


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------


def _recorded_lumoda():
    return engine.Recorder(engine.lumoda("replenishment"))


def test_cache_second_call_does_not_run(tmp_path, monkeypatch):
    """The first call runs and writes; a second call with the same key returns the same
    run (tables, hidden truth, logs) without calling the engine at all. Another key (demand
    seed, an injection in another hook) runs again; a half-written record is not read."""
    first = engine.run(replenishment=_recorded_lumoda(), name="lumoda_recorded", parameters={},
                       cache=tmp_path, **SMALL)
    assert not first.from_cache
    assert first.meta["name"] == "lumoda_recorded" and first.meta["n_days"] == N_DAYS
    assert sorted(first.logs) == ["initial_allocation", "markdown", "replenishment", "rpt"]
    assert len(first.logs["replenishment"]) > 0
    assert first.meta["types"] == {"replenishment": "initial_allocation.engine.Recorder"}
    assert first.meta["policies"]["replenishment"]["base_policy"]["class_name"].endswith(
        "lumoda_replenishment")
    if sys.platform == "win32":
        assert first.meta["peak_memory_gb"] > 0
    assert len(list(tmp_path.iterdir())) == 1

    def forbidden(*a, **k):
        raise AssertionError("the cached run was run again")

    monkeypatch.setattr(engine, "_v4_simulate", forbidden)
    second = engine.run(replenishment=_recorded_lumoda(), name="lumoda_recorded", parameters={},
                        cache=tmp_path, **SMALL)
    assert second.from_cache
    _same_run(first, second)
    assert second.meta == first.meta

    for extra in ({"demand_seed": 7}, {"rpt": engine.Recorder(engine.lumoda("rpt"))},
                  {"initial_allocation": engine.lumoda("initial_allocation")}):
        with pytest.raises(AssertionError, match="again"):
            engine.run(replenishment=_recorded_lumoda(), name="lumoda_recorded", parameters={},
                       cache=tmp_path, **extra, **SMALL)

    # meta.json is the last step of writing: without it the record is half-written and is
    # not read
    (folder,) = [d for d in tmp_path.iterdir() if d.is_dir()]
    (folder / "meta.json").unlink()
    with pytest.raises(AssertionError, match="again"):
        engine.run(replenishment=_recorded_lumoda(), name="lumoda_recorded", parameters={},
                   cache=tmp_path, **SMALL)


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
    (folder / "log_markdown.parquet").unlink()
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
    (`RunRecord`); every table read and the filtered rows are the same as the full run's;
    the schedule and the clip table are built from the lazy record too. There is no lazy run
    without the cache; a record with a missing Parquet is run again."""
    full = engine.run(name="lumoda", parameters={}, cache=tmp_path, **SMALL)
    k = engine.run(name="lumoda", parameters={}, cache=tmp_path, lazy=True, **SMALL)
    assert isinstance(k, engine.RunRecord) and k.from_cache and k.meta == full.meta
    assert sorted(k.tables) == sorted(full.tables)
    for name in ("sales", "product", "shipment"):
        pd.testing.assert_frame_equal(k.tables[name], full.tables[name], obj=name)
    pd.testing.assert_frame_equal(k.truth, full.truth)
    for name in full.logs:
        pd.testing.assert_frame_equal(k.logs[name], full.logs[name], obj=name)
    assert engine.schedule(k).identity == engine.schedule(full).identity
    pd.testing.assert_frame_equal(engine.clip_table(k), engine.clip_table(full))
    products = sorted(set(full.tables["sales"]["product_id"].astype(str)))[:7]
    for r in (k, full):
        s = r.table("sales", columns=["date", "product_id", "units"], products=products)
        assert list(s.columns) == ["date", "product_id", "units"] and len(s) > 0
        assert set(s["product_id"].astype(str)) <= set(products)
        g = r.table("truth", products=products)
        assert set(g["product_id"].astype(str)) <= set(products)
    pd.testing.assert_frame_equal(k.load().tables["stock"], full.tables["stock"])

    with pytest.raises(ValueError, match="lazy"):
        engine.run(name="lumoda", parameters={}, cache=None, lazy=True, **SMALL)

    (k.folder / "table_stock.parquet").unlink()
    with pytest.warns(UserWarning, match="missing"):
        again = engine.run(name="lumoda", parameters={}, cache=tmp_path, lazy=True, **SMALL)
    assert not again.from_cache and (again.folder / "table_stock.parquet").exists()


def test_run_input_checks():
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


def test_tables_are_english(lumoda_small):
    """The run's tables carry the published English names: table and column names from
    the glossary, English ids and labels (no Turkish id or label survives the boundary)."""
    k = lumoda_small
    assert {"sales", "stock", "dc_stock", "shipment", "purchase_order", "product", "store",
            "pack", "price"} <= set(k.tables)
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


def test_truth_identities(lumoda_small):
    """Cell-day identities (the referee's definition): own_sales + unmet_demand = demand,
    substituted + permanent_loss = unmet_demand; all ≥ 0; the rows are the cell-days with
    demand inside the window. The `unmet_demand > 0` subset is the referee's table itself;
    the totals agree with the raw run."""
    from perakende_veri.v4 import tablolar as v4t
    from perakende_veri.v4.motor import simule_et
    from retail_analytics import referee

    g = lumoda_small.truth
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
