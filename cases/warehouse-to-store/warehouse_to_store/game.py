"""The game: runs the arms on the same customer stream in the v4 engine (spec §4.5,
Ruling R28).

    ..\\..\\.venv\\Scripts\\python -m warehouse_to_store.game                   # grid: equivalence, demo, sweep
    ..\\..\\.venv\\Scripts\\python -m warehouse_to_store.game grid --block demo
    ..\\..\\.venv\\Scripts\\python -m warehouse_to_store.game preparation       # path 0: forecaster, daily table, multipliers
    ..\\..\\.venv\\Scripts\\python -m warehouse_to_store.game equality          # offline ↔ view feature equality
    ..\\..\\.venv\\Scripts\\python -m warehouse_to_store.game calibration       # output/calibration.json (Task 9)
    ..\\..\\.venv\\Scripts\\python -m warehouse_to_store.game story-input       # output/story_input/ (Task 11, R31)

**The reference point** (R28): path 0 (the published world), buy 1.0, the safety stock
family the calibration chose (`output/calibration.json`: fixed 4), the pack rule (A α 0.4
β 3), the reference cap (25,826 units/week) ×1.0, priority cover. The values are passed
explicitly from the file, not taken from the `Settings` defaults (R20). Each run of the
grid (`RunSpec`) is written as its deviations from the reference point (`build_settings`).

**The grid** (`GRID`; names unique, `tests/test_game.py`):

    equivalence    `lumoda_unconstrained`: Lumoda + recorders (R4), the published v4 itself
    demo           buy {0.4; 0.7; 1.0} × method {rule, forecast_floor, forecast} × cap
                   {unconstrained (`Settings.unconstrained`), loose ×1.6, tight ×0.6} = 27
    sweep          the reference + families (ros 6, statistical); no cartons, B, C; priority
                   need, equal @1.0 and cover/need/equal @0.4; cap ×0.4 and constrained ∞
                   (×0.6 / ×1.6 from the demo, ×1.0 the reference); lumoda constrained;
                   rule_simple; forecast_floor, forecast; horizon (R30: ros safety stock
                   14 / 21 / 28 days) = 20
    sweep_scarce   priority cover/need/equal @0.2: only if at @0.4 scarcity does not bind
                   the priority (`scarcity_decision`: the availability range of the three
                   priorities < `SCARCITY_THRESHOLD` points)

Paths (`path_list`, `warehouse_to_store.paths`): on path p > 0 `lumoda_unconstrained`
(the learning history) + {lumoda constrained, rule, forecast_floor, forecast} @reference;
path 0's names are the grid's (the same key, from the cache).

**Preparation** (`preparation(path)`; an explicit step, not a test side effect — Task 7
note). The path's `lumoda_unconstrained` run; on path 0 (FULL) the published DuckDB, on
path p the published form of the run (`engine.published_form`) is written to
`output/paths/path<p>/lumoda-v4.duckdb` (`build_database`; the RPT pattern). The LightGBM
forecaster is trained from that data with `forecast.train_offline` (up to `TRAINING_END`)
and written to `output/forecast/path<p>.json`; if the `key` of the `_summary.json` beside
it (data identity + the run code digest + parameters) matches, it is not trained again.
Training does not depend on the buy level (it ends before the AW25 launch): path 0's
forecaster is the same at every buy level. The multipliers of `rule_simple` (it runs only
on path 0) come from the case's own daily table (`output/daily.parquet`, the shared
`prepare.write_daily`; R19) through `multipliers_closed(..., GAME_START)`.

**Run and measurement** (`run_one`). `engine.run(..., lazy=True)` (cache `output/runs/`,
sequential); an arm run's log is compared with `shipment` (a difference means the engine
cut the request and the shadow ledger slipped: `RuntimeError`), `metrics.check` tests
conservation, then `metrics.compute` and `line_breakdown` (window, `cap_ref` = the
reference cap). The result goes to `output/game.json` (run name → group, arm, buy level,
path, settings, key, metrics, line) after every run; every finished run to
`output/progress.jsonl`. A restarted grid continues from the cache; a record whose key
and measure code (`measure_code`) are the same is not measured again. When the buy level
changes, `engine.world.cache_clear()` (memory). In a long run the machine does not sleep
(`keep_awake`).

**Equality check** (`equality_check`; Task 7 note): on a pre-game Monday of path 0's
Lumoda stream (2025-08-04) the LightGBM features are built two ways: offline (`source`
matrices, the published DuckDB) and online (the engine's `View`, the engine runs up to
that day). Per feature the equal share and the difference; `output/equality.json`.

CALIBRATION (Task 9). `calibration.calibrate` leaves the run to the injected
`run_fn(name, settings)` (Ruling R5). `calibration_runner` runs the `rule` arm with the
given `Settings` on path 0 at buy 1.0 and measures in the arm's window
(`metrics.basic_metrics`).

STORY INPUT (Task 11). `story` is among the decision modules and cannot see the engine:
what it needs from the runs (the Lumoda request log and shipments of
`lumoda_unconstrained`, the per-option metrics of R31's two arms) `write_story_input`
reads from the cache and writes to `output/story_input/`; the run keys must match those
in `game.json`.
"""

import argparse
import hashlib
import json
import math
import sys
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from . import calibration, engine, forecast, metrics, ordering, policy, source
from .constants import (
    BUY_LEVELS,
    DEMAND_SEED_BASE,
    DEMO_CAPS,
    GAME_END,
    GAME_START,
    N_PATHS,
    OUTPUT,
    TRAINING_END,
)
from .need import SafetyStock
from .policy import ARMS, Settings

PROGRESS = OUTPUT / "progress.jsonl"
EQUIVALENCE = "lumoda_unconstrained"
SCARCE_BUY = 0.4
SCARCER_BUY = 0.2
SCARCITY_THRESHOLD = 0.5      # points: below this availability range of the three priorities scarcity does not bind
EQUALITY_DATE = date(2025, 8, 4)
HORIZON_DAYS = (14, 21, 28)   # R30: 2–4 weeks of cover with the ros safety stock
DUCKDB_MEMORY = "6GB"         # DuckDB memory limit: large daily queries spill to disk past it


def demand_seed(path: int, base: int = DEMAND_SEED_BASE) -> int | None:
    """The path's demand seed: path 0 the published world (None), path p > 0 `base + p`."""
    return None if int(path) == 0 else int(base) + int(path)


def _progress(name: str, seconds: float, from_cache: bool, file: Path | None = PROGRESS, **extra) -> None:
    line = {"name": name, "seconds": round(float(seconds), 1), "from_cache": bool(from_cache),
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"), **extra}
    print(json.dumps(line, ensure_ascii=False), flush=True)
    if file is not None:
        Path(file).parent.mkdir(parents=True, exist_ok=True)
        with open(file, "a", encoding="utf-8") as f:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")


def keep_awake() -> None:
    """On Windows keeps the system from sleeping while the process lasts (no effect
    elsewhere)."""
    if sys.platform == "win32":
        import ctypes

        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)


def _sha(x) -> str:
    return hashlib.sha256(json.dumps(x, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _file_digest(*paths) -> str:
    return _sha({Path(p).name: hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                 for p in paths})


def _json_write(path: Path, content: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".writing")
    temp.write_text(json.dumps(content, ensure_ascii=False, indent=1, default=_json_value), encoding="utf-8")
    temp.replace(path)


def _json_value(x):
    if isinstance(x, (np.integer, np.floating)):
        return x.item()
    if isinstance(x, (date, pd.Timestamp)):
        return x.isoformat()
    raise TypeError(type(x).__name__)


def _json_read(path: Path) -> dict:
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


# ---------------------------------------------------------------------------
# Grid
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RunSpec:
    """One grid run: deviations from the reference point (module note).

    arm                 "lumoda_unconstrained" (the equivalence run, `Recorder(lumoda)`) or an
                        `ARMS` name
    buy_level           the initial buy ratio (AW25)
    cap_multiple        a multiple of the reference cap (∞ = no cap, constrained)
    unconstrained       `Settings.unconstrained` (cap ∞, no carton obligation)
    safety_stock        the safety stock family (None: the calibration's choice)
    safety_stock_value  the family's value (None: the one the calibration chose for that
                        family; e.g. the ros number of days)
    pack                "none" | "A" | "B" | "C" (None: the calibration's choice)
    priority            the `allocate` priority (always proportional in the lumoda arm)
    path                the demand path (`demand_seed`)
    """

    name: str
    arm: str
    buy_level: float = 1.0
    cap_multiple: float = 1.0
    unconstrained: bool = False
    safety_stock: str | None = None
    safety_stock_value: float | None = None
    pack: str | None = None
    priority: str = "cover"
    path: int = 0

    def __post_init__(self):
        if self.arm != EQUIVALENCE and self.arm not in ARMS:
            raise ValueError(f"unknown arm: {self.arm!r}")


def _a(buy: float) -> str:
    return f"a{round(buy * 100):03d}"


def _demo() -> tuple[RunSpec, ...]:
    specs = []
    for buy in sorted(BUY_LEVELS, reverse=True):
        for arm in ("rule", "forecast_floor", "forecast"):
            for position, multiple in DEMO_CAPS.items():
                specs.append(RunSpec(f"demo_{arm}_{_a(buy)}_{position}", arm, buy_level=buy,
                                     cap_multiple=math.inf if position == "unconstrained" else multiple,
                                     unconstrained=position == "unconstrained"))
    return tuple(specs)


def _priorities(buy: float, priorities) -> tuple[RunSpec, ...]:
    if buy == 1.0:
        return tuple(RunSpec(f"rule_priority_{o}", "rule", priority=o) for o in priorities)
    return tuple(RunSpec(f"rule_{_a(buy)}_priority_{o}", "rule", buy_level=buy, priority=o) for o in priorities)


GRID: dict[str, tuple[RunSpec, ...]] = {
    "equivalence": (RunSpec(EQUIVALENCE, EQUIVALENCE),),
    "demo": _demo(),
    "sweep": (
        RunSpec("rule_ref", "rule"),
        RunSpec("rule_ss_ros", "rule", safety_stock="ros"),
        RunSpec("rule_ss_statistical", "rule", safety_stock="statistical"),
        # R30: the rule's target max(7-day forecast, ros × days); with 2–4 weeks of cover the
        # rule and the constrained Lumoda are compared on the availability–store stock frontier
        *(RunSpec(f"rule_horizon_{d}", "rule", safety_stock="ros", safety_stock_value=float(d)) for d in HORIZON_DAYS),
        RunSpec("rule_pack_none", "rule", pack="none"),
        RunSpec("rule_pack_B", "rule", pack="B"),
        RunSpec("rule_pack_C", "rule", pack="C"),
        *_priorities(1.0, ("need", "equal")),
        *_priorities(SCARCE_BUY, ("cover", "need", "equal")),
        RunSpec("rule_cap_x040", "rule", cap_multiple=0.4),
        RunSpec("rule_cap_inf", "rule", cap_multiple=math.inf),
        RunSpec("lumoda_ref", "lumoda"),
        RunSpec("rule_simple_ref", "rule_simple"),
        RunSpec("forecast_floor_ref", "forecast_floor"),
        RunSpec("forecast_ref", "forecast"),
    ),
    "sweep_scarce": _priorities(SCARCER_BUY, ("cover", "need", "equal")),
}

# The arms run on each path (short name → the grid run on path 0)
PATH_ARMS = ("lumoda_unconstrained", "lumoda_ref", "rule_ref", "forecast_floor_ref", "forecast_ref")


def all_specs() -> dict[str, RunSpec]:
    return {s.name: s for block in GRID.values() for s in block}


def path_list(path: int) -> list[tuple[str, RunSpec]]:
    """(short name, `RunSpec`): on path 0 the grid's runs, on path p the same with the
    `p<p>_` prefix."""
    every = all_specs()
    if int(path) == 0:
        return [(a, every[a]) for a in PATH_ARMS]
    return [(a, RunSpec(**{**every[a].__dict__, "name": f"p{path}_{a}", "path": int(path)})) for a in PATH_ARMS]


def run_count() -> int:
    """The grid (the conditional `sweep_scarce` included) + the runs of paths p > 0."""
    return sum(len(b) for b in GRID.values()) + (N_PATHS - 1) * len(PATH_ARMS)


def build_settings(s: RunSpec, cal: calibration.Calibration, window=(GAME_START, GAME_END)) -> Settings:
    """The RunSpec's `Settings`: the calibration's reference point + deviations. The cap in
    units, ⌊reference × multiple⌋ (an ∞ multiple = no cap)."""
    ss = cal.safety_stock[s.safety_stock or cal.chosen_family]
    if s.safety_stock_value is not None:
        ss = SafetyStock(ss.family, float(s.safety_stock_value))
    if s.unconstrained:
        return Settings(unconstrained=True, safety_stock=ss, priority=s.priority, window=tuple(window))
    pack_name = s.pack or cal.chosen_pack
    pack = "none" if pack_name == "none" else cal.pack[pack_name]
    cap = math.inf if math.isinf(s.cap_multiple) else float(math.floor(cal.cap * s.cap_multiple))
    return Settings(pack=pack, cap=cap, safety_stock=ss, priority=s.priority, window=tuple(window))


# ---------------------------------------------------------------------------
# Setup and preparation
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Setup:
    """Where and how the runs are made (FULL by default; the tests narrow it on the SMALL
    world)."""

    scale: str = "full"
    cache: Path = engine.RUN_DIR
    output: Path = OUTPUT
    window: tuple = (GAME_START, GAME_END)
    n_days: int | None = None
    forecast_parameters: dict = field(default_factory=lambda: dict(forecast.PARAMETERS))
    progress: bool = True

    @property
    def progress_path(self) -> Path | None:
        return Path(self.output) / "progress.jsonl" if self.progress else None

    def path_dir(self, path: int) -> Path:
        return Path(self.output) / "paths" / f"path{int(path)}"

    def is_published(self, path: int) -> bool:
        """Path 0 on the FULL world learns from the published DuckDB; every other path
        builds its own DuckDB."""
        return int(path) == 0 and self.scale == "full"


def connect(db: Path, setup: "Setup"):
    """`source.connect` + the memory limit (`DUCKDB_MEMORY`) and the temporary folder
    (`output/duckdb_temp`). DuckDB's default limit is 80% of RAM: when the machine's
    available commit memory is lower, a large daily query (`stock.daily_store`, ~2.6
    years) fails with "Allocation failure" instead of spilling to disk. The limit only
    manages memory; it does not change the result."""
    con = source.connect(db)
    temp = Path(setup.output) / "duckdb_temp"
    temp.mkdir(parents=True, exist_ok=True)
    con.execute(f"SET memory_limit='{DUCKDB_MEMORY}'")
    con.execute(f"SET temp_directory='{temp.as_posix()}'")
    return con


DIRTIED_TABLES = ("sales", "stock", "shipment")     # the tables publishing's dirtying step touches


def build_database(run_, db: Path, scale: str = "full") -> Path:
    """Writes the run's published form (`engine.published_form`) to `db` (the same way as
    the published v4 DuckDB: `CREATE TABLE … AS SELECT` per table; the RPT pattern; tables
    one by one, only the three dirtied ones held in memory together). The `<db>.run` beside
    it holds the run's key; if it was built from the same run it is not written again."""
    import duckdb

    db = Path(db)
    trace = db.with_suffix(".run")
    key = run_.meta["key"]
    if db.exists() and trace.exists() and trace.read_text(encoding="utf-8") == key:
        return db
    db.parent.mkdir(parents=True, exist_ok=True)
    temp = db.with_name(db.name + ".writing")
    temp.unlink(missing_ok=True)
    con = duckdb.connect(str(temp))

    def write(name, df):
        con.register("temp", df)
        con.execute(f"CREATE TABLE {name} AS SELECT * FROM temp")
        con.unregister("temp")

    try:
        # Dirty records are added only to these three tables (`kirlet`; the same stream): the
        # three are built together, written and released first, then the other tables one by
        # one (they are not all held in memory at once)
        dirty = engine.published_form({a: run_.table(a) for a in DIRTIED_TABLES}, scale)
        if sorted(dirty) != sorted(DIRTIED_TABLES):
            raise RuntimeError(f"published_form returned unexpected tables: {sorted(dirty)}")
        for name in DIRTIED_TABLES:
            write(name, dirty.pop(name))
        del dirty
        for name in run_.meta["tables"]:
            if name not in DIRTIED_TABLES:
                write(name, run_.table(name))
    finally:
        con.close()
    trace.unlink(missing_ok=True)
    temp.replace(db)
    trace.write_text(key, encoding="utf-8")
    return db


def _lumoda_run(path: int, setup: Setup, name: str | None = None, buy: float = 1.0):
    return engine.run(engine.Recorder(engine.lumoda("replenishment")), name=name or EQUIVALENCE,
                      parameters={}, initial_buy_ratio=buy, demand_seed=demand_seed(path),
                      cache=setup.cache, scale=setup.scale, n_days=setup.n_days, lazy=True)


@dataclass(eq=False)
class Preparation:
    """A path's learning history and what is learnt from it (module note)."""

    path: int
    demand_seed: int | None
    setup: Setup
    lumoda: engine.RunRecord          # the path's lumoda_unconstrained run (the realised history)
    db: Path
    source_identity: list             # the data's identity (the published fingerprint or a run key)
    forecaster: forecast.Forecaster
    forecast_summary: dict
    _multipliers: object = None

    @property
    def training_source(self) -> str:
        """The training data identity that enters the forecast arms' `parameters`."""
        return "published" if self.setup.is_published(self.path) else self.lumoda.meta["key"]

    def daily(self) -> Path:
        """The case's own daily table (R19): `output/daily.parquet` on path 0 FULL, in the
        path's folder on another path. The `.source` beside it holds the data identity and
        the digest of the shared code."""
        from retail_analytics import prepare as shared_prepare
        from retail_analytics import stock as shared_stock

        from .snapshot import WINDOW

        path = (Path(self.setup.output) / "daily.parquet" if self.setup.is_published(self.path)
                else self.setup.path_dir(self.path) / "daily.parquet")
        trace = path.with_suffix(".source")
        identity = _sha({"data": self.source_identity, "window": [str(p) for p in WINDOW],
                         "code": _file_digest(shared_prepare.__file__, shared_stock.__file__)})
        if path.exists() and trace.exists() and trace.read_text(encoding="utf-8") == identity:
            return path
        t0 = time.perf_counter()
        path.parent.mkdir(parents=True, exist_ok=True)
        con = connect(self.db, self.setup)
        try:
            n = shared_prepare.write_daily(con, path, WINDOW)
        finally:
            con.close()
        trace.write_text(identity, encoding="utf-8")
        _progress(f"p{self.path}_daily", time.perf_counter() - t0, False, self.setup.progress_path, rows=n)
        return path

    def multipliers(self):
        """`rule_simple`'s decision-time multipliers (from the seasons closed at the start
        of the game)."""
        if self._multipliers is None:
            from retail_analytics import prepare as shared_prepare

            daily = self.daily()
            con = connect(self.db, self.setup)
            try:
                self._multipliers = shared_prepare.multipliers_closed(con, daily, self.setup.window[0])
            finally:
                con.close()
        return self._multipliers


def prepare_forecaster(path: int, db: Path, source_identity: list, setup: Setup) -> tuple[forecast.Forecaster, dict]:
    """The path's LightGBM: from `output/forecast/path<p>.json` if its key matches,
    trained otherwise."""
    folder = Path(setup.output) / "forecast"
    model, summary_path = folder / f"path{path}.json", folder / f"path{path}_summary.json"
    key = _sha({"data": source_identity, "code": engine.code_digest(), "end": TRAINING_END.isoformat(),
                "parameters": setup.forecast_parameters, "scale": setup.scale})
    old = _json_read(summary_path)
    if model.exists() and old.get("key") == key:
        return forecast.Forecaster.load(model), old
    t0 = time.perf_counter()
    w = engine.world(setup.scale)
    con = connect(db, setup)
    try:
        t, summary = forecast.train_offline(con, w, source.build_cell_map(w), TRAINING_END,
                                            setup.forecast_parameters)
    finally:
        con.close()
    summary = {**summary, "key": key, "data": source_identity, "previous_identity": old.get("identity")}
    folder.mkdir(parents=True, exist_ok=True)
    t.save(model)
    _json_write(summary_path, summary)
    _progress(f"p{path}_forecast_training", time.perf_counter() - t0, False, setup.progress_path,
              rows=summary["rows"], validation_deviance=round(summary["validation_deviance"], 4),
              same_identity=old.get("identity") == t.identity if old.get("identity") else None)
    return t, summary


def preparation(path: int = 0, setup: Setup | None = None) -> Preparation:
    """The path's `lumoda_unconstrained` run, its data (DuckDB) and its forecaster (module
    note)."""
    setup = setup or Setup()
    name = EQUIVALENCE if int(path) == 0 else f"p{path}_{EQUIVALENCE}"
    lum = _lumoda_run(path, setup, name)
    if setup.is_published(path):
        db, identity = Path(source.DATABASE), ["published", engine.data_fingerprint()]
    else:
        t0 = time.perf_counter()
        db = build_database(lum, setup.path_dir(path) / "lumoda-v4.duckdb", setup.scale)
        identity = ["run", lum.meta["key"]]
        _progress(f"p{path}_database", time.perf_counter() - t0, False, setup.progress_path)
    t, summary = prepare_forecaster(int(path), db, identity, setup)
    return Preparation(path=int(path), demand_seed=demand_seed(path), setup=setup, lumoda=lum, db=db,
                       source_identity=identity, forecaster=t, forecast_summary=summary)


# ---------------------------------------------------------------------------
# Run and measurement
# ---------------------------------------------------------------------------


# The measurement code's digest once at import time: even if the file on disk changes while
# the process lasts, the records carry the digest of the code that really ran in that process
METRICS_DIGEST = _file_digest(metrics.__file__)
MEASURE_VERSION = 2


def measure_code(cal: calibration.Calibration, setup: Setup) -> str:
    """What fixes the measurement: the metrics code (at import time), the version, the
    reference cap (the fill denominator), the window."""
    return _sha({"metrics": METRICS_DIGEST, "version": MEASURE_VERSION, "cap": cal.cap,
                 "window": [str(p) for p in setup.window]})


def build_policy(s: RunSpec, H: Preparation, cal: calibration.Calibration, setup: Setup):
    """(policy, parameters, settings | None)."""
    base = engine.lumoda("replenishment")
    if s.arm == EQUIVALENCE:
        return engine.Recorder(base), {}, None
    settings = build_settings(s, cal, setup.window)
    extra, parameters = {}, {}
    if s.arm in ("forecast", "forecast_floor"):
        extra["forecaster"] = H.forecaster
        parameters["training"] = H.training_source
    elif s.arm == "rule_simple":
        extra["multipliers"] = H.multipliers()
    return ARMS[s.arm](base, settings, **extra), parameters, settings


def run_one(s: RunSpec, H: Preparation, cal: calibration.Calibration, setup: Setup, previous: dict | None = None):
    """Run (from the cache or new), check and measure; (`RunRecord`, record dictionary).
    `previous` (this run's old record) is not measured again if its key and measure code
    match."""
    if s.path != H.path:
        raise ValueError(f"{s.name}: path {s.path}, preparation path {H.path}")
    t0 = time.perf_counter()
    pol, parameters, settings = build_policy(s, H, cal, setup)
    k = engine.run(pol, name=s.name, parameters=parameters, initial_buy_ratio=s.buy_level,
                   demand_seed=H.demand_seed, cache=setup.cache, scale=setup.scale, n_days=setup.n_days,
                   lazy=True)
    del pol
    t1 = time.perf_counter()
    code = measure_code(cal, setup)
    if previous and previous.get("key") == k.meta["key"] and previous.get("measure_code") == code:
        record = previous
    else:
        diff_rows = None
        if s.arm != EQUIVALENCE:
            diff = policy.compare_with_shipments(k)
            if not diff.empty:
                raise RuntimeError(f"{s.name}: the arm's log differs from the shipments on {len(diff)} rows "
                                   "(the run is invalid)")
            diff_rows = 0
        metrics.check(k)
        w = engine.world(setup.scale, s.buy_level)
        start, end = setup.window
        o = metrics.compute(k, w, start, end, cap_ref=cal.cap)
        lk = metrics.line_breakdown(k, w, start, end)
        record = {
            "arm": s.arm, "buy_level": s.buy_level, "path": s.path, "demand_seed": H.demand_seed,
            "run_spec": {a: (None if isinstance(v, float) and math.isinf(v) else v) for a, v in s.__dict__.items()}
            | {"cap_multiple": "inf" if math.isinf(s.cap_multiple) else s.cap_multiple},
            "settings": None if settings is None else settings.to_dict(),
            "key": k.meta["key"], "measure_code": code, "shipment_diff": diff_rows,
            "engine_seconds": k.meta.get("engine_seconds"), "total_seconds": k.meta.get("total_seconds"),
            "peak_memory_gb": k.meta.get("peak_memory_gb"),
            "metrics": o, "line": lk.to_dict("records"),
        }
    _progress(s.name, time.perf_counter() - t0, k.from_cache, setup.progress_path,
              engine_seconds=k.meta.get("engine_seconds"), peak_gb=k.meta.get("peak_memory_gb"),
              measure_seconds=round(time.perf_counter() - t1, 1),
              availability=round(record["metrics"]["availability"], 3))
    return k, record


def scarcity_decision(runs: dict, buy: float = SCARCE_BUY) -> dict:
    """The scarcity indicator of the priority sweep: the availability of the three
    priorities at `buy` and at 1.0, its range, the DC-empty loss share and the cut share of
    the unconstrained demo arm (the DC stock alone). `binding`: the range at `buy` ≥
    `SCARCITY_THRESHOLD` points."""
    def name(a, o):
        if o == "cover" and a == 1.0:
            return "rule_ref"
        return f"rule_priority_{o}" if a == 1.0 else f"rule_{_a(a)}_priority_{o}"

    result = {}
    for a in (1.0, buy):
        value = {o: runs[name(a, o)]["metrics"] for o in ("cover", "need", "equal") if name(a, o) in runs}
        if len(value) < 3:
            continue
        b = [v["availability"] for v in value.values()]
        demo = runs.get(f"demo_rule_{_a(a)}_unconstrained", {}).get("metrics", {})
        result[_a(a)] = {
            "availability": {o: v["availability"] for o, v in value.items()},
            "range": max(b) - min(b),
            "dc_empty_loss_share_pct": {o: v["dc_empty_loss_share_pct"] for o, v in value.items()},
            "cut_share_pct": {o: v["cut_share_pct"] for o, v in value.items()},
            "unconstrained_cut_share_pct": demo.get("cut_share_pct"),
            "unconstrained_dc_empty_loss_share_pct": demo.get("dc_empty_loss_share_pct"),
        }
    if _a(buy) in result:
        result["binding"] = bool(result[_a(buy)]["range"] >= SCARCITY_THRESHOLD)
        result["threshold_pts"] = SCARCITY_THRESHOLD
    return result


def _order(specs) -> list[RunSpec]:
    """By buy level (descending, stable): the world cache is built once per level."""
    return sorted(specs, key=lambda s: -s.buy_level)


def _blocks(block: str) -> list[str]:
    if block == "all":
        return ["equivalence", "demo", "sweep"]
    if block not in GRID:
        raise ValueError(f"the block must be one of {sorted(GRID) + ['all']}: {block!r}")
    return [block]


def run_all(block: str = "all", setup: Setup | None = None, cal: calibration.Calibration | None = None,
            keep: bool = True) -> dict:
    """The block's runs in sequence (lazy `RunRecord`; with `keep=False` not kept in the
    dictionary) and their measurements to `output/game.json`. "all" is equivalence + demo
    + sweep, then `sweep_scarce` if needed (`scarcity_decision`)."""
    setup = setup or Setup()
    cal = cal or calibration.read()
    path = Path(setup.output) / "game.json"
    record = _json_read(path)
    record.setdefault("runs", {})
    record["calibration"] = {"cap": cal.cap,
                             "safety_stock": {a: g.family + f" {g.value:g}" for a, g in cal.safety_stock.items()},
                             "chosen_family": cal.chosen_family, "chosen_pack": cal.chosen_pack,
                             "pack": {a: [c.alpha, c.beta, c.gamma] for a, c in cal.pack.items()},
                             "target_availability": cal.target_availability}
    record["window"] = [str(p) for p in setup.window]
    H = preparation(0, setup)
    result = {}
    state = {"buy_level": 1.0}       # the preparation built the buy 1.0 world; tracked across blocks

    def run_list(specs, group):
        for s in _order(specs):
            if s.buy_level != state["buy_level"]:
                engine.world.cache_clear()     # two FULL worlds are not held in the cache at once
                state["buy_level"] = s.buy_level
            k, e = run_one(s, H, cal, setup, record["runs"].get(s.name))
            record["runs"][s.name] = {"group": group, **e}
            _json_write(path, record)
            if keep:
                result[s.name] = k
            del k

    for b in _blocks(block):
        run_list(GRID[b], b)
    if block == "all":
        decision = scarcity_decision(record["runs"])
        record["scarcity"] = decision
        _json_write(path, record)
        print(f"scarcity decision: {json.dumps(decision, ensure_ascii=False)}", flush=True)
        if decision.get("binding") is False:
            run_list(GRID["sweep_scarce"], "sweep_scarce")
            decision = scarcity_decision(record["runs"])
            decision["scarcer"] = scarcity_decision(record["runs"], SCARCER_BUY)
            record["scarcity"] = decision
            _json_write(path, record)
    engine.world.cache_clear()
    return result


# ---------------------------------------------------------------------------
# Equality check (offline ↔ view)
# ---------------------------------------------------------------------------


class _Caught(Exception):
    pass


class _Catcher:
    """Calls Lumoda unchanged; on `day` builds the view features and stops the run."""

    def __init__(self, day: int, cell_map, attributes):
        self.base = engine.lumoda("replenishment")
        self.day, self.cell_map, self.attributes = day, cell_map, attributes
        self.X = None

    def __call__(self, view):
        if int(view.day) == self.day:
            self.X = forecast.view_features(view, self.cell_map, self.attributes)
            raise _Caught
        return self.base(view)


def _compare(X_off: pd.DataFrame, X_on: pd.DataFrame) -> dict:
    result = {}
    for s in forecast.FEATURES:
        a, b = X_off[s], X_on[s]
        if s in forecast.CATEGORICAL:
            result[s] = {"equal_share": float((a.astype(str).to_numpy() == b.astype(str).to_numpy()).mean())}
            continue
        a, b = a.to_numpy(dtype=float), b.to_numpy(dtype=float)
        diff = b - a
        result[s] = {"equal_share": float(np.isclose(a, b, rtol=0, atol=1e-9).mean()),
                     "mean_offline": float(a.mean()), "mean_view": float(b.mean()),
                     "mean_diff": float(diff.mean()), "mean_abs_diff": float(np.abs(diff).mean()),
                     "max_abs_diff": float(np.abs(diff).max()) if len(diff) else 0.0}
    return result


def equality_check(setup: Setup | None = None, date_: date = EQUALITY_DATE,
                   H: Preparation | None = None) -> dict:
    """The check of the module note; the result is also written to `output/equality.json`."""
    setup = setup or Setup()
    t0 = time.perf_counter()
    w = engine.world(setup.scale)
    h = source.build_cell_map(w)
    day0 = pd.Timestamp(w.calendar["date"].iloc[0])
    d = int((pd.Timestamp(date_) - day0).days)
    catcher = _Catcher(d, h, forecast.view_attributes(w, h))
    try:
        engine.run(catcher, name="equality", parameters={}, cache=None, scale=setup.scale, n_days=d + 1)
    except _Caught:
        pass
    if catcher.X is None:
        raise RuntimeError(f"{date_}: replenishment was not called (not a Monday?)")
    H = H or preparation(0, setup)
    con = connect(H.db, setup)
    try:
        key = source.cell_key(w)
        last = pd.Timestamp(date_) - pd.Timedelta(days=1)
        sales = source.daily_sales_matrix(con, key, forecast.OFFLINE_START, last)
        in_stock = source.daily_in_stock_matrix(con, key, forecast.OFFLINE_START, last)
    finally:
        con.close()
    at = forecast.build_attributes(w, h, forecast.OFFLINE_START)
    X_off = forecast.feature_table(sales, in_stock, h, at, at.row(date_))
    del sales, in_stock
    phys = ~h.pair_online
    p_off, p_on = H.forecaster.predict(X_off[phys]), H.forecaster.predict(catcher.X[phys])
    result = {
        "date": str(date_), "pairs": int(len(phys)), "physical_pairs": int(phys.sum()),
        "physical": _compare(X_off[phys].reset_index(drop=True), catcher.X[phys].reset_index(drop=True)),
        "all": {s: v["equal_share"] for s, v in _compare(X_off, catcher.X).items()},
        "forecast": {"mean_offline": float(p_off.mean()), "mean_view": float(p_on.mean()),
                     "mean_abs_diff": float(np.abs(p_on - p_off).mean()),
                     "relative_abs_diff": float(np.abs(p_on - p_off).sum() / max(p_off.sum(), 1e-9)),
                     "forecaster": H.forecaster.identity},
        "total_seconds": round(time.perf_counter() - t0, 1),
    }
    _json_write(Path(setup.output) / "equality.json", result)
    return result


# ---------------------------------------------------------------------------
# Calibration (Task 9)
# ---------------------------------------------------------------------------


def calibration_runner(*, scale: str = "full", cache: Path | None = engine.RUN_DIR,
                       n_days: int | None = None, progress: Path | None = PROGRESS):
    """`calibrate`'s `run_fn(name, settings) -> dict` (module note). `scale`, `cache`,
    `n_days` are for tests."""

    def run_fn(name: str, settings: policy.Settings) -> dict:
        t0 = time.perf_counter()
        arm = policy.RuleArm(engine.lumoda("replenishment"), settings)
        k = engine.run(arm, name=name, parameters={}, cache=cache, scale=scale, n_days=n_days,
                       lazy=cache is not None, record=True)
        diff = policy.compare_with_shipments(k)
        if not diff.empty:
            raise RuntimeError(f"{name}: the arm's log differs from the shipments on {len(diff)} rows "
                               "(the run is invalid)")
        start, end = settings.window
        metric = metrics.basic_metrics(k, start, end)
        _progress(name, time.perf_counter() - t0, k.from_cache, progress,
                  engine_seconds=k.meta.get("engine_seconds"), peak_gb=k.meta.get("peak_memory_gb"),
                  availability=round(metric["availability"], 3))
        return metric

    return run_fn


def run_calibration(path: Path = calibration.FILE) -> calibration.Calibration:
    """The real calibration: the reference cap (published data) → `calibrate` → `path`."""
    t0 = time.perf_counter()
    con = source.connect()
    try:
        cap = calibration.reference_cap(con)
    finally:
        con.close()
    print(f"reference cap: {cap}", flush=True)
    k = calibration.calibrate(calibration_runner(), cap)
    calibration.write(k, path, total_seconds=round(time.perf_counter() - t0, 1))
    return k


# ---------------------------------------------------------------------------
# Story input (Task 11)
# ---------------------------------------------------------------------------

# R31: the scene's world (the published v4) and the rule arm under the same constraint
STORY_RUNS = {"lumoda": EQUIVALENCE, "rule": "demo_rule_a100_unconstrained"}
STORY_INPUT = "story_input"
_TRUTH_COLUMNS = ["date", "store_id", "product_id", "demand", "own_sales", "unmet_demand", "substituted",
                  "permanent_loss"]


def _in_window(df: pd.DataFrame, start: date, end: date, column: str = "date") -> np.ndarray:
    t = pd.to_datetime(df[column]).dt.normalize()
    return ((t >= pd.Timestamp(start)) & (t <= pd.Timestamp(end))).to_numpy()


def option_metrics(truth: pd.DataFrame, product_option: pd.Series) -> pd.DataFrame:
    """`metrics.customer_metrics` per option (`truth` in the window and physical; the caller
    filters): `availability`, `lost_sales_rate`, `demand_units` indexed by option_id."""
    o = truth["product_id"].astype(str).map(product_option).to_numpy()
    groups = dict(tuple(truth.groupby(o, sort=False)))
    # Options in canonical order (the Turkish edition's `groupby(sort=True)` over option ids)
    rows = {oid: metrics.customer_metrics(groups[oid]) for oid in ordering.sort_values(groups, "option_id")}
    return pd.DataFrame.from_dict(rows, orient="index")[["availability", "lost_sales_rate", "demand_units"]]


def story_inputs(lumoda_run, rule_run, w, start: date = GAME_START, end: date = GAME_END) -> dict:
    """Everything `story` reads from the runs (that module does not see the engine; the
    leak lock):

    requests      Lumoda's physical store requests on the window Mondays (the `Recorder`
                  log: day, cell index, units → date, store_id, product_id, request; R4)
    shipments     the run's `replenishment` shipments from the DC to the physical stores
                  (departure day): date, store_id, product_id, units
    rule_metrics  the two arms' window metric per option (R31): availability,
                  lost_sales_rate, demand_units; with the `_rule` / `_lumoda` suffixes

    `w` the run's world (the cell axis and the calendar; public fields only)."""
    k = lumoda_run.logs.get("replenishment")
    if k is None or not {"day", "index", "value"} <= set(k.columns):
        raise ValueError("the Lumoda run has no replenishment log (it must run with a Recorder; R4)")
    calendar = pd.to_datetime(w.calendar["date"]).dt.normalize().to_numpy()
    hm = w.stores["store_id"].to_numpy().astype(str)[np.asarray(w.cell_store)]
    hs = w.products["product_id"].to_numpy().astype(str)[np.asarray(w.cell_sku)]
    dates = calendar[k["day"].to_numpy(dtype=np.int64)]
    p = (dates >= np.datetime64(pd.Timestamp(start))) & (dates <= np.datetime64(pd.Timestamp(end)))
    c = k["index"].to_numpy(dtype=np.int64)[p]
    req = pd.DataFrame({"date": dates[p], "store_id": hm[c], "product_id": hs[c],
                        "request": k["value"].to_numpy(dtype=np.int64)[p]})
    req = req[(req["store_id"] != source.ONLINE).to_numpy() & (req["request"] > 0).to_numpy()]

    sv = lumoda_run.table("shipment", ["date", "destination", "product_id", "units", "type"])
    sv = sv[_in_window(sv, start, end) & (sv["type"].astype(str) == "replenishment").to_numpy()
            & (sv["destination"].astype(str) != source.ONLINE).to_numpy()]
    sv = pd.DataFrame({"date": pd.to_datetime(sv["date"]).dt.normalize().to_numpy(),
                       "store_id": sv["destination"].astype(str).to_numpy(),
                       "product_id": sv["product_id"].astype(str).to_numpy(),
                       "units": sv["units"].to_numpy(dtype=np.int64)})
    # Groups in canonical (date, store, product) order: the Turkish groupby sorts the ids as text
    sv = sv.groupby(["date", "store_id", "product_id"], as_index=False, sort=False)["units"].sum()
    sv = ordering.sort_frame(sv, ["date", ("store_id", "store_id"), ("product_id", "product_id")]
                             ).reset_index(drop=True)

    product_option = pd.Series(w.products["option_id"].to_numpy().astype(str),
                               index=w.products["product_id"].to_numpy().astype(str))
    parts = []
    for role, run_ in (("rule", rule_run), ("lumoda", lumoda_run)):
        g = run_.table("truth", _TRUTH_COLUMNS)
        g = g[_in_window(g, start, end) & (g["store_id"].astype(str) != source.ONLINE).to_numpy()]
        parts.append(option_metrics(g, product_option).add_suffix(f"_{role}"))
        del g
    ko = parts[0].join(parts[1], how="outer")
    # The outer join sorts the option ids as text: put them back in canonical order
    ko = ordering.sort_index(ko, {0: "option_id"}).rename_axis("option_id").reset_index()
    req = ordering.sort_frame(req, ["date", ("product_id", "product_id"), ("store_id", "store_id")]
                              ).reset_index(drop=True)
    return {"requests": req, "shipments": sv, "rule_metrics": ko}


def write_story_input(setup: Setup | None = None, cal: calibration.Calibration | None = None,
                      specs: dict | None = None) -> Path:
    """Reads R31's runs (`specs`: role → `RunSpec`; by default `STORY_RUNS`) from the cache,
    compares their keys with the measured record in `game.json` (on a mismatch
    `RuntimeError`: the scene must not be built from an unmeasured run) and writes
    `story_inputs` to `<output>/story_input/` (Parquet + `source.json`: role → {name, key},
    window)."""
    setup = setup or Setup()
    cal = cal or calibration.read()
    if specs is None:
        every = all_specs()
        specs = {role: every[name] for role, name in STORY_RUNS.items()}
    record = _json_read(Path(setup.output) / "game.json").get("runs", {})
    runs, source_json = {}, {}
    for role, s in specs.items():
        if s.name not in record:
            raise RuntimeError(f"{s.name} is not in game.json: run the grid first")
        pol, parameters, _ = build_policy(s, None, cal, setup)
        k = engine.run(pol, name=s.name, parameters=parameters, initial_buy_ratio=s.buy_level,
                       demand_seed=demand_seed(s.path), cache=setup.cache, scale=setup.scale,
                       n_days=setup.n_days, lazy=True)
        if k.meta["key"] != record[s.name]["key"]:
            raise RuntimeError(f"{s.name}: the run key differs from the measured record in game.json (code or "
                               "data changed); measure the grid again first")
        runs[role], source_json[role] = k, {"name": s.name, "key": k.meta["key"]}
    buys = {s.buy_level for s in specs.values()}
    if len(buys) != 1:
        raise ValueError(f"the story runs must be in the same world (buy level): {buys}")
    w = engine.world(setup.scale, buys.pop())
    start, end = setup.window
    inputs = story_inputs(runs["lumoda"], runs["rule"], w, start, end)
    folder = Path(setup.output) / STORY_INPUT
    folder.mkdir(parents=True, exist_ok=True)
    for name, df in inputs.items():
        df.to_parquet(folder / f"{name}.parquet", index=False)
    _json_write(folder / "source.json", {"runs": source_json, "window": [str(start), str(end)]})
    return folder


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv=None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(prog="python -m warehouse_to_store.game")
    sub = ap.add_subparsers(dest="command")
    sub.add_parser("calibration", help="calibration in the AW24 window (output/calibration.json)")
    gr = sub.add_parser("grid", help="the game grid (output/game.json)")
    gr.add_argument("--block", default="all", choices=[*GRID, "all"])
    pr = sub.add_parser("preparation", help="the path's forecaster (and on path 0 the daily table, multipliers)")
    pr.add_argument("--path", type=int, default=0)
    sub.add_parser("equality", help="offline ↔ view feature equality (output/equality.json)")
    sub.add_parser("story-input", help="the run input of story (output/story_input/; R31)")
    choice = ap.parse_args(argv)
    command = choice.command or "grid"
    keep_awake()
    if command == "calibration":
        k = run_calibration()
        columns = ["stage", "name", "availability", "picking_cost_try", "store_stock_end"]
        print(k.table[columns].to_string(), flush=True)
        print(f"target {k.target_availability:.3f}  safety stock {k.safety_stock}  family {k.chosen_family}  "
              f"pack {k.pack}  chosen pack {k.chosen_pack}  cap {k.cap}", flush=True)
    elif command == "preparation":
        H = preparation(choice.path)
        if choice.path == 0:
            H.multipliers()
        print(json.dumps({"path": H.path, "db": str(H.db), "forecaster": H.forecaster.identity,
                          "validation_deviance": H.forecast_summary.get("validation_deviance")},
                         ensure_ascii=False))
    elif command == "equality":
        print(json.dumps(equality_check(), ensure_ascii=False, indent=1))
    elif command == "story-input":
        print(f"written: {write_story_input()}", flush=True)
    else:
        run_all(getattr(choice, "block", "all"), keep=False)


if __name__ == "__main__":
    main()
