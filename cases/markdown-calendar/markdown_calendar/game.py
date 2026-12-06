"""The game: calibration and the grid; builds the arms on the paths, runs and measures them (spec §4.3–4.5,
Rulings R4, R5, R18).

    ..\\..\\.venv\\Scripts\\python -m markdown_calendar.game calibration              # 18 runs, output/calibration.json
    ..\\..\\.venv\\Scripts\\python -m markdown_calendar.game grid --block path0       # path 0: lumoda + 8 arms × 2 seasons
    ..\\..\\.venv\\Scripts\\python -m markdown_calendar.game grid --block paths [--path P]   # paths 1–4: lumoda + 6 arms × 2
    ..\\..\\.venv\\Scripts\\python -m markdown_calendar.game grid --block ablation    # path 0: rule_calendar, rule_no_dc × 2 (R24)
    ..\\..\\.venv\\Scripts\\python -m markdown_calendar.game measure                  # measure the cached runs again
    ... --scale SMALL                                                                # output/small/

This module is on the measurement side (`simulation.RUN_EXCLUDED`; `tests/test_leak.py` `MEASURE_MODULES`):
it builds the arms and runs them with `simulation.run`, measures them with `metrics`; the `referee` builds
the oracle's input. It does not touch the world's hidden fields itself (AST lock).

**Arms** (`ARMS`, spec §3.4; `mode` the conservation mode, `policy.MODES`): `uniform` (calendar; the rate
from the calibration), `rule` (free; α from the calibration), `opt_trap` (free, ε̂ from markdown), `opt`
(free, ε̂ from promotions; the main proposal), `opt_calendar` (calendar), `opt_no_early` (no_early),
`opt_floor` (floor), `oracle` (free, true input). On path 0 the eight (`PATH0_ARMS`), on paths 1–4
`PATH_ARMS` (six). The decomposition arms (Ruling R24; `policy_ablation`, path 0 only, the `ablation`
block, α from the calibration): `rule_calendar` (no_early: the window is the markdown day) and
`rule_no_dc` (free: the stock is shelf + in transit).

**Runs** (`grid_list`; a run is one season, Ruling R5). Names: Lumoda without a season `lumoda` /
`p<p>_lumoda`; a decision arm `<arm>_<season>` (path 0) / `p<p>_<arm>_<season>`; calibration
`cal_<arm>_<value>_<season>` (path 0; `rule` α 0.6 → `a060`, 1.25 → `a125`; `uniform` 30% → `30`).
Blocks: `calibration` 18 (`rule` α ∈ {0.6, 0.8, 1.0, 1.25, 1.5, 2.0} and `uniform` {30%, 40%, 50%}, AW23
and SS24; the α grid was widened downwards once by Ruling R20: at full scale 1.0 had been chosen at the
edge), `path0` 1 + 16, `paths` 4 × 13, `ablation` 2 × 2 (Ruling R24; not in `all`); 91 in total.

**Path** (`GamePath`, per path, lazy). Order: (1) the path's Lumoda run `simulation.run(lumoda_name(p),
None, path=p, rpt_schedule=None)`; (2) the RPT schedule `simulation.rpt_schedule(lumoda)` (R4: this
schedule is replayed in every arm); (3) learning, both test seasons on one connection, once:
`learning.learn(con, season, LEARNING_END[season], cache=<learning>, source_identity=...)`. On FULL path
0 `con = source.connect()` with the file's default identity; on every other path (and in the SMALL world)
`con` is a DuckDB holding the published form of the path's Lumoda run (`simulation.published`),
`source_identity` that run's key (required: without it the learning cache on path p would silently read
path 0's learning). The published form is written table by table into a temporary DuckDB file instead of
being registered in `:memory:` (the same content, R10; its pandas copy does not stay in memory while
learning runs) and deleted after learning. (4) The oracle input `referee.oracle_input(w, test_idx)`, once
per season, shared across the paths (the world and λ are the same on the paths; the paths only change the
customer flow, spec §4.4).
(5) The arms. The calibration arms (`rule`, `uniform`) need no learning; `learn` is not called in the
calibration.

**Calibration** (`calibrate`, spec §4.3, R20). 18 runs on path 0, with path 0 Lumoda's RPT schedule; the
choice (`choose_calibration`) is the value with the largest sum of the two seasons' season contribution
(`metrics` `contribution`), one value for both seasons; a candidate with a run whose conservation broke is
not chosen; on a tie the grid's first value. The result is `calibration.json` (the value, the table, at
the grid's edge, the calibration seasons' earliest free decision day). The test arms `uniform` and `rule`
read the value from here (`read_calibration`); the value enters the arm's `parameters()`, that is the run
key.

**Measurement** (`measurement_record`, `run_one`). `game.json` `runs[name]`: name, path, arm, season,
(in the calibration) value, the arm's parameters (the number of test options instead of their list), key,
the path's Lumoda key, the measure code, times and the measurement fields (`MEASURE_FIELDS`): `metrics`
(`metrics.summarise`, that is `compute`), `quartiles` (by that path's Lumoda markdown-start STR quartiles),
`accuracy`, `conservation` (with the arm's mode), `side_effects`, `option_table`
(`output/measure/<name>.parquet`, the components per option; for the totals and the report), `valid`
(conservation all True; if broken no error is raised, it is marked, the report rejects it). In the Lumoda
record `metrics`, `quartiles`, `option_table` are dicts per season (the test seasons; on path 0 the
calibration seasons too). `totals[path][arm]`: `summarise` over the union of the two test seasons' option
tables (the sum of the two runs; the rates correct too), the sum of the side effects, validity.
`paths[path]`: the source, the Lumoda run, a summary of what was learnt, the true ε (with the Lumoda run's
sales, `referee.true_eps`), the oracle input's identity.

**Measurement cache** (the Size and pack R14/R18 pattern). A record whose run key, Lumoda key and measure
code (`MEASURE_DIGEST`: `metrics.py`, `referee.py`, the source of this module's `MEASURE_FUNCTIONS`, the
repr of `ARMS`, `MEASURE_VERSION`; once at import) are the same and whose option table is on disk is not
measured again; if the measure code changed the run is read from the cache and only the measurement is
renewed (`measure` does this to every cached run without running; `measure --force` measures again even
with the same code). For a fix that changes the measurement but falls outside this scope
`MEASURE_VERSION` is raised.
After every run a line goes to `progress.jsonl` (Initial allocation's `game._progress`) and `game.json`
is written; runs are sequential, every run's tables are released after measuring. FULL memory: a run ~8
GB; the process peaks at ~13 GB in the learning step of path p > 0 (building the published form and
learning; in the Turkish run's `ilerleme.jsonl` `surec_tepe_gb` 13.24 after the `y1_ogrenme_AW24` line;
the last code review M2).
"""

import argparse
import functools
import gc
import hashlib
import inspect
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from initial_allocation import engine
from initial_allocation import game as ia_game

from markdown_calendar import (constants, learning, metrics, policy, policy_ablation, referee, simulation,
                               source)

OUTPUT = simulation.PACKAGE_ROOT.parent / "output"
# MEASURE_VERSION: raised by one with every fix that changes the measurement but falls outside
# MEASURE_FUNCTIONS, metrics.py and referee.py.
MEASURE_VERSION = 1
MEASURE_FUNCTIONS = ("measurement_record", "totals_record", "choose_calibration", "_records",
                     "GamePath.lumoda_table", "GamePath.lumoda_str", "lumoda_seasons")
MEASURE_FIELDS = ("metrics", "quartiles", "accuracy", "conservation", "side_effects", "option_table", "valid",
                  "measure_seconds")
LUMODA = "lumoda"
PATHS = tuple(range(1, constants.PATH_COUNT))
PUBLISHED = "published"       # the learning source on FULL path 0: the published DuckDB


@dataclass(frozen=True)
class Arm:
    name: str
    mode: str                   # the conservation mode (policy.MODES)
    eps: str | None             # the optimisation's ε̂ source; None: an arm that needs no learning
    description: str


ARMS = {k.name: k for k in (
    Arm("uniform", "calendar", None, "the same rate for all from the markdown day to the exit (rate from the calibration)"),
    Arm("rule", "free", None, "coverage rule, a single threshold α (from the calibration); knows no elasticity"),
    Arm("opt_trap", "free", "markdown", "optimisation, ε̂ from markdown (the trap)"),
    Arm("opt", "free", "promotion", "optimisation, ε̂ from promotions, free (the main proposal)"),
    Arm("opt_calendar", "calendar", "promotion", "optimisation, tied to the calendar (control)"),
    Arm("opt_no_early", "no_early", "promotion", "optimisation, no markdown before the markdown day (decomposition)"),
    Arm("opt_floor", "floor", "promotion", "optimisation, starts early, a 30% floor from the markdown day (decomposition)"),
    Arm("oracle", "free", "promotion", "opt with the true demand and elasticity as input"),
    Arm("rule_calendar", "no_early", None, "coverage rule, the decision window is the markdown day (decomposition, Ruling R24)"),
    Arm("rule_no_dc", "free", None, "coverage rule, the stock only shelf + in transit (decomposition, Ruling R24)"),
)}
PATH0_ARMS = ("uniform", "rule", "opt_trap", "opt", "opt_calendar", "opt_no_early", "opt_floor", "oracle")
# Ruling R24: the rule's decomposition arms (path 0 only, the `ablation` block; the α the calibration chose)
ABLATION_ARMS = ("rule_calendar", "rule_no_dc")
PATH_ARMS = ("uniform", "rule", "opt_trap", "opt", "opt_calendar", "oracle")
# Ruling R20: the α grid was widened downwards once (FULL had chosen 1.0 at the edge); the old runs keep name and key
CAL_VALUES = {"rule": (0.6, 0.8, 1.0, 1.25, 1.5, 2.0), "uniform": (0.30, 0.40, 0.50)}
BLOCKS = ("calibration", "path0", "paths", "ablation")
ALL = "all"


# ---------------------------------------------------------------------------
# Names and the grid
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RunSpec:
    """A run of the grid: `value` a calibration run's α or rate (None in a test arm: from
    `calibration.json`)."""

    name: str
    path: int
    arm: str
    season: str | None
    value: float | None = None


def value_label(arm: str, value: float) -> str:
    """The name label of a calibration value: `rule` α 1.25 → `a125`, `uniform` 30% → `30`."""
    n = int(round(100 * float(value)))
    return f"a{n:03d}" if arm == "rule" else f"{n:02d}"


def run_name(path: int, arm: str, season: str | None = None, value: float | None = None) -> str:
    """The run's name (module note); a wrong combination `ValueError`, an unknown arm `KeyError`."""
    path = int(path)
    if arm == LUMODA:
        if season is not None or value is not None:
            raise ValueError("a Lumoda run has no season (every option)")
        return simulation.lumoda_name(path)
    if arm not in ARMS:
        raise KeyError(f"unknown arm: {arm!r}")
    if season is None:
        raise ValueError(f"a decision arm runs in one season (Ruling R5): {arm!r}")
    if value is not None:
        if arm not in CAL_VALUES or path != 0 or season not in constants.CALIBRATION_SEASONS:
            raise ValueError(f"calibration only on path 0, in the {sorted(CAL_VALUES)} arms and the "
                             f"{constants.CALIBRATION_SEASONS} seasons: {arm!r}, path {path}, {season!r}")
        return f"cal_{arm}_{value_label(arm, value)}_{season}"
    if season not in constants.TEST_SEASONS:
        raise ValueError(f"a test arm runs in one of {constants.TEST_SEASONS}: {season!r}")
    if arm in ABLATION_ARMS and path != 0:
        raise ValueError(f"a decomposition arm runs on path 0 only (Ruling R24): {arm!r}, path {path}")
    return f"{arm}_{season}" if path == 0 else f"p{path}_{arm}_{season}"


def _spec(path: int, arm: str, season=None, value=None) -> RunSpec:
    return RunSpec(run_name(path, arm, season, value), int(path), arm, season, value)


def grid_list(block: str = ALL, path: int | None = None) -> list[RunSpec]:
    """The order of the runs: `calibration`, `path0`, `paths`, `ablation` or `all` (path0 + paths; the
    calibration and the ablation are separate blocks). With `path` only that path's runs (`ValueError`
    if the block has none)."""
    if block not in (*BLOCKS, ALL):
        raise ValueError(f"the block must be one of {BLOCKS} or '{ALL}': {block!r}")
    out: list[RunSpec] = []
    if block == "calibration":
        out = [_spec(0, arm, s, d) for arm, values in CAL_VALUES.items() for d in values
               for s in constants.CALIBRATION_SEASONS]
    if block in ("path0", ALL):
        out += [_spec(0, LUMODA)] + [_spec(0, arm, s) for s in constants.TEST_SEASONS for arm in PATH0_ARMS]
    if block == "ablation":
        out = [_spec(0, arm, s) for s in constants.TEST_SEASONS for arm in ABLATION_ARMS]
    if block in ("paths", ALL):
        for p in PATHS:
            out += [_spec(p, LUMODA)] + [_spec(p, arm, s) for s in constants.TEST_SEASONS
                                         for arm in PATH_ARMS]
    if path is not None:
        paths = {k.path for k in out}
        if int(path) not in paths:
            raise ValueError(f"no path {path} in the {block} block (paths: {sorted(paths)})")
        out = [k for k in out if k.path == int(path)]
    return out


# ---------------------------------------------------------------------------
# Setup and the calibration file
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Setup:
    """Where and how the runs are made (FULL by default; tests in the SMALL world, in a temporary folder)."""

    scale: str = "full"
    cache: Path = simulation.RUN_DIR
    output: Path = OUTPUT
    learning: Path = OUTPUT / "learning"
    n_days: int | None = None
    progress: bool = True

    @property
    def progress_path(self) -> Path | None:
        return Path(self.output) / "progress.jsonl" if self.progress else None

    @property
    def game_path(self) -> Path:
        return Path(self.output) / "game.json"

    @property
    def calibration_path(self) -> Path:
        return Path(self.output) / "calibration.json"

    def is_published(self, path: int) -> bool:
        """Path 0 in the FULL world learns from the published DuckDB; every other path from the
        published form of its Lumoda run."""
        return int(path) == 0 and self.scale == "full" and self.n_days is None


def read_calibration(setup: Setup) -> dict[str, float]:
    """The values `calibration.json` chose: {"rule": α, "uniform": rate}."""
    if not setup.calibration_path.exists():
        raise FileNotFoundError(f"no {setup.calibration_path}: first `python -m markdown_calendar.game calibration`")
    k = ia_game.read_json(setup.calibration_path)
    if k.get("scale") != setup.scale:
        raise ValueError(f"{setup.calibration_path} is at scale {k.get('scale')!r}; this grid {setup.scale!r}")
    return {"rule": float(k["rule"]["alpha"]), "uniform": float(k["uniform"]["rate"])}


def choose_calibration(runs: dict) -> dict:
    """The calibration choice (module note): per arm the valid value with the largest sum of the two
    calibration seasons' `contribution`. A missing run `KeyError`, no valid candidate `ValueError`."""
    result = {}
    for arm, values in CAL_VALUES.items():
        table = []
        for d in values:
            names = [run_name(0, arm, s, d) for s in constants.CALIBRATION_SEASONS]
            missing = [a for a in names if a not in runs]
            if missing:
                raise KeyError(f"no calibration run: {missing}")
            r = [runs[a] for a in names]
            row = {"value": d, **{s: float(x["metrics"]["contribution"]) for s, x in
                                  zip(constants.CALIBRATION_SEASONS, r)},
                   "valid": all(bool(x.get("valid")) for x in r), "runs": names}
            row["total"] = sum(row[s] for s in constants.CALIBRATION_SEASONS)
            table.append(row)
        candidates = [s for s in table if s["valid"]]
        if not candidates:
            raise ValueError(f"{arm}: no valid calibration candidate")
        best = candidates[0]
        for s in candidates[1:]:
            if s["total"] > best["total"]:
                best = s
        name = "alpha" if arm == "rule" else "rate"
        result[arm] = {name: best["value"], "table": table,
                       "at_grid_edge": best["value"] in (values[0], values[-1])}
    return result


# ---------------------------------------------------------------------------
# Path
# ---------------------------------------------------------------------------


def learnt_summary(lt: learning.Learnt) -> dict:
    return {"identity": lt.identity(), "end": lt.end.isoformat(), "seasons": list(lt.seasons),
            "eps_promotion": dict(lt.eps_promotion), "eps_markdown": dict(lt.eps_markdown),
            "eps_plain": float(lt.eps_plain), "salvage": float(lt.salvage), "returns": dict(lt.returns),
            "transaction_discount": float(lt.transaction_discount)}


class GamePath:
    """A path's Lumoda run, RPT schedule, what was learnt and its arms (module note), lazy.
    `oracle_cache`: the oracle inputs shared across the paths ((scale, season) → input)."""

    def __init__(self, path: int, setup: Setup, oracle_cache: dict | None = None):
        self.path, self.setup = int(path), setup
        self._oracle = {} if oracle_cache is None else oracle_cache
        self._lumoda_tables: dict = {}
        self._true_eps: dict = {}

    @functools.cached_property
    def w(self):
        return engine.world(self.setup.scale)

    @functools.cached_property
    def lumoda(self):
        """The path's Lumoda run (from the cache or run)."""
        return simulation.run(simulation.lumoda_name(self.path), None, self.path, self.setup.scale, parameters={},
                              rpt_schedule=None, cache=self.setup.cache, n_days=self.setup.n_days, lazy=True)

    @functools.cached_property
    def schedule(self):
        """The path's Lumoda RPT schedule (Ruling R4)."""
        return simulation.rpt_schedule(self.lumoda)

    @property
    def source_name(self) -> str:
        """Learning's table source: "published" or the Lumoda run's folder name."""
        return PUBLISHED if self.setup.is_published(self.path) else f"case:{self.lumoda.folder.name}"

    def _connection(self, folder: Path) -> tuple[duckdb.DuckDBPyConnection, str | None]:
        """(a connection, the learning cache's source identity). On path p the published form of the
        path's Lumoda run is written table by table into a temporary DuckDB file in `folder` and every
        DataFrame is released once written: while learning builds its own cut copies the pandas copy of
        the published form does not stay in memory (the FULL process still peaks at ~13 GB in learning;
        module note). The content equals a `:memory:` registration (Ruling R10)."""
        if self.setup.is_published(self.path):
            return source.connect(), None
        t = simulation.published(self.lumoda)
        con = duckdb.connect(str(Path(folder) / f"p{self.path}_published.duckdb"))
        try:
            for name in sorted(t):
                con.register("_table", t.pop(name))
                con.execute(f"create table {name} as select * from _table")
                con.unregister("_table")
                gc.collect()
        except BaseException:
            con.close()                                   # so the temporary folder can be deleted
            raise
        del t
        return con, self.lumoda.meta["key"]

    @functools.cached_property
    def _learnt(self) -> dict:
        """Test season → (Learnt, seconds); both seasons on one connection (module note)."""
        result = {}
        with tempfile.TemporaryDirectory(prefix="markdown_path_") as folder:
            con, identity = self._connection(Path(folder))
            try:
                for s in constants.TEST_SEASONS:
                    t0 = time.perf_counter()
                    lt = learning.learn(con, s, constants.LEARNING_END[s], cache=self.setup.learning,
                                        source_identity=identity)
                    sec = time.perf_counter() - t0
                    result[s] = (lt, round(sec, 1))
                    ia_game._progress(f"p{self.path}_learning_{s}", sec, False, self.setup.progress_path,
                                      source=self.source_name, identity=lt.identity(),
                                      process_peak_gb=engine._peak_memory_gb())
            finally:
                con.close()
                gc.collect()
        return result

    def learnt(self, season: str) -> learning.Learnt:
        return self._learnt[season][0]

    def test_idx(self, season: str) -> np.ndarray:
        return source.season_options(self.w.options, season)

    def oracle_input(self, season: str) -> policy.OracleInput:
        key = (self.setup.scale, season)
        if key not in self._oracle:
            self._oracle[key] = referee.oracle_input(self.w, self.test_idx(season))
        return self._oracle[key]

    def build_arm(self, k: RunSpec, cal: dict | None) -> Callable:
        """`build_arm(base)`: the arm's object (spec §3.4). A calibration run uses its own value, a test
        arm `cal`'s (`read_calibration`)."""
        idx = self.test_idx(k.season)
        arm = ARMS[k.arm]
        if arm.name in ABLATION_ARMS:
            if cal is None:
                raise ValueError(f"{k.name}: a decomposition arm needs the α the calibration chose (calibration.json)")
            a, cls = float(cal["rule"]), policy_ablation.ARMS[arm.name]
            return lambda base: cls(base, idx, a)
        if arm.name in CAL_VALUES:
            if k.value is None and cal is None:
                raise ValueError(f"{k.name}: a test arm needs the value the calibration chose (calibration.json)")
            d = float(k.value if k.value is not None else cal[arm.name])
            if arm.name == "uniform":
                return lambda base: policy.Uniform(base, idx, d)
            return lambda base: policy.Rule(base, idx, d)
        lt = self.learnt(k.season)
        if arm.name == "oracle":
            given = self.oracle_input(k.season)
            return lambda base: policy.Oracle(base, idx, lt, given)
        return lambda base: policy.Optimisation(base, idx, lt, mode=arm.mode, eps=arm.eps)

    def _run_arguments(self, k: RunSpec, cal: dict | None) -> dict:
        return dict(name=k.name, build_arm=self.build_arm(k, cal), path=self.path, scale=self.setup.scale,
                    parameters={"season": k.season}, rpt_schedule=self.schedule, n_days=self.setup.n_days)

    def run(self, k: RunSpec, cal: dict | None):
        """The run's lazy record (from the cache or run)."""
        if k.arm == LUMODA:
            return self.lumoda
        return simulation.run(**self._run_arguments(k, cal), cache=self.setup.cache, lazy=True)

    def in_cache(self, k: RunSpec, cal: dict | None) -> bool:
        """Is the run in the cache (without running; if the path's Lumoda is not cached, none is)."""
        lum = simulation.prepare(simulation.lumoda_name(self.path), None, self.path, self.setup.scale,
                                 parameters={}, rpt_schedule=None, n_days=self.setup.n_days)
        if not simulation.in_cache(lum, self.setup.cache):
            return False
        if k.arm == LUMODA:
            return True
        return simulation.in_cache(simulation.prepare(**self._run_arguments(k, cal)), self.setup.cache)

    # --- measurement inputs ------------------------------------------------

    def lumoda_table(self, season: str) -> pd.DataFrame:
        """The Lumoda run's `season` option table (once)."""
        if season not in self._lumoda_tables:
            self._lumoda_tables[season] = metrics.option_table(self.lumoda, self.w, season)
        return self._lumoda_tables[season]

    def lumoda_str(self, season: str) -> pd.Series:
        """Lumoda's markdown-start STR (the quartiles' measure)."""
        return metrics.markdown_start_str(self.lumoda, self.w, season, table=self.lumoda_table(season))

    def true_eps(self, season: str) -> dict:
        """The hidden true ε, weighted by the Lumoda run's markdown-period sales (referee)."""
        if season not in self._true_eps:
            so = np.asarray(self.w.sku_option, dtype=np.int64)
            sku = self.w.products["product_id"].astype(str).to_numpy()[np.isin(so, self.test_idx(season))]
            sales = self.lumoda.table("sales", ["date", "store_id", "product_id", "units"], products=sku)
            self._true_eps[season] = referee.true_eps(self.w, sales, season)
        return self._true_eps[season]

    def info(self) -> dict:
        """The `game.json` `paths` record (only what was built in this process)."""
        if "lumoda" not in vars(self):
            return {"path": self.path}
        b = {"path": self.path, "source": self.source_name, "lumoda": self.lumoda.folder.name,
             "lumoda_key": self.lumoda.meta["key"], "demand_seed": self.lumoda.meta.get("demand_seed")}
        if "_learnt" in vars(self):
            b["learning"] = {s: {**learnt_summary(lt), "seconds": sec, "true_eps": self.true_eps(s)}
                             for s, (lt, sec) in self._learnt.items()}
        oracle = {s: g.identity() for (o, s), g in self._oracle.items() if o == self.setup.scale}
        if oracle:
            b["oracle_input"] = oracle
        return b


# ---------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------


def _records(df: pd.DataFrame) -> list[dict]:
    return [{a: (v.item() if isinstance(v, np.generic) else v) for a, v in r.items()}
            for r in df.to_dict("records")]


def _write_table(setup: Setup, name: str, t: pd.DataFrame) -> str:
    """Writes the option table to `output/measure/<name>.parquet`; the path relative to `output`."""
    relative = f"measure/{name}.parquet"
    path = Path(setup.output) / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".writing")
    t.to_parquet(temp, index=False)
    temp.replace(path)
    return relative


def lumoda_seasons(path: int) -> tuple[str, ...]:
    """The seasons the Lumoda record is measured in: the test seasons (on path 0 the calibration seasons
    too)."""
    return constants.TEST_SEASONS + (constants.CALIBRATION_SEASONS if int(path) == 0 else ())


def measurement_record(k, P: GamePath, ks: RunSpec) -> dict:
    """A run's measurement fields (module note)."""
    w = P.w
    if ks.arm == LUMODA:
        mtr, qrt, files = {}, {}, {}
        for s in lumoda_seasons(ks.path):
            t = P.lumoda_table(s)
            mtr[s] = metrics.summarise(t)
            qrt[s] = _records(metrics.quartiles(k, w, s, P.lumoda_str(s), table=t))
            files[s] = _write_table(P.setup, f"{ks.name}_{s}", t)
        return {"metrics": mtr, "quartiles": qrt, "option_table": files, "valid": True}
    s = ks.season
    t = metrics.option_table(k, w, s)
    cons = metrics.conservation(k, P.lumoda, ARMS[ks.arm].mode, w)
    return {"metrics": metrics.summarise(t),
            "quartiles": _records(metrics.quartiles(k, w, s, P.lumoda_str(s), table=t)),
            "accuracy": metrics.accuracy(k, w), "conservation": cons,
            "side_effects": metrics.side_effects(k, P.lumoda, w, s),
            "option_table": _write_table(P.setup, ks.name, t), "valid": all(bool(v) for v in cons.values())}


def _tables_exist(setup: Setup, record: dict) -> bool:
    d = record.get("option_table")
    paths = list(d.values()) if isinstance(d, dict) else [d]
    return bool(paths) and all(isinstance(y, str) and (Path(setup.output) / y).exists() for y in paths)


def _plain(x):
    """The form written to JSON (numpy types to Python); the record in memory equals the one on disk."""
    if isinstance(x, dict):
        return {str(a): _plain(v) for a, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, pd.Timestamp):
        return x.date().isoformat()
    return x


def _arm_parameters(k) -> dict:
    p = dict(((k.meta.get("policies") or {}).get("markdown") or {}).get("parameters") or {})
    if "test_options" in p:
        p["test_option_count"] = len(p.pop("test_options"))
    return p


def measure_code() -> str:
    """The measure code's digest (module note; `MEASURE_DIGEST`, built at import)."""
    return MEASURE_DIGEST


def run_one(ks: RunSpec, P: GamePath, cal: dict | None, previous: dict | None = None, force: bool = False) -> dict:
    """A run (from the cache or new) and its measurement; the record dict (module note). If `previous`
    (this run's old record) has the same run key, Lumoda key and measure code and its option table is on
    disk, it is not measured again (with `force` it always is)."""
    if ks.path != P.path:
        raise ValueError(f"{ks.name}: path {ks.path}, GamePath {P.path}")
    t0 = time.perf_counter()
    k = P.run(ks, cal)
    t1 = time.perf_counter()
    code = measure_code()
    lum = P.lumoda.meta["key"]
    if (not force and previous and previous.get("key") == k.meta["key"] and previous.get("measure_code") == code
            and previous.get("lumoda_key") == lum and _tables_exist(P.setup, previous)):
        measured, did = {a: previous[a] for a in MEASURE_FIELDS if a in previous}, False
    else:
        measured, did = measurement_record(k, P, ks) | {"measure_seconds": round(time.perf_counter() - t1, 1)}, True
    record = _plain({"name": ks.name, "path": ks.path, "arm": ks.arm, "season": ks.season, "value": ks.value,
                     "calibration": ks.value is not None,
                     "description": "Lumoda (the v4 rule)" if ks.arm == LUMODA else ARMS[ks.arm].description,
                     "parameters": _arm_parameters(k), "key": k.meta["key"], "lumoda_key": lum,
                     "measure_code": code, "demand_seed": k.meta.get("demand_seed"),
                     "engine_seconds": k.meta.get("engine_seconds"), "run_seconds": k.meta.get("total_seconds"),
                     "peak_memory_gb": k.meta.get("peak_memory_gb"), **measured})
    from_cache = bool(k.from_cache)
    del k
    gc.collect()
    o = record["metrics"]
    contribution = o.get("contribution") if ks.arm != LUMODA else {s: v["contribution"] for s, v in o.items()}
    ia_game._progress(ks.name, time.perf_counter() - t0, from_cache, P.setup.progress_path,
                      measured=did, engine_seconds=record["engine_seconds"], peak_gb=record["peak_memory_gb"],
                      measure_seconds=record.get("measure_seconds"), process_peak_gb=engine._peak_memory_gb(),
                      contribution=contribution, valid=record["valid"])
    return record


def totals_record(runs: dict, setup: Setup) -> dict:
    """`totals[path][arm]`: the sum of the two test seasons (module note); a (path, arm) with a missing
    record or a different measure code is left out."""
    result: dict = {}
    for path in (0, *PATHS):
        for arm in (LUMODA, *(PATH0_ARMS + ABLATION_ARMS if path == 0 else PATH_ARMS)):
            if arm == LUMODA:
                r = runs.get(run_name(path, LUMODA))
                if not r or not _tables_exist(setup, r):
                    continue
                files, records = [r["option_table"].get(s) for s in constants.TEST_SEASONS], [r]
                if None in files:
                    continue
                side = None
            else:
                records = [runs.get(run_name(path, arm, s)) for s in constants.TEST_SEASONS]
                if not all(records) or not all(_tables_exist(setup, r) for r in records):
                    continue
                files = [r["option_table"] for r in records]
                side = {a: sum(float(r["side_effects"][a]) for r in records) for a in records[0]["side_effects"]}
            if len({r["measure_code"] for r in records}) != 1:
                continue
            t = pd.concat([pd.read_parquet(Path(setup.output) / d) for d in files], ignore_index=True)
            result.setdefault(str(path), {})[arm] = {
                "metrics": metrics.summarise(t), **({"side_effects": side} if side is not None else {}),
                "valid": all(bool(r["valid"]) for r in records), "runs": [r["name"] for r in records]}
    return _plain(result)


def run_all(block: str = ALL, setup: Setup | None = None, *, names=None, path: int | None = None,
            cache_only: bool = False, force: bool = False) -> dict:
    """Runs and measures the grid (`grid_list(block, path)`; with `names` only those run names or arms) in
    order; `game.json` after every run. A restarted grid resumes from the cache. `cache_only`: a run not
    in the cache is skipped, not run (`measure`); `force`: measured even if the record matches."""
    setup = Setup() if setup is None else setup
    todo = [k for k in grid_list(block, path)
            if names is None or k.name in names or k.arm in names]
    record = ia_game.read_json(setup.game_path)
    if record.get("scale", setup.scale) != setup.scale:
        raise ValueError(f"{setup.game_path} is at scale {record['scale']}; this grid {setup.scale}")
    record["scale"] = setup.scale
    runs, paths = record.setdefault("runs", {}), record.setdefault("paths", {})
    cal = read_calibration(setup) if any((k.arm in CAL_VALUES or k.arm in ABLATION_ARMS) and k.value is None
                                         for k in todo) else None
    P, oracle = None, {}
    for ks in todo:
        if P is None or P.path != ks.path:
            P = None
            gc.collect()                                  # the previous path's tables are released
            P = GamePath(ks.path, setup, oracle)
        if cache_only and not P.in_cache(ks, cal):
            ia_game._progress(ks.name, 0.0, False, setup.progress_path, skipped="not in the cache")
            continue
        runs[ks.name] = run_one(ks, P, cal, runs.get(ks.name), force=force)
        paths[str(P.path)] = {**paths.get(str(P.path), {}), **P.info()}
        record["totals"] = totals_record(runs, setup)
        ia_game.write_json(setup.game_path, record)
    return record


def earliest_decision(w, season: str) -> str:
    """The earliest free decision day of the season's Collection options (a date; for the calibration
    records, the calibration seasons' counterpart of `LEARNING_END`)."""
    g = int(source.decision_window(w.options, source.season_options(w.options, season), "free").min())
    return str(np.datetime64(constants.DAY_ZERO, "D") + np.timedelta64(g, "D"))


def calibrate(setup: Setup | None = None, cache_only: bool = False, force: bool = False) -> dict:
    """18 calibration runs, the choice and `calibration.json` (module note)."""
    setup = Setup() if setup is None else setup
    record = run_all("calibration", setup, cache_only=cache_only, force=force)
    choice = choose_calibration(record["runs"])
    w = engine.world(setup.scale)
    choice = {"scale": setup.scale, **choice, "measure_code": measure_code(),
              "lumoda_key": record["runs"][run_name(0, "rule", constants.CALIBRATION_SEASONS[0], 1.0)]["lumoda_key"],
              "criterion": "contribution (the sum of the two calibration seasons)",
              "earliest_decision": {s: earliest_decision(w, s) for s in constants.CALIBRATION_SEASONS}}
    ia_game.write_json(setup.calibration_path, choice)
    return choice


# ---------------------------------------------------------------------------
# The measure code's digest
# ---------------------------------------------------------------------------


def measure_texts() -> dict[str, str]:
    """The inputs of the measure digest: `metrics.py`, `referee.py`, the source of `MEASURE_FUNCTIONS`, the
    repr of `ARMS` (the conservation mode) (line ends LF)."""
    m = {Path(y).name: Path(y).read_bytes().replace(b"\r\n", b"\n").decode("utf-8")
         for y in (metrics.__file__, referee.__file__)}
    for name in MEASURE_FUNCTIONS:
        obj = globals()[name.split(".")[0]]
        for part in name.split(".")[1:]:
            obj = vars(obj)[part]
        m[name] = inspect.getsource(obj).replace("\r\n", "\n")
    m["ARMS"] = repr(ARMS)
    return m


def measure_digest(texts: dict[str, str], version: int) -> str:
    h = hashlib.sha256()
    for name in sorted(texts):
        h.update(name.encode("utf-8") + b"\0" + texts[name].encode("utf-8") + b"\0")
    h.update(f"version={int(version)}".encode())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _setup(scale: str) -> Setup:
    scale = scale.lower()
    return Setup(scale=scale, output=OUTPUT if scale == "full" else OUTPUT / "small")


def main(argv=None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(prog="python -m markdown_calendar.game")
    sub = ap.add_subparsers(dest="command", required=True)
    ca = sub.add_parser("calibration", help="18 calibration runs and output/calibration.json")
    gr = sub.add_parser("grid", help="the test grid (output/game.json, output/progress.jsonl)")
    gr.add_argument("--block", default=ALL, choices=["path0", "paths", "ablation", ALL])
    gr.add_argument("--path", type=int, default=None, help="only this path")
    gr.add_argument("--name", action="append", help="only this run (or arm); repeatable")
    me = sub.add_parser("measure", help="measure every cached run again (no runs)")
    me.add_argument("--force", action="store_true", help="measure again even with the same measure code")
    for p in (ca, gr, me):
        p.add_argument("--scale", default="FULL", type=str.upper, choices=["FULL", "SMALL"])
    a = ap.parse_args(argv)
    ia_game.keep_awake()
    t0 = time.perf_counter()
    setup = _setup(a.scale)
    if a.command == "calibration":
        choice = calibrate(setup)
        print(f"calibration: α {choice['rule']['alpha']}, uniform {choice['uniform']['rate']}", flush=True)
    elif a.command == "grid":
        run_all(a.block, setup, names=None if a.name is None else set(a.name), path=a.path)
    else:
        calibrate(setup, cache_only=True, force=a.force)
        run_all(ALL, setup, cache_only=True, force=a.force)
        run_all("ablation", setup, cache_only=True, force=a.force)
    print(f"{a.command} done: {time.perf_counter() - t0:.0f} s", flush=True)


# The measure code's digest, once at import (after every function is defined)
MEASURE_DIGEST = measure_digest(measure_texts(), MEASURE_VERSION)


if __name__ == "__main__":
    main()
