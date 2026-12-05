"""The game: the plan cache, the grid and the measurement (spec §0 K8, K12, K22; Rulings R7, R17, R24).

    .venv/Scripts/python -m broken_sizes.game plans  --block path0 [--path P] [--scale SMALL]   # plans, no simulation
    .venv/Scripts/python -m broken_sizes.game grid   --block path0 [--path P] [--scale SMALL]   # Lumoda, plans, runs
    .venv/Scripts/python -m broken_sizes.game measure [--force] [--scale SMALL]                 # measure what is cached

`--block` ∈ {path0, ablation, paths, all}. FULL output `output/` (runs `output/runs/`), SMALL `output/small/`.

This module is on the measurement side (`simulation.RUN_EXCLUDED`; `tests/test_leak.py` MEASURE): it builds
the arms' plans with the decision modules, runs them with `simulation.run` and measures them with `metrics`;
the referee builds the oracle's input.

**Arms** (K8; `ARMS`). `rule` = `rule.rule_plan(g)`; `rule_28` = the same rule, scored on the last 28 days
only; `opt` = `model.solve(g, forecast.horizon_demand(g, lt), lt.salvage, medium package)`, no set condition,
every store may donate; `opt_set` = the same with the set condition, donors only broken pairs; `oracle` =
`opt` with `referee.oracle_input(w, lumoda, g, cells, lt.returns["store"])` in place of the demand (K22; the
cells are the forecast's cells). Before the oracle is solved, price_full ≥ price_markdown ≥ 0 is checked in
every cell (`oracle_price_check`, Ruling R17).

**Grid** (K12; `grid_list`, 47 FULL runs). Blocks: `path0` = path 0's Lumoda + {rule, opt, opt_set, oracle} ×
{AW24, SS25}; `ablation` = rule_28 × 2 seasons (path 0); `paths` = for each of paths 1–4 its Lumoda + 8 arm runs
(`--path P` P only). Names: Lumoda `simulation.lumoda_name(p)`; an arm run on path 0 `<arm>_<season>`, on path
p `p<p>_<arm>_<season>`. The SMALL grid has the same shape.

**Path** (`PathInputs`, per path, lazy). (1) The Lumoda run (from the cache or run); (2) the schedule
`simulation.schedule(lumoda)` (replayed in every arm, K6, K23); (3) the decision input, both seasons on one
connection: `decision_database` → `source.decision_input(con, season)` and `forecast.learnt(con, season,
cache=output/learning, source_identity=identity)`; `forecast.horizon_demand` once per season. In FULL the
connection is `simulation.decision_database` (path 0 the published v4, identity None; path p the published
form of that path's Lumoda run, identity the run's key). In the SMALL world the published v4 is the FULL
world's data; so SMALL path 0 is also built from the published form of the Lumoda run (the Markdown calendar
`Setup.is_published` pattern; unchanged because `simulation.py` enters the run key). The grid first builds
all of a path's plans, releases the connection and the inputs, then runs the arm runs in turn.

**Plan cache** (`build_plan`). `output/plans/<arm>_<season>_p<path>_<key[:20]>.parquet` (the moves) and
`.json` (key, content, identity, info; Parquet first, then JSON, each written under a temporary name and moved
into place). The key content (`plan_content`): arm, season, path, scale, the key of the path's Lumoda run,
the code digest of the decision closure (`decision_code_digest`), the PuLP version (the CBC solution depends
on the version; an addition, free). The decision closure: the case's decision modules (`DECISION_MODULES`,
with the canonical order `ordering` and the Initial allocation `ordering` it builds on), the Markdown
calendar `learning` / `source` / `constants` / `ordering`, the closure of the `retail_analytics` modules they
import (`engine.shared_closure`, as in the run key), for `oracle` also `referee.py`; and the source of this
module's functions that shape the plan (`DECISION_FUNCTIONS`: the arm wiring, the info conversion, building
the decision input); line ends turned to LF (like `simulation.case_code_digest`). `info["input"] = {"path":
path, "lumoda_key": …}` (Ruling R7); a rule plan's score table is not written, `score_count` instead (Ruling
R24). A plan read from the cache whose input is not the requested path and Lumoda key, or whose identity
differs from the recorded one, is a `ValueError` (path p's decision cannot have been built from path 0's
data; Review Focus). The plan enters the run's key through its identity (`simulation` module note).

**Measurement** (`measure`, `measure_record`). For every grid run in the cache: `metrics.conservation`; if a
field is False the record is `valid: false` with no measurement; otherwise `metrics.measure`.
`output/game.json`: `scale`, `lumoda[path]` (name, key, times), `runs[name]` (name, arm, season, path, run key,
Lumoda key, plan identity, `measure_digest`, conservation, valid, measurement, times and peak memory). The
measurement cache (Size and pack R14/R18, the Markdown calendar pattern): if the run key, the Lumoda key, the
plan identity and the measurement code (`MEASURE_DIGEST`: `metrics.py` and the case modules it imports, the
source of this module's `MEASURE_FUNCTIONS`, `MEASURE_VERSION`) are the same, nothing is measured again
(`--force` measures). A run whose plan or run (or the path's Lumoda) is not in the cache is skipped; an old
record is replaced with `{valid: false, measurement: None, skipped: reason}` (the Lumoda record too), so an old
measurement never looks valid. `measure` neither runs nor builds plans. After each measurement `game.json`
(written under a temporary name and moved into place). Forecast accuracy in `forecast[path]` (R27).

**Progress** `output/progress.jsonl` (Initial allocation `game._progress`): one line per plan, run, learning
and measurement (`kind`, time, from the cache, the process's peak memory `process_peak_gb`; for a run the
engine's time and the run's peak memory).
"""

import argparse
import contextlib
import functools
import gc
import hashlib
import importlib.metadata
import inspect
import json
import sys
import tempfile
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import duckdb
import markdown_calendar
import numpy as np
import pandas as pd
from initial_allocation import constants as ia_constants
from initial_allocation import engine
from initial_allocation import game as ia_game
from initial_allocation import ordering as ia_ordering

from broken_sizes import constants, forecast, metrics, model, referee, rule, simulation, source
from broken_sizes.plan import Plan

PACKAGE_ROOT = simulation.PACKAGE_ROOT
OUTPUT = PACKAGE_ROOT.parent / "output"
LUMODA = "lumoda"
ARMS = ("rule", "rule_28", "opt", "opt_set", "oracle")
MAIN_ARMS = ("rule", "opt", "opt_set", "oracle")              # on every path
ABLATION_ARMS = ("rule_28",)                                  # path 0 only (the `ablation` block)
PATHS = tuple(range(ia_constants.PATH_COUNT))                 # Initial allocation's 5 demand paths
BLOCKS = ("path0", "ablation", "paths")
ALL = "all"
# The decision closure (the plan key): the arms' decision code and the Markdown calendar modules it imports
DECISION_MODULES = ("constants", "source", "measures", "eligibility", "forecast", "rule", "model", "plan", "ordering")
MARKDOWN_MODULES = ("learning", "source", "constants", "ordering")
# The code in this module that shapes the plan (arm wiring, info conversion, building the decision input): its
# source enters the decision code digest
DECISION_FUNCTIONS = ("_compute_plan", "build_plan", "_input", "oracle_price_check", "decision_database",
                      "PathInputs._connection", "PathInputs.decision_input", "PathInputs.learnt",
                      "PathInputs.demand")
# The measurement code: metrics.py and the case modules it imports (kept equal by a test) + MEASURE_FUNCTIONS.
# MEASURE_VERSION: raised by one with every fix that changes the measurement but lies outside this scope.
MEASURE_MODULES = ("metrics", "source", "measures", "plan", "constants", "ordering")
MEASURE_FUNCTIONS = ("measure_record", "accuracy_metrics", "forecast_accuracy")
MEASURE_VERSION = 1


# ---------------------------------------------------------------------------
# Grid
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RunSpec:
    """One run of the grid: Lumoda (`arm == "lumoda"`, season None) or an arm's run in one season."""

    arm: str
    season: str | None
    path: int

    @property
    def name(self) -> str:
        return run_name(self.arm, self.season, self.path)


def run_name(arm: str, season: str | None, path: int) -> str:
    """The run's name (module note); a wrong combination is a `ValueError`."""
    path = int(path)
    if path not in PATHS:
        raise ValueError(f"path must be one of {PATHS}: {path}")
    if arm == LUMODA:
        if season is not None:
            raise ValueError("a Lumoda run has no season (both seasons are measured from the same run)")
        return simulation.lumoda_name(path)
    if arm not in ARMS:
        raise ValueError(f"unknown arm: {arm!r} (arms: {ARMS})")
    if season not in constants.TEST_SEASONS:
        raise ValueError(f"an arm run is in one of {constants.TEST_SEASONS}: {season!r}")
    if arm in ABLATION_ARMS and path != 0:
        raise ValueError(f"{arm} runs on path 0 only (K8): path {path}")
    return f"{arm}_{season}" if path == 0 else f"p{path}_{arm}_{season}"


def _path_specs(path: int, arms: tuple[str, ...], lumoda: bool) -> list[RunSpec]:
    specs = [RunSpec(LUMODA, None, path)] if lumoda else []
    return specs + [RunSpec(a, s, path) for s in constants.TEST_SEASONS for a in arms]


def block_list(block: str, path: int | None = None) -> list[RunSpec]:
    """The block's runs in order (module note); `all` the whole grid. With `path`, only that path's (a
    `ValueError` if the block does not have that path)."""
    if block not in (*BLOCKS, ALL):
        raise ValueError(f"the block must be one of {BLOCKS} or 'all': {block!r}")
    specs: list[RunSpec] = []
    if block in ("path0", ALL):
        specs += _path_specs(0, MAIN_ARMS, lumoda=True)
    if block in ("ablation", ALL):
        specs += _path_specs(0, ABLATION_ARMS, lumoda=False)
    if block in ("paths", ALL):
        for p in PATHS[1:]:
            specs += _path_specs(p, MAIN_ARMS, lumoda=True)
    if path is not None:
        if int(path) not in {s.path for s in specs}:
            raise ValueError(f"the {block} block has no path {path}")
        specs = [s for s in specs if s.path == int(path)]
    return specs


def grid_list(scale: str = "full") -> list[RunSpec]:
    """The whole grid (K12): path0 + ablation + paths; 47 runs in FULL, the same shape in SMALL."""
    if str(scale).lower() not in engine.SCALES:
        raise ValueError(f"the scale must be one of {sorted(engine.SCALES)}: {scale!r}")
    return block_list(ALL)


def _by_path(specs: list[RunSpec]) -> dict[int, list[RunSpec]]:
    result: dict[int, list[RunSpec]] = {}
    for s in specs:
        result.setdefault(s.path, []).append(s)
    return result


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Setup:
    """Where the runs and the output go (FULL by default; tests in the SMALL world, in a temporary folder)."""

    scale: str = "full"
    cache: Path = simulation.RUN_DIR
    output: Path = OUTPUT

    @property
    def plans(self) -> Path:
        return Path(self.output) / "plans"

    @property
    def learning(self) -> Path:
        return Path(self.output) / "learning"

    @property
    def game_path(self) -> Path:
        return Path(self.output) / "game.json"

    @property
    def progress_path(self) -> Path:
        return Path(self.output) / "progress.jsonl"


def default_setup(scale: str = "full") -> Setup:
    """The scale's default setup: FULL `output/` (runs `output/runs/`), SMALL `output/small/`."""
    scale = str(scale).lower()
    if scale not in engine.SCALES:
        raise ValueError(f"the scale must be one of {sorted(engine.SCALES)}: {scale!r}")
    if scale == "full":
        return Setup()
    return Setup(scale=scale, cache=OUTPUT / scale / "runs", output=OUTPUT / scale)


def _setup(scale: str, s: Setup | None) -> Setup:
    s = default_setup(scale) if s is None else s
    if s.scale != str(scale).lower():
        raise ValueError(f"the scales disagree: setup {s.scale!r}, asked {scale!r}")
    return s


def _progress(s: Setup, name: str, seconds: float, from_cache: bool, **extra) -> None:
    ia_game._progress(name, seconds, from_cache, s.progress_path, **extra, process_peak_gb=engine._peak_memory_gb())


# ---------------------------------------------------------------------------
# The code digest of the decision closure
# ---------------------------------------------------------------------------


def decision_code_files(arm: str) -> dict[str, Path]:
    """The code that fixes the arm's plan (module note "Plan cache"): relative name → file, sorted."""
    files = {f"broken_sizes/{m}.py": PACKAGE_ROOT / f"{m}.py" for m in DECISION_MODULES}
    if arm == "oracle":
        files["broken_sizes/referee.py"] = PACKAGE_ROOT / "referee.py"
    files["initial_allocation/ordering.py"] = Path(ia_ordering.__file__).resolve()
    md_root = Path(markdown_calendar.__file__).resolve().parent
    files |= {f"markdown_calendar/{m}.py": md_root / f"{m}.py" for m in MARKDOWN_MODULES}
    shared_root = Path(engine.CODE_ROOTS["shared"])
    shared = engine.shared_closure(list(files.values()), shared_root, seed=())
    files |= {f"shared/{m}.py": shared_root / f"{m}.py" for m in shared}
    return dict(sorted(files.items()))


def code_digest(files: dict[str, Path]) -> str:
    """sha256 of relative name + content (line ends LF)."""
    digest = hashlib.sha256()
    for name in sorted(files):
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(Path(files[name]).read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()


def _source(name: str) -> str:
    """The source of this module's function `name` (`f` or `Class.f`), from the object at call time (LF)."""
    obj = globals()[name.split(".")[0]]
    for part in name.split(".")[1:]:
        obj = vars(obj)[part]
    obj = getattr(obj, "__wrapped__", obj)                      # contextmanager
    return inspect.getsource(obj).replace("\r\n", "\n")


def decision_texts(arm: str) -> dict[str, str]:
    """The inputs of the decision code digest: the contents of `decision_code_files` and the source of
    `DECISION_FUNCTIONS` (LF)."""
    t = {name: p.read_bytes().replace(b"\r\n", b"\n").decode("utf-8") for name, p in decision_code_files(arm).items()}
    return t | {name: _source(name) for name in DECISION_FUNCTIONS}


def decision_code_digest(arm: str) -> str:
    """The digest of the arm's decision closure (module note "Plan cache"; for the oracle `referee.py` too).
    Built from the files and the functions' source at every call."""
    t = decision_texts(arm)
    h = hashlib.sha256()
    for name in sorted(t):
        h.update(name.encode("utf-8") + b"\0" + t[name].encode("utf-8") + b"\0")
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Plan cache
# ---------------------------------------------------------------------------


def _version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def plan_content(arm: str, season: str, path: int, scale: str, lumoda_key: str) -> dict:
    """The content of the plan key (module note)."""
    run_name(arm, season, path)                                   # checks the combination
    return {"arm": arm, "season": season, "path": int(path), "scale": str(scale).lower(),
            "lumoda_key": str(lumoda_key), "code": decision_code_digest(arm), "pulp": _version("pulp")}


def plan_key(content: dict) -> str:
    return hashlib.sha256(json.dumps(content, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _plan_stem(s: Setup, content: dict, key: str) -> Path:
    return s.plans / f"{content['arm']}_{content['season']}_p{content['path']}_{key[:20]}"


def _input(path: int, lumoda_key: str) -> dict:
    return {"path": int(path), "lumoda_key": str(lumoda_key)}


def write_plan(s: Setup, p: Plan, content: dict) -> None:
    """Writes the plan to the cache (Parquet then JSON; each under a temporary name, then moved into place)."""
    if (p.arm, p.season) != (content["arm"], content["season"]):
        raise ValueError(f"plan {p.arm}/{p.season}, content {content['arm']}/{content['season']}")
    key = plan_key(content)
    stem = _plan_stem(s, content, key)
    stem.parent.mkdir(parents=True, exist_ok=True)
    pq = stem.with_suffix(".parquet")
    temp = pq.with_name(pq.name + ".writing")
    p.moves.to_parquet(temp, index=False)
    temp.replace(pq)
    ia_game.write_json(stem.with_suffix(".json"), {"key": key, "content": content, "identity": p.identity,
                                                   "arm": p.arm, "season": p.season, "info": p.info})


def _read_plan(s: Setup, content: dict) -> Plan | None:
    """The cached plan (None if absent); a `ValueError` if its key, input or identity does not match."""
    key = plan_key(content)
    stem = _plan_stem(s, content, key)
    js, pq = stem.with_suffix(".json"), stem.with_suffix(".parquet")
    if not (js.exists() and pq.exists()):
        return None
    d = json.loads(js.read_text(encoding="utf-8"))
    if d.get("key") != key:
        raise ValueError(f"{js.name}: the key does not match")
    expected = _input(content["path"], content["lumoda_key"])
    if (d.get("info") or {}).get("input") != expected:
        raise ValueError(f"{js.name}: the plan's input is {(d.get('info') or {}).get('input')}, expected {expected} "
                         "(the plan was built from another path's or another Lumoda run's data)")
    p = Plan(arm=d["arm"], season=d["season"], moves=pd.read_parquet(pq), info=d["info"])
    if p.identity != d.get("identity"):
        raise ValueError(f"{js.name}: the identity of the plan built from the Parquet differs from the recorded one")
    return p


def _check_lumoda(lumoda_run, path: int, scale: str) -> None:
    meta = lumoda_run.meta
    if meta.get("types") != {}:
        raise ValueError(f"a Lumoda run was expected (no injected hook): {sorted(meta.get('types') or {})}")
    run_path = int((meta.get("parameters") or {}).get("path", 0))
    if run_path != int(path):
        raise ValueError(f"the Lumoda run is path {run_path}'s, path {path} was asked for")
    if meta.get("scale") != scale:
        raise ValueError(f"the Lumoda run's scale is {meta.get('scale')!r}, {scale!r} was asked for")


def oracle_price_check(demand: pd.DataFrame) -> None:
    """Ruling R17: price_full ≥ price_markdown ≥ 0 in every cell (the program's concavity condition); the cells
    that break it are a `ValueError`."""
    pf, pm = demand["price_full"].to_numpy(dtype=float), demand["price_markdown"].to_numpy(dtype=float)
    bad = ~((pf >= pm) & (pm >= 0))                                 # NaN is bad too
    if bad.any():
        h = demand.loc[bad, ["store_id", "product_id", "price_full", "price_markdown"]]
        sample = ", ".join(f"({r.store_id}, {r.product_id}: {r.price_full:.2f} / {r.price_markdown:.2f})"
                           for r in h.head(10).itertuples())
        raise ValueError(f"{int(bad.sum())} cells of the oracle input break price_full ≥ price_markdown ≥ 0: {sample}")


def _compute_plan(arm: str, season: str, inputs: "PathInputs") -> Plan:
    """The arm's plan (module note "Arms"); the inputs are the path's decision input, learnt values and horizon
    demand."""
    g = inputs.decision_input(season)
    if arm == "rule":
        return rule.rule_plan(g)
    if arm == "rule_28":
        return rule.rule_plan(g, windows=(28,), arm="rule_28")
    lt, demand = inputs.learnt(season), inputs.demand(season)
    package = constants.COST_PACKAGES[constants.DECISION_PACKAGE]
    if arm in ("opt", "opt_set"):
        set_ = arm == "opt_set"
        return model.solve(g, demand, lt.salvage, package, set_condition=set_, donor_broken_only=set_, arm=arm)
    if arm == "oracle":
        od = referee.oracle_input(inputs.w, inputs.lumoda, g, demand[["store_id", "product_id"]], lt.returns["store"])
        oracle_price_check(od)
        return model.solve(g, od, lt.salvage, package, set_condition=False, donor_broken_only=False, arm="oracle")
    raise ValueError(f"unknown arm: {arm!r}")


def build_plan(arm: str, season: str, path: int, scale: str, lumoda_run, *, setup: Setup | None = None,
               inputs: "PathInputs | None" = None, build: bool = True) -> Plan | None:
    """The arm's `season` plan on path `path`, from the cache or built (module note "Plan cache"). `lumoda_run`
    must be the path's Lumoda run; with `inputs` (`PathInputs`) the decision input comes from it (the same
    path and the same Lumoda run), otherwise it opens its own connection. `build=False`: None if not cached
    (no build)."""
    scale = str(scale).lower()
    s = _setup(scale, setup)
    _check_lumoda(lumoda_run, path, scale)
    lum_key = lumoda_run.meta["key"]
    content = plan_content(arm, season, path, scale, lum_key)
    p = _read_plan(s, content)
    if p is not None or not build:
        return p
    if inputs is None:
        with PathInputs(path, s, lumoda=lumoda_run) as P:
            return build_plan(arm, season, path, scale, lumoda_run, setup=s, inputs=P)
    if inputs.path != int(path) or inputs.setup.scale != scale:
        raise ValueError(f"inputs path {inputs.path} / {inputs.setup.scale}, plan path {path} / {scale}")
    if inputs.lumoda.meta["key"] != lum_key:
        raise ValueError("the inputs' Lumoda run is not the plan's Lumoda run")
    t0 = time.perf_counter()
    raw = _compute_plan(arm, season, inputs)
    info = dict(raw.info)
    if "scores" in info:
        info["score_count"] = len(info.pop("scores"))
    info["input"] = _input(path, lum_key)
    write_plan(s, Plan(arm=raw.arm, season=raw.season, moves=raw.moves, info=info), content)
    p = _read_plan(s, content)
    _progress(s, f"plan_{arm}_{season}_p{path}", time.perf_counter() - t0, False, kind="plan",
              moves=len(p.moves), units=int(p.moves["units"].sum()), status=p.info.get("status"),
              gap=p.info.get("gap"))
    return p


# ---------------------------------------------------------------------------
# Path
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def decision_database(lumoda_run, path: int, scale: str) -> Iterator[tuple[duckdb.DuckDBPyConnection, str | None]]:
    """The connection of the plan's input and the learning cache's source identity (module note "Path"): FULL
    or path p > 0 `simulation.decision_database`; SMALL path 0 the published form of the Lumoda run in a
    temporary DuckDB file, the identity the run's key."""
    if scale == "full" or int(path) != 0:
        with simulation.decision_database(lumoda_run, path) as connection:
            yield connection
        return
    _check_lumoda(lumoda_run, 0, scale)
    with tempfile.TemporaryDirectory(prefix="broken_sizes_small_") as folder:
        t = simulation.published(lumoda_run)
        con = duckdb.connect(str(Path(folder) / "p0_published.duckdb"))
        try:
            for name in sorted(t):
                con.register("_table", t.pop(name))
                con.execute(f"create table {name} as select * from _table")
                con.unregister("_table")
            del t
            yield con, lumoda_run.meta["key"]
        finally:
            con.close()


class PathInputs:
    """A path's Lumoda run, schedule, decision inputs, plans and arm runs (module note), lazy. A context
    manager: on exit the decision connection closes and the inputs are released. With `lumoda` that run is
    used (it must be the path's Lumoda run)."""

    def __init__(self, path: int, setup: Setup, lumoda=None):
        self.path, self.setup = int(path), setup
        if lumoda is not None:
            _check_lumoda(lumoda, self.path, setup.scale)
            self.__dict__["lumoda"] = lumoda
        self._stack = contextlib.ExitStack()
        self._con: tuple | None = None
        self._g: dict = {}
        self._lt: dict = {}
        self._demand: dict = {}

    def __enter__(self) -> "PathInputs":
        return self

    def __exit__(self, *_) -> None:
        self.release_inputs()

    @functools.cached_property
    def w(self):
        return engine.world(self.setup.scale)

    def lumoda_prepared(self) -> simulation.Prepared:
        return simulation.prepare(simulation.lumoda_name(self.path), self.path, self.setup.scale, parameters={})

    def has_lumoda(self) -> bool:
        """Is the Lumoda run in memory or in the cache (without running)?"""
        return "lumoda" in vars(self) or simulation.in_cache(self.lumoda_prepared(), self.setup.cache)

    @functools.cached_property
    def lumoda(self):
        """The path's Lumoda run (from the cache or run)."""
        t0 = time.perf_counter()
        k = simulation.run(simulation.lumoda_name(self.path), self.path, self.setup.scale, parameters={},
                           cache=self.setup.cache, lazy=True)
        _progress(self.setup, simulation.lumoda_name(self.path), time.perf_counter() - t0, bool(k.from_cache),
                  kind="run", engine_seconds=k.meta.get("engine_seconds"), peak_gb=k.meta.get("peak_memory_gb"))
        return k

    @functools.cached_property
    def schedule(self) -> engine.Schedule:
        return simulation.schedule(self.lumoda)

    # --- decision inputs ---------------------------------------------------

    def _connection(self) -> tuple[duckdb.DuckDBPyConnection, str | None]:
        if self._con is None:
            self._con = self._stack.enter_context(decision_database(self.lumoda, self.path, self.setup.scale))
        return self._con

    def decision_input(self, season: str) -> source.DecisionInput:
        if season not in self._g:
            self._g[season] = source.decision_input(self._connection()[0], season)
        return self._g[season]

    def learnt(self, season: str):
        if season not in self._lt:
            con, identity = self._connection()
            t0 = time.perf_counter()
            self._lt[season] = forecast.learnt(con, season, cache=self.setup.learning, source_identity=identity)
            _progress(self.setup, f"p{self.path}_learning_{season}", time.perf_counter() - t0, False,
                      kind="learning", identity=self._lt[season].identity())
        return self._lt[season]

    def demand(self, season: str) -> pd.DataFrame:
        if season not in self._demand:
            self._demand[season] = forecast.horizon_demand(self.decision_input(season), self.learnt(season))
        return self._demand[season]

    def release_inputs(self) -> None:
        """Closes the decision connection and releases the inputs (so memory is free before the runs)."""
        self._stack.close()
        self._stack = contextlib.ExitStack()
        self._con = None
        self._g.clear()
        self._lt.clear()
        self._demand.clear()
        gc.collect()

    # --- plans and runs ----------------------------------------------------

    def plan(self, arm: str, season: str, build: bool = True) -> Plan | None:
        return build_plan(arm, season, self.path, self.setup.scale, self.lumoda, setup=self.setup, inputs=self,
                          build=build)

    def _run_arguments(self, spec: RunSpec, p: Plan) -> dict:
        if spec.path != self.path or spec.arm == LUMODA:
            raise ValueError(f"{spec.name}: not an arm run of this path (path {self.path})")
        if p.info.get("input") != _input(self.path, self.lumoda.meta["key"]):
            raise ValueError(f"{spec.name}: the plan's input {p.info.get('input')} is not this path's Lumoda run")
        return dict(name=spec.name, path=self.path, scale=self.setup.scale,
                    plan=simulation.transfer_plan(p, self.w), schedule=self.schedule,
                    decision_day=simulation.decision_day(spec.season),
                    parameters={"season": spec.season, "arm": spec.arm})

    def arm_prepared(self, spec: RunSpec, p: Plan) -> simulation.Prepared:
        return simulation.prepare(**self._run_arguments(spec, p))

    def run(self, spec: RunSpec):
        """The run's lazy record (from the cache or run; the plan from the cache or built)."""
        if spec.arm == LUMODA:
            if spec.path != self.path:
                raise ValueError(f"{spec.name}: path {spec.path}, PathInputs {self.path}")
            return self.lumoda
        p = self.plan(spec.arm, spec.season)
        t0 = time.perf_counter()
        k = simulation.run(**self._run_arguments(spec, p), cache=self.setup.cache, lazy=True)
        _progress(self.setup, spec.name, time.perf_counter() - t0, bool(k.from_cache), kind="run",
                  engine_seconds=k.meta.get("engine_seconds"), peak_gb=k.meta.get("peak_memory_gb"),
                  plan=p.identity[:12])
        return k


# ---------------------------------------------------------------------------
# Plans and grid
# ---------------------------------------------------------------------------


def plans(block: str = "path0", scale: str = "full", *, path: int | None = None, setup: Setup | None = None
          ) -> dict[str, Plan]:
    """Builds or reads from the cache all of the block's plans, without simulating; the path's Lumoda run must be
    cached (otherwise `ValueError`). Returns `<arm>_<season>_p<path>` → Plan."""
    s = _setup(scale, setup)
    result = {}
    for p, specs in _by_path(block_list(block, path)).items():
        with PathInputs(p, s) as P:
            if not P.has_lumoda():
                raise ValueError(f"path {p}'s Lumoda run is not in the cache ({s.cache}): run the grid first")
            for spec in specs:
                if spec.arm != LUMODA:
                    result[f"{spec.arm}_{spec.season}_p{p}"] = P.plan(spec.arm, spec.season)
    return result


def grid(block: str = "path0", scale: str = "full", *, path: int | None = None, setup: Setup | None = None
         ) -> list[dict]:
    """The block's runs in turn: per path Lumoda, all the plans (then the inputs are released), the arm runs.
    No measurement (`measure`). A restarted grid continues from the cache. Returns a summary per run."""
    s = _setup(scale, setup)
    summary = []
    for p, specs in _by_path(block_list(block, path)).items():
        with PathInputs(p, s) as P:
            arms = [spec for spec in specs if spec.arm != LUMODA]
            for spec in arms:
                P.plan(spec.arm, spec.season)
            P.release_inputs()
            for spec in specs:
                k = P.run(spec)
                summary.append({"name": spec.name, "key": k.meta["key"], "from_cache": bool(k.from_cache),
                                "engine_seconds": k.meta.get("engine_seconds"),
                                "peak_memory_gb": k.meta.get("peak_memory_gb")})
                del k
                gc.collect()
    return summary


# ---------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------


def measure_record(arm_run, lumoda_run, p: Plan, season: str) -> dict:
    """Conservation; if all True, the measurement (module note "Measurement"): {conservation, valid,
    measurement}."""
    conservation = metrics.conservation(arm_run, lumoda_run, p, constants.DECISION[season])
    valid = all(conservation.values())
    return {"conservation": conservation, "valid": valid,
            "measurement": metrics.measure(arm_run, lumoda_run, p, season) if valid else None}


ACCURACY_FIELDS = ("mu_full", "mu_markdown", "total")


def accuracy_metrics(forecast_: pd.DataFrame, oracle: pd.DataFrame) -> dict:
    """Two demand tables with the same cells in the same order (`forecast.COLUMNS`): per phase (`mu_full`,
    `mu_markdown`, their sum `total`) Σ forecast, Σ oracle, WAPE = Σ |forecast − oracle| ÷ Σ oracle and bias =
    (Σ forecast − Σ oracle) ÷ Σ oracle (None if Σ oracle is 0); `cells` the number of cells. A `ValueError` if
    the cells disagree."""
    a = forecast_[["store_id", "product_id"]].astype(str).to_numpy()
    b = oracle[["store_id", "product_id"]].astype(str).to_numpy()
    if a.shape != b.shape or (a != b).any():
        raise ValueError("accuracy: the forecast and the oracle must carry the same cells in the same order")
    result: dict = {"cells": int(len(a))}
    for field in ACCURACY_FIELDS:
        if field == "total":
            f = forecast_["mu_full"].to_numpy(dtype=float) + forecast_["mu_markdown"].to_numpy(dtype=float)
            o = oracle["mu_full"].to_numpy(dtype=float) + oracle["mu_markdown"].to_numpy(dtype=float)
        else:
            f, o = forecast_[field].to_numpy(dtype=float), oracle[field].to_numpy(dtype=float)
        sf, so = float(f.sum()), float(o.sum())
        result[field] = {"forecast": sf, "oracle": so, "wape": float(np.abs(f - o).sum()) / so if so else None,
                         "bias": (sf - so) / so if so else None}
    return result


def forecast_accuracy(P: "PathInputs", season: str, opt_plan: Plan) -> dict:
    """Ruling R27: `forecast.horizon_demand` (the forecast the arms see) against `referee.oracle_input` (the
    true demand, the same cells), on the path's decision input: `all` all the forecast's cells, `receiver` the
    `opt` plan's receiver cells ((receiver, product_id); `accuracy_metrics`). `receiver_cells` the plan's
    distinct receiver cells (all among the forecast's cells; otherwise `ValueError`). On the measurement side:
    it enters neither the decision nor the plan key."""
    if opt_plan.arm != "opt" or opt_plan.season != season:
        raise ValueError(f"an opt plan was expected ({season}): {opt_plan.arm}/{opt_plan.season}")
    g, lt, demand = P.decision_input(season), P.learnt(season), P.demand(season)
    od = referee.oracle_input(P.w, P.lumoda, g, demand[["store_id", "product_id"]], lt.returns["store"])
    receivers = set(zip(opt_plan.moves["receiver"].astype(str), opt_plan.moves["product_id"].astype(str)))
    key = pd.Series(list(zip(demand["store_id"].astype(str), demand["product_id"].astype(str))), dtype=object)
    chosen = key.isin(receivers).to_numpy()
    if int(chosen.sum()) != len(receivers):
        raise ValueError(f"{len(receivers) - int(chosen.sum())} receiver cells of the opt plan are not among the "
                         "forecast's cells")
    return {"all": accuracy_metrics(demand, od), "receiver": accuracy_metrics(demand[chosen], od[chosen]),
            "receiver_cells": len(receivers)}


def _measure_forecast(s: Setup, record: dict, P: "PathInputs", force: bool) -> None:
    """The forecast accuracy of the path's two seasons (`record["forecast"][path][season]`), if its inputs
    changed (the Lumoda key, the `opt` plan's identity, the measurement code, the oracle's decision code); if
    the `opt` plan is not cached the old record is invalid."""
    fc = record.setdefault("forecast", {}).setdefault(str(P.path), {})
    for season in constants.TEST_SEASONS:
        pl = P.plan("opt", season, build=False)
        if pl is None:
            if season in fc:
                fc[season] = {"valid": False, "accuracy": None, "skipped": "opt plan not in the cache"}
            continue
        key = {"lumoda_key": P.lumoda.meta["key"], "plan_identity": pl.identity,
               "measure_digest": measure_code(), "decision_code": decision_code_digest("oracle")}
        previous = fc.get(season) or {}
        if not force and previous.get("valid") and all(previous.get(a) == v for a, v in key.items()):
            continue
        t0 = time.perf_counter()
        accuracy = forecast_accuracy(P, season, pl)
        seconds = time.perf_counter() - t0
        fc[season] = json.loads(json.dumps({**key, "valid": True, "accuracy": accuracy,
                                            "measure_seconds": round(seconds, 1)}, default=_json_value))
        ia_game.write_json(s.game_path, record)
        _progress(s, f"p{P.path}_forecast_{season}", seconds, False, kind="forecast")
    P.release_inputs()


def measure_texts() -> dict[str, str]:
    """The inputs of the measurement digest (LF): `broken_sizes/<m>.py` (`MEASURE_MODULES`) and the source of
    `MEASURE_FUNCTIONS`."""
    t = {f"broken_sizes/{name}.py": (PACKAGE_ROOT / f"{name}.py").read_bytes().replace(b"\r\n", b"\n").decode("utf-8")
         for name in MEASURE_MODULES}
    for name in MEASURE_FUNCTIONS:
        t[name] = inspect.getsource(globals()[name]).replace("\r\n", "\n")
    return t


def measure_digest(texts: dict[str, str], version: int) -> str:
    h = hashlib.sha256()
    for name in sorted(texts):
        h.update(name.encode("utf-8") + b"\0" + texts[name].encode("utf-8") + b"\0")
    h.update(f"version={int(version)}".encode())
    return h.hexdigest()


def measure_code() -> str:
    """The digest of the measurement code (`MEASURE_DIGEST`, built at import)."""
    return MEASURE_DIGEST


def _current(previous: dict | None, key: str, lumoda_key: str, plan_identity: str, code: str) -> bool:
    return bool(previous) and (previous.get("key"), previous.get("lumoda_key"), previous.get("plan_identity"),
                               previous.get("measure_digest")) == (key, lumoda_key, plan_identity, code)


def _skip(s: Setup, records: dict, spec: RunSpec, reason: str) -> None:
    """A skipped run: a progress line; an old record is replaced with an invalid one (no old measurement
    stays)."""
    _progress(s, spec.name, 0.0, False, kind="measure", skipped=reason)
    if spec.name in records:
        records[spec.name] = {"name": spec.name, "arm": spec.arm, "season": spec.season, "path": spec.path,
                              "valid": False, "measurement": None, "skipped": reason}


def measure(force: bool = False, scale: str = "full", *, setup: Setup | None = None) -> dict:
    """Measures every grid run in the cache (module note "Measurement"); neither runs nor builds plans. Per path
    the two seasons' forecast accuracy `forecast[path][season]` (`_measure_forecast`; Ruling R27). Returns the
    content of `game.json`."""
    s = _setup(scale, setup)
    record = ia_game.read_json(s.game_path)
    if record.get("scale", s.scale) != s.scale:
        raise ValueError(f"{s.game_path} is at scale {record['scale']!r}; {s.scale!r} was asked for")
    record["scale"] = s.scale
    lumodas, runs = record.setdefault("lumoda", {}), record.setdefault("runs", {})
    for p, specs in _by_path(grid_list(s.scale)).items():
        P = PathInputs(p, s)
        if not P.has_lumoda():
            reason = "Lumoda run not in the cache"
            _progress(s, simulation.lumoda_name(p), 0.0, False, kind="measure", skipped=reason)
            if str(p) in lumodas:
                lumodas[str(p)] = {"name": simulation.lumoda_name(p), "valid": False, "skipped": reason}
            for spec in specs:
                if spec.arm != LUMODA:
                    _skip(s, runs, spec, reason)
            for season in list((record.get("forecast") or {}).get(str(p), {})):
                record["forecast"][str(p)][season] = {"valid": False, "accuracy": None, "skipped": reason}
            continue
        lum = P.lumoda
        lumodas[str(p)] = {"name": simulation.lumoda_name(p), "key": lum.meta["key"],
                           "demand_seed": lum.meta.get("demand_seed"), "engine_seconds": lum.meta.get("engine_seconds"),
                           "run_seconds": lum.meta.get("total_seconds"), "peak_memory_gb": lum.meta.get("peak_memory_gb")}
        ia_game.write_json(s.game_path, record)
        for spec in specs:
            if spec.arm == LUMODA:
                continue
            pl = P.plan(spec.arm, spec.season, build=False)
            if pl is None:
                _skip(s, runs, spec, "plan not in the cache")
                continue
            h = P.arm_prepared(spec, pl)
            if not simulation.in_cache(h, s.cache):
                _skip(s, runs, spec, "run not in the cache")
                continue
            code = measure_code()
            if not force and _current(runs.get(spec.name), h.key, lum.meta["key"], pl.identity, code):
                _progress(s, spec.name, 0.0, True, kind="measure", measured=False, valid=runs[spec.name]["valid"])
                continue
            t0 = time.perf_counter()
            k = P.run(spec)
            m = measure_record(k, lum, pl, spec.season)
            seconds = time.perf_counter() - t0
            runs[spec.name] = json.loads(json.dumps({
                "name": spec.name, "arm": spec.arm, "season": spec.season, "path": spec.path, "key": k.meta["key"],
                "lumoda_key": lum.meta["key"], "plan_identity": pl.identity, "measure_digest": code, **m,
                "measure_seconds": round(seconds, 1), "engine_seconds": k.meta.get("engine_seconds"),
                "run_seconds": k.meta.get("total_seconds"), "peak_memory_gb": k.meta.get("peak_memory_gb")},
                default=_json_value))
            del k
            gc.collect()
            ia_game.write_json(s.game_path, record)
            _progress(s, spec.name, seconds, True, kind="measure", measured=True, valid=m["valid"])
        _measure_forecast(s, record, P, force)
    ia_game.write_json(s.game_path, record)
    return record


def _json_value(x):
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x).__name__)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv=None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(prog="python -m broken_sizes.game")
    sub = ap.add_subparsers(dest="command", required=True)
    pl = sub.add_parser("plans", help="build the block's plans (needs the Lumoda runs; no simulation)")
    gr = sub.add_parser("grid", help="the block's Lumoda, plan and arm runs (no measurement)")
    for p in (pl, gr):
        p.add_argument("--block", required=True, choices=[*BLOCKS, ALL])
        p.add_argument("--path", type=int, default=None, help="this path only")
    me = sub.add_parser("measure", help="measure the cached runs (output/game.json; no runs)")
    me.add_argument("--force", action="store_true", help="measure again even if the measurement code is the same")
    for p in (pl, gr, me):
        p.add_argument("--scale", default="FULL", type=str.upper, choices=["FULL", "SMALL"])
    a = ap.parse_args(argv)
    ia_game.keep_awake()
    t0 = time.perf_counter()
    scale = a.scale.lower()
    if a.command == "plans":
        result = plans(a.block, scale, path=a.path)
        print(f"{len(result)} plans", flush=True)
    elif a.command == "grid":
        grid(a.block, scale, path=a.path)
    else:
        k = measure(force=a.force, scale=scale)["runs"]
        print(f"{sum(bool(r['valid']) for r in k.values())}/{len(k)} valid runs", flush=True)
    print(f"{a.command} done: {time.perf_counter() - t0:.0f} s", flush=True)


# The digest of the measurement code, once at import (after every function is defined)
MEASURE_DIGEST = measure_digest(measure_texts(), MEASURE_VERSION)


if __name__ == "__main__":
    main()
